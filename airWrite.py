import cv2
import numpy as np
import mediapipe as mp
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple, Optional

@dataclass
class Point:
    x: int
    y: int

@dataclass  
class Stroke:
    points: List[Point]
    color: Tuple[int, int, int]
    thickness: int
    is_eraser: bool

# --- CONFIGURATION ---
WINDOW_W, WINDOW_H = 1280, 720
FPS = 60

# Brush settings
MIN_BRUSH = 3
MAX_BRUSH = 50
DEFAULT_BRUSH = 8
eraser_thick = 60

# Premium Color Palette (BGR format)
COLORS = [
    (255, 105, 180),  # Hot Pink
    (255, 140, 0),    # Dark Orange
    (0, 215, 255),    # Gold
    (50, 205, 50),    # Lime Green
    (238, 130, 238),  # Violet
    (255, 255, 0),    # Cyan
    (0, 0, 255),      # Red
    (255, 255, 255),  # White
]

# UI Colors (Glassmorphism Dark Theme)
UI_BG = (20, 20, 30)
UI_ACCENT = (100, 150, 255)
UI_TEXT = (240, 240, 240)
UI_HIGHLIGHT = (255, 200, 100)

# State
class DrawState:
    def __init__(self):
        self.color_idx = 0
        self.brush_size = DEFAULT_BRUSH
        self.mode = "draw"  # "draw" or "erase"
        self.is_drawing = False
        self.history: List[Stroke] = []
        self.redo_stack: List[Stroke] = []
        self.current_stroke: Optional[Stroke] = None
        self.show_preview = True

state = DrawState()

# --- SETUP ---
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WINDOW_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WINDOW_H)
cap.set(cv2.CAP_PROP_FPS, 30)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# Canvas with alpha channel for smooth rendering
canvas = np.zeros((WINDOW_H, WINDOW_W, 3), np.uint8)
canvas_overlay = np.zeros((WINDOW_H, WINDOW_W, 4), np.uint8)

# Smooth cursor tracking
cursor_history = deque(maxlen=5)
smooth_x, smooth_y = 0, 0

# Animation states
header_alpha = 0.0
pip_scale = 0.0
last_action_time = 0

# --- HELPER FUNCTIONS ---

def lerp(a, b, t):
    """Linear interpolation for smooth animations"""
    return a + (b - a) * t

def get_distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

def get_angle(p1, p2, p3):
    """Calculate angle between three points"""
    a = math.dist((p1[0], p1[1]), (p2[0], p2[1]))
    b = math.dist((p2[0], p2[1]), (p3[0], p3[1]))
    c = math.dist((p1[0], p1[1]), (p3[0], p3[1]))
    if a * b == 0:
        return 0
    # Clamp value to avoid math domain error
    cos_val = (a**2 + b**2 - c**2) / (2 * a * b)
    cos_val = max(-1.0, min(1.0, cos_val))
    return math.degrees(math.acos(cos_val))

def are_fingers_up(lmList):
    """Enhanced finger detection with angle-based logic"""
    fingers = []
    
    # Wrist reference
    wrist = lmList[0]
    
    # Finger tip and PIP joints
    finger_configs = [
        (4, 2, 1),      # Thumb (tip, ip, mcp)
        (8, 6, 5),      # Index
        (12, 10, 9),    # Middle  
        (16, 14, 13),   # Ring
        (20, 18, 17),   # Pinky
    ]
    
    for tip, pip, mcp in finger_configs:
        # Use angle-based detection for more accuracy
        angle = get_angle(lmList[tip], lmList[pip], lmList[mcp])
        dist_tip = get_distance(lmList[tip], wrist)
        dist_pip = get_distance(lmList[pip], wrist)
        
        # Finger is up if angle is open AND tip is further than pip
        is_open = (angle > 160 or dist_tip > dist_pip * 1.15)
        fingers.append(1 if is_open else 0)
            
    return fingers

def smooth_cursor(x, y, factor=0.3):
    """Apply smoothing to cursor movement"""
    global smooth_x, smooth_y
    if smooth_x == 0 and smooth_y == 0:
        smooth_x, smooth_y = x, y
    smooth_x = lerp(smooth_x, x, factor)
    smooth_y = lerp(smooth_y, y, factor)
    return int(smooth_x), int(smooth_y)

def draw_glass_panel(img, x, y, w, h, alpha=0.85, corner_radius=15):
    """Draw glassmorphism panel with rounded corners"""
    overlay = img.copy()
    
    # Draw rounded rectangle
    cv2.rectangle(overlay, (x + corner_radius, y), (x + w - corner_radius, y + h), (*UI_BG, 180), -1)
    cv2.rectangle(overlay, (x, y + corner_radius), (x + w, y + h - corner_radius), (*UI_BG, 180), -1)
    
    # Draw corner circles
    cv2.circle(overlay, (x + corner_radius, y + corner_radius), corner_radius, (*UI_BG, 180), -1)
    cv2.circle(overlay, (x + w - corner_radius, y + corner_radius), corner_radius, (*UI_BG, 180), -1)
    cv2.circle(overlay, (x + corner_radius, y + h - corner_radius), corner_radius, (*UI_BG, 180), -1)
    cv2.circle(overlay, (x + w - corner_radius, y + h - corner_radius), corner_radius, (*UI_BG, 180), -1)
    
    # Blend
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    
    # Border
    cv2.rectangle(img, (x + corner_radius, y), (x + w - corner_radius, y + h), (*UI_ACCENT, 100), 2)
    cv2.rectangle(img, (x, y + corner_radius), (x + w, y + h - corner_radius), (*UI_ACCENT, 100), 2)

def draw_rounded_button(img, x, y, w, h, color, is_active, is_hovered=False, label=""):
    """Draw modern rounded button with glow and hover effects"""
    corner = 15
    
    # Expand hit area visually when hovered
    expand = 3 if is_hovered else 0
    
    # Outer glow for hover
    if is_hovered:
        glow = img.copy()
        cv2.rectangle(glow, (x-5, y-5), (x+w+5, y+h+5), (*UI_HIGHLIGHT, 100), corner+5)
        cv2.addWeighted(glow, 0.4, img, 0.6, 0, img)
    
    # Active state glow
    if is_active:
        glow = img.copy()
        cv2.rectangle(glow, (x-4, y-4), (x+w+4, y+h+4), (*UI_HIGHLIGHT, 180), corner+4)
        cv2.addWeighted(glow, 0.5, img, 0.5, 0, img)
    
    # Button background with gradient effect
    overlay = img.copy()
    bg_color = tuple(min(255, c + 40) for c in color) if is_hovered else color
    
    cv2.rectangle(overlay, (x + corner, y), (x + w - corner, y + h), (*bg_color, 220 if is_hovered else 180), -1)
    cv2.rectangle(overlay, (x, y + corner), (x + w, y + h - corner), (*bg_color, 220 if is_hovered else 180), -1)
    cv2.circle(overlay, (x + corner, y + corner), corner, (*bg_color, 220 if is_hovered else 180), -1)
    cv2.circle(overlay, (x + w - corner, y + corner), corner, (*bg_color, 220 if is_hovered else 180), -1)
    cv2.circle(overlay, (x + corner, y + h - corner), corner, (*bg_color, 220 if is_hovered else 180), -1)
    cv2.circle(overlay, (x + w - corner, y + h - corner), corner, (*bg_color, 220 if is_hovered else 180), -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
    
    # Border - bright when hovered
    border_color = UI_HIGHLIGHT if is_hovered else (UI_HIGHLIGHT if is_active else (150, 150, 150))
    border_thick = 3 if is_hovered else (2 if is_active else 1)
    cv2.rectangle(img, (x + corner, y), (x + w - corner, y + h), border_color, border_thick)
    
    # Label with shadow for readability
    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(label, font, 0.6, 2)[0]
        text_x = x + (w - text_size[0]) // 2
        text_y = y + (h + text_size[1]) // 2
        # Shadow
        cv2.putText(img, label, (text_x+1, text_y+1), font, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        # Text
        text_color = (255, 255, 255) if is_hovered else UI_TEXT
        cv2.putText(img, label, (text_x, text_y), font, 0.6, text_color, 2, cv2.LINE_AA)
    
    # Return button center for distance calculations
    return (x + w//2, y + h//2)

def draw_brush_preview(img, x, y, size, color):
    """Draw brush size preview with gradient effect"""
    # Outer glow
    for r in range(size + 10, size, -2):
        alpha = int(30 * (1 - (r - size) / 10))
        cv2.circle(img, (x, y), r, (*color, alpha), -1)
    # Core
    cv2.circle(img, (x, y), size, color, -1)
    cv2.circle(img, (x, y), size, (255, 255, 255), 1)

def draw_overlay(img, state):
    global header_alpha
    header_alpha = lerp(header_alpha, 0.95, 0.1)
    
    # Header background with IMPROVED glass effect
    header = img.copy()
    # Gradient header
    for y in range(100):
        alpha = int(220 * (1 - y / 150))
        cv2.rectangle(header, (0, y), (WINDOW_W, y + 1), (*UI_BG, alpha), -1)
    cv2.addWeighted(header, header_alpha, img, 1 - header_alpha, 0, img)
    
    # Top accent line
    cv2.line(img, (0, 0), (WINDOW_W, 0), UI_ACCENT, 3)
    # Bottom separator
    cv2.line(img, (0, 100), (WINDOW_W, 100), (100, 100, 120), 2)
    
    # Bottom gradient fade
    gradient = np.zeros((60, WINDOW_W, 3), dtype=np.uint8)
    for i in range(60):
        alpha = int(180 * (1 - i / 60))
        gradient[i, :] = UI_BG[:3]
    img[WINDOW_H-60:WINDOW_H, :] = cv2.addWeighted(
        img[WINDOW_H-60:WINDOW_H, :], 0.5, gradient, 0.5, 0
    )
    
    # === LEFT SECTION: Tools ===
    # Track which button is hovered for visual feedback
    hovered_btn = getattr(state, 'hovered_button', None)
    
    # Eraser button - with icon indicator
    is_eraser = state.mode == "erase"
    is_hovered = hovered_btn == "eraser"
    eraser_color = (100, 100, 120) if is_eraser else (60, 60, 70)
    draw_rounded_button(img, 15, 15, 100, 70, eraser_color, is_eraser, is_hovered, "ERASER")
    
    # Eraser icon (simple X)
    if is_eraser:
        cv2.line(img, (40, 35), (90, 65), UI_HIGHLIGHT, 3)
        cv2.line(img, (90, 35), (40, 65), UI_HIGHLIGHT, 3)
    
    # Brush size slider - IMPROVED with visible track area
    slider_label = f"SIZE: {state.brush_size}px"
    cv2.putText(img, slider_label, (130, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, UI_TEXT, 1, cv2.LINE_AA)
    
    # Slider dimensions - BIGGER hit area
    slider_x, slider_y = 130, 45
    slider_w, slider_h = 140, 25  # Taller for easier clicking
    
    # Background track (visual area)
    cv2.rectangle(img, (slider_x, slider_y), (slider_x + slider_w, slider_y + slider_h), (50, 50, 60), -1)
    cv2.rectangle(img, (slider_x, slider_y), (slider_x + slider_w, slider_y + slider_h), (100, 100, 120), 2)
    
    # Fill showing current value
    fill_w = int((state.brush_size - MIN_BRUSH) / (MAX_BRUSH - MIN_BRUSH) * slider_w)
    cv2.rectangle(img, (slider_x, slider_y), (slider_x + fill_w, slider_y + slider_h), UI_ACCENT, -1)
    
    # Handle - bigger and more visible
    handle_x = slider_x + fill_w
    cv2.circle(img, (handle_x, slider_y + slider_h//2), 12, UI_HIGHLIGHT, -1)
    cv2.circle(img, (handle_x, slider_y + slider_h//2), 12, (255, 255, 255), 3)
    cv2.circle(img, (handle_x, slider_y + slider_h//2), 6, (0, 0, 0), -1)
    
    # Brush preview
    preview_x = 280
    cv2.putText(img, "BRUSH", (preview_x - 15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
    current_color = (0, 0, 0) if state.mode == "erase" else COLORS[state.color_idx]
    preview_size = eraser_thick//3 if state.mode == "erase" else state.brush_size
    draw_brush_preview(img, preview_x + 25, 75, min(preview_size, 20), current_color)
    
    # === CENTER: Color Palette ===
    palette_start = 380
    color_btn_size = 50
    color_gap = 15
    
    # Palette label
    cv2.putText(img, "COLORS", (380, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, UI_TEXT, 1, cv2.LINE_AA)
    
    for i, col in enumerate(COLORS):
        x = palette_start + i * (color_btn_size + color_gap)
        is_active = state.mode == "draw" and state.color_idx == i
        is_hovered = hovered_btn == f"color_{i}"
        
        # Shadow
        shadow_offset = 3 if is_hovered else 2
        cv2.rectangle(img, (x+shadow_offset, 52+shadow_offset), 
                     (x + color_btn_size+shadow_offset, 52 + color_btn_size+shadow_offset), 
                     (0, 0, 0), -1)
        
        # Color button with rounded corners
        corner = 8
        overlay = img.copy()
        bg_col = tuple(min(255, c + 30) for c in col) if is_hovered else col
        cv2.rectangle(overlay, (x + corner, 50), (x + color_btn_size - corner, 50 + color_btn_size), bg_col, -1)
        cv2.rectangle(overlay, (x, 50 + corner), (x + color_btn_size, 50 + color_btn_size - corner), bg_col, -1)
        cv2.circle(overlay, (x + corner, 50 + corner), corner, bg_col, -1)
        cv2.circle(overlay, (x + color_btn_size - corner, 50 + corner), corner, bg_col, -1)
        cv2.circle(overlay, (x + corner, 50 + color_btn_size - corner), corner, bg_col, -1)
        cv2.circle(overlay, (x + color_btn_size - corner, 50 + color_btn_size - corner), corner, bg_col, -1)
        cv2.addWeighted(overlay, 0.8, img, 0.2, 0, img)
        
        # Selection indicator
        if is_active:
            cv2.rectangle(img, (x-4, 46), (x + color_btn_size+4, 54 + color_btn_size), UI_HIGHLIGHT, 3)
            cv2.rectangle(img, (x, 50), (x + color_btn_size, 50 + color_btn_size), (255, 255, 255), 2)
        elif is_hovered:
            cv2.rectangle(img, (x-2, 48), (x + color_btn_size+2, 52 + color_btn_size), (255, 255, 255), 1)
    
    # === RIGHT SECTION: Actions ===
    # Actions label
    cv2.putText(img, "ACTIONS", (930, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, UI_TEXT, 1, cv2.LINE_AA)
    
    # Undo button - with arrow icon
    is_hovered = hovered_btn == "undo"
    can_undo = len(state.history) > 0
    undo_color = (100, 100, 120) if can_undo else (50, 50, 50)
    draw_rounded_button(img, 930, 15, 90, 50, undo_color, False, is_hovered, "UNDO")
    if can_undo:
        # Left arrow icon
        cv2.arrowedLine(img, (975, 40), (945, 40), UI_HIGHLIGHT, 2)
    
    # Redo button - with arrow icon
    is_hovered = hovered_btn == "redo"
    can_redo = len(state.redo_stack) > 0
    redo_color = (100, 100, 120) if can_redo else (50, 50, 50)
    draw_rounded_button(img, 1030, 15, 90, 50, redo_color, False, is_hovered, "REDO")
    if can_redo:
        # Right arrow icon
        cv2.arrowedLine(img, (1045, 40), (1075, 40), UI_HIGHLIGHT, 2)
    
    # Clear button - with trash icon
    is_hovered = hovered_btn == "clear"
    clear_color = (80, 50, 50) if is_hovered else (60, 40, 40)
    draw_rounded_button(img, 1130, 15, 110, 50, clear_color, False, is_hovered, "CLEAR")
    # Trash icon (X)
    cv2.line(img, (1170, 30), (1190, 50), (255, 100, 100), 2)
    cv2.line(img, (1190, 30), (1170, 50), (255, 100, 100), 2)
    
    # === STATUS BAR ===
    # Glass status bar background
    status_bg = img.copy()
    cv2.rectangle(status_bg, (0, WINDOW_H - 40), (WINDOW_W, WINDOW_H), (*UI_BG, 180), -1)
    cv2.addWeighted(status_bg, 0.9, img, 0.1, 0, img)
    cv2.line(img, (0, WINDOW_H - 40), (WINDOW_W, WINDOW_H - 40), UI_ACCENT, 1)
    
    mode_text = "ERASER MODE" if state.mode == "erase" else f"BRUSH: {state.brush_size}px"
    color_text = "" if state.mode == "erase" else f" | COLOR {state.color_idx + 1}/{len(COLORS)}"
    status = f"{mode_text}{color_text} | HISTORY: {len(state.history)}"
    cv2.putText(img, status, (20, WINDOW_H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, UI_TEXT, 1, cv2.LINE_AA)
    
    # Instructions with better styling
    hint = "Index+Middle: Select | Index: Draw | Fist: Stop"
    hint_size = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
    cv2.putText(img, hint, (WINDOW_W - hint_size[0] - 20, WINDOW_H - 15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

# --- MAIN LOOP ---
print("🎨 Air Canvas Pro - Starting...")
print("Controls: Index+Middle=Select | Index=Draw | Fist=Stop | Q=Quit")

# Initialize previous points
xp, yp = 0, 0
last_click_time = 0
dwell_start_time = 0
dwell_target = None
DWELL_DURATION = 0.4  # seconds to hover before click

while True:
    success, img = cap.read()
    if not success:
        continue
        
    img = cv2.flip(img, 1)
    h, w, c = img.shape
    
    # Process hand detection
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    
    # Create display canvas
    display = img.copy()
    
    # Draw existing strokes on canvas
    if state.history:
        for stroke in state.history:
            if len(stroke.points) > 1:
                pts = np.array([(p.x, p.y) for p in stroke.points], np.int32)
                pts = pts.reshape((-1, 1, 2))
                cv2.polylines(display, [pts], False, stroke.color, stroke.thickness)
    
    # Draw current stroke being made
    if state.current_stroke and len(state.current_stroke.points) > 1:
        pts = np.array([(p.x, p.y) for p in state.current_stroke.points], np.int32)
        pts = pts.reshape((-1, 1, 2))
        cv2.polylines(display, [pts], False, state.current_stroke.color, state.current_stroke.thickness)
    
    # Hand tracking logic
    hand_detected = False
    cursor_x, cursor_y = 0, 0
    
    if results.multi_hand_landmarks:
        hand_detected = True
        hand_landmark = results.multi_hand_landmarks[0]
        
        # Build landmark list
        lmList = []
        for lm in hand_landmark.landmark:
            cx, cy = int(lm.x * w), int(lm.y * h)
            lmList.append((cx, cy))
        
        # Get finger states FIRST (needed for visualization)
        fingers = are_fingers_up(lmList)
        x_index, y_index = lmList[8]
        x_middle, y_middle = lmList[12]
        
        # === PROFESSIONAL HAND SKELETON ===
        # Draw connection lines with modern styling
        for connection in mp_hands.HAND_CONNECTIONS:
            start_idx = connection[0]
            end_idx = connection[1]
            x1, y1 = lmList[start_idx]
            x2, y2 = lmList[end_idx]
            
            # Gradient line effect
            cv2.line(display, (x1, y1), (x2, y2), (60, 60, 80), 6)  # Shadow
            cv2.line(display, (x1, y1), (x2, y2), (0, 200, 255), 3)  # Cyan glow
            cv2.line(display, (x1, y1), (x2, y2), (255, 255, 255), 1)  # White core
        
        # Draw joints with 3D sphere effect
        for i, (cx, cy) in enumerate(lmList):
            # Determine joint importance
            is_tip = i in [4, 8, 12, 16, 20]
            is_knuckle = i in [1, 5, 9, 13, 17]
            
            # Size based on importance
            outer_r = 12 if is_tip else (10 if is_knuckle else 6)
            inner_r = 8 if is_tip else (6 if is_knuckle else 4)
            
            # Color: Index (green), Middle (magenta), others (white)
            if i == 8:
                color = (0, 255, 100)  # Index - Green
                glow = (0, 100, 50)
            elif i == 12:
                color = (255, 0, 200)  # Middle - Magenta
                glow = (100, 0, 80)
            elif is_tip:
                color = (255, 200, 100)  # Other tips - Gold
                glow = (100, 80, 40)
            else:
                color = (200, 200, 200)  # Others - White
                glow = (100, 100, 100)
            
            # Outer glow
            cv2.circle(display, (cx, cy), outer_r, glow, -1)
            # Main joint
            cv2.circle(display, (cx, cy), inner_r, color, -1)
            # Highlight for 3D effect
            cv2.circle(display, (cx-2, cy-2), inner_r//3, (255, 255, 255), -1)
        
        # Draw gesture mode indicator near hand
        wrist_x, wrist_y = lmList[0]
        mode_text = ""
        mode_color = (255, 255, 255)
        
        if fingers[1] and fingers[2]:
            mode_text = "SELECT MODE"
            mode_color = (0, 200, 255)
        elif fingers[1] and not fingers[2]:
            mode_text = "DRAW MODE"
            mode_color = (0, 255, 100)
        else:
            mode_text = "IDLE"
            mode_color = (150, 150, 150)
        
        # Mode badge
        text_size = cv2.getTextSize(mode_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        badge_x = wrist_x - text_size[0]//2
        badge_y = wrist_y - 40
        
        # Badge background
        cv2.rectangle(display, (badge_x-10, badge_y-20), 
                      (badge_x + text_size[0]+10, badge_y+10), (20, 20, 30), -1)
        cv2.rectangle(display, (badge_x-10, badge_y-20), 
                      (badge_x + text_size[0]+10, badge_y+10), mode_color, 2)
        cv2.putText(display, mode_text, (badge_x, badge_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, mode_color, 2, cv2.LINE_AA)
        
        # Smooth cursor
        cursor_x, cursor_y = smooth_cursor(x_index, y_index)
        
        # === MODE DETECTION ===
        current_time = time.time()
        
        # Helper: Get what button is being hovered - EXPANDED HIT AREAS
        def get_hovered_button(x, y):
            if y > 120:  # Below header area
                return None
            # Eraser - LARGER HIT AREA (15,15) to (115,85)
            if 15 < x < 115 and 15 < y < 85:
                return "eraser"
            # Brush slider track - BIGGER hit area (matches new visual)
            if 130 < x < 280 and 45 < y < 70:
                return "slider"
            # Colors (370-910 range) - expanded
            if 40 < y < 110 and 370 < x < 910:
                for i in range(len(COLORS)):
                    x_start = 375 + i * 65
                    if x_start < x < x_start + 60:
                        return f"color_{i}"
            # Undo - LARGER HIT AREA
            if 930 < x < 1020 and 15 < y < 65:
                return "undo"
            # Redo - LARGER HIT AREA
            if 1030 < x < 1120 and 15 < y < 65:
                return "redo"
            # Clear - LARGER HIT AREA
            if 1130 < x < 1240 and 15 < y < 65:
                return "clear"
            return None
        
        # SELECTION MODE: Index + Middle fingers up (Pinch to select)
        if fingers[1] and fingers[2]:
            # SAVE current stroke before switching to select mode!
            if state.is_drawing and state.current_stroke and len(state.current_stroke.points) > 0:
                state.history.append(state.current_stroke)
                state.redo_stack.clear()
            
            state.is_drawing = False
            state.current_stroke = None
            xp, yp = 0, 0
            
            # Draw cursor with dwell indicator
            hovered = get_hovered_button(cursor_x, cursor_y)
            
            # Outer ring
            cv2.circle(display, (cursor_x, cursor_y), 30, UI_ACCENT, 2)
            
            # Visual feedback - show what's being hovered
            state.hovered_button = hovered
            
            # Dwell progress ring
            if hovered:
                if dwell_target != hovered:
                    dwell_target = hovered
                    dwell_start_time = current_time
                
                progress = min(1.0, (current_time - dwell_start_time) / DWELL_DURATION)
                
                # Draw progress arc filling up
                if progress < 1.0:
                    angle = int(360 * progress)
                    # Outer progress ring
                    cv2.ellipse(display, (cursor_x, cursor_y), (35, 35), -90, 0, angle, UI_HIGHLIGHT, 6)
                    # Inner dot pulsing
                    pulse = int(8 + 4 * math.sin(current_time * 10))
                    cv2.circle(display, (cursor_x, cursor_y), pulse, UI_HIGHLIGHT, -1)
                    # Show button name near cursor
                    btn_name = hovered.replace("color_", "COLOR ").replace("_", " ").upper()
                    name_size = cv2.getTextSize(btn_name, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                    cv2.rectangle(display, 
                                  (cursor_x - name_size[0]//2 - 5, cursor_y - 60),
                                  (cursor_x + name_size[0]//2 + 5, cursor_y - 35),
                                  (20, 20, 30), -1)
                    cv2.putText(display, btn_name, 
                                (cursor_x - name_size[0]//2, cursor_y - 42),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, UI_HIGHLIGHT, 2)
                else:
                    # Dwell complete - execute click with visual feedback
                    cv2.circle(display, (cursor_x, cursor_y), 40, (0, 255, 0), 4)
                    cv2.circle(display, (cursor_x, cursor_y), 30, (255, 255, 255), 2)
                    
                    if hovered == "eraser":
                        state.mode = "erase" if state.mode == "draw" else "draw"
                    elif hovered == "slider":
                        # Click anywhere on slider to jump to that size
                        ratio = max(0, min(1, (cursor_x - 130) / 140))
                        state.brush_size = int(MIN_BRUSH + ratio * (MAX_BRUSH - MIN_BRUSH))
                    elif hovered.startswith("color_"):
                        idx = int(hovered.split("_")[1])
                        state.color_idx = idx
                        state.mode = "draw"
                    elif hovered == "undo" and state.history:
                        state.redo_stack.append(state.history.pop())
                    elif hovered == "redo" and state.redo_stack:
                        state.history.append(state.redo_stack.pop())
                    elif hovered == "clear":
                        state.history.clear()
                        state.redo_stack.clear()
                    
                    dwell_target = None  # Reset after click
            else:
                state.hovered_button = None
                dwell_target = None
                # Selection mode cursor
                cv2.circle(display, (cursor_x, cursor_y), 15, UI_ACCENT, 2)
                cv2.circle(display, (cursor_x, cursor_y), 6, UI_HIGHLIGHT, -1)
        
        # DRAWING MODE: Only index finger up
        elif fingers[1] and not fingers[2] and not fingers[3] and not fingers[4]:
            if cursor_y > 100:  # Below header
                if not state.is_drawing:
                    state.is_drawing = True
                    color = (0, 0, 0) if state.mode == "erase" else COLORS[state.color_idx]
                    thickness = eraser_thick if state.mode == "erase" else state.brush_size
                    state.current_stroke = Stroke([], color, thickness, state.mode == "erase")
                
                # Add point to current stroke with interpolation for smoothness
                if len(state.current_stroke.points) > 0:
                    last_point = state.current_stroke.points[-1]
                    # Interpolate if distance is too large (prevents gaps)
                    dist = math.hypot(cursor_x - last_point.x, cursor_y - last_point.y)
                    if dist > 10:  # If gap > 10px, fill intermediate points
                        steps = int(dist / 5)
                        for i in range(1, steps):
                            interp_x = int(last_point.x + (cursor_x - last_point.x) * i / steps)
                            interp_y = int(last_point.y + (cursor_y - last_point.y) * i / steps)
                            state.current_stroke.points.append(Point(interp_x, interp_y))
                state.current_stroke.points.append(Point(cursor_x, cursor_y))
                
                # Draw cursor - VISIBLE for both brush and eraser
                if state.mode == "erase":
                    # White eraser with red outline for visibility
                    cv2.circle(display, (cursor_x, cursor_y), eraser_thick//2, (255, 255, 255), 2)
                    cv2.circle(display, (cursor_x, cursor_y), 8, (0, 0, 255), -1)
                    cv2.circle(display, (cursor_x, cursor_y), 12, (255, 255, 255), 2)
                else:
                    # Colored brush with white outline
                    brush_color = COLORS[state.color_idx]
                    cv2.circle(display, (cursor_x, cursor_y), state.brush_size, brush_color, -1)
                    cv2.circle(display, (cursor_x, cursor_y), state.brush_size + 2, (255, 255, 255), 2)
        
        # STOP MODE: No fingers or closed fist
        else:
            if state.is_drawing and state.current_stroke:
                state.history.append(state.current_stroke)
            state.is_drawing = False
            state.current_stroke = None
            xp, yp = 0, 0
    
    # No hand detected
    else:
        if state.is_drawing and state.current_stroke:
            state.history.append(state.current_stroke)
        state.is_drawing = False
        state.current_stroke = None
        smooth_x, smooth_y = 0, 0
    
    # === DRAW UI ===
    draw_overlay(display, state)
    
    # === PIP CAMERA (Bottom Right - Modern Style) ===
    pip_scale = lerp(pip_scale, 1.0, 0.1)
    
    # Create styled PIP
    pip_w, pip_h = 320, 180
    pip_x, pip_y = WINDOW_W - pip_w - 25, WINDOW_H - pip_h - 85
    
    # Get raw camera frame
    pip_frame = cv2.resize(img, (pip_w - 8, pip_h - 8))
    
    # Create rounded PIP with shadow
    pip_surface = np.zeros((pip_h, pip_w, 3), dtype=np.uint8)
    
    # Shadow
    shadow_offset = 4
    cv2.rectangle(pip_surface, (shadow_offset, shadow_offset), 
                  (pip_w, pip_h), (0, 0, 0), -1)
    
    # Main PIP area
    corner = 20
    overlay = pip_surface.copy()
    
    # Draw rounded background
    cv2.rectangle(overlay, (corner, 0), (pip_w - corner, pip_h), (40, 40, 50), -1)
    cv2.rectangle(overlay, (0, corner), (pip_w, pip_h - corner), (40, 40, 50), -1)
    cv2.circle(overlay, (corner, corner), corner, (40, 40, 50), -1)
    cv2.circle(overlay, (pip_w - corner, corner), corner, (40, 40, 50), -1)
    cv2.circle(overlay, (corner, pip_h - corner), corner, (40, 40, 50), -1)
    cv2.circle(overlay, (pip_w - corner, pip_h - corner), corner, (40, 40, 50), -1)
    
    # Place video inside
    pip_surface[4:pip_h-4, 4:pip_w-4] = pip_frame
    
    # Border
    cv2.rectangle(pip_surface, (corner, 0), (pip_w - corner, pip_h), UI_ACCENT, 2)
    cv2.rectangle(pip_surface, (0, corner), (pip_w, pip_h - corner), UI_ACCENT, 2)
    
    # Corner accents
    accent_len = 15
    cv2.line(pip_surface, (corner, corner), (corner + accent_len, corner), UI_HIGHLIGHT, 2)
    cv2.line(pip_surface, (corner, corner), (corner, corner + accent_len), UI_HIGHLIGHT, 2)
    cv2.line(pip_surface, (pip_w - corner, corner), (pip_w - corner - accent_len, corner), UI_HIGHLIGHT, 2)
    cv2.line(pip_surface, (pip_w - corner, corner), (pip_w - corner, corner + accent_len), UI_HIGHLIGHT, 2)
    cv2.line(pip_surface, (corner, pip_h - corner), (corner + accent_len, pip_h - corner), UI_HIGHLIGHT, 2)
    cv2.line(pip_surface, (corner, pip_h - corner), (corner, pip_h - corner - accent_len), UI_HIGHLIGHT, 2)
    cv2.line(pip_surface, (pip_w - corner, pip_h - corner), (pip_w - corner - accent_len, pip_h - corner), UI_HIGHLIGHT, 2)
    cv2.line(pip_surface, (pip_w - corner, pip_h - corner), (pip_w - corner, pip_h - corner - accent_len), UI_HIGHLIGHT, 2)
    
    # Recording indicator dot
    if hand_detected:
        cv2.circle(pip_surface, (pip_w - 30, 25), 6, (0, 0, 255), -1)
        cv2.circle(pip_surface, (pip_w - 30, 25), 8, (255, 255, 255), 1)
    
    # Scale and place PIP
    scaled_pip = cv2.resize(pip_surface, (0, 0), fx=pip_scale, fy=pip_scale)
    sh, sw = scaled_pip.shape[:2]
    
    if sh > 0 and sw > 0:
        y1, y2 = pip_y + pip_h - sh, pip_y + pip_h
        x1, x2 = pip_x + pip_w - sw, pip_x + pip_w
        if y2 > y1 and x2 > x1:
            # Blend PIP onto display
            roi = display[y1:y2, x1:x2]
            if roi.shape[:2] == scaled_pip.shape[:2]:
                mask = np.any(scaled_pip > 0, axis=2).astype(np.uint8) * 255
                mask_inv = cv2.bitwise_not(mask)
                bg = cv2.bitwise_and(roi, roi, mask=mask_inv)
                fg = cv2.bitwise_and(scaled_pip, scaled_pip, mask=mask)
                display[y1:y2, x1:x2] = cv2.add(bg, fg)
    
    # === FINAL DISPLAY ===
    cv2.imshow("Air Canvas Pro", display)
    
    # Key controls
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:  # Q or ESC
        break
    elif key == ord('+'):  # Increase brush
        state.brush_size = min(state.brush_size + 2, MAX_BRUSH)
    elif key == ord('-'):  # Decrease brush  
        state.brush_size = max(state.brush_size - 2, MIN_BRUSH)
    elif key == ord('c'):  # Clear
        state.history.clear()
        state.redo_stack.clear()
    elif key == ord('z') and not state.is_drawing:  # Undo
        if state.history:
            state.redo_stack.append(state.history.pop())
    elif key == ord('y') and not state.is_drawing:  # Redo
        if state.redo_stack:
            state.history.append(state.redo_stack.pop())
    elif key == ord('e'):  # Toggle eraser
        state.mode = "erase" if state.mode == "draw" else "draw"
    elif key >= ord('1') and key <= ord('8'):  # Color shortcut
        idx = key - ord('1')
        if idx < len(COLORS):
            state.color_idx = idx
            state.mode = "draw"

print("👋 Closing Air Canvas Pro...")
cap.release()
cv2.destroyAllWindows()