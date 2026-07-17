import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7)

screen_w, screen_h = pyautogui.size()
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ---------- panel kalibrasi ----------
def nothing(v): pass
DEFAULTS = {"Engage x100": 30, "Release x100": 55, "Smooth": 5, "Dwell x10 (0=off)": 0, "Scroll gain": 3}
cv2.namedWindow("Panel")
for name, val in DEFAULTS.items():
    hi = 100 if "x100" in name else (30 if "Dwell" in name else (15 if name == "Smooth" else 10))
    cv2.createTrackbar(name, "Panel", val, hi, nothing)
cv2.createTrackbar("RESET (set 1)", "Panel", 0, 1, nothing)

def reset_panel():
    for n, v in DEFAULTS.items():
        cv2.setTrackbarPos(n, "Panel", v)

# ---------- state ----------
prev_x, prev_y = 0, 0
control_on = True
mouse_down = False
pinched = False
dragging = False
engage_time = 0
engage_x = engage_y = 0
last_right = 0
last_toggle = 0
lost_frames = 0
GRACE = 5
DRAG_HOLD = 0.22
DRAG_MOVE = 45

prev_scroll_pos = None
vel_x, vel_y = 0.0, 0.0
FRICTION = 0.90

dwell_anchor = None
dwell_start = 0
dwell_done = False

prev_span = None
ctrl_held = False       # status Ctrl ditahan untuk zoom

last_pose = None
pose_frames = 0
pose_fired = False
SHORTCUT_HOLD = 10

feedbacks = []
def add_feedback(x, y):
    feedbacks.append([x, y, time.time() + 0.4])

def clear_state():
    global mouse_down, pinched, dragging, vel_x, vel_y, ctrl_held
    if mouse_down:
        pyautogui.mouseUp(); mouse_down = False
    if ctrl_held:
        pyautogui.keyUp('ctrl'); ctrl_held = False
    pinched = dragging = False
    vel_x = vel_y = 0.0

def fingers_up(lm):
    f = [1 if lm[4].x < lm[3].x else 0]
    for tip in [8, 12, 16, 20]:
        f.append(1 if lm[tip].y < lm[tip - 2].y else 0)
    return f

def palm(lm, w, h):
    return int(lm[9].x * w), int(lm[9].y * h)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    mode = "PAUSED" if not control_on else "-"

    # tombol reset (slider)
    if cv2.getTrackbarPos("RESET (set 1)", "Panel") == 1:
        reset_panel()
        cv2.setTrackbarPos("RESET (set 1)", "Panel", 0)
        clear_state()

    ENGAGE = max(cv2.getTrackbarPos("Engage x100", "Panel"), 1) / 100.0
    RELEASE = max(cv2.getTrackbarPos("Release x100", "Panel"), 1) / 100.0
    smooth = max(cv2.getTrackbarPos("Smooth", "Panel"), 1)
    DWELL = cv2.getTrackbarPos("Dwell x10 (0=off)", "Panel") / 10.0
    SCROLL_GAIN = max(cv2.getTrackbarPos("Scroll gain", "Panel"), 1)

    two_finger = False
    move_active = False
    zooming = False
    hlist = res.multi_hand_landmarks if res.multi_hand_landmarks else []

    # ===== ZOOM: dua tangan (hanya saat ON) =====
    if control_on and len(hlist) == 2:
        zooming = True
        for hlm in hlist:
            mp_draw.draw_landmarks(frame, hlm, mp_hands.HAND_CONNECTIONS)
        c0 = palm(hlist[0].landmark, w, h)
        c1 = palm(hlist[1].landmark, w, h)
        cv2.line(frame, c0, c1, (255, 0, 255), 2)
        span = np.hypot(c0[0] - c1[0], c0[1] - c1[1])
        mode = "ZOOM"
        if not ctrl_held:
            pyautogui.keyDown('ctrl'); ctrl_held = True
        if prev_span is not None:
            diff = span - prev_span
            if abs(diff) > 6:                          # deadzone anti-getar
                steps = min(int(abs(diff) / 6), 5)     # proporsional, dibatasi
                pyautogui.scroll((1 if diff > 0 else -1) * steps)
                mode = "ZOOM IN" if diff > 0 else "ZOOM OUT"
        prev_span = span
        if mouse_down:
            pyautogui.mouseUp(); mouse_down = False
        pinched = dragging = False
        vel_x = vel_y = 0.0

    # ===== satu tangan (tetap diproses walau OFF, agar bisa di-ON-kan lagi) =====
    elif len(hlist) >= 1:
        prev_span = None
        hand = hlist[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
        lm = hand.landmark
        f = fingers_up(lm)
        total = sum(f)
        pose = tuple(f)

        ix, iy = int(lm[8].x * w), int(lm[8].y * h)
        px, py = palm(lm, w, h)
        hand_size = np.hypot(lm[0].x - lm[5].x, lm[0].y - lm[5].y)
        pinch = np.hypot(lm[8].x - lm[4].x, lm[8].y - lm[4].y) / (hand_size + 1e-6)

        if pose == last_pose:
            pose_frames += 1
        else:
            last_pose = pose
            pose_frames = 0
            pose_fired = False

        # ---- KEPAL: toggle ON/OFF (SELALU aktif) ----
        if total == 0:
            if time.time() - last_toggle > 1.2:
                control_on = not control_on
                last_toggle = time.time()
                clear_state()
            dwell_anchor = None

        # ---- gesture lain HANYA saat ON ----
        elif control_on:
            if f[0] == 1 and f[1] == 0 and f[2] == 0 and f[3] == 0 and f[4] == 0:
                if not pose_fired and pose_frames >= SHORTCUT_HOLD:
                    pyautogui.hotkey('alt', 'tab'); add_feedback(px, py); pose_fired = True
                mode = "ALT+TAB"; vel_x = vel_y = 0.0

            elif f[1] == 1 and f[2] == 1 and f[3] == 0 and f[4] == 0:
                two_finger = True; mode = "SCROLL"
                if prev_scroll_pos is not None:
                    dx = px - prev_scroll_pos[0]; dy = py - prev_scroll_pos[1]
                    pyautogui.scroll(int(dy * SCROLL_GAIN))
                    pyautogui.hscroll(int(-dx * SCROLL_GAIN))
                    vel_x, vel_y = dx, dy
                prev_scroll_pos = (px, py)

            elif f[1] == 1 and f[2] == 1 and f[3] == 1 and f[4] == 0:
                if not pose_fired and pose_frames >= SHORTCUT_HOLD:
                    pyautogui.hotkey('ctrl', 'c'); add_feedback(px, py); pose_fired = True
                mode = "COPY"; vel_x = vel_y = 0.0

            elif f[1] == 1 and f[2] == 1 and f[3] == 1 and f[4] == 1:
                if not pose_fired and pose_frames >= SHORTCUT_HOLD:
                    pyautogui.hotkey('ctrl', 'v'); add_feedback(px, py); pose_fired = True
                mode = "PASTE"; vel_x = vel_y = 0.0

            elif f[1] == 1 and f[2] == 0 and f[3] == 0 and f[4] == 1:
                if time.time() - last_right > 0.8:
                    pyautogui.rightClick(); add_feedback(ix, iy); last_right = time.time()
                mode = "RIGHT CLICK"; vel_x = vel_y = 0.0

            elif f[1] == 1 and f[2] == 0 and f[3] == 0 and f[4] == 0:
                move_active = True; vel_x = vel_y = 0.0
                margin = 100
                sx = np.interp(ix, [margin, w - margin], [0, screen_w])
                sy = np.interp(iy, [margin, h - margin], [0, screen_h])
                dist_move = np.hypot(sx - prev_x, sy - prev_y)
                factor = smooth + (6 if dist_move < 40 else 0)
                cx = prev_x + (sx - prev_x) / factor
                cy = prev_y + (sy - prev_y) / factor
                pyautogui.moveTo(cx, cy); prev_x, prev_y = cx, cy
                mode = "MOVE (presisi)" if dist_move < 40 else "MOVE"

                if not pinched and pinch < ENGAGE:
                    pinched = True; engage_time = time.time()
                    engage_x, engage_y = cx, cy; dragging = False
                elif pinched:
                    moved = np.hypot(cx - engage_x, cy - engage_y)
                    if not dragging and (time.time() - engage_time > DRAG_HOLD or moved > DRAG_MOVE):
                        dragging = True; pyautogui.mouseDown(); mouse_down = True
                    if dragging: mode = "DRAG"
                    if pinch > RELEASE:
                        if dragging:
                            pyautogui.mouseUp(); mouse_down = False; dragging = False
                        else:
                            pyautogui.click(); add_feedback(ix, iy); mode = "CLICK"
                        pinched = False

                if DWELL > 0 and not pinched:
                    if dwell_anchor is None or np.hypot(cx - dwell_anchor[0], cy - dwell_anchor[1]) > 35:
                        dwell_anchor = (cx, cy); dwell_start = time.time(); dwell_done = False
                    else:
                        prog = (time.time() - dwell_start) / DWELL
                        cv2.circle(frame, (ix, iy), int(18 * min(prog, 1.0)) + 4, (0, 255, 0), 2)
                        if not dwell_done and prog >= 1.0:
                            pyautogui.click(); add_feedback(ix, iy); dwell_done = True; mode = "DWELL CLICK"
                else:
                    dwell_anchor = None
            else:
                dwell_anchor = None

    # lepas Ctrl kalau sudah tidak dalam mode zoom
    if ctrl_held and not zooming:
        pyautogui.keyUp('ctrl'); ctrl_held = False

    # grace period drag
    if move_active:
        lost_frames = 0
    else:
        lost_frames += 1
        if lost_frames > GRACE:
            if dragging and mouse_down:
                pyautogui.mouseUp(); mouse_down = False
            pinched = dragging = False

    # momentum scroll
    if not two_finger:
        prev_scroll_pos = None
        if control_on and (abs(vel_x) > 0.4 or abs(vel_y) > 0.4):
            pyautogui.scroll(int(vel_y * SCROLL_GAIN))
            pyautogui.hscroll(int(-vel_x * SCROLL_GAIN))
            vel_x *= FRICTION; vel_y *= FRICTION
            mode = "MOMENTUM"
        else:
            vel_x = vel_y = 0.0

    # feedback lingkaran hijau
    now = time.time()
    feedbacks[:] = [fb for fb in feedbacks if fb[2] > now]
    for fx, fy, _ in feedbacks:
        cv2.circle(frame, (fx, fy), 22, (0, 255, 0), 3)

    color = (0, 255, 0) if control_on else (0, 0, 255)
    cv2.putText(frame, f"{'ON' if control_on else 'OFF'} | {mode}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(frame, "q=keluar  r=reset", (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.imshow("Gesture Control Pro", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('r'):
        reset_panel(); clear_state()

if ctrl_held:
    pyautogui.keyUp('ctrl')
cap.release()
cv2.destroyAllWindows()