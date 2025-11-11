# run_local_video.py
import os
import time
import random
import glob
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import pygame  # for non-blocking mp3 playback

from model.resnet import ResNet
from utils.transforms import eval_transforms
from utils.constant import IDX_TO_EMOTION
from utils.logging import write_log, current_log_path

# ---------------- Config ----------------
SMOOTHING = True
SMOOTH_K = 5
HAAR_SCALE_FACTOR = 1.2
HAAR_MIN_NEIGHBORS = 5
HAAR_MIN_SIZE = 80
PRINT_INTERVAL = 0.2        # seconds
CAM_INDEX = 0               # change if you have multiple cameras
TARGET_RES = (1000, 640)    # (width, height)
PAD = 0.05                  # face crop padding

# --- Supportive feedback policy ---
# We will NOT give feedback for 'neutral'
# Only give supportive tips for these emotions (customize as you like):
FEEDBACK_TARGETS = {"sad", "fear", "happy", "surprise", "anger", "disgust"}   # add "anger", "disgust" if you want
CONF_THRESHOLD = 0.60                # require >= 60% confidence
BATCH_WINDOW_SEC = 4.0               # accumulate for 3 seconds, then decide once
SUBTITLE_SHOW_SEC = 3.5              # subtitle card visible for 2 sec
AUDIO_ROOT = os.path.join(os.getcwd(), "feedback")  # mp3/<emotion>/*.mp3

SUPPORTIVE_FEEDBACK = {
    "happy": [
        "I can see your happiness shining, keep embracing that beautiful energy and share it with the world.",
        "Your smile truly lights up the room, keep spreading that positivity everywhere you go.",
        "Happiness looks wonderful on you, so enjoy this moment and let it inspire others too.",
        "It's great to see you feeling so good, you deserve every bit of this joyful energy.",
        "Moments like these are precious, so take them in and remember how far you have come.",
        "Your good vibes are contagious, keep smiling and lifting everyone around you.",
        "This happiness is well deserved, so keep cherishing it and building more moments like this.",
        "Every smile you share makes the world a little brighter, so keep sharing it.",
        "You have such a positive energy, and it makes everything around you feel lighter.",
        "Enjoy this happy moment fully, you earned it and you deserve to celebrate it."
    ],
    "surprise": [
        "Wow, that was unexpected, but I believe you can handle this new twist with confidence and curiosity.",
        "Life is full of surprises, take a moment to enjoy the excitement and see where it leads you.",
        "Sometimes surprises bring the best opportunities, so stay open and embrace this moment.",
        "That caught you off guard, but I know you have the strength to adapt and make the best out of it.",
        "Unexpected things can be a blessing in disguise, trust yourself as you navigate this change.",
        "Take a deep breath and smile, surprises can be the start of something wonderful.",
        "It may feel sudden, but you are capable of handling this moment with calm and positivity.",
        "Sometimes the best memories are made in unexpected moments, so enjoy this one.",
        "This surprise might be just what you needed, stay curious and optimistic about what comes next.",
        "Let this unexpected moment remind you that life still has many good things waiting for you."
    ],
    "sad": [
        "I know things feel heavy right now, but this moment will pass and brighter days are ahead of you.",
        "It is okay to feel down sometimes, just remember that you are stronger than you think and you will rise again.",
        "You are not alone in this, take it one step at a time and let yourself heal slowly.",
        "Your feelings are valid, but remember that you deserve peace and happiness too.",
        "Even when it feels dark, the sun will rise again, so hold on to that hope and keep moving forward.",
        "You have overcome so much before, trust that you have the strength to get through this too.",
        "Take a moment to breathe deeply and let your heart rest, you are doing your best.",
        "Sadness does not define you, your courage and kindness are what truly shine.",
        "Allow yourself to feel but never forget that you are loved, valued, and capable of happiness again.",
        "This is just one chapter, not the whole story, better days are waiting for you ahead."
    ],
    "anger": [
        "I understand that you are upset, but take a deep breath and remind yourself that calm brings clarity.",
        "Anger is powerful, but you are stronger than the anger you feel right now.",
        "Take a moment to pause and let the heat settle, you will see things more clearly soon.",
        "It is okay to be frustrated, but you deserve the peace that comes from letting go.",
        "Try to focus on your breathing and center your thoughts, you are in control of this moment.",
        "Let your anger drift away slowly, your calm and clear mind will guide you forward.",
        "You have the strength to stay collected and handle this situation with patience and wisdom.",
        "Channel this emotion into something positive, you have the ability to turn this around.",
        "It is okay to step away and find your calm, you deserve to protect your peace.",
        "You are in control of how you respond, and I believe in your ability to stay calm and steady."
    ],
    "disgust": [
        "I understand that this situation feels uncomfortable, but you are strong enough to handle it calmly.",
        "Take a deep breath and let go of what is bothering you, your peace matters most.",
        "You do not need to hold on to that feeling, focus on the things that make you feel safe and comfortable.",
        "Sometimes it is best to step back and give yourself the space you need to feel better.",
        "Your emotions are valid, but you deserve to find comfort and calm in this moment.",
        "Take this as a chance to refocus on what truly matters to you and let the rest fade away.",
        "Not everything deserves your energy, keep your heart and mind clear and at peace.",
        "It is okay to distance yourself from what feels unpleasant, your well-being is important.",
        "Focus on the good around you and let that guide you out of this feeling.",
        "You are safe and in control, take this time to let the discomfort pass naturally."
    ],
    "fear": [
        "You are safe in this moment, take a slow breath and remind yourself that you are okay.",
        "Even when fear feels overwhelming, you have the strength to stay calm and steady.",
        "Close your eyes for a moment, breathe deeply, and remind yourself that you are not alone.",
        "It is okay to feel scared, but you are stronger than this moment and you will get through it.",
        "Your safety matters, so take comfort in the present and let the fear slowly fade away.",
        "You have handled difficult moments before, and you have the courage to do it again.",
        "Let your breath guide you back to calm, you are in control here and now.",
        "Fear may be loud, but your strength and resilience are louder.",
        "Focus on one thing at a time, you are doing well and you are safe.",
        "Every moment you breathe deeply, you are taking back your calm and your confidence."
    ]
}

# -------------- Model & Detector --------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ResNet(num_classes=7).to(device)

best_model_path = os.path.join(os.getcwd(), "training", "resnet", "best_model.pth")
state = torch.load(best_model_path, map_location=device)
if isinstance(state, dict) and "state_dict" in state:
    model.load_state_dict(state["state_dict"])
else:
    model.load_state_dict(state)
model.eval()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
if face_cascade.empty():
    raise RuntimeError("Failed to load Haar Cascade. Check your OpenCV install.")

# --------------- Helpers ---------------
def preprocess_face(frame_rgb, box, pad=PAD):
    (x, y, w, h) = box
    H, W, _ = frame_rgb.shape
    px = int(w * pad)
    py = int(h * pad)
    x0 = max(0, x - px)
    y0 = max(0, y - py)
    x1 = min(W, x + w + px)
    y1 = min(H, y + h + py)
    crop = frame_rgb[y0:y1, x0:x1]
    pil = Image.fromarray(crop)
    t = eval_transforms(pil)
    return t.unsqueeze(0).to(device), (x0, y0, x1, y1)

@torch.no_grad()
def predict_emotion(face_tensor):
    logits = model(face_tensor)
    probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
    idx = int(np.argmax(probs))
    return idx, float(probs[idx]), probs

def pick_feedback(label: str):
    """
    Pick a feedback *index and text* for the given label.
    We must keep index to match the audio file name, e.g. mp3/<label>/<index>.wav
    """
    lst = SUPPORTIVE_FEEDBACK.get(label, [])
    if not lst:
        return None, ""
    idx = random.randrange(len(lst))
    return idx, lst[idx]

def play_feedback_audio(label: str, idx: int):
    """
    Play ./mp3/<label>/<idx>.wav (preferred). If missing, try .mp3 then .mp2.
    Uses pygame.mixer.Sound for non-blocking playback.
    """
    if idx is None:
        return False
    base = os.path.join(AUDIO_ROOT, label, str(idx))
    for ext in (".wav", ".mp3", ".mp2"):
        path = base + ext
        if os.path.exists(path):
            try:
                if not pygame.mixer.get_init():
                    # small, voice-friendly buffer; safe defaults
                    pygame.mixer.pre_init(frequency=22050, size=-16, channels=2, buffer=512)
                    pygame.init()
                    pygame.mixer.init()
                snd = pygame.mixer.Sound(path)
                snd.play()
                print(f"[Audio] Playing: {path}")
                return True
            except Exception as e:
                print(f"[Audio] Failed to play {path}: {e}")
                return False
    print(f"[Audio] Missing audio for {label}/{idx} (.wav/.mp3/.mp2) under {AUDIO_ROOT}")
    return False

def _wrap_text_to_width(text: str, max_width: int,
                        font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=0.7, thickness=2):
    """Greedy word wrap so each rendered line fits within max_width."""
    words = text.split()
    if not words:
        return [""]

    lines, line = [], words[0]
    for w in words[1:]:
        test = f"{line} {w}"
        (tw, _), _ = cv2.getTextSize(test, font, font_scale, thickness)
        if tw <= max_width:
            line = test
        else:
            lines.append(line)
            line = w
    lines.append(line)
    return lines

def draw_translucent_card(bgr, text_lines, pad=14, alpha=0.35):
    """
    Draw a translucent rectangle with *wrapped* multiline white text near the bottom.
    `text_lines` can be a list like ["Supportive Tip:", "Long sentence ..."].
    """
    H, W = bgr.shape[:2]
    card_w = min(int(W * 0.92), 980)
    x0 = (W - card_w) // 2

    # Font settings (same as before)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2

    # Compute available width for text (inside border + padding)
    inner_w = card_w - 2 * pad

    # Wrap each incoming logical line to multiple drawn lines
    wrapped = []
    for line in text_lines:
        # Allow empty separators
        if not line.strip():
            wrapped.append("")
            continue
        wrapped.extend(_wrap_text_to_width(line, inner_w, font, font_scale, thickness))

    # Measure line height with a representative string
    (_, th), _ = cv2.getTextSize("Ag", font, font_scale, thickness)
    line_gap = max(6, int(th * 0.35))      # small vertical gap between lines
    line_h = th + line_gap

    # Compute card height based on number of wrapped lines
    num_lines = max(1, len(wrapped))
    card_h = 2 * pad + num_lines * line_h

    # Position the card at the bottom with a margin
    y0 = max(0, H - card_h - 24)

    # Translucent background
    overlay = bgr.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + card_w, y0 + card_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, bgr, 1 - alpha, 0, bgr)

    # Border
    cv2.rectangle(bgr, (x0, y0), (x0 + card_w, y0 + card_h), (255, 255, 255), 2)

    # Draw wrapped text
    y = y0 + pad + th  # baseline at first line
    x_text = x0 + pad
    for line in wrapped:
        cv2.putText(bgr, line, (x_text, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        y += line_h

def list_mp3_choices(label: str):
    """Return a list of mp3 files for the emotion label under ./mp3/<label>"""
    folder = os.path.join(AUDIO_ROOT, label)
    return sorted(glob.glob(os.path.join(folder, "*.mp3")))

def play_mp3_async(path: str):
    """Play MP3 without blocking the main loop."""
    try:
        if not pygame.mixer.get_init():
            pygame.mixer.init()  # default settings are fine for voice
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
    except Exception as e:
        print(f"[Audio] Failed to play {path}: {e}")

# --------------- Main loop ---------------
def main():
    print(f"[Video] Logging to: {current_log_path()}")
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)  # CAP_DSHOW helps on Windows
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, TARGET_RES[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_RES[1])
    cap.set(cv2.CAP_PROP_FPS, 30)

    # short-term smoothing (per-frame) to stabilize labels
    history = deque(maxlen=SMOOTH_K)

    # rolling buffer for batch decision (3 seconds)
    # we store (timestamp, label_str, confidence_float)
    batch = deque()

    last_log_ts = 0.0
    last_batch_eval_ts = time.time()

    # Subtitle state (what to draw + until when)
    subtitle_lines = None
    subtitle_end_ts = 0.0
    prev_best_lbl = None
    skip_same_once = False

    window_name = "Elderly Emotion Recognition (Local Video)"
    print("Press 'q' or ESC to quit.")

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            print("Camera read failed.")
            break

        frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            frame_gray,
            scaleFactor=HAAR_SCALE_FACTOR,
            minNeighbors=HAAR_MIN_NEIGHBORS,
            minSize=(HAAR_MIN_SIZE, HAAR_MIN_SIZE),
        )
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        current_label = None
        current_conf = None

        if len(faces) > 0:
            # pick largest face
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            face_tensor, (x0, y0, x1, y1) = preprocess_face(frame_rgb, (x, y, w, h))

            raw_idx, raw_conf, probs = predict_emotion(face_tensor)
            idx = raw_idx
            if SMOOTHING:
                history.append(raw_idx)
                vals, counts = np.unique(history, return_counts=True)
                idx = int(vals[np.argmax(counts)])

            conf = float(probs[idx])
            label_text = IDX_TO_EMOTION[idx]
            current_label, current_conf = label_text, conf

            # draw face box + label
            label_vis = f"{label_text} ({conf*100:.1f}%)"
            cv2.rectangle(frame_bgr, (x0, y0), (x1, y1), (0, 255, 0), 2)
            (tw, th), _ = cv2.getTextSize(label_vis, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            ty = max(0, y0 - th - 8)
            cv2.rectangle(frame_bgr, (x0, ty), (x0 + tw + 10, ty + th + 10), (0, 255, 0), -1)
            cv2.putText(frame_bgr, label_vis, (x0 + 5, ty + th + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)

            # push to batch buffer
            now_ts = time.time()
            batch.append((now_ts, label_text, conf))

        else:
            # no face -> still add a 'neutral' placeholder if you prefer, or skip
            current_label, current_conf = None, None

        # keep only last 3 seconds in batch
        now = time.time()
        cutoff = now - BATCH_WINDOW_SEC
        while batch and batch[0][0] < cutoff:
            batch.popleft()

        # Evaluate batch strictly every 3 seconds
        if now - last_batch_eval_ts >= BATCH_WINDOW_SEC:
            last_batch_eval_ts = now
            # Decide the dominant emotion inside the last 3 seconds
            if batch:
                # Aggregate counts and average confidence per label (conf kept only for logging)
                counts = {}
                conf_sums = {}
                for _, lbl, c in batch:
                    counts[lbl] = counts.get(lbl, 0) + 1
                    conf_sums[lbl] = conf_sums.get(lbl, 0.0) + float(c)

                # pick by highest count, break ties by avg confidence (for stability only)
                best_lbl = None
                best_count = -1
                best_avg_conf = -1.0
                for lbl, cnt in counts.items():
                    avg_conf = conf_sums[lbl] / cnt
                    if (cnt > best_count) or (cnt == best_count and avg_conf > best_avg_conf):
                        best_lbl = lbl
                        best_count = cnt
                        best_avg_conf = avg_conf

                print(f"[Batch] best={best_lbl}, count={best_count}, avg_conf={best_avg_conf:.3f}")

                # Skip neutral and only act on targeted labels
                if not best_lbl or best_lbl.lower() == "neutral" or best_lbl not in FEEDBACK_TARGETS:
                    subtitle_lines = None
                    subtitle_end_ts = 0.0
                else:
                    # --- Skip-one-interval-if-same logic ---
                    if best_lbl == prev_best_lbl:
                        if not skip_same_once:
                            # First repeat -> skip once
                            print(f"[Batch] Repeated '{best_lbl}' -> skipping this interval once.")
                            skip_same_once = True
                            subtitle_lines = None
                            subtitle_end_ts = 0.0
                        else:
                            # Second consecutive interval with same label -> allow feedback
                            print(f"[Batch] Repeated '{best_lbl}' second interval -> showing feedback.")
                            skip_same_once = False
                            tip_idx, tip = pick_feedback(best_lbl)
                            if tip:
                                subtitle_lines = ["Supportive Tip:", tip]
                                subtitle_end_ts = now + SUBTITLE_SHOW_SEC
                                played = play_feedback_audio(best_lbl, tip_idx)
                                if not played:
                                    print(f"[Audio] Could not play audio for {best_lbl}/{tip_idx} to match text: {tip}")
                            else:
                                subtitle_lines = None
                                subtitle_end_ts = 0.0
                    else:
                        # Label changed -> show feedback and reset skip flag
                        print(f"[Batch] Label changed {prev_best_lbl} -> {best_lbl} -> showing feedback.")
                        skip_same_once = False
                        tip_idx, tip = pick_feedback(best_lbl)
                        if tip:
                            subtitle_lines = ["Supportive Tip:", tip]
                            subtitle_end_ts = now + SUBTITLE_SHOW_SEC
                            played = play_feedback_audio(best_lbl, tip_idx)
                            if not played:
                                print(f"[Audio] Could not play audio for {best_lbl}/{tip_idx} to match text: {tip}")
                        else:
                            subtitle_lines = None
                            subtitle_end_ts = 0.0

                # update previous label after decision
                prev_best_lbl = best_lbl
            else:
                print("[Batch] Empty buffer; nothing to decide.")
                subtitle_lines = None
                subtitle_end_ts = 0.0
        # periodic logging for analytics (every PRINT_INTERVAL)
        if now - last_log_ts >= PRINT_INTERVAL:
            if current_label is None:
                write_log(None, None)
            else:
                write_log(current_label, current_conf)
            last_log_ts = now

        # Draw subtitle card while active
        if subtitle_lines and now < subtitle_end_ts:
            draw_translucent_card(frame_bgr, subtitle_lines)
        elif subtitle_lines and now >= subtitle_end_ts:
            subtitle_lines = None  # hide after timeout

        cv2.imshow(window_name, frame_bgr)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):  # ESC or 'q'
            break

    cap.release()
    cv2.destroyAllWindows()
    try:
        if not pygame.mixer.get_init():
            pygame.mixer.pre_init(frequency=22050, size=-16, channels=2, buffer=512)
            pygame.init()
            pygame.mixer.init()
            print("[Audio] pygame.mixer initialized.")
    except Exception as e:
        print(f"[Audio] Mixer init failed: {e}")

if __name__ == "__main__":
    main()
