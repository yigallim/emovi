import os
import time
import json
import glob
import queue
from collections import deque
from datetime import datetime
import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration, WebRtcMode
from streamlit_autorefresh import st_autorefresh
from model.resnet import ResNet
from utils.transforms import eval_transforms
from utils.constant import IDX_TO_EMOTION

SMOOTHING = True
SMOOTH_K = 5
HAAR_SCALE_FACTOR = 1.2
HAAR_MIN_NEIGHBORS = 5
HAAR_MIN_SIZE = 80  
PRINT_INTERVAL = 0.2  

LOG_DIR = os.path.join(os.getcwd(), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

def current_log_path():
    """Daily log file; will be reused (appended) if it exists."""
    day = datetime.now().strftime("%Y-%m-%d")
    return os.path.join(LOG_DIR, f"emotion_{day}.jsonl")

def write_log(emotion: str | None, conf: float | None):
    """Append one line of JSON to the daily log."""
    rec = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "ts_unix": time.time(),
        "emotion": ("no_face" if emotion is None else emotion),
        "conf": (None if conf is None else float(conf)),
    }
    try:
        with open(current_log_path(), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as e:
        print("log_write_error:", e)

st.set_page_config(page_title="Elderly FER (Webcam)", page_icon="🙂", layout="centered")
st.markdown(
    """
    <style>
        .block-container {
            max-width: 95% !important;
            padding-left: 2rem;
            padding-right: 2rem;
        }
    </style>
    """,
    unsafe_allow_html=True
)
st.title("🎥 Elderly Emotion Recognition")
st.caption("Largest-face only • Smoothed prediction • Prints & logs emotion every 0.2 seconds")

tabs = st.tabs(["📹 Webcam", "📊 Analytics"])

@st.cache_resource(show_spinner=True)
def load_model_and_detector():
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

    return model, device, face_cascade

model, device, face_cascade = load_model_and_detector()

def preprocess_face(frame_rgb, box, pad=0.05):
    (x, y, w, h) = box
    H, W, _ = frame_rgb.shape
    px = int(w * pad); py = int(h * pad)
    x0 = max(0, x - px); y0 = max(0, y - py)
    x1 = min(W, x + w + px); y1 = min(H, y + h + py)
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

class EmotionProcessor(VideoProcessorBase):
    def __init__(self):
        self.history = deque(maxlen=SMOOTH_K)
        self.last_print_ts = 0.0
        self.current_label = None
        self.current_conf = None

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        frame_bgr = img
        frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            frame_gray,
            scaleFactor=HAAR_SCALE_FACTOR,
            minNeighbors=HAAR_MIN_NEIGHBORS,
            minSize=(HAAR_MIN_SIZE, HAAR_MIN_SIZE),
        )

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            face_tensor, (x0, y0, x1, y1) = preprocess_face(frame_rgb, (x, y, w, h), pad=0.05)

            raw_idx, _raw_conf, probs = predict_emotion(face_tensor)
            idx = raw_idx

            if SMOOTHING:
                self.history.append(raw_idx)
                vals, counts = np.unique(self.history, return_counts=True)
                idx = int(vals[np.argmax(counts)])

            conf = float(probs[idx])
            label_text = IDX_TO_EMOTION[idx]
            self.current_label = label_text
            self.current_conf = conf

            label_vis = f"{label_text} ({conf*100:.1f}%)"
            cv2.rectangle(frame_bgr, (x0, y0), (x1, y1), (0, 255, 0), 2)
            (tw, th), _ = cv2.getTextSize(label_vis, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            ty = max(0, y0 - th - 8)
            cv2.rectangle(frame_bgr, (x0, ty), (x0 + tw + 10, ty + th + 10), (0, 255, 0), -1)
            cv2.putText(frame_bgr, label_vis, (x0 + 5, ty + th + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
        else:
            self.history.clear()
            self.current_label = None
            self.current_conf = None

        # keep writing to file for Analytics, but no UI queue
        now = time.time()
        if now - self.last_print_ts >= PRINT_INTERVAL:
            if self.current_label is None:
                write_log(None, None)
            else:
                write_log(self.current_label, self.current_conf)
            self.last_print_ts = now

        return av.VideoFrame.from_ndarray(frame_bgr, format="bgr24")

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

with tabs[0]:
    st.subheader("Webcam")
    st.write(f"📁 Logging to: `{current_log_path()}`")

    left_col, right_col = st.columns([1.75, 1], gap="small")


    with left_col:
        webrtc_ctx = webrtc_streamer(
            key="elderly-fer",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            video_processor_factory=EmotionProcessor,
            async_processing=True,   # keep this for smoother FPS
            media_stream_constraints={
                "video": {"width": {"ideal": 1280}, "height": {"ideal": 720}, "frameRate": {"ideal": 30}},
                "audio": False,
            },
        )
        # (no Streamlit log UI)

    with right_col:
        st.markdown(
            """
            <div style="border:1px solid #e0e0e0;border-radius:12px;padding:16px;height:100%;min-height:420px;">
                <h4 style="margin-top:0">Right Panel</h4>
                <p>Put anything you want here (e.g., current stats, tips, controls, caregiver contact, etc.).</p>
                <ul>
                    <li>Session info</li>
                    <li>Instructions</li>
                    <li>Buttons/switches</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

def load_jsonl(path: str) -> pd.DataFrame:
    rows = []
    if not os.path.exists(path):
        return pd.DataFrame(columns=["ts", "ts_unix", "emotion", "conf"])
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                rows.append(obj)
            except json.JSONDecodeError:
                continue
    df = pd.DataFrame(rows)
    if not df.empty:

        if "ts_unix" in df.columns:
            df["ts_unix"] = pd.to_numeric(df["ts_unix"], errors="coerce")
        if "ts" in df.columns:
            df["ts_dt"] = pd.to_datetime(df["ts"], errors="coerce")
        else:
            df["ts_dt"] = pd.to_datetime(df["ts_unix"], unit="s", errors="coerce")
    return df

def load_today_df() -> pd.DataFrame:
    return load_jsonl(current_log_path())

def load_total_df() -> pd.DataFrame:

    files = sorted(glob.glob(os.path.join(LOG_DIR, "emotion_*.jsonl")))
    if not files:
        return pd.DataFrame(columns=["ts", "ts_unix", "emotion", "conf", "ts_dt"])
    dfs = [load_jsonl(p) for p in files]
    if not dfs:
        return pd.DataFrame(columns=["ts", "ts_unix", "emotion", "conf", "ts_dt"])
    return pd.concat(dfs, ignore_index=True)

def filter_window(df, hours):
    df = df.copy()

    df["ts_dt"] = pd.to_datetime(df["ts_dt"], errors="coerce", utc=True)

    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)
    return df[df["ts_dt"] >= cutoff]

def plot_distribution(df: pd.DataFrame, title: str):
    if df.empty:

        all_emotions = list(IDX_TO_EMOTION.values())
        counts = pd.Series([0]*len(all_emotions), index=all_emotions)
    else:
        data = df.copy()
        data = data[data["emotion"] != "no_face"]  
        all_emotions = list(IDX_TO_EMOTION.values())
        counts = data["emotion"].value_counts().reindex(all_emotions, fill_value=0)

    st.bar_chart(counts, use_container_width=True)
    st.caption(title)

with tabs[1]:
    st.subheader("Analytics")

    st_autorefresh(interval=5000, key="auto_ref_analytics")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Last 3 minutes**")
        df3 = filter_window(load_today_df(), 3)
        plot_distribution(df3, "Distribution over the last 3 minutes")

        st.markdown("**Last 60 minutes**")
        df60 = filter_window(load_today_df(), 60)
        plot_distribution(df60, "Distribution over the last 60 minutes")

    with col2:
        st.markdown("**Last 15 minutes**")
        df15 = filter_window(load_today_df(), 15)
        plot_distribution(df15, "Distribution over the last 15 minutes")

        st.markdown("**All (today)**")
        dftoday = load_today_df()
        plot_distribution(dftoday, "Distribution for today (all logs)")

    st.markdown("---")
    st.markdown("**Total (from start)**")
    dftotal = load_total_df()
    plot_distribution(dftotal, "Distribution across all log files")

    if not dftotal.empty:
        total = len(dftotal)
        by_emotion = dftotal["emotion"].value_counts().to_dict()
        st.write("**Counts (total):**", by_emotion)
        st.write(f"**Total records:** {total}")