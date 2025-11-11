# streamlit_analytics.py
import os, glob, json
import pandas as pd
import numpy as np
import altair as alt
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from utils.constant import IDX_TO_EMOTION
from utils.logging import current_log_path, LOG_DIR

st.set_page_config(page_title="Elderly FER Analytics", page_icon="📊", layout="centered")
st.title("📊 Elderly FER — Analytics Only")
st.caption(f"Reading logs from: `{current_log_path()}`")

# ---------- Data loading ----------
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
                rows.append(json.loads(line))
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
        # make tz-aware (UTC) so time filtering works reliably
        df["ts_dt"] = pd.to_datetime(df["ts_dt"], errors="coerce", utc=True)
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
    if df.empty:
        return df
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)
    return df[df["ts_dt"] >= cutoff]

def plot_distribution(df: pd.DataFrame, title: str, *, height: int = 400):
    # Build counts with stable category order and exclude "no_face"
    all_emotions = list(IDX_TO_EMOTION.values())

    if df.empty:
        counts = pd.Series([0]*len(all_emotions), index=all_emotions)
    else:
        data = df.copy()
        data = data[data["emotion"] != "no_face"]  # exclude no_face
        counts = data["emotion"].value_counts().reindex(all_emotions, fill_value=0)

    chart_df = pd.DataFrame({
        "Emotion": all_emotions,
        "Count": counts.values
    })

    chart = (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("Emotion:N", sort=all_emotions, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Count:Q"),
            tooltip=["Emotion", "Count"]
        )
        .properties(height=height)  # <-- fixed vertical size (prevents shrink)
        .configure_view(continuousHeight=height)  # ensure view doesn’t auto-resize
    )

    st.altair_chart(chart, use_container_width=True)  # width follows column, height fixed
    st.caption(title)

# ---------- UI ----------
st_autorefresh(interval=5000, key="auto_ref_analytics")

tabs = st.tabs([
    "Last 3 minutes",
    "Last 15 minutes",
    "Last 60 minutes",
    "Today (all)",
    "Total (from start)"
])

with tabs[0]:
    st.markdown("**Last 3 minutes**")
    plot_distribution(filter_window(load_today_df(), 0.05), "Distribution over the last 3 minutes")

with tabs[1]:
    st.markdown("**Last 15 minutes**")
    plot_distribution(filter_window(load_today_df(), 0.25), "Distribution over the last 15 minutes")

with tabs[2]:
    st.markdown("**Last 60 minutes**")
    plot_distribution(filter_window(load_today_df(), 1.0), "Distribution over the last 60 minutes")

with tabs[3]:
    st.markdown("**All (today)**")
    plot_distribution(load_today_df(), "Distribution for today (all logs)")

with tabs[4]:
    st.markdown("**Total (from start)**")
    dftotal = load_total_df()
    plot_distribution(dftotal, "Distribution across all log files")

    if not dftotal.empty:
        total = len(dftotal)
        by_emotion = dftotal[dftotal["emotion"] != "no_face"]["emotion"].value_counts().to_dict()
        st.write("**Counts (total, excluding `no_face`):**", by_emotion)
        st.write(f"**Total records (all, including `no_face`):** {total}")
