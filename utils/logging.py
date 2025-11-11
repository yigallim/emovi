import os, time, json
from datetime import datetime

LOG_DIR = os.path.join(os.getcwd(), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

def current_log_path() -> str:
    """Daily log file; appended if exists."""
    day = datetime.now().strftime("%Y-%m-%d")
    return os.path.join(LOG_DIR, f"emotion_{day}.jsonl")

def write_log(emotion: str | None, conf: float | None):
    """Append one JSON line to the daily log."""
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
