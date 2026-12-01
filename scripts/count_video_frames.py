
from pathlib import Path
import cv2
import pandas as pd
import time

VIDEO_DIR = Path(r"C:\Users\USER\Desktop\github-tins")
OUTPUT_DIR = Path(r"C:\Users\USER\Documents\UniHealth_Data\video")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

results = []

for path in sorted(VIDEO_DIR.glob("*.avi")):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        print(f"FAILED: {path.name}")
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = 0
    start = time.time()

    while True:
        success, frame = cap.read()
        if not success:
            break
        frames += 1

    elapsed = time.time() - start
    cap.release()

    duration = frames / fps if fps > 0 else None

    results.append({
        "filename": path.name,
        "fps": fps,
        "decoded_frames": frames,
        "duration_seconds": duration,
        "file_size_mb": round(path.stat().st_size / 1e6, 2),
        "decoding_time_seconds": round(elapsed, 2),
    })

    print(
        f"{path.name}: {frames:,} frames | "
        f"{duration:.2f} seconds | "
        f"{elapsed:.2f}s processing"
    )

df = pd.DataFrame(results)
output = OUTPUT_DIR / "video_frame_count_audit.csv"
df.to_csv(output, index=False)

print("\nTotal videos:", len(df))
print("Total decoded frames:", df["decoded_frames"].sum())
print("Total duration (minutes):",
      round(df["duration_seconds"].sum() / 60, 2))
print("Saved:", output)
