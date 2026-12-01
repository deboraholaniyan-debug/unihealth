import cv2
import numpy as np
import pandas as pd
from pathlib import Path

VIDEO_DIR = Path(
    r"C:\Users\USER\Documents\UniHealth_Data\video\quality_samples"
)

OUTPUT_DIR = Path(
    r"C:\Users\USER\Documents\UniHealth_Data\video\quality_assessment\rppg_roi_signals"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_FILES = [
    "1020_FullHDwebcam_after.avi",
    "1020_FullHDwebcam_before.avi",
    "1020_IriunWebcam_after.avi",
    "1020_IriunWebcam_before.avi",
    "1020_USBVideo_before.avi"
]

cascade_path = (
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)
detector = cv2.CascadeClassifier(cascade_path)

if detector.empty():
    raise RuntimeError("Could not load OpenCV face detector.")

def extract_rgb(frame, box):
    x, y, w, h = box
    H, W = frame.shape[:2]

    # Relative facial regions
    regions = {
        "forehead": (
            int(x + 0.25*w), int(y + 0.15*h),
            int(x + 0.75*w), int(y + 0.38*h)
        ),
        "left_cheek": (
            int(x + 0.15*w), int(y + 0.45*h),
            int(x + 0.42*w), int(y + 0.72*h)
        ),
        "right_cheek": (
            int(x + 0.58*w), int(y + 0.45*h),
            int(x + 0.85*w), int(y + 0.72*h)
        )
    }

    output = {}

    for name, (x1, y1, x2, y2) in regions.items():
        x1 = max(0, min(W, x1))
        x2 = max(0, min(W, x2))
        y1 = max(0, min(H, y1))
        y2 = max(0, min(H, y2))

        roi = frame[y1:y2, x1:x2]

        if roi.size == 0:
            output[name] = (np.nan, np.nan, np.nan, 0)
            continue

        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        means = np.mean(rgb, axis=(0, 1))

        output[name] = (
            float(means[0]),
            float(means[1]),
            float(means[2]),
            int(roi.shape[0] * roi.shape[1])
        )

    return output


summaries = []

for filename in VIDEO_FILES:
    video_path = VIDEO_DIR / filename

    if not video_path.exists():
        print(f"NOT FOUND: {video_path}")
        continue

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"COULD NOT OPEN: {filename}")
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        print(f"Invalid FPS: {filename}")
        cap.release()
        continue

    records = []
    frame_number = 0
    detected_frames = 0
    last_box = None

    print(f"\nProcessing: {filename} ({fps:.2f} FPS)")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        if len(faces) > 0:
            box = max(faces, key=lambda f: f[2] * f[3])
            last_box = tuple(map(int, box))
            detected_frames += 1
        else:
            box = last_box

        if box is None:
            continue

        x, y, w, h = box

        # Reject implausibly small or out-of-frame boxes
        if w < 60 or h < 60:
            continue

        regions = extract_rgb(frame, box)

        row = {
            "frame": frame_number,
            "time_seconds": (frame_number - 1) / fps,
            "face_x": x,
            "face_y": y,
            "face_width": w,
            "face_height": h,
            "face_area_ratio": (w * h) / (frame.shape[0] * frame.shape[1]),
            "face_detected_this_frame": int(len(faces) > 0)
        }

        for region_name, values in regions.items():
            r, g, b, pixels = values
            row[f"{region_name}_R"] = r
            row[f"{region_name}_G"] = g
            row[f"{region_name}_B"] = b
            row[f"{region_name}_pixels"] = pixels

        records.append(row)

        if frame_number % 1000 == 0:
            print(f"  Processed {frame_number} frames")

    cap.release()

    if not records:
        print(f"No usable facial ROI records: {filename}")
        continue

    df = pd.DataFrame(records)

    output_file = OUTPUT_DIR / (
        Path(filename).stem + "_rgb_signals.csv"
    )
    df.to_csv(output_file, index=False)

    detection_rate = detected_frames / frame_number if frame_number else 0

    summaries.append({
        "video": filename,
        "fps": fps,
        "decoded_frames": frame_number,
        "frames_with_roi": len(df),
        "face_detection_rate": detection_rate,
        "duration_seconds": round((frame_number - 1) / fps, 2),
        "mean_forehead_pixels": round(df["forehead_pixels"].mean(), 1),
        "mean_left_cheek_pixels": round(df["left_cheek_pixels"].mean(), 1),
        "mean_right_cheek_pixels": round(df["right_cheek_pixels"].mean(), 1),
        "output_file": str(output_file)
    })

    print(
        f"Completed: {filename} | "
        f"ROI records: {len(df)} | "
        f"Face detections: {detection_rate:.1%}"
    )

if summaries:
    summary = pd.DataFrame(summaries)
    summary.to_csv(
        OUTPUT_DIR / "rppg_extraction_summary.csv",
        index=False
    )

    print("\n========== EXTRACTION SUMMARY ==========")
    print(summary.to_string(index=False))
    print(f"\nSaved results in: {OUTPUT_DIR}")
else:
    print("\nNo recordings were successfully processed.")
