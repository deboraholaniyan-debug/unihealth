import cv2
import numpy as np
import pandas as pd
from pathlib import Path

VIDEO_DIR = Path(r"C:\Users\USER\Documents\UniHealth_Data\video\quality_samples")
OUTPUT_DIR = Path(r"C:\Users\USER\Documents\UniHealth_Data\video\quality_samples\quality_assessment")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(cascade_path)

video_files = [
    "1020_FullHDwebcam_after.avi",
    "1020_FullHDwebcam_before.avi",
    "1020_IriunWebcam_after.avi",
    "1020_IriunWebcam_before.avi",
    "1020_USBVideo_before.avi"
]

results = []

for filename in video_files:
    path = VIDEO_DIR / filename

    if not path.exists():
        print(f"NOT FOUND: {filename}")
        continue

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        print(f"Could not open: {filename}")
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frame_number = 0
    sampled = 0
    face_frames = 0
    face_areas = []
    face_positions = []
    brightness_values = []
    sharpness_values = []
    face_brightness = []
    face_sharpness = []

    print(f"\nAssessing: {filename}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_number += 1

        # Sample approximately one frame per second
        interval = max(1, round(fps))
        if frame_number % interval != 1:
            continue

        sampled += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        brightness_values.append(float(np.mean(gray)))
        sharpness_values.append(
            float(cv2.Laplacian(gray, cv2.CV_64F).var())
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        if len(faces) > 0:
            # Use the largest detected face
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            face_frames += 1

            face_areas.append((w * h) / (width * height))
            face_positions.append(
                ((x + w / 2) / width, (y + h / 2) / height)
            )

            roi = gray[y:y+h, x:x+w]
            face_brightness.append(float(np.mean(roi)))
            face_sharpness.append(
                float(cv2.Laplacian(roi, cv2.CV_64F).var())
            )

    cap.release()

    duration = frame_number / fps if fps > 0 else 0

    results.append({
        "video": filename,
        "width": width,
        "height": height,
        "fps": fps,
        "decoded_frames": frame_number,
        "sampled_frames": sampled,
        "duration_seconds": round(duration, 2),
        "face_detection_rate": round(face_frames / sampled, 4) if sampled else 0,
        "mean_face_area_ratio": round(float(np.mean(face_areas)), 4) if face_areas else 0,
        "mean_face_centre_x": round(float(np.mean([p[0] for p in face_positions])), 4) if face_positions else 0,
        "mean_face_centre_y": round(float(np.mean([p[1] for p in face_positions])), 4) if face_positions else 0,
        "mean_frame_brightness": round(float(np.mean(brightness_values)), 2) if brightness_values else 0,
        "mean_frame_sharpness": round(float(np.mean(sharpness_values)), 2) if sharpness_values else 0,
        "mean_face_brightness": round(float(np.mean(face_brightness)), 2) if face_brightness else 0,
        "mean_face_sharpness": round(float(np.mean(face_sharpness)), 2) if face_sharpness else 0
    })

    print(
        f"Decoded: {frame_number} | "
        f"Sampled: {sampled} | "
        f"Face detection: {face_frames / sampled:.1%}" if sampled else
        f"No frames sampled: {filename}"
    )

df = pd.DataFrame(results)

csv_path = OUTPUT_DIR / "video_quality_assessment.csv"
df.to_csv(csv_path, index=False)

print("\n========== VIDEO QUALITY SUMMARY ==========")
if not df.empty:
    print(df.to_string(index=False))
    print(f"\nResults saved to: {csv_path}")
else:
    print("No videos were successfully assessed.")
