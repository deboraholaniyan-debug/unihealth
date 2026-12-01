
from pathlib import Path
import cv2
import math

VIDEO_DIR = Path(r"C:\Users\USER\Desktop\github-tins")
OUTPUT_DIR = Path(
    r"C:\Users\USER\Documents\UniHealth_Data\video\quality_samples"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for path in sorted(VIDEO_DIR.glob("*.avi")):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        print("Cannot open:", path.name)
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = 180

    samples = []

    for second in range(0, duration + 1, 15):
        cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        success, frame = cap.read()

        if success and frame is not None:
            frame = cv2.resize(frame, (320, 240))
            cv2.putText(
                frame,
                f"{second}s",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            samples.append(frame)

    cap.release()

    if not samples:
        print("No sample frames:", path.name)
        continue

    columns = 3
    rows = math.ceil(len(samples) / columns)

    sheet = cv2.copyMakeBorder(
        samples[0], 0, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0)
    )

    import numpy as np

    canvas = np.zeros(
        (rows * 240, columns * 320, 3),
        dtype=np.uint8
    )

    for i, frame in enumerate(samples):
        r = i // columns
        c = i % columns
        canvas[r*240:(r+1)*240, c*320:(c+1)*320] = frame

    output = OUTPUT_DIR / f"{path.stem}_contact_sheet.jpg"
    cv2.imwrite(str(output), canvas)

    print(f"{path.name}: {len(samples)} sample frames")
    print("Saved:", output)

print("\nVideo quality sampling completed.")
