
from pathlib import Path
import cv2

VIDEO_DIR = Path(r"C:\Users\USER\Desktop\github-tins")

for path in sorted(VIDEO_DIR.glob("*.avi")):
    cap = cv2.VideoCapture(str(path))

    opened = cap.isOpened()
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    success, frame = cap.read()

    print(f"\nFile: {path.name}")
    print(f"Container opened: {opened}")
    print(f"Reported frames: {reported_frames}")
    print(f"FPS: {fps}")
    print(f"First frame decoded: {success}")

    if success and frame is not None:
        print(f"Decoded frame shape: {frame.shape}")
    else:
        print("WARNING: No frame could be decoded.")

    cap.release()
