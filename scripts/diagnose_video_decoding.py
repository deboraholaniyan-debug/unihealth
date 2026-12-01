from pathlib import Path
import cv2

VIDEO_DIR = Path(r"C:\Users\USER\Desktop\github-tins")

for path in sorted(VIDEO_DIR.glob("*.avi")):
    cap = cv2.VideoCapture(str(path))

    print(f"\nFile: {path.name}")
    print("Container opened:", cap.isOpened())
    print("Reported frames:", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    print("FPS:", cap.get(cv2.CAP_PROP_FPS))

    success, frame = cap.read()
    print("First frame decoded:", success)

    if success and frame is not None:
        print("Frame dimensions:", frame.shape)

    cap.release()
