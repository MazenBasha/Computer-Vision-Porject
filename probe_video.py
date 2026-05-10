"""Read basic info from the input video and save the first frame for inspection."""
import cv2
import config

cap = cv2.VideoCapture(str(config.INPUT_VIDEO))
if not cap.isOpened():
    raise SystemExit(f"Could not open: {config.INPUT_VIDEO}")

fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"file   : {config.INPUT_VIDEO.name}")
print(f"size   : {w} x {h}")
print(f"fps    : {fps:.2f}")
print(f"frames : {n}")
print(f"length : {n / fps:.2f}s")

ok, frame = cap.read()
if ok:
    out = config.OUTPUT_DIR / "first_frame.jpg"
    cv2.imwrite(str(out), frame)
    print(f"saved  : {out}")

mid = n // 2
cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
ok, frame = cap.read()
if ok:
    out = config.OUTPUT_DIR / "mid_frame.jpg"
    cv2.imwrite(str(out), frame)
    print(f"saved  : {out}")

cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 2))
ok, frame = cap.read()
if ok:
    out = config.OUTPUT_DIR / "last_frame.jpg"
    cv2.imwrite(str(out), frame)
    print(f"saved  : {out}")

cap.release()
