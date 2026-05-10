"""Detect bowling pins, time their falls, and annotate the video.

Hybrid approach (best parts of detect_and_track + detect_multi):
  1. YOLOv8 + ByteTrack gives us reliable bbox localization and persistent IDs.
     The model's standing-vs-fallen class label is *ignored* (too noisy on this
     dataset; the bowling ball is sometimes mislabelled as a fallen pin).
  2. Pin identity = HSV cap color, voted across upright frames.
  3. A pin is FALLEN when its bbox aspect ratio (W/H) jumps from upright to
     sideways for FALL_CONFIRM_FRAMES consecutive frames.
  4. The bowling ball / car classes are dropped at the source — never drawn.
  5. Once confirmed fallen, the fall time is locked. The pin keeps its red
     box + fall-time label for the rest of the video.

HUD lists each known color and its current state:
  yellow: standing
  red:    standing
  blue:   FALL@7.80s
"""
import json
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO

import config


CLASS_PIN_NAMES = ("standing-pins", "fallen-pins")

HISTORY_LEN = 8
FALL_CONFIRM_FRAMES = 4
COLOR_VOTES_REQUIRED = 4

# Aspect-ratio gates (W/H of the bbox).
UPRIGHT_ASPECT_MAX = 0.70   # below this = clearly upright
FALLEN_ASPECT_MIN = 0.90    # above this = clearly not upright
ASPECT_JUMP = 0.30          # short_med - long_med must rise by at least this
UNAMBIGUOUS_FALLEN_AR = 1.50  # at this aspect or higher, no upright history needed
SHORT_WIN = 5
LONG_WIN = 60

EDGE_MARGIN_PX = 4          # don't confirm a fall when the bbox touches the frame edge

# When ByteTrack assigns a new ID at the fall moment (because the bbox shape
# changes dramatically), stitch the new track back to a recently-vanished
# colored track so we don't lose the upright history needed to confirm a fall.
STITCH_MAX_GAP = 300        # 10 seconds at 30fps (camera pans a lot)
STITCH_IOU_THRESHOLD = 0.15

CLASS_COLOR_BGR = {
    "red":    (0, 0, 255),
    "orange": (0, 140, 255),
    "yellow": (0, 220, 220),
    "green":  (0, 220, 0),
    "blue":   (255, 80, 0),
    "purple": (200, 0, 200),
    "white":  (240, 240, 240),
}
DEFAULT_COLOR_BGR = (200, 200, 200)
FALLEN_BGR = (0, 0, 255)

HSV_RANGES = {
    "red":    [((0,   120, 70),  (10,  255, 255)),
               ((170, 120, 70),  (180, 255, 255))],
    "orange": [((11,  120, 90),  (20,  255, 255))],
    "yellow": [((21,  100, 100), (34,  255, 255))],
    "green":  [((40,  60,  50),  (85,  255, 255))],
    "blue":   [((95,  90,  60),  (130, 255, 255))],
    "purple": [((131, 60,  50),  (160, 255, 255))],
    "white":  [((0,   0,   200), (180, 40,  255))],
}


def normalize(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def _dominant_hsv_color(roi):
    if roi is None or roi.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    best, best_count = "unknown", 0
    for name, ranges in HSV_RANGES.items():
        mask = None
        for lo, hi in ranges:
            m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            mask = m if mask is None else cv2.bitwise_or(mask, m)
        c = int(cv2.countNonZero(mask))
        if c > best_count:
            best_count, best = c, name
    if best_count < 0.05 * roi.shape[0] * roi.shape[1]:
        return "unknown"
    return best


def cap_color(frame, xyxy) -> str:
    """Sample the top portion of an upright pin's bbox."""
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    h, w = frame.shape[:2]
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(w, x2); y2 = min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 6:
        return "unknown"
    cap_h = max(4, int((y2 - y1) * 0.35))
    return _dominant_hsv_color(frame[y1:y1 + cap_h, x1:x2])


def body_color(frame, xyxy) -> str:
    """Sample the central body of a fallen pin (cap is no longer at the top)."""
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    h, w = frame.shape[:2]
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(w, x2); y2 = min(h, y2)
    if x2 - x1 < 6 or y2 - y1 < 6:
        return "unknown"
    mx = max(2, (x2 - x1) // 10)
    my = max(2, (y2 - y1) // 10)
    return _dominant_hsv_color(frame[y1 + my:y2 - my, x1 + mx:x2 - mx])


class PinTrack:
    __slots__ = ("color", "color_votes", "short_window", "long_window",
                 "confirm_buffer", "fallen", "fall_time", "fall_box",
                 "first_seen_s", "last_seen_s", "last_seen_frame",
                 "last_box", "seen_upright")

    def __init__(self, t, frame_idx=-1):
        self.color = "unknown"
        self.color_votes = {}
        self.short_window = deque(maxlen=SHORT_WIN)
        self.long_window = deque(maxlen=LONG_WIN)
        self.confirm_buffer = deque(maxlen=FALL_CONFIRM_FRAMES)
        self.fallen = False
        self.fall_time = None
        self.fall_box = None
        self.first_seen_s = t
        self.last_seen_s = t
        self.last_seen_frame = frame_idx
        self.last_box = None
        self.seen_upright = False

    def vote_color(self, sample):
        if sample == "unknown":
            return
        self.color_votes[sample] = self.color_votes.get(sample, 0) + 1
        if self.color_votes[sample] >= COLOR_VOTES_REQUIRED:
            self.color = max(self.color_votes.items(), key=lambda kv: kv[1])[0]

    def observe(self, xyxy, frame, frame_idx, fps, touches_edge):
        if self.fallen:
            return  # frozen — keep the snapshot at fall_box
        self.last_box = xyxy
        self.last_seen_s = frame_idx / fps
        self.last_seen_frame = frame_idx
        bw = float(xyxy[2] - xyxy[0])
        bh = float(xyxy[3] - xyxy[1])
        if bh <= 0:
            return
        aspect = bw / bh
        self.short_window.append(aspect)
        short_med = float(np.median(self.short_window))
        if short_med <= UPRIGHT_ASPECT_MAX:
            self.seen_upright = True
            self.long_window.append(aspect)
            self.vote_color(cap_color(frame, xyxy))
        elif self.color == "unknown" and short_med >= FALLEN_ASPECT_MIN:
            # No color from cap — the pin is sideways. Sample its body.
            self.vote_color(body_color(frame, xyxy))
        long_med = float(np.median(self.long_window)) if self.long_window else short_med

        # Fallen if: aspect crossed into "not upright" zone AND we have evidence
        # this represents an actual fall (either the pin used to be upright, or
        # the aspect is unambiguously horizontal).
        in_fallen_zone = short_med >= FALLEN_ASPECT_MIN and not touches_edge
        if in_fallen_zone and self.seen_upright:
            ok = (short_med - long_med) >= ASPECT_JUMP
        elif in_fallen_zone:
            ok = short_med >= UNAMBIGUOUS_FALLEN_AR
        else:
            ok = False

        self.confirm_buffer.append(ok)
        if (len(self.confirm_buffer) == FALL_CONFIRM_FRAMES
                and all(self.confirm_buffer)):
            first_fall_frame = frame_idx - FALL_CONFIRM_FRAMES + 1
            self.fall_time = round(first_fall_frame / fps, 3)
            self.fall_box = tuple(float(v) for v in xyxy)
            self.fallen = True


def draw_label(frame, xyxy, label, color):
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    yt = max(th + 4, y1)
    cv2.rectangle(frame, (x1, yt - th - 6), (x1 + tw + 6, yt), color, -1)
    cv2.putText(frame, label, (x1 + 3, yt - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1); inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2); inter_y2 = min(ay2, by2)
    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def colored_pin_summary(pins):
    """Reduce all tracks to one entry per color; prefer fallen if present."""
    by_color = {}
    for p in pins.values():
        if p.color == "unknown":
            continue
        existing = by_color.get(p.color)
        if existing is None:
            by_color[p.color] = p
        elif p.fallen and not existing.fallen:
            by_color[p.color] = p
        elif p.fallen and existing.fallen and p.fall_time < existing.fall_time:
            by_color[p.color] = p
    return by_color


def render_hud(frame, by_color, frame_idx, fps):
    t = frame_idx / fps
    lines = [f"frame {frame_idx:04d}  t={t:6.2f}s"]
    for c in sorted(by_color):
        p = by_color[c]
        if p.fallen:
            lines.append(f"{c}: FALL@{p.fall_time:.2f}s")
        else:
            lines.append(f"{c}: standing")
    pad = 6
    box_w = 280
    box_h = 20 * len(lines) + pad * 2
    cv2.rectangle(frame, (0, 0), (box_w, box_h), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (8, 18 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def main():
    if not config.INPUT_VIDEO.exists():
        raise SystemExit(f"Missing input video: {config.INPUT_VIDEO}")
    if not config.MODEL_WEIGHTS.exists():
        raise SystemExit(f"Missing trained weights at {config.MODEL_WEIGHTS}")

    model = YOLO(str(config.MODEL_WEIGHTS))
    names = {cid: normalize(n) for cid, n in model.names.items()}
    print(f"Model classes: {names}")

    cap = cv2.VideoCapture(str(config.INPUT_VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    print(f"Video: {w}x{h} @ {fps:.1f}fps, {n_frames} frames ({n_frames/fps:.1f}s)")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(config.OUTPUT_VIDEO), fourcc, fps, (w, h))

    pins: dict[int, PinTrack] = {}
    aliases: dict[int, int] = {}

    stream = model.track(
        source=str(config.INPUT_VIDEO),
        stream=True, persist=True,
        tracker=config.TRACKER,
        conf=config.CONF_THRESHOLD,
        iou=config.IOU_THRESHOLD,
        verbose=False,
    )

    frame_idx = -1
    for result in stream:
        frame_idx += 1
        frame = result.orig_img.copy()
        fh, fw = frame.shape[:2]

        seen_pin_tids: set[int] = set()

        if result.boxes is not None and len(result.boxes) > 0:
            cls_ids = result.boxes.cls.int().cpu().tolist()
            xyxys = result.boxes.xyxy.cpu().numpy()
            ids_t = result.boxes.id
            track_ids = (ids_t.int().cpu().tolist()
                         if ids_t is not None else [None] * len(cls_ids))

            for tid, cid, xyxy in zip(track_ids, cls_ids, xyxys):
                cname = names.get(cid, str(cid))
                if cname not in CLASS_PIN_NAMES or tid is None:
                    continue
                seen_pin_tids.add(tid)

                touches_edge = (
                    xyxy[0] <= EDGE_MARGIN_PX
                    or xyxy[1] <= EDGE_MARGIN_PX
                    or xyxy[2] >= fw - EDGE_MARGIN_PX
                    or xyxy[3] >= fh - EDGE_MARGIN_PX
                )

                resolved_tid = aliases.get(tid, tid)
                track = pins.get(resolved_tid)

                if track is None:
                    # Try stitching to a recently-vanished colored track
                    # (handles ByteTrack swapping the ID at the fall moment).
                    best_cand, best_iou = None, 0.0
                    for cand_tid, cand in pins.items():
                        if cand.fallen or cand.last_box is None:
                            continue
                        if frame_idx - cand.last_seen_frame > STITCH_MAX_GAP:
                            continue
                        if not cand.seen_upright:
                            continue
                        score = iou_xyxy(cand.last_box, xyxy)
                        if score > best_iou:
                            best_iou, best_cand = score, cand_tid
                    if best_cand is not None and best_iou >= STITCH_IOU_THRESHOLD:
                        aliases[tid] = best_cand
                        resolved_tid = best_cand
                        track = pins[resolved_tid]
                    else:
                        track = PinTrack(frame_idx / fps, frame_idx)
                        pins[resolved_tid] = track

                track.observe(xyxy, frame, frame_idx, fps, touches_edge)

                if track.fallen:
                    continue  # drawn below from fall_box snapshot

                bw = float(xyxy[2] - xyxy[0])
                bh = float(xyxy[3] - xyxy[1])
                ar = bw / max(1.0, bh)
                color = CLASS_COLOR_BGR.get(track.color, DEFAULT_COLOR_BGR)
                cname_lbl = track.color if track.color != "unknown" else "?"
                draw_label(frame, xyxy, f"{cname_lbl}  ar={ar:.2f}", color)

        # Draw fallen pins from their frozen snapshot, so they stay visible
        # even after the tracker drops them off-screen. Dedupe by color so a
        # single physical pin doesn't get two boxes (duplicate tracks).
        drawn_colors: set[str] = set()
        for p in sorted((q for q in pins.values()
                         if q.fallen and q.fall_box is not None),
                        key=lambda q: q.fall_time or 0):
            if p.color != "unknown":
                if p.color in drawn_colors:
                    continue
                drawn_colors.add(p.color)
            draw_label(frame, p.fall_box,
                       f"{p.color}  t={p.fall_time:.2f}s",
                       FALLEN_BGR)

        render_hud(frame, colored_pin_summary(pins), frame_idx, fps)
        writer.write(frame)

    writer.release()

    by_color = colored_pin_summary(pins)
    payload = {
        "video": config.INPUT_VIDEO.name,
        "fps": fps,
        "frames": frame_idx + 1,
        "duration_s": round((frame_idx + 1) / fps, 3),
        "pins": {c: {
            "fall_time_s": p.fall_time,
            "fallen": p.fallen,
            "first_seen_s": round(p.first_seen_s, 3),
            "last_seen_s": round(p.last_seen_s, 3),
        } for c, p in by_color.items()},
    }
    config.RESULTS_JSON.write_text(json.dumps(payload, indent=2))

    print()
    print(f"Annotated video : {config.OUTPUT_VIDEO}")
    print(f"Results JSON    : {config.RESULTS_JSON}")
    if not by_color:
        print("  (no colored pins identified)")
    else:
        for c in sorted(by_color):
            p = by_color[c]
            if p.fallen:
                print(f"  {c:7s} FALL @ {p.fall_time:.3f}s")
            else:
                print(f"  {c:7s} standing")


if __name__ == "__main__":
    main()
