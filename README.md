# Bowling Pin Fall Detection

Detect bowling pins in a throw video, track each pin across frames, identify
each pin by its cap color, and stamp the moment it falls.

This was built as a CV bonus project. Input is a phone-shot clip of a bowling
throw; output is an annotated video plus a JSON file with the fall time of
each pin.

---

## What's in the repo

```
CV_Project/
├── config.py                 # paths + thresholds (single source of truth)
├── detect_hybrid.py          # main pipeline: detection + tracking + fall logic
├── train.py                  # YOLOv8 fine-tune script (used to produce the weights)
├── probe_video.py            # tiny diagnostic: dumps first/mid/last frame
├── requirements.txt
├── dataset/                  # Roboflow dataset (train/valid/test + data.yaml)
├── models/yolov8n.pt         # fine-tuned weights (4 classes)
├── runs/train/bowling_pins/  # full training artifacts (results.csv, plots, weights/best.pt)
├── Videos/                   # input clips
└── output/                   # annotated videos + fall_times JSON + frame dumps
```

## Setup

```powershell
pip install -r requirements.txt
```

Required packages (see `requirements.txt`):
- `ultralytics>=8.3.0` — YOLOv8 + ByteTrack
- `opencv-python>=4.9.0` — video I/O, HSV color sampling, drawing
- `supervision>=0.21.0`
- `numpy>=1.26.0`

## Run

1. Put the input clip in `Videos/`.
2. Set `INPUT_VIDEO` (and optionally `OUTPUT_VIDEO` / `RESULTS_JSON`) in `config.py`.
3. Run:

   ```powershell
   python detect_hybrid.py
   ```

4. Outputs:
   - `output/<name>.mp4` — annotated video with bounding boxes, color labels, fall timestamps, and a HUD listing each pin's state.
   - `output/<name>.json` — per-pin first-seen, last-seen, and fall time.

---

## The model

### Base architecture
**Ultralytics YOLOv8n** — the smallest YOLOv8 variant (~3M params). Picked
because the project runs on CPU and a small model is the only way to keep
training time tolerable.

### Dataset
Roboflow Universe project: **`ahmed-mohsen-on9f0/cv-bonus-project-v1-5-4` v3**
(CC BY 4.0). Vendored under `dataset/` with `data.yaml`.

- **Classes (4):** `ball`, `car`, `fallen-pins`, `standing-pins`
- **Train:** 2,332 images
- **Validation:** 240 images
- **Test:** 120 images

The `car` class is in the dataset but irrelevant to the task — `detect_hybrid.py`
filters it out at inference time. `ball` is also dropped from drawing because
the model occasionally confuses the bowling ball with a fallen pin.

### Training setup (`train.py`)

| Setting              | Value         |
|----------------------|---------------|
| Epochs               | 60            |
| Patience (early stop)| 12            |
| Batch size           | 16            |
| Image size           | 640           |
| Device               | CPU           |
| Optimizer            | auto (SGD)    |
| LR schedule          | cosine        |
| `lr0` / `lrf`        | 0.005 / 0.01  |
| Weight decay         | 0.0005        |
| Warmup epochs        | 2             |
| Frozen layers        | 10 (backbone frozen) |
| Box / cls / dfl gain | 7.5 / 0.7 / 1.5 |
| Augmentations        | mosaic 1.0, mixup 0.05, hflip 0.5, hsv (0.015/0.6/0.4), rot ±5°, scale 0.5, erasing 0.4 |
| Close mosaic         | last 10 epochs |

Two design choices worth calling out:

- **Backbone frozen (`freeze=10`).** With a small dataset and CPU training,
  there's no point retraining low-level COCO features. Most of the headroom
  lives in the head distinguishing `fallen-pins` from background.
- **`cls` gain bumped to 0.7.** An earlier 5-epoch run had ~63% background→fallen-pins
  confusion. Raising the classification loss weight pushed the head harder on
  separating the two.

### Training progress

Total training time: **~8h 9m on CPU** (60 epochs, ~7–9 min/epoch).

Headline metrics on the validation set:

| Metric       | Final (ep 60) | Best  | Best epoch |
|--------------|---------------|-------|------------|
| Precision    | 0.931         | 0.951 | 26         |
| Recall       | 0.896         | 0.907 | 10         |
| mAP@0.5      | 0.926         | 0.929 | 35         |
| mAP@0.5–0.95 | **0.736**     | 0.737 | 55         |

The curves flatten around epoch ~30 — by that point box/cls loss has
stabilized and gains in mAP@0.5–0.95 come slowly. Cosine LR plus the close-mosaic
phase (last 10 epochs) gives a small final bump (~+0.01 mAP@0.5–0.95).

Full per-epoch log: `runs/train/bowling_pins/results.csv`.
Plots (PR curve, F1 curve, confusion matrices, sample val predictions):
`runs/train/bowling_pins/*.png` / `*.jpg`.

The best checkpoint (`runs/train/bowling_pins/weights/best.pt`) is copied to
`models/yolov8n.pt` at the end of training; that's what `detect_hybrid.py` loads.

---

## Inference pipeline (`detect_hybrid.py`)

The pipeline is hybrid for a reason: the model alone is not reliable enough
to call "this pin is fallen" by itself. Geometry + color make up the gap.

1. **Detection + tracking.** YOLOv8 + ByteTrack (`tracker=bytetrack.yaml`,
   `conf=0.35`, `iou=0.5`). Each detection comes with a persistent track ID.
   The model's `standing-pins` vs `fallen-pins` label is **ignored** — too
   noisy on this footage (the ball is sometimes mislabelled as a fallen pin).

2. **Pin identity = cap color.** While a pin is upright, the top 35% of its
   bbox is sampled and matched against fixed HSV ranges for red, orange,
   yellow, green, blue, purple, white. Each track collects votes; the color
   is locked once it has 4+ votes for the same hue. If the pin only ever
   appears sideways, the script samples the body interior instead. Result:
   "track 7 is the yellow pin", regardless of what ID ByteTrack assigns later.

3. **Fall rule (geometric).** A pin is **fallen** when its bbox aspect ratio
   `W/H` flips from upright (`< 0.70`) to sideways (`≥ 0.90`) for
   `FALL_CONFIRM_FRAMES = 4` consecutive frames. Two cases:
   - Has been seen upright before: median aspect must jump by `0.30`.
   - Never seen upright: aspect must hit `≥ 1.50` (unambiguously horizontal).
   Bounding boxes touching the frame edge are excluded so a pin half-cropped
   by the camera pan doesn't trigger a false fall.

4. **Track stitching.** ByteTrack often assigns a new ID at the moment of
   the fall (the bbox shape changes drastically). When a brand-new track
   appears spatially close to a colored track that just vanished
   (`IoU ≥ 0.15`, gap `≤ 300` frames), the new ID is aliased onto the old
   one so the upright history isn't lost. This is what makes the fall rule
   actually trigger on real plays instead of failing at the critical frame.

5. **Frozen snapshot once fallen.** The first confirmed fall locks the
   timestamp and bbox. The pin keeps its red box + `t=…s` label for the
   rest of the video, even after the camera pans away. The HUD lists every
   known color and its current state (`standing` / `FALL@t.tts`).

6. **Timestamp.** `(first_fall_frame) / fps`, where `first_fall_frame` is
   the first frame in the 4-frame confirm window — i.e. when the fall
   visually started, not when it was confirmed.

### Tunable knobs (`config.py` and constants in `detect_hybrid.py`)
| Knob                       | Default | Purpose                                  |
|----------------------------|---------|------------------------------------------|
| `CONF_THRESHOLD`           | 0.35    | YOLO confidence floor                    |
| `IOU_THRESHOLD`            | 0.5     | NMS IoU                                  |
| `UPRIGHT_ASPECT_MAX`       | 0.70    | bbox W/H below this = clearly upright    |
| `FALLEN_ASPECT_MIN`        | 0.90    | bbox W/H above this = clearly not upright|
| `ASPECT_JUMP`              | 0.30    | min jump from long-window median         |
| `UNAMBIGUOUS_FALLEN_AR`    | 1.50    | aspect alone is enough at this point     |
| `FALL_CONFIRM_FRAMES`      | 4       | consecutive frames in fallen zone        |
| `COLOR_VOTES_REQUIRED`     | 4       | HSV votes to lock a pin's color          |
| `STITCH_MAX_GAP`           | 300     | frames a track can vanish and still stitch |
| `STITCH_IOU_THRESHOLD`     | 0.15    | min IoU to stitch a new ID onto an old one |

---

## Results so far

Tested on `Videos/WhatsApp Video 2026-05-08 at 7.53.16 PM.mp4` (478×850, 30 fps, 30.6s):

| Pin    | Fall time |
|--------|-----------|
| red    | 4.99 s    |
| yellow | 13.02 s   |
| blue   | 25.57 s   |

Annotated video and JSON: `output/bowling_annotated_7.53.mp4`,
`output/fall_times_7.53.json`. Older runs against the other clips in `Videos/`
are saved alongside.

---

## Reproducing the model

If you want to retrain (GPU recommended; CPU is what we used and it's slow):

```powershell
python train.py
```

This resumes from `models/yolov8n.pt` if present, otherwise pulls the COCO
YOLOv8n weights from Ultralytics. Outputs go to
`runs/train/bowling_pins/`; the best checkpoint is copied back to
`models/yolov8n.pt` at the end.

## Sanity-checking a new clip

```powershell
python probe_video.py
```

Prints fps / size / duration and dumps `first_frame.jpg`, `mid_frame.jpg`,
`last_frame.jpg` so you can eyeball framing before committing to a full run.
