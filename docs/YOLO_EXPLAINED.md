# YOLO Explained — Every Important Component

> Written for someone doing their first computer-vision project. It starts from
> "what is an image to a computer" and ends at the exact code in this repo.
> Each section says **what** the thing is, **why** it exists, and **where** it
> appears in this project.

---

## Table of contents

1. [The problem object detection solves](#1-the-problem-object-detection-solves)
2. [What an image is, to a model](#2-what-an-image-is-to-a-model)
3. [Why YOLO is called "You Only Look Once"](#3-why-yolo-is-called-you-only-look-once)
4. [The anatomy of a YOLO model](#4-the-anatomy-of-a-yolo-model)
5. [The five stages of one inference call](#5-the-five-stages-of-one-inference-call)
6. [Bounding boxes and coordinate formats](#6-bounding-boxes-and-coordinate-formats)
7. [Confidence — what the number actually means](#7-confidence--what-the-number-actually-means)
8. [IoU and Non-Maximum Suppression](#8-iou-and-non-maximum-suppression)
9. [Letterboxing and `imgsz`](#9-letterboxing-and-imgsz)
10. [Classes and the COCO dataset](#10-classes-and-the-coco-dataset)
11. [Model sizes: n, s, m, l, x](#11-model-sizes-n-s-m-l-x)
12. [Detection vs. tracking — and why counting needs both](#12-detection-vs-tracking--and-why-counting-needs-both)
13. [How the virtual counting line works](#13-how-the-virtual-counting-line-works)
14. [Measuring speed honestly: FPS and latency](#14-measuring-speed-honestly-fps-and-latency)
15. [Devices: CPU, CUDA, MPS](#15-devices-cpu-cuda-mps)
16. [The knobs you will actually turn](#16-the-knobs-you-will-actually-turn)
17. [Common mistakes](#17-common-mistakes)
18. [Where to go next](#18-where-to-go-next)

---

## 1. The problem object detection solves

Three different computer-vision tasks are easy to confuse:

| Task | Question it answers | Output |
|---|---|---|
| **Classification** | "What is in this image?" | One label: `cat` |
| **Detection** | "What is in it, and *where*?" | Labels + boxes: `cat` at (x1,y1,x2,y2) |
| **Segmentation** | "Which exact *pixels* are the cat?" | A per-pixel mask |

This project does **detection**. That is the right level for counting: you need
to know that there are three cars and roughly where each one is, but you do not
need to know which precise pixels belong to each car.

Detection is strictly harder than classification. A classifier outputs one
answer per image. A detector must output a *variable* number of answers — zero
objects, or forty — and get each position right. Handling that variable-length
output is what most of the architecture below is about.

---

## 2. What an image is, to a model

A colour image is a 3-D array of numbers: **height × width × channels**.

A 640×480 webcam frame is `480 × 640 × 3` = 921,600 numbers. Each is 0–255,
where 0 is dark and 255 is bright.

Two conventions matter and cause real bugs:

**Channel order.** OpenCV (which this project uses to decode and draw) stores
pixels as **BGR** — blue, green, red. Almost everything else, including PIL and
matplotlib, uses **RGB**. Get it backwards and your image looks blue-tinted.
In `app/services/annotator.py`, every colour tuple is BGR for exactly this
reason:

```python
_LINE_COLOR = (0, 255, 255)   # OpenCV BGR -> this is yellow, not cyan
```

**Axis order.** NumPy indexes as `[row, column]` = `[y, x]`, so
`frame.shape` is `(height, width, channels)` — height first. Nearly every other
API takes `(width, height)`. That is why the code reads:

```python
height, width = frame.shape[:2]
```

Before reaching the network, those 0–255 integers get divided by 255 into 0.0–1.0
floats. Neural networks train far more stably on small, centred numbers than on
raw byte values.

---

## 3. Why YOLO is called "You Only Look Once"

Before YOLO, the leading detectors were **two-stage**:

1. A region-proposal step suggests ~2,000 boxes that *might* contain something.
2. A classifier runs on each proposed box.

Accurate, but you just ran a CNN two thousand times for one image. R-CNN took
roughly 47 seconds per image.

YOLO's insight: make detection a **single regression problem**. Push the whole
image through one network **once**. Divide the output into a grid. Every grid
cell directly predicts box coordinates, an objectness score, and class scores
for the objects whose centre falls in that cell.

One forward pass, all objects, all at once. That is the entire reason this
project can run on a webcam in real time — and why the name is literal, not
marketing.

The trade-off, historically, was accuracy on small and clustered objects.
Modern YOLO versions (v8, v11) have largely closed that gap.

---

## 4. The anatomy of a YOLO model

Every modern YOLO splits into three parts.

```
  input image
      │
 ┌────▼────┐
 │ BACKBONE │  extract features: edges → textures → shapes → object parts
 └────┬────┘
      │  feature maps at 3 scales (large / medium / small objects)
 ┌────▼────┐
 │   NECK   │  fuse scales, so fine detail and broad context mix
 └────┬────┘
      │
 ┌────▼────┐
 │   HEAD   │  predict boxes + objectness + class scores
 └────┬────┘
      │
   raw predictions  →  NMS  →  final detections
```

### Backbone

A convolutional network that turns pixels into **features**. Early layers
respond to edges and colour blobs; middle layers to textures and patterns; deep
layers to object parts like "wheel" or "face".

As it goes deeper it *downsamples*: the spatial grid shrinks (640→320→160→80…)
while the channel count grows. You trade "where exactly" for "what is it".

YOLOv8's backbone is called **CSPDarknet**. The "CSP" (Cross-Stage Partial)
trick splits the feature map, sends half through heavy processing, and
concatenates it back — nearly the same accuracy for noticeably less compute.

### Neck

The problem the neck solves: deep features know *what* but have poor spatial
resolution; shallow features know *where* precisely but not what. A small,
distant object may survive only in the shallow layers.

The neck (a **FPN + PAN** structure) fuses them, passing information both
top-down and bottom-up, and emits feature maps at **three scales**:

| Scale | Grid for a 640px input | Detects |
|---|---|---|
| P3 | 80 × 80 | small objects (distant people) |
| P4 | 40 × 40 | medium objects |
| P5 | 20 × 20 | large objects (a nearby car) |

Three scales is why a detector can find both a face filling the frame and a
pedestrian 50 metres away in the same pass.

### Head

The head converts feature maps into numbers you can use. For each of the
`80×80 + 40×40 + 20×20 = 8,400` grid positions it predicts:

- **4 box numbers** — position and size
- **objectness** — "is there anything here at all?"
- **80 class scores** — one per COCO class

Two modern refinements worth knowing the names of:

- **Anchor-free.** Older YOLOs used predefined "anchor boxes" of fixed aspect
  ratios and predicted offsets from them; anchors had to be tuned per dataset.
  YOLOv8 predicts box edges directly. Simpler, and no tuning.
- **Decoupled head.** Classification and box regression get separate branches,
  because "what is it" and "where exactly is it" want different features.

So one 640×640 image produces **8,400 candidate boxes**. Almost all are junk.
Sections 7 and 8 are how they get filtered down to the handful you see.

---

## 5. The five stages of one inference call

When `app/services/detector.py` calls `model.predict(frame)`, this happens:

### Stage 1 — Pre-process

1. **Letterbox resize** to 640×640 keeping aspect ratio, padding with grey (§9).
2. **BGR → RGB.**
3. **HWC → CHW**: PyTorch wants `(channels, height, width)`.
4. **Normalise**: `uint8` 0–255 → `float32` 0.0–1.0.
5. **Add a batch dimension**: `(3, 640, 640)` → `(1, 3, 640, 640)`.

Reported as `preprocess_ms`. Typically 1–4 ms.

### Stage 2 — Forward pass

The tensor flows through backbone → neck → head. This is the actual "AI" part,
and on CPU it dominates everything else.

Reported as `inference_ms`. **~74 ms** for yolov8n at 640px on the CPU this was
developed on.

### Stage 3 — Post-process

1. Drop every candidate below the **confidence threshold** (§7).
2. Run **NMS** to remove duplicate boxes (§8).
3. **Rescale** surviving boxes from letterboxed 640×640 space back to the
   original frame's pixel coordinates.

Reported as `postprocess_ms`. Usually 1–3 ms.

### Stage 4 — Results object

Ultralytics returns a `Results` object with parallel tensors:

```python
result.boxes.xyxy   # (N, 4) corner coordinates, already in original-frame pixels
result.boxes.conf   # (N,)   confidence, 0–1
result.boxes.cls    # (N,)   class indices, as floats
result.speed        # {'preprocess': ms, 'inference': ms, 'postprocess': ms}
```

### Stage 5 — Our conversion

`_to_detections()` turns those tensors into typed `Detection` objects. It pulls
them to CPU **once** as NumPy arrays rather than indexing tensors N times:

```python
xyxy = boxes.xyxy.cpu().numpy()      # one transfer
confs = boxes.conf.cpu().numpy()
class_ids = boxes.cls.cpu().numpy().astype(int)
```

Indexing a GPU tensor in a Python loop triggers a separate device→host
synchronisation per element. On a GPU that alone can cost more than inference.

---

## 6. Bounding boxes and coordinate formats

Three formats are in circulation, and mixing them is a classic bug:

| Format | Meaning | Used by |
|---|---|---|
| `xyxy` | `(left, top, right, bottom)` | drawing, IoU, this project |
| `xywh` | `(centre_x, centre_y, width, height)` | YOLO's internal predictions |
| `xywh` (COCO) | `(left, top, width, height)` | COCO annotation files |

Note the trap: two different things are called `xywh`. YOLO's is **centre**-based;
COCO's is **corner**-based.

This project uses `xyxy` in **absolute pixels** everywhere, defined in
`app/schemas/detection.py`:

```python
class BoundingBox(BaseModel):
    x1: float  # left
    y1: float  # top
    x2: float  # right
    y2: float  # bottom
```

**Normalised vs. absolute.** Coordinates can be pixels (`x=320`) or fractions of
the frame (`x=0.5`). This project deliberately uses both:

- **Boxes: absolute pixels.** They describe one specific frame.
- **The counting line: normalised 0–1.** It must survive a resolution change.
  If the user drags the line at 1280×720 and the camera later delivers 640×480,
  a pixel-based line would be in the wrong place; a normalised one is not.

The conversion lives in `line_counter.py`:

```python
@staticmethod
def _to_pixels(point: Point, width: int, height: int) -> Vec:
    return (point.x * width, point.y * height)
```

---

## 7. Confidence — what the number actually means

Confidence is **objectness × class probability**:

```
confidence = P(an object is here) × P(it is a car | an object is here)
```

A box at `car 0.87` means the model is 87% sure both that something is there
*and* that it is a car.

**The threshold is a dial between two failure modes:**

| Threshold | You get | You miss |
|---|---|---|
| Low (0.15) | Ghost detections, flickering boxes | Almost nothing |
| Medium (0.35) | Balanced — this project's default | Some distant/occluded objects |
| High (0.70) | Only rock-solid detections | Small, dark, or partly hidden objects |

There is no universally correct value; it depends on whether false positives or
false negatives cost you more. Counting cars for traffic statistics? A missed
car matters less than a phantom one, so go higher. Detecting a person near
machinery? A missed person is unacceptable, so go lower and accept the noise.

Adjust it live with the **Confidence threshold** slider and watch the boxes
change — this is the single most instructive experiment in the app.

**Confidence is not calibrated probability.** A model reporting 0.9 is not
right 90% of the time. It is a relative score: 0.9 is more confident than 0.6.
Do not treat it as a statistical guarantee.

---

## 8. IoU and Non-Maximum Suppression

### IoU (Intersection over Union)

The standard way to ask "are these two boxes describing the same thing?"

```
        area of overlap
IoU = ────────────────────
        area of union
```

- `1.0` — identical boxes
- `0.5` — substantial overlap
- `0.0` — no overlap at all

Implemented in `app/services/tracker.py`:

```python
def iou(a: BoundingBox, b: BoundingBox) -> float:
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)
    inter_w = max(0.0, inter_x2 - inter_x1)   # max(0, ...) handles no overlap
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    ...
```

The `max(0.0, ...)` matters: without it, non-overlapping boxes produce negative
widths that multiply into a bogus *positive* area.

### NMS (Non-Maximum Suppression)

Remember the model emits 8,400 candidates. A single car will be confidently
predicted by several neighbouring grid cells. Without cleanup you would draw
five boxes on one car — and count it five times.

NMS, per class:

1. Sort surviving boxes by confidence, highest first.
2. Take the top box; keep it.
3. Delete every remaining box whose IoU with it exceeds the threshold.
4. Repeat with the next-highest survivor.

The IoU threshold controls aggressiveness:

| Value | Behaviour | Risk |
|---|---|---|
| 0.3 | Aggressive de-duplication | Merges genuinely adjacent objects into one |
| 0.45 | Balanced — this project's default | — |
| 0.7 | Permissive | Leaves duplicate boxes on single objects |

For a crowd where people genuinely overlap, a **higher** IoU threshold is
better: it stops NMS from deleting the person standing behind someone else.

> **Two thresholds, easy to confuse.** *Confidence* decides whether a box is
> reported at all. *IoU* decides whether two reported boxes are duplicates.
> The dashboard exposes both, deliberately.

---

## 9. Letterboxing and `imgsz`

The network requires a fixed square input (640×640 by default). Webcam frames
are 4:3 or 16:9. Squashing a 16:9 frame into a square would stretch every
object — and the model was trained on undistorted shapes, so accuracy drops.

**Letterboxing** scales the image to fit while preserving aspect ratio, then
pads the leftover space with grey (value 114):

```
  640×480 original          640×640 letterboxed
 ┌───────────────┐         ┌───────────────┐
 │               │         │▓▓▓▓ padding ▓▓│
 │     image     │   ──▶   ├───────────────┤
 │               │         │     image     │
 └───────────────┘         ├───────────────┤
                           │▓▓▓▓ padding ▓▓│
                           └───────────────┘
```

Ultralytics does this automatically, **and** maps the resulting boxes back to
original-frame coordinates for you. That is why `result.boxes.xyxy` is directly
usable — a detail that is easy to take for granted until you write it yourself.

### Choosing `imgsz`

Must be a multiple of 32 (the network downsamples by 32 at the deepest level).
`app/core/config.py` enforces it:

```python
@field_validator("IMAGE_SIZE")
@classmethod
def _multiple_of_32(cls, value: int) -> int:
    if value % 32 != 0:
        raise ValueError("IMAGE_SIZE must be a multiple of 32 (YOLO stride)")
    return value
```

Measured on the development CPU with `yolov8n.pt`, on an otherwise idle machine:

| `imgsz` | Inference | Trade-off |
|---|---|---|
| 320 | ~31 ms | 2.4× faster, misses small/distant objects |
| 416 | ~46 ms | Good middle ground |
| 640 | ~74 ms | Native training resolution, best accuracy |

Those are best-case numbers. With a browser and dev server competing for CPU the
same measurements roughly double (640px → ~145 ms), and end-to-end throughput
through the dashboard lands around 4–7 FPS. Always benchmark under the conditions
you will actually run in.

Compute scales with **area**, so halving `imgsz` is roughly a 4× speedup — the
cheapest performance win available, if your objects are large in frame.

---

## 10. Classes and the COCO dataset

The pretrained checkpoints were trained on **COCO** (Common Objects in Context):
~120,000 images, ~880,000 labelled objects, **80 classes**.

`model.names` maps index → label:

```python
{0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
 5: 'bus', 6: 'train', 7: 'truck', ... 79: 'toothbrush'}
```

The three this project counts:

| id | name |
|---|---|
| 0 | `person` |
| 2 | `car` |
| 3 | `motorcycle` |

**The model can only ever detect these 80 things.** It will never find a
license plate, a forklift, or your cat's specific breed — not because it is bad,
but because nobody showed it those categories. Detecting something outside COCO
requires *fine-tuning* on your own labelled data (§18).

**Class filtering** is applied inside post-processing rather than afterwards:

```python
results = self._model.predict(source=frame, classes=[0, 2, 3], ...)
```

Passing `classes` lets NMS skip irrelevant categories entirely, which is faster
than detecting all 80 and discarding 77.

---

## 11. Model sizes: n, s, m, l, x

Every YOLO ships in five sizes — same architecture, different width and depth:

| Model | Params | mAP50-95 | Relative speed | Good for |
|---|---|---|---|---|
| `yolov8n.pt` | 3.2 M | 37.3 | fastest | **This project** — CPU, real time |
| `yolov8s.pt` | 11.2 M | 44.9 | ~2× slower | Better small-object recall |
| `yolov8m.pt` | 25.9 M | 50.2 | ~5× slower | GPU, accuracy matters |
| `yolov8l.pt` | 43.7 M | 52.9 | ~8× slower | GPU, offline analysis |
| `yolov8x.pt` | 68.2 M | 53.9 | ~12× slower | Maximum accuracy, batch jobs |

**mAP50-95** (mean Average Precision) is the standard accuracy metric: average
precision across all classes, averaged over IoU thresholds from 0.50 to 0.95.
Higher is better. The jump from 37.3 to 53.9 is large in benchmark terms but
costs 12× the compute.

**`n` (nano) is the right default here** because a webcam demands real-time
throughput on whatever hardware you happen to have, and the objects of interest
(people and vehicles near the camera) are large in frame — exactly the case
where a small model gives up the least.

Swap models with one environment variable:

```bash
MODEL_NAME=yolov8s.pt
```

`yolo11n.pt` is the newer generation: slightly *fewer* parameters (2.6 M) and
better accuracy than `yolov8n`. Worth trying once the app is running.

---

## 12. Detection vs. tracking — and why counting needs both

**This is the single most important concept for the counting feature.**

YOLO is **stateless**. It looks at one frame and reports boxes. It has no memory.
It does not know that the car in frame 51 is the car it saw in frame 50.

Now try to "count cars crossing a line" with detection alone. A car takes ~15
frames to cross. You would count it 15 times.

You need **identity**: a `track_id` that stays attached to one physical object
across frames. That is what a tracker provides.

### The tracker in this project

`app/services/tracker.py` implements a SORT-style tracker (SORT minus the Kalman
filter). Per frame:

1. **Predict** — shift each existing track's box by its recent velocity, so a
   moving object is compared against where it *should* be now.
2. **Match** — score every (track, detection) pair, greedily accept the best
   pairs. Matching is **per class**: a person can never inherit a car's id.
3. **Update** — matched tracks absorb the new box and refresh velocity.
4. **Age** — unmatched tracks survive `max_age` frames (brief occlusion), then die.
5. **Create** — unmatched detections become new tracks, reported only after
   `min_hits` sightings so one-frame false positives are suppressed.

### The subtlety: fast objects break pure-IoU matching

A car moving 30 px per frame, in a 40 px box, barely overlaps its own previous
position. Pure-IoU matching gives it a **new id every frame** — and a counter
built on those ids reports one car as five.

So the association score falls back to *how far the centre moved, relative to
the object's own size*:

```python
def _score(self, predicted: BoundingBox, detected: BoundingBox) -> float:
    overlap = iou(predicted, detected)
    if overlap >= self.iou_threshold:
        return overlap                       # real overlap always wins

    distance = normalised_center_distance(predicted, detected)
    if distance >= self.max_center_distance:
        return 0.0                           # too far: cannot be the same object

    proximity = 1.0 - (distance / self.max_center_distance)
    return min(proximity * self.iou_threshold, self.iou_threshold * 0.99)
```

The fallback is capped below `iou_threshold` so any genuine overlap outranks any
proximity guess during greedy matching.

### Why not Ultralytics' built-in `model.track()`?

Ultralytics ships excellent trackers (ByteTrack, BoT-SORT) via
`model.track(persist=True)`. This project does **not** use them, for one
specific reason: those trackers keep **mutable state on the model object**. One
shared model serving several browser sessions would interleave everybody's
tracking state and produce nonsense ids.

Keeping the model stateless (`predict` only) and owning a tracker per session
makes concurrency correct by construction. For a single-stream application,
ByteTrack is the better choice — it handles crowds and occlusion far better.

---

## 13. How the virtual counting line works

Implemented in `app/services/line_counter.py`.

Each tracked object leaves a **trail** of centre points, one per frame. When the
short segment between its *previous* centre and its *current* centre crosses the
line, it has crossed — count it once, record direction, remember the id so it
is never counted again.

```
      previous centre
            ●
             ╲
  ═══════════╳═══════════   the counting line
               ╲
                ● current centre       →  crossing detected
```

### Why segment intersection, not "which side am I on?"

The obvious approach is to check which side of the line a point sits on and fire
when the sign flips. That is subtly wrong: a mathematical line is **infinite**,
so an object walking past far beyond the end of your drawn line still registers
a sign flip and gets counted.

Testing whether the two *segments* properly intersect handles the endpoints
correctly and for free:

```python
def segments_intersect(p1, p2, q1, q2) -> bool:
    d1 = _cross(q1, q2, p1)
    d2 = _cross(q1, q2, p2)
    d3 = _cross(p1, p2, q1)
    d4 = _cross(p1, p2, q2)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))
```

The segments cross exactly when each one separates the other's endpoints.

There is a test for precisely this failure mode:

```python
def test_object_beyond_the_line_ends_is_not_counted(self):
    """A short line must not count traffic passing outside it."""
```

### Direction

The sign of the 2-D cross product `(B−A) × (P−A)` says which side of line `A→B`
the point `P` is on. Negative → positive is labelled "up", the reverse "down".
The labels are arbitrary but consistent; swapping the line's endpoints swaps them.

### Counted once, ever

```python
if track.track_id in self._counted_ids:
    continue
```

An object loitering on the line for 40 frames still counts exactly once.

---

## 14. Measuring speed honestly: FPS and latency

### The naive FPS calculation is misleading

```python
fps = 1 / time_for_last_frame        # ← flickers between 12 and 40
```

One slow frame makes the number collapse; one fast frame makes it spike. It is
unreadable on a dashboard.

`app/services/fps.py` keeps a sliding window of recent timestamps:

```python
fps = (len(timestamps) - 1) / (newest - oldest)
```

A true moving average: stable to read, still responsive within a second.

Note `- 1`. With N timestamps there are N−1 *intervals*, and FPS is about
intervals. Forgetting this over-reports by `N/(N-1)` — 3.4% at a 30-frame window.

### FPS is not latency

They answer different questions:

- **FPS** — throughput. "How many frames per second get processed?"
- **Latency** — delay. "How old is what I am looking at?"

You can have high FPS *and* terrible latency, if frames are queued. The
dashboard shows both: **Server FPS** and **Round trip** (capture → result).

### Backpressure: why the client waits

A webcam produces 30 fps. A CPU handles ~13. Send on a fixed timer and the
excess frames queue up — after a minute you are watching something that happened
30 seconds ago.

`frontend/src/hooks/useDetectionStream.ts` sends **one frame at a time** and
waits for its result before capturing the next:

```typescript
if (awaitingResult.current) return   // the backpressure gate
```

Latency then stays at exactly one frame, the display always reflects the
present, and the app self-tunes to whatever the hardware can do. The backend
enforces the same rule defensively, dropping frames that arrive while one is in
flight rather than queueing them.

**This is the correct pattern for any real-time inference pipeline.**

### Where the time actually goes

The dashboard breaks down every frame:

| Stage | Typical | What it is |
|---|---|---|
| Pre-process | 1–4 ms | decode, letterbox, normalise |
| **Inference** | **75–220 ms** | the forward pass — the bottleneck |
| Post-process | 1–3 ms | NMS, rescaling |
| Annotate | 3–8 ms | drawing, JPEG encoding |

Inference dominates. Optimising anything else first is wasted effort — which is
exactly the kind of thing a timing breakdown tells you and guesswork does not.

---

## 15. Devices: CPU, CUDA, MPS

| Device | Hardware | Speed for yolov8n @640 |
|---|---|---|
| `cpu` | Any processor | ~13 FPS |
| `cuda` / `cuda:0` | NVIDIA GPU | 100–300+ FPS |
| `mps` | Apple Silicon | 30–60 FPS |

`DEVICE=auto` picks the best available:

```python
if torch.cuda.is_available():
    return "cuda:0"
mps = getattr(torch.backends, "mps", None)
if mps is not None and mps.is_available():
    return "mps"
return "cpu"
```

### Why warm-up matters

The **first** inference is dramatically slower than the rest — 5.4 seconds
versus 74 ms in this project's own startup logs. CUDA context creation, cuDNN
algorithm autotuning and lazy memory allocation all happen on first use.

So the app runs one throwaway inference on a black frame at startup:

```python
def warmup(self) -> None:
    blank = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
    self.predict(blank)
```

Without it, the user's first real frame pays that cost and the app feels broken.

### FP16 (half precision)

`HALF_PRECISION=true` uses 16-bit floats instead of 32-bit. On a modern NVIDIA
GPU that is roughly a 2× speedup for negligible accuracy loss. On CPU it does
nothing useful — there is no fast FP16 path — so the code guards it:

```python
half=settings.HALF_PRECISION and self.device.startswith("cuda")
```

---

## 16. The knobs you will actually turn

| Setting | Default | Raise it to… | Lower it to… |
|---|---|---|---|
| `CONFIDENCE_THRESHOLD` | 0.35 | cut false positives | catch faint/distant objects |
| `IOU_THRESHOLD` | 0.45 | keep overlapping objects in crowds | de-duplicate more aggressively |
| `IMAGE_SIZE` | 640 | detect smaller objects | go much faster (320 ≈ 2.4×) |
| `MODEL_NAME` | `yolov8n.pt` | `yolov8s.pt` for accuracy | — |
| `TRACK_MAX_AGE` | 30 | survive longer occlusions | drop lost objects sooner |
| `TRACK_MIN_HITS` | 2 | suppress more false positives | react to new objects faster |
| `MAX_DETECTIONS` | 100 | handle dense crowds | bound worst-case latency |

### Recipes

**"It's too slow."** `IMAGE_SIZE=320` first — biggest win by far. Then
`MAX_FPS` lower in the UI, then set the class filter to only what you need.

**"It misses distant people."** `IMAGE_SIZE=960`, `CONFIDENCE_THRESHOLD=0.2`,
`MODEL_NAME=yolov8s.pt`. Expect a large speed cost.

**"Boxes flicker on and off."** `CONFIDENCE_THRESHOLD` is too close to the
model's score for those objects. Lower it, or raise `TRACK_MAX_AGE` so tracks
coast through the gaps.

**"One car counted several times."** Track identity is breaking. Raise
`TRACK_MAX_AGE`, raise `TRACK_MAX_CENTER_DISTANCE`, or send frames faster so
objects move less between them.

---

## 17. Common mistakes

**Confusing the confidence and IoU thresholds.** Confidence decides *whether a
box is reported*. IoU decides *whether two boxes are duplicates*.

**Forgetting BGR ≠ RGB.** Blue-tinted output means the channels are swapped.

**Assuming detection gives you tracking.** It does not. Counting without a
tracker counts the same object once per frame (§12).

**Using an infinite line for crossing tests.** Objects far outside your drawn
line get counted (§13).

**Comparing pixel coordinates across resolutions.** Store anything that must
outlive a resolution change in normalised 0–1 coordinates (§6).

**Sending frames on a fixed timer.** Guarantees an ever-growing latency backlog.
Wait for each result instead (§14).

**Benchmarking the first inference.** It includes one-off initialisation and can
be 70× slower. Warm up first (§15).

**Expecting classes COCO does not have.** The model knows 80 things. Nothing
else exists to it (§10).

**Blocking the event loop with inference.** `model.predict()` is synchronous and
CPU-bound; calling it directly in an `async def` freezes every other client.
This project runs it in a thread pool:

```python
result = await asyncio.get_running_loop().run_in_executor(
    self._executor, lambda: self.detector.predict(frame, ...))
```

**Writing to the database per detection.** At 25 FPS × 8 objects that is 200
INSERTs/second on the hot path. This project queues them and flushes in batches
from a background task (`app/services/writer.py`).

---

## 18. Where to go next

### Train on your own classes

The real step up. To detect something COCO does not include:

1. **Collect** a few hundred images of your object, in realistic conditions.
2. **Label** them (CVAT, Label Studio, or Roboflow) in YOLO format: one `.txt`
   per image, `class_id centre_x centre_y width height`, all normalised 0–1.
3. **Fine-tune** from the pretrained weights — do not train from scratch:

```python
from ultralytics import YOLO
model = YOLO("yolov8n.pt")          # start from COCO weights
model.train(data="my_dataset.yaml", epochs=100, imgsz=640)
```

Starting from pretrained weights is **transfer learning**: the backbone already
knows edges, textures and shapes, so it needs only to learn your specific
objects. This is why a few hundred images can be enough, instead of a hundred
thousand.

### Other tasks

The same library does more than boxes:

```python
YOLO("yolov8n-seg.pt")   # segmentation — per-pixel masks
YOLO("yolov8n-pose.pt")  # pose — 17 human keypoints
YOLO("yolov8n-obb.pt")   # oriented boxes — rotated, for aerial imagery
YOLO("yolov8n-cls.pt")   # plain classification
```

### Faster inference

- **ONNX / OpenVINO** — `model.export(format="onnx")`. 2–3× faster on CPU.
- **TensorRT** — NVIDIA-specific, largest GPU speedup.
- **Quantisation (INT8)** — 8-bit weights: smaller and faster, slightly less accurate.

### Reading

- [Ultralytics docs](https://docs.ultralytics.com/) — the practical reference
- [YOLOv1 paper](https://arxiv.org/abs/1506.02640) — the original idea, still very readable
- [SORT paper](https://arxiv.org/abs/1602.00763) — the tracking algorithm this project follows
- [COCO dataset](https://cocodataset.org/) — what the pretrained models learned from

---

## Quick reference

| Term | One-line meaning |
|---|---|
| **Backbone** | CNN that extracts features from pixels |
| **Neck** | Fuses features across scales (FPN/PAN) |
| **Head** | Predicts boxes, objectness and class scores |
| **Anchor-free** | Predicts box edges directly, no predefined box shapes |
| **Objectness** | "Is there anything here at all?" |
| **Confidence** | objectness × class probability |
| **IoU** | Overlap ÷ union — "are these the same object?" |
| **NMS** | Removes duplicate boxes of the same object |
| **Letterbox** | Aspect-preserving resize with grey padding |
| **`imgsz`** | Network input size; must be a multiple of 32 |
| **mAP50-95** | Standard accuracy metric; higher is better |
| **COCO** | The 80-class dataset the pretrained models learned |
| **Track ID** | Stable identity for one object across frames |
| **Warm-up** | Throwaway first inference to absorb init cost |
| **Backpressure** | Waiting for a result before sending the next frame |
