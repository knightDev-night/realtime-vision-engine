# Architecture

How the pieces fit together, and why each decision was made.

---

## System overview

```
┌─────────────────────────── BROWSER ────────────────────────────┐
│                                                                │
│   getUserMedia ──▶ <video> ──▶ canvas.toDataURL()              │
│                       │              │                         │
│                       │         base64 JPEG                     │
│                       │              │                          │
│                  <canvas overlay>    │                          │
│                    (bounding boxes)  │                          │
└──────────────────────────┬───────────┴──────────────────────────┘
                           │  WebSocket  /ws/detect
                           │  (REST /api/detect as fallback)
┌──────────────────────────▼──────────────────────────────────────┐
│                        FASTAPI BACKEND                          │
│                                                                 │
│   decode ──▶ DETECT ──▶ TRACK ──▶ COUNT ──▶ ANNOTATE ──▶ encode │
│              (YOLO)   (per-session)  (line)   (OpenCV)          │
│                 │                       │                       │
│                 └──── queue ────────────┘                       │
│                          │                                      │
│                  background writer (batched)                    │
└──────────────────────────┬──────────────────────────────────────┘
                           ▼
                    ┌─────────────┐
                    │   SQLite    │   detections + line_crossings
                    └─────────────┘
```

---

## Backend

### Layered structure

```
app/
├── main.py            application factory + lifespan (startup/shutdown order)
├── core/
│   ├── config.py      pydantic-settings; every knob, one place
│   └── logging.py     one log format for app + uvicorn
├── api/
│   ├── deps.py        DI accessors — routes never touch globals
│   └── routes/
│       ├── health.py      /api/health, /api/model
│       ├── detection.py   /api/detect (REST)
│       ├── stream.py      /ws/detect  (WebSocket)
│       └── stats.py       /api/stats/* (analytics)
├── services/          all the logic; no framework imports
│   ├── detector.py       YOLO wrapper — stateless, thread-safe
│   ├── tracker.py        per-session identity across frames
│   ├── line_counter.py   crossing detection
│   ├── annotator.py      OpenCV drawing
│   ├── fps.py            sliding-window rate meter
│   ├── session.py        per-client state + TTL eviction
│   ├── writer.py         batched background DB writes
│   └── pipeline.py       orchestrates one frame end-to-end
├── db/
│   ├── database.py    async engine, SQLite PRAGMAs
│   ├── models.py      ORM tables
│   └── repository.py  every SQL query
└── schemas/
    └── detection.py   the wire contract
```

**The rule:** `services/` contains no FastAPI imports. That is what makes the
tracker, counter and FPS meter testable without spinning up a web server — and
the test suite exercises them directly.

### Request lifecycle

Both transports call the same `FramePipeline.process()`, so REST and WebSocket
can never drift apart.

1. **Guard** — reject frames over `MAX_FRAME_BYTES`.
2. **Session lock** — serialises frames *within* one stream. Two frames racing
   through the same tracker would corrupt track ids. Different sessions still
   run concurrently.
3. **Semaphore** — caps total in-flight frames. An overloaded server should shed
   latency, not accumulate an unbounded backlog.
4. **Decode** in a thread (`asyncio.to_thread`).
5. **Detect** in the inference thread pool.
6. **Track → Count → Annotate** — pure CPU, fast, inside the lock.
7. **Persist** — `queue.put_nowait()`, never awaited on the hot path.
8. **Respond.**

### Concurrency model

`model.predict()` is synchronous and CPU-bound. Calling it inside an `async def`
would block the event loop and freeze every other client. So:

```python
result = await asyncio.get_running_loop().run_in_executor(
    self._executor, lambda: self.detector.predict(frame, ...))
```

PyTorch releases the GIL during the forward pass, so a thread pool gives real
parallelism here — this is one of the few cases in Python where threads help
CPU-bound work.

One model instance is shared by everyone (weights are ~6 MB; loading takes ~1 s).
It is safe to share **because it is stateless** — see the tracker note below.

### Why a custom tracker instead of Ultralytics' ByteTrack

Ultralytics' `model.track(persist=True)` stores tracking state **on the model
object**. With one shared model serving several browser sessions, everybody's
state would interleave and track ids would be meaningless.

Keeping the model stateless (`predict` only) and giving each session its own
tracker makes concurrency correct by construction. The trade-off is a simpler
tracker; for a single-stream deployment ByteTrack handles crowds better.

### Session state and eviction

A session owns the tracker, line counter, FPS meter and the client's settings.
Without eviction, every browser tab that ever connected would leak a tracker.
`SessionManager` therefore sweeps idle sessions on a TTL and evicts the
least-recently-used one at capacity.

### Why writes are batched

At 25 FPS × 8 objects that is 200 INSERTs per second. Committing each inside the
request would dominate the frame budget and keep SQLite fsync-ing constantly.

`DetectionWriter` accepts rows via a **bounded** queue and a background task
flushes them in batches. Bounded matters: if the database stalls, dropping
analytics rows is acceptable; exhausting memory is not.

### SQLite tuning

```python
PRAGMA journal_mode=WAL       # readers do not block the writer
PRAGMA synchronous=NORMAL     # far fewer fsyncs, tiny durability window
PRAGMA busy_timeout=5000      # wait rather than fail on lock contention
```

WAL is what lets the dashboard read history while detections are being written.

---

## Frontend

```
src/
├── App.tsx              state owner; wires hooks to panels
├── hooks/
│   ├── useWebcam.ts           MediaStream lifecycle + frame capture
│   ├── useDetectionStream.ts  WebSocket, backpressure, reconnect
│   └── useStats.ts            polls the analytics endpoints
├── components/
│   ├── VideoStage.tsx      video + box overlay + draggable line
│   ├── ControlPanel.tsx    thresholds, filters, line presets
│   ├── StatsPanels.tsx     performance, object counts, crossings
│   ├── HistoryPanels.tsx   history table, activity chart, totals
│   ├── Header.tsx          status, camera picker, main actions
│   └── ui.tsx              shared primitives
├── lib/                 api client, config, formatting
└── types/api.ts         mirrors the backend schemas
```

Data flows one way: `useWebcam` → `useDetectionStream` → backend → panels.

### Backpressure

The single most important frontend decision. A webcam produces 30 fps; a CPU
handles ~13. Sending on a timer builds a queue and the display drifts further
behind reality every second.

Instead: **send one frame, wait for its result, then capture a fresh one.**

```typescript
if (awaitingResult.current) return   // the gate
```

Latency stays at one frame, the display always shows the present, and the app
self-tunes to the hardware. `maxFps` is only an upper bound for saving battery.

### Two render modes

- **`client`** (default) — raw `<video>` with boxes drawn on a canvas above it.
  The video stays smooth at camera frame rate while boxes update at detection
  rate, and no image data travels back over the wire.
- **`server`** — display the JPEG the backend annotated. Heavier, but it is
  exactly what the pipeline produced, which makes it useful for verification.

### Coordinate spaces

Three are in play, and mixing them is the classic overlay bug:

1. **Frame pixels** — what the model reports (640×480).
2. **Canvas pixels** — the backing store, sized to the frame.
3. **CSS pixels** — on-screen size, which changes with layout.

Drawing happens in space 2 (canvas sized to the frame, CSS scales it). Pointer
events arrive in space 3 and are converted back via `getBoundingClientRect()`.

The counting line is stored **normalised (0–1)** so it survives resolution
changes; boxes are absolute pixels because they describe one specific frame.

---

## Data model

```sql
CREATE TABLE detections (
    id           INTEGER PRIMARY KEY,
    timestamp    DATETIME NOT NULL,   -- required
    object_name  VARCHAR(64) NOT NULL,-- required
    confidence   FLOAT NOT NULL,      -- required
    session_id   VARCHAR(64) NOT NULL,
    track_id     INTEGER,
    class_id     INTEGER NOT NULL,
    x1, y1, x2, y2 FLOAT NOT NULL     -- replayable later
);

CREATE TABLE line_crossings (
    id           INTEGER PRIMARY KEY,
    timestamp    DATETIME NOT NULL,
    object_name  VARCHAR(64) NOT NULL,
    confidence   FLOAT NOT NULL,
    direction    VARCHAR(8) NOT NULL, -- 'up' | 'down'
    session_id   VARCHAR(64) NOT NULL,
    track_id     INTEGER NOT NULL
);
```

Crossings are a **separate table** because a crossing is a discrete *event* —
one row per object per crossing — whereas `detections` is one row per object per
frame. Mixing them would make "how many cars crossed?" require deduplication.

Indexes cover the actual access patterns: `timestamp` (history sorting),
`object_name` (class grouping), `(session_id, timestamp)` (per-session queries).

---

## API surface

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | model + database readiness |
| `GET` | `/api/model` | loaded model, device, class list |
| `POST` | `/api/detect` | one frame (multipart) → detections |
| `POST` | `/api/detect/base64` | one frame (JSON) → detections |
| `POST` | `/api/detect/image` | one frame → annotated JPEG |
| `WS` | `/ws/detect` | live stream |
| `GET` | `/api/detect/sessions` | list active sessions |
| `PUT` | `/api/detect/sessions/{id}/line` | move the counting line |
| `POST` | `/api/detect/sessions/{id}/reset` | zero the counters |
| `GET` | `/api/stats/detections` | paginated history |
| `GET` | `/api/stats/summary` | totals per class |
| `GET` | `/api/stats/timeline` | bucketed activity |
| `GET` | `/api/stats/crossings` | persisted crossing totals |
| `GET` | `/api/stats/live` | in-memory session snapshot |
| `DELETE` | `/api/stats/detections` | purge history |

Interactive docs at `/docs`.

### WebSocket protocol

Client → server:

```jsonc
{"type": "frame",  "image": "data:image/jpeg;base64,...", "confidence": 0.35,
 "iou": 0.45, "classes": [0,2,3], "return_image": false, "line": {...}}
{"type": "config", "confidence": 0.5, "line": {...}}
{"type": "reset"}
{"type": "ping"}
```

Server → client:

```jsonc
{"type": "ready",  "session_id": "...", "model": "...", "classes": {...}}
{"type": "result", ...}      // full DetectionResponse
{"type": "config", ...}      // SessionInfo
{"type": "dropped", "reason": "busy"}
{"type": "error",  "detail": "...", "code": "..."}
{"type": "pong"}
```

An `error` never closes the socket — the client stays usable and the loop is
unblocked so one bad frame cannot wedge the stream.

---

## Production notes

Deliberately **not** included, because they depend on your deployment:

- **Authentication.** Every endpoint is open, including `DELETE /api/stats/detections`.
- **Rate limiting.** A client can send frames as fast as the semaphore allows.
- **HTTPS.** Required for camera access from anything other than localhost.
- **Multi-process scaling.** Session state is in-memory and per-process; scaling
  past one worker needs sticky sessions or shared state (Redis).
- **Database.** SQLite is right for one node. Under sustained multi-client write
  load, move to PostgreSQL — only `db/database.py` and the URL change.
