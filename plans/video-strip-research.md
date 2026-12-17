# VideoStrip — Human Detection & Extraction: Research & 3 Plans

## Problem Statement

Build a Windows application (minimal GUI) that:
1. Loads a large video file (8+ hours, multi-GB)
2. Analyzes **every frame** (no sparse sampling) for human/person presence
3. Outputs a new video file containing **only** segments where a person is detected
4. Includes a configurable buffer (e.g., 5s before/after) around each detected segment
5. Uses Ollama (served on local network from Linux) with the qwen35 vision model
6. Streams in-place — does NOT copy the source file
7. Errs on the side of caution: extra non-person footage > missing person footage

---

## Key Technical Constraints & Insights

### Frame Volume
- 8 hours × 25fps = **720,000 frames**
- 8 hours × 30fps = **864,000 frames**
- At 1920×1080, each JPEG frame ≈ 100–200KB → 72–170GB of raw frame data

### "No Sparse Sampling" Interpretation
This does NOT mean we must send every frame to the AI model. It means we must **account for every frame** in our detection logic. A valid approach:
- Extract every frame
- Compare each frame to the previous (pixel-diff / SSIM)
- If a frame is **identical or near-identical** to a previously-analyzed frame, inherit its result
- Only send **distinct** frames to the AI model for analysis
- This guarantees no frame is "skipped" — we just avoid redundant AI calls

### Ollama Vision API Performance
- Ollama's `/api/generate` endpoint accepts base64-encoded images
- qwen35 (likely Qwen2.5-VL-7B or similar) inference: ~0.5–3 seconds per image (GPU-dependent)
- For 720K frames, even at 1s/frame = 200 hours (unacceptable)
- With frame differencing: if only 5,000–20,000 distinct frames exist in a typical 8hr video → 1–6 hours (feasible, especially with concurrency)
- Network latency on LAN: negligible (~1–5ms per request)

### FFmpeg Strategies for Large Files
- **`-c copy`** (stream copy): No re-encoding, cuts at keyframes (I-frames). Fast but cuts may be off by up to one GOP (typically 1–10s)
- **Re-encode**: Frame-accurate cuts but CPU/GPU intensive. For a 2GB output from a 20GB source, re-encoding only the kept segments is manageable
- **Concat demuxer**: Join multiple extracted segments into one output file
- **Seeking**: FFmpeg can seek to arbitrary timestamps in a file without reading from the start (uses index/moov atom)
- For 8hr videos, the `moov` atom (index) is typically at the start (fast-start) or end. If at end, FFmpeg reads it first — still fast for MP4

### Local Person Detection (YOLO)
- YOLOv8n / YOLO11n: ~30–50 FPS on modern CPU, ~200+ FPS on GPU
- Accuracy for "person" class: 90–95% on typical scenes
- Can detect partial persons (limbs, heads) depending on model
- Runs entirely locally — no network dependency
- For 720K frames at 30 FPS = ~40 minutes (CPU) or ~5 minutes (GPU)
- **This is the critical speed enabler** — it allows true per-frame analysis

### Windows GUI Options
- **Python + Tkinter**: Built-in, minimal, sufficient for file picker + progress bar + settings
- **Python + PySide6**: More polished, heavier install
- **Tauri (Rust)**: Modern, tiny binaries, but more complex build
- **Console + rich library**: Zero GUI, but user-friendly with progress bars
- For "minimal GUI": **Tkinter** is the sweet spot (no extra deps, native Windows look)

### Network File Access (for Plan C)
- **SMB/CIFS**: Windows shares folder → Linux mounts with `mount -t cifs`. Supports random access (seeking) which FFmpeg needs. Gigabit LAN = ~100MB/s effective
- **SSHFS**: FUSE-based, slower than SMB for random access
- **NFS**: Not natively supported on Windows (server role required)
- **Direct HTTP streaming**: Possible but complex for random access
- **SMB is the clear winner** for this use case — fast, supports seeking, easy to set up

---

## Plan A: Hybrid Local YOLO + Ollama Verification (Windows-Native)

### Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Windows Machine                       │
│                                                         │
│  ┌─────────────┐     ┌──────────────┐                  │
│  │  Tkinter    │     │  FFmpeg      │                  │
│  │  GUI        │────▶│  (extract    │                  │
│  │  (file      │     │   frames +   │                  │
│  │   picker,   │     │   output)    │                  │
│  │   progress) │     └──────┬───────┘                  │
│  └─────────────┘            │                           │
│                             ▼                           │
│                    ┌─────────────────┐                  │
│                    │  Frame Pipeline  │                  │
│                    │  (per-frame)    │                  │
│                    └────────┬────────┘                  │
│                             │                           │
│              ┌──────────────┼──────────────┐           │
│              ▼              ▼              ▼           │
│     ┌──────────────┐ ┌──────────┐ ┌──────────────┐   │
│     │ YOLOv8n      │ │ Frame    │ │ Segment      │   │
│     │ (local,      │ │ Diff     │ │ Builder      │   │
│     │  every frame)│ │ (SSIM)   │ │ (merge +     │   │
│     └──────┬───────┘ └────┬─────┘ │  buffer)     │   │
│            │              │       └──────┬───────┘   │
│            │              │              │            │
│            ▼              ▼              ▼            │
│     ┌─────────────────────────────────────────┐      │
│     │         Decision Engine                  │      │
│     │  (YOLO high-conf → keep)                 │      │
│     │  (YOLO low-conf → send to Ollama)        │      │
│     │  (YOLO no-person → skip unless motion)   │      │
│     └────────────────────┬────────────────────┘      │
│                          │                            │
└──────────────────────────┼────────────────────────────┘
                           │ HTTP (LAN)
                           ▼
┌─────────────────────────────────────────────────────────┐
│                  Linux Machine (Ollama)                  │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Ollama API  /api/generate                      │   │
│  │  Model: evilEd/qwen35 (vision)                  │   │
│  │  Prompt: "Is a person or part of a person       │   │
│  │           visible? Answer: YES or NO"           │   │
│  └─────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

### Pipeline (per frame)

1. **Extract frame** from video via FFmpeg pipe (no temp files, streams to memory)
2. **Run YOLOv8n** on the frame (local, ~30ms per frame)
   - Confidence ≥ 0.7 → **Person detected** (keep)
   - Confidence 0.3–0.7 → **Uncertain** (send to Ollama)
   - Confidence < 0.3 → **No person** (skip, unless frame-diff shows significant change)
3. **Frame differencing**: Compare to previous frame (SSIM threshold)
   - If near-identical → inherit previous frame's result (no AI call needed)
   - If significantly different → full analysis required
4. **Ollama verification** (only for uncertain frames): Send base64 image to qwen35
   - "YES" → keep
   - "NO" → skip (but flag for review due to caution bias)
5. **Segment builder**: Track contiguous "keep" ranges, add 5s buffer, merge overlapping segments
6. **FFmpeg output**: For each final segment, extract with `-ss`/`-to` and `-c copy` (or re-encode for frame accuracy), concat into output file

### Performance Estimate (8hr, 25fps, 720K frames)
- YOLO on CPU: ~40 minutes
- YOLO on GPU (if available): ~5 minutes
- Ollama verification (assuming 5% uncertain = 36K frames): ~3–10 hours (network + inference)
  - With 4 concurrent requests: ~1–2.5 hours
- FFmpeg extraction + concat: ~5–15 minutes
- **Total: ~2–4 hours** (GPU + concurrent Ollama) or ~5–8 hours (CPU only)

### Pros
- **Fastest overall** — YOLO handles the bulk locally at near-real-time
- **Most accurate** — two-stage verification (YOLO + qwen35) catches edge cases
- **Robust** — if Ollama goes down, YOLO still provides reasonable results
- **True per-frame analysis** — every frame gets a YOLO pass
- **Partial person detection** — YOLO is specifically trained for this

### Cons
- **Most complex** — two ML models, two decision paths, more code
- **Windows ML setup** — needs ultralytics/YOLOv8 installed (pip, ~200MB with torch)
- **Memory** — processing 1080p frames + model weights: ~2–4GB RAM
- **YOLO may miss unusual cases** (heavily occluded, very distant, partial body in frame edge) — mitigated by Ollama verification

### Tech Stack
- Python 3.11+, Tkinter (GUI), FFmpeg (subprocess), ultralytics (YOLOv8n), requests (Ollama API)
- Single `pip install` + FFmpeg binary on PATH
- ~500–800 lines of Python

---

## Plan B: Frame-Differencing + Ollama Primary (Windows-Native)

### Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Windows Machine                       │
│                                                         │
│  ┌─────────────┐     ┌──────────────┐                  │
│  │  Tkinter    │     │  FFmpeg      │                  │
│  │  GUI        │────▶│  (extract    │                  │
│  └─────────────┘     │   frames +   │                  │
│                      │   output)    │                  │
│                      └──────┬───────┘                  │
│                             │                           │
│                             ▼                           │
│                    ┌─────────────────┐                  │
│                    │  Frame Pipeline  │                  │
│                    │  (per-frame)    │                  │
│                    └────────┬────────┘                  │
│                             │                           │
│              ┌──────────────┴──────────────┐           │
│              ▼                              ▼           │
│     ┌──────────────┐              ┌──────────────┐    │
│     │ Frame Diff    │             │ Ollama Client │    │
│     │ (pixel/SSIM)  │────────────▶│ (qwen35)     │    │
│     │ "Is this      │  "New frame │ (vision)     │    │
│     │  frame new?"  │  detected"  └──────────────┘    │
│     └──────────────┘              (only for distinct   │
│                                    frames)             │
│              │                                          │
│              ▼                                          │
│     ┌─────────────────────────────────────────┐        │
│     │         Decision Engine                  │        │
│     │  (inherit result for duplicate frames)   │        │
│     │  (Ollama result for new frames)          │        │
│     └────────────────────┬────────────────────┘        │
│                          │                              │
│                          ▼                              │
│     ┌─────────────────────────────────────────┐        │
│     │  Segment Builder + FFmpeg Output        │        │
│     │  (merge, buffer, extract, concat)       │        │
│     └─────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────┘
                           │ HTTP (LAN)
                           ▼
┌─────────────────────────────────────────────────────────┐
│                  Linux Machine (Ollama)                  │
│  Ollama API / qwen35 vision model                       │
└─────────────────────────────────────────────────────────┘
```

### Pipeline (per frame)

1. **Extract frame** from video via FFmpeg pipe
2. **Frame differencing**: Compare current frame to last-analyzed frame
   - Use SSIM (Structural Similarity Index) or mean pixel difference
   - Threshold: if similarity > 0.98 → **duplicate** (inherit result)
   - If similarity ≤ 0.98 → **new/distinct** frame
3. **Ollama analysis** (only for distinct frames): Send base64 JPEG to qwen35
   - Prompt: "Is a person or any part of a person (head, torso, limbs, face) visible in this image? Answer strictly YES or NO."
   - Use 4 concurrent requests for throughput
4. **Segment builder**: Same as Plan A (contiguous ranges + 5s buffer + merge)
5. **FFmpeg output**: Same as Plan A

### Performance Estimate (8hr, 25fps, 720K frames)
- Frame extraction + diff: ~10–15 minutes (CPU)
- Distinct frames: Highly video-dependent
  - Static surveillance (mostly still): ~2,000–10,000 distinct frames
  - Active/moving scene: ~50,000–200,000 distinct frames
  - Worst case (every frame different): 720,000 frames
- Ollama at 1s/frame, 4 concurrent:
  - 10K distinct: ~40 minutes
  - 100K distinct: ~6.5 hours
  - 720K distinct: ~45 hours (worst case, unlikely)
- **Typical total: 1–4 hours** (depends heavily on video content)
- **Worst case: 20–50 hours** (highly dynamic video)

### Pros
- **Simplest architecture** — one AI model, no local ML dependencies
- **Highest accuracy per analyzed frame** — qwen35 is a strong vision model
- **Smallest footprint** — no torch/ultralytics, just Python + requests + FFmpeg
- **Easy to understand and debug** — one decision path

### Cons
- **Speed is unpredictable** — depends entirely on how many distinct frames exist
- **Network-bound** — every distinct frame goes over LAN to Ollama
- **Single point of failure** — if Ollama goes down, processing stops
- **Worst case is painful** — a highly dynamic 8hr video could take days
- **Frame diff threshold is critical** — too aggressive = miss subtle changes; too loose = too many Ollama calls
- **qwen35 may struggle with** very small/distant/partial persons (less specialized than YOLO)

### Tech Stack
- Python 3.11+, Tkinter (GUI), FFmpeg (subprocess), requests (Ollama API), Pillow (image diff)
- Single `pip install` + FFmpeg binary on PATH
- ~300–500 lines of Python

---

## Plan C: Linux-Hosted App with SMB Remote File Access

### Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Windows Machine                       │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Video file (8hr, 20GB)                         │   │
│  │  Shared via: \\WINDOWS-PC\VideoShare\           │   │
│  │  (SMB/CIFS share, read+write)                   │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Minimal GUI (optional)                         │   │
│  │  - Just shows "processing" + progress           │   │
│  │  - Or: no GUI, just watch the output folder     │   │
│  └─────────────────────────────────────────────────┘   │
└──────────────────────┬──────────────────────────────────┘
                       │ SMB/CIFS (LAN, ~100MB/s)
                       │ (random access / seeking supported)
                       ▼
┌─────────────────────────────────────────────────────────┐
│                  Linux Machine (this machine)            │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  /mnt/windows/video.mp4  (SMB mount)            │   │
│  └──────────────────────┬──────────────────────────┘   │
│                         │                               │
│                         ▼                               │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Python App (same pipeline as Plan A or B)      │   │
│  │  - FFmpeg reads from SMB mount (random seek)    │   │
│  │  - YOLO / Frame-diff / Ollama detection         │   │
│  │  - FFmpeg writes output to SMB mount            │   │
│  └─────────────────────────────────────────────────┘   │
│                         │                               │
│                         ▼ (local, zero latency)         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Ollama (localhost:11434) / qwen35             │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
│  Output written to: /mnt/windows/output/video_trimmed   │
│  → Appears on Windows as: \\WINDOWS-PC\VideoShare\      │
└─────────────────────────────────────────────────────────┘
```

### Pipeline
Identical to Plan A or Plan B (choose based on speed vs simplicity preference). The only difference is **where the code runs** and **how the file is accessed**.

### Performance Estimate
- Same detection pipeline as A or B
- **Additional overhead**: SMB file I/O
  - Reading: ~100MB/s on gigabit LAN (vs ~500MB/s+ on local SSD)
  - For a 20GB file: ~3 minutes to stream (negligible vs detection time)
  - Random seeking: SMB handles this fine (FFmpeg uses it for `-ss` seeking)
  - Writing output: ~100MB/s (output is much smaller than source)
- **Ollama is LOCAL** — zero network latency for AI calls (big win vs Plans A/B)
- **Total: Same as A/B for detection, but Ollama calls are ~2–5x faster** (no network hop)

### Pros
- **Ollama is local** — fastest possible AI inference (no LAN hop per frame)
- **No Windows ML setup** — all heavy lifting on the Linux machine
- **Easiest to develop/debug** — run everything on this machine
- **Scales well** — can use all Linux CPU/GPU resources
- **Output appears on Windows** — user just sees the file in their share
- **Can use the Linux machine's GPU** (if available) for YOLO

### Cons
- **SMB dependency** — Windows share must be accessible and stable
- **Network is a bottleneck** — if LAN is slow/unstable, processing stalls
- **Two machines involved** — harder to troubleshoot (is it the share? the app? Ollama?)
- **Windows machine must stay on** — and the share must be mounted
- **SMB mount can be finicky** — permissions, reconnection after sleep, etc.
- **User experience** — the "app" is really on Linux; Windows is just file storage
- **No real-time feedback on Windows** (unless we build a small status indicator)
- **Single point of failure**: If the Linux machine reboots, the SMB mount drops mid-processing

### Tech Stack
- Same as Plan A or B, but running on Linux
- SMB mount: `mount -t cifs //WINDOWS-PC/VideoShare /mnt/windows -o user=ed,pass=...`
- Optional: small Tkinter or web-based status page on Linux
- ~300–800 lines of Python (same as A or B)

---

## Comparison Matrix

| Criterion | Plan A (Hybrid) | Plan B (Ollama-only) | Plan C (Linux+SMB) |
|-----------|----------------|---------------------|-------------------|
| **Speed (typical)** | ★★★★★ (2–4 hr) | ★★★☆☆ (1–4 hr, unpredictable) | ★★★★★ (1–3 hr, local Ollama) |
| **Speed (worst case)** | ★★★★☆ (5–8 hr) | ★★☆☆☆ (20–50 hr) | ★★★★☆ (3–8 hr) |
| **Accuracy** | ★★★★★ (two-stage) | ★★★★☆ (single model) | ★★★★★ (same as A) or ★★★★☆ (same as B) |
| **Complexity** | ★★★☆☆ (most code) | ★★★★★ (simplest) | ★★★☆☆ (SMB adds ops complexity) |
| **Reliability** | ★★★★☆ (YOLO fallback) | ★★★☆☆ (Ollama SPOF) | ★★★☆☆ (SMB + Ollama) |
| **Setup effort** | ★★★☆☆ (YOLO install) | ★★★★★ (minimal) | ★★★☆☆ (SMB config) |
| **Windows footprint** | ~2–4GB RAM, ~500MB disk | ~500MB RAM, ~100MB disk | Minimal (just file share) |
| **Partial person detection** | ★★★★★ (YOLO excels) | ★★★☆☆ (qwen35 varies) | ★★★★★ (same as A) |
| **Dev speed** | ★★★☆☆ | ★★★★★ | ★★★☆☆ |
| **User experience** | ★★★★☆ (native Windows app) | ★★★★☆ (native Windows app) | ★★☆☆☆ (app is "on the other machine") |

---

## Recommendation

**Plan A (Hybrid Local YOLO + Ollama Verification)** is the best fit for the stated requirements because:

1. **Speed**: YOLO processes every frame locally at near-real-time, making the pipeline predictable and fast regardless of video content
2. **Accuracy**: Two-stage verification (YOLO + qwen35) maximizes detection accuracy, especially for partial/occluded persons
3. **Robustness**: If Ollama is unavailable, YOLO still provides reasonable results (graceful degradation)
4. **True per-frame**: Every frame gets a YOLO pass — satisfies "no sparse sampling" in the strongest sense
5. **Windows-native**: The app runs where the user expects it to

**Plan B** is the best choice if you want **simplicity over speed** and your videos are mostly static (surveillance-style).

**Plan C** is the best choice if you want to **leverage the Linux machine's resources** (GPU, local Ollama) and don't mind the operational complexity of SMB.

---

## Buffer & Segment Logic (All Plans)

```python
# Pseudocode for segment merging with buffer
BUFFER = 5.0  # seconds

segments = []  # list of (start_time, end_time) where person detected

for frame in frames:
    if person_detected(frame):
        if segments and frame.time - segments[-1][1] <= FRAME_INTERVAL:
            segments[-1] = (segments[-1][0], frame.time)  # extend
        else:
            segments.append((frame.time, frame.time))  # new segment

# Apply buffer
buffered = [(max(0, s - BUFFER), e + BUFFER) for s, e in segments]

# Merge overlapping segments
merged = merge_overlapping(buffered)

# Extract with FFmpeg
for start, end in merged:
    ffmpeg -ss {start} -to {end} -i input.mp4 -c copy part_{n}.mp4
# Concat all parts
ffmpeg -f concat -safe 0 -i parts_list.txt -c copy output.mp4
```

### Stream Copy vs Re-encode Trade-off
- **`-c copy`**: Fast, but cuts align to keyframes (may include up to 1 extra GOP of non-person footage at boundaries). This is FINE given our "err on caution" requirement
- **Re-encode**: Frame-accurate, but 5–20x slower. Only needed if the user wants exact boundaries
- **Recommendation**: Use `-c copy` by default, offer re-encode as an option

---

## Ollama Prompt (All Plans)

```
You are analyzing a single video frame for human presence.
Look carefully for: full persons, partial persons (heads, torsos, limbs, hands, feet),
people in the background, people partially hidden by objects, people at a distance.

Answer with ONLY one word: YES (if any part of a person is visible) or NO.

Do not explain. Do not add punctuation. Just YES or NO.
```

This prompt is designed to:
- Bias toward YES (caution requirement)
- Catch partial persons explicitly
- Return a parseable single-word answer
- Minimize tokens (speed)

---

## Next Steps (After Plan Selection)

1. Set up project structure (Python, pyproject.toml)
2. Implement FFmpeg frame extraction pipeline
3. Implement detection module (YOLO / frame-diff / Ollama as chosen)
4. Implement segment builder with buffer logic
5. Implement FFmpeg output (extract + concat)
6. Build minimal Tkinter GUI
7. Test with a short sample video
8. Test with a full 8hr video
9. Optimize (concurrency, memory, speed)
