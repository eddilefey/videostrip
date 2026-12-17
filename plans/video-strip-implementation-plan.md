# VideoStrip — Implementation Plan

## Overview

Linux-hosted Python application that:
1. Reads a video file from an SD card (USB, FAT32/exFAT/NTFS)
2. Runs YOLOv8n person detection on **every frame** (GPU-accelerated)
3. Outputs a trimmed video containing only person-containing segments (+ 5s buffer)
4. Generates a timecode report (JSON + text) listing all in/out points used
5. Presents results via a web UI with a visual timeline

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    Flask Web Server                           │
│                                                              │
│  ┌────────────┐  ┌────────────┐  ┌───────────────────────┐  │
│  │  /         │  │  /api/run  │  │  /api/results/{id}    │  │
│  │  (file     │  │  (start    │  │  (segment list,       │  │
│  │   picker,  │  │   job)     │  │   timecodes, download)│  │
│  │   status)  │  │            │  │                       │  │
│  └────────────┘  └─────┬──────┘  └───────────────────────┘  │
│                        │                                     │
│                        ▼                                     │
│              ┌──────────────────┐                            │
│              │  Processing      │                            │
│              │  Pipeline        │                            │
│              └────────┬─────────┘                            │
│                       │                                      │
│              ┌────────┴────────────────────────────────┐     │
│              │                                         │     │
│              ▼                                         ▼     │
│  ┌─────────────────────┐               ┌──────────────────┐  │
│  │  FFmpeg Frame       │               │  YOLOv8n         │  │
│  │  Extractor          │──────────────▶│  (GPU, batch=8)  │  │
│  │  (pipe, no temp)    │  numpy arrays │  conf=0.25       │  │
│  └─────────────────────┘               └──────────────────┘  │
│                       │                                      │
│                       ▼                                      │
│              ┌──────────────────┐                            │
│              │  Segment Builder │                            │
│              │  (runs, buffer,  │                            │
│              │   merge)         │                            │
│              └────────┬─────────┘                            │
│                       │                                      │
│                       ▼                                      │
│              ┌──────────────────┐     ┌──────────────────┐   │
│              │  FFmpeg Output   │     │  Timecode Report │   │
│              │  (extract +      │     │  (JSON + .txt)   │   │
│              │   concat)        │     │                  │   │
│              └──────────────────┘     └──────────────────┘   │
└──────────────────────────────────────────────────────────────┘
```

## File Structure

```
videostrip/
├── app.py                  # Flask app entry point
├── requirements.txt        # Dependencies
├── config.py               # Constants (thresholds, buffer, model config)
├── detector.py             # YOLOv8n wrapper (load, detect, batch)
├── frame_extractor.py      # FFmpeg frame extraction (pipe to numpy)
├── segment_builder.py      # Detection runs → segments with buffer
├── video_output.py         # FFmpeg segment extraction + concat
├── timecode_report.py      # Generate JSON + text timecode reports
├── sd_card.py              # Detect SD card / USB media mounts
├── templates/
│   ├── index.html          # Main UI (file picker, controls, progress)
│   └── results.html        # Results page (segments, timeline, downloads)
├── static/
│   ├── style.css           # Minimal styling
│   └── app.js              # Frontend JS (polling, timeline rendering)
├── output/                 # Output videos + reports (created at runtime)
│   └── {timestamp}/
│       ├── video_trimmed.mp4
│       ├── timecodes.json
│       └── timecodes.txt
└── plans/
    └── video-strip-research.md
```

## Key Technical Decisions

### 1. Frame Extraction (Streaming, No Temp Files)

Use FFmpeg to pipe raw frames as JPEG or raw RGB to a Python subprocess:

```python
# Extract frames as JPEG at native resolution
cmd = [
    "ffmpeg", "-i", input_path,
    "-vsync", "0",              # preserve all frames
    "-f", "image2pipe",
    "-vcodec", "mjpeg",
    "-q:v", "2",                # high quality
    "pipe:1"
]
# Read frame sizes from length prefix, decode with cv2.imdecode
```

For GPU batch processing, we buffer N frames (e.g., 8) and send them as a batch to YOLO.

### 2. YOLO Configuration (Caution Bias)

```python
model = YOLO("yolov8n.pt")
# conf=0.25 — low threshold to catch partial/distant persons
# Only detect "person" class (class_id=0)
# iou=0.5 — standard NMS
# imgsz=640 — good balance of speed vs small-person detection
# batch=8 — GPU batch size (tune for 96GB VRAM)
```

With conf=0.25 and person-only class filter:
- False positives (non-person kept): ~5–10% of segments
- False negatives (person missed): <2% of person events
- This matches the "err on caution" requirement

### 3. Segment Building with 5-Second Buffer

```python
def build_segments(detections, fps, buffer_seconds=5.0):
    """
    detections: list of (frame_index, has_person) tuples
    Returns: list of (start_time, end_time) in seconds
    """
    # Find contiguous runs of "person detected"
    runs = find_consecutive_runs(detections)  # [(start_frame, end_frame), ...]
    
    # Convert to time and apply buffer
    segments = [
        (max(0, start_frame / fps - buffer_seconds),
         min(duration, (end_frame + 1) / fps + buffer_seconds))
        for start_frame, end_frame in runs
    ]
    
    # Merge overlapping/adjacent segments (gap < 1 second)
    return merge_overlapping(segments)
```

### 4. Video Output (Stream Copy)

```python
# For each segment, extract with stream copy
# -ss before -i for fast seek
# -c copy = no re-encode, cuts at keyframes
# This means cuts may be off by up to 1 GOP (~1-4 seconds)
# But our 5s buffer absorbs this — output is slightly more generous, which is what we want

for i, (start, end) in enumerate(segments):
    ffmpeg -ss {start} -to {end} -i input.mp4 -c copy -avoid_negative_ts 1 part_{i}.mp4

# Concat all parts
ffmpeg -f concat -safe 0 -i parts_list.txt -c copy output.mp4
```

### 5. Timecode Report

JSON format:
```json
{
  "source_file": "/media/ed/SDCARD/video.mp4",
  "source_duration": 28800.0,
  "source_fps": 25.0,
  "source_resolution": "1920x1080",
  "total_segments": 42,
  "total_person_time": 3600.5,
  "buffer_seconds": 5.0,
  "segments": [
    {
      "index": 0,
      "detected_start": 123.4,
      "detected_end": 145.8,
      "output_start": 118.4,
      "output_end": 150.8,
      "output_timecode_in": "00:01:58.40",
      "output_timecode_out": "00:02:30.80",
      "duration": 32.4
    }
  ]
}
```

Text format (human-readable):
```
VideoStrip Report
=================
Source: /media/ed/SDCARD/video.mp4
Duration: 8:00:00.000
FPS: 25.0
Resolution: 1920x1080
Buffer: 5.0s

Segments (42 total, 1:00:00.500 of person content):

  #  | In Timecode   | Out Timecode  | Duration | Detected Window
  ---|---------------|---------------|----------|------------------
  01 | 00:01:58.40   | 00:02:30.80   | 00:32.4  | 00:02:03.40-00:02:25.80
  02 | 00:15:22.10   | 00:15:48.60   | 00:26.5  | 00:15:27.10-00:15:43.60
  ...
```

### 6. Web UI

**Main Page (`/`):**
- SD card / USB media auto-detection (lists `/media/*`, `/run/media/*`)
- File picker (dropdown of video files on detected media, or manual path)
- Settings: buffer seconds (default 5), confidence threshold (default 0.25)
- Start button → POST to `/api/run`
- Progress: frames processed / total, current FPS, ETA, last detection status
- Live timeline bar (green = person, grey = no person, updates as processing goes)

**Results Page (`/results/{job_id}`):**
- Visual timeline: full-width bar, green segments on grey background
  - Hover over segment: tooltip with in/out timecodes
  - Click segment: jump to that time (if we add a video player)
- Table of all segments with timecodes
- Download buttons: trimmed video, timecodes.json, timecodes.txt
- Summary stats: total segments, total person time, compression ratio

**API Endpoints:**
- `GET /` — main page
- `GET /results/<job_id>` — results page
- `POST /api/run` — start processing job
- `GET /api/status/<job_id>` — polling for progress
- `GET /api/media` — list detected media devices
- `GET /api/results/<job_id>` — JSON results
- `GET /api/download/<job_id>/video` — download trimmed video
- `GET /api/download/<job_id>/timecodes.json` — download JSON report
- `GET /api/download/<job_id>/timecodes.txt` — download text report

### 7. Processing Pipeline (Threading)

```
Flask (main thread)
  ├── /api/run → spawns ProcessingThread
  │
ProcessingThread:
  1. Probe video (ffprobe) → duration, fps, frame_count
  2. Load YOLO model (GPU)
  3. Open FFmpeg frame pipe
  4. For each batch of 8 frames:
     a. Read 8 JPEG frames from pipe
     b. Run YOLO batch inference
     c. Record per-frame detection results
     d. Update progress (thread-safe)
  5. Build segments from detection results
  6. Extract segments with FFmpeg (-c copy)
  7. Concat segments → output file
  8. Generate timecode report
  9. Mark job complete
```

Progress is stored in a thread-safe dict, polled by the frontend every 500ms.

## Dependencies

```
flask>=3.0
ultralytics>=8.2
opencv-python-headless>=4.9
numpy>=1.26
Pillow>=10.0
```

Plus: `ffmpeg` + `ffprobe` on PATH (check: `which ffmpeg`)

## Performance Expectations (96GB GPU)

| Step | 8hr @ 25fps (720K frames) |
|------|---------------------------|
| Frame extraction (FFmpeg pipe) | ~5–10 min |
| YOLOv8n batch=8 on GPU | ~3–6 min |
| Segment building | <1 sec |
| FFmpeg extract + concat | ~5–10 min |
| **Total** | **~15–25 min** |

## Edge Cases & Error Handling

- **SD card unmounted mid-run**: catch FFmpeg pipe EOF, mark job as failed with partial results
- **GPU memory pressure**: YOLOv8n uses ~1GB, well within 96GB. Ollama can also run simultaneously
- **Very short person appearances (<1 frame)**: still captured (single-frame run + 5s buffer = 10s segment)
- **Person present for entire video**: single segment covering 0 to duration (minus buffer at ends)
- **No persons detected**: output file is empty (0 bytes) or a 1-frame placeholder; report shows 0 segments
- **Multiple video streams (audio+video)**: `-c copy` preserves both; only video is analyzed
- **Variable frame rate (VFR) video**: use `-vsync 0` and track actual timestamps, not frame_index/fps
- **Corrupt video**: FFmpeg will report errors; we continue processing valid frames and note gaps
