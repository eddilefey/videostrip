# VideoStrip

AI-powered person detection video trimming. Extracts segments containing people from large video files using YOLOv8n person detection.

## Features

- **GPU-accelerated detection** using YOLOv8n on NVIDIA GPUs (CUDA)
- **Processes every frame** — no sparse sampling, no missed content
- **5-second buffer** on either side of detected segments (configurable)
- **Timecode reports** — JSON and human-readable text listing all in/out points
- **Web UI** — file picker, real-time progress, results page with timeline visualization
- **SD card / USB support** — auto-detects mounted media
- **Stream copy output** — fast extraction without re-encoding

## Requirements

- Python 3.11+
- FFmpeg and ffprobe on PATH
- NVIDIA GPU with CUDA support (recommended, but CPU fallback available)
- ~3GB disk space for PyTorch + dependencies

## Installation

```bash
# Create virtual environment
python3 -m venv venv

# Install PyTorch with CUDA support (adjust version for your GPU)
./venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Install other dependencies
./venv/bin/pip install flask ultralytics opencv-python-headless
```

## Usage

### Start the web server

```bash
./venv/bin/python3 app.py
```

Open http://127.0.0.1:5000 in your browser.

### Workflow

1. **Select video file** — the app auto-detects SD cards and USB drives
2. **Adjust settings** — buffer seconds (default: 5s)
3. **Click "Start Processing"** — real-time progress shown
4. **View results** — timeline visualization, segment list, timecodes
5. **Download output** — trimmed video, JSON report, text report

### Command-line testing

```bash
# Test the pipeline directly
./venv/bin/python3 -c "
from sd_card import probe_video
from detector import PersonDetector
from frame_extractor import FrameExtractor

meta = probe_video('/path/to/video.mp4')
detector = PersonDetector()
detector.load()

with FrameExtractor('/path/to/video.mp4', meta['fps'], meta['nb_frames']) as ext:
    for batch in ext.frames_batched(32):
        results = detector.detect_batch(batch)
        print(results)
"
```

## Configuration

Edit `config.py` to adjust:

- `YOLO_CONFIDENCE` — detection threshold (default: 0.25, lower = more sensitive)
- `BUFFER_SECONDS` — buffer around segments (default: 5.0)
- `YOLO_BATCH_SIZE` — GPU batch size (default: 32)
- `YOLO_DEVICE` — "cuda" or "cpu"

## Project Structure

```
videostrip/
├── app.py              # Flask web server
├── config.py           # Configuration constants
├── detector.py         # YOLOv8n person detection
├── frame_extractor.py  # Video frame extraction (OpenCV)
├── segment_builder.py  # Build time segments with buffer
├── video_output.py     # FFmpeg segment extraction + concat
├── timecode_report.py  # Generate JSON + text reports
├── sd_card.py          # SD card / USB detection
├── pipeline.py         # Processing pipeline orchestration
├── templates/          # HTML templates
├── static/             # CSS + JavaScript
├── output/             # Output files (created at runtime)
└── requirements.txt    # Python dependencies
```

## Performance

On an NVIDIA RTX PRO 6000 Blackwell (96GB VRAM):

- **~150 fps** processing speed
- **~17 minutes** for a 1.76 hour (158K frame) 1080p video
- Scales with GPU — CPU-only will be slower

## How It Works

1. **Probe video** — extract duration, fps, resolution, frame count
2. **Extract frames** — read every frame using OpenCV
3. **Detect persons** — run YOLOv8n on each frame (batched for GPU efficiency)
4. **Build segments** — find contiguous runs of "person detected", add 5s buffer, merge overlapping
5. **Extract output** — use FFmpeg stream copy to extract segments, concat to single file
6. **Generate reports** — JSON + text timecode lists for manual verification

## Caution Bias

The app is configured to **err on the side of caution**:

- Low confidence threshold (0.25) catches partial/distant persons
- 5-second buffer on either side of each detection
- Segments are merged if gap < 1 second
- Better to include extra non-person footage than miss person content

## License

MIT
