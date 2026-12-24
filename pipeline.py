"""Processing pipeline: orchestrates frame extraction, detection, segment building, and output.

Runs in a background thread, updating progress in a thread-safe dict.
"""

import os
import threading
import time
import traceback
from datetime import datetime
from typing import Optional

import config
from detector import PersonDetector
from novelty_detector import NoveltyDetector
from frame_extractor import FrameExtractor
from segment_builder import build_segments
from video_output import VideoOutput
from timecode_report import generate_report
from sd_card import probe_video
from annotated_output import AnnotatedOutput
from edge_annotated_output import EdgeAnnotatedOutput


class JobStatus:
    """Thread-safe job status tracker."""
    
    def __init__(self, job_id: str):
        self.job_id = job_id
        self._lock = threading.Lock()
        self._data = {
            "job_id": job_id,
            "status": "pending",  # pending, running, extracting, concatenating, complete, failed, cancelled
            "progress": 0.0,  # 0.0 to 1.0
            "message": "Initializing...",
            "frames_processed": 0,
            "total_frames": 0,
            "fps": 0.0,
            "eta_seconds": None,
            "detections": 0,  # Number of frames with person detected
            "segments": [],
            "output_path": None,
            "report_path": None,
            "error": None,
            "started_at": None,
            "completed_at": None,
            "cancel_requested": False,
        }
    
    def update(self, **kwargs):
        """Update status fields (thread-safe)."""
        with self._lock:
            self._data.update(kwargs)
    
    def get(self) -> dict:
        """Get a copy of the current status."""
        with self._lock:
            return dict(self._data)
    
    def request_cancel(self):
        """Request cancellation of the job."""
        with self._lock:
            self._data["cancel_requested"] = True
    
    def is_cancelled(self) -> bool:
        with self._lock:
            return self._data["cancel_requested"]


# Global job registry
_jobs: dict[str, JobStatus] = {}
_jobs_lock = threading.Lock()


def create_job(job_id: str) -> JobStatus:
    """Create a new job and register it."""
    status = JobStatus(job_id)
    with _jobs_lock:
        _jobs[job_id] = status
    return status


def get_job(job_id: str) -> Optional[JobStatus]:
    """Get a job by ID."""
    with _jobs_lock:
        return _jobs.get(job_id)


def get_all_jobs() -> list[dict]:
    """Get all job statuses."""
    with _jobs_lock:
        return [j.get() for j in _jobs.values()]
def run_pipeline(
    job_id: str,
    video_path: str,
    output_dir: str,
    buffer_seconds: float = None,
    min_confidence: float = None,
    detection_mode: str = "yolo",
    novelty_buffer_seconds: float = None,
    novelty_min_confidence: float = None,
):
    """Run the full processing pipeline in a background thread.
    
    Args:
        job_id: Unique job identifier.
        video_path: Path to the source video file.
        output_dir: Directory to write output files to.
        buffer_seconds: Buffer to add around detected segments (YOLO).
        min_confidence: Minimum confidence threshold to consider a detection valid (YOLO).
        detection_mode: Detection mode - "yolo", "novelty", or "both".
        novelty_buffer_seconds: Buffer to add around detected segments (novelty).
        novelty_min_confidence: Minimum novelty score threshold (novelty).
    """
    status = get_job(job_id)
    if not status:
        return
    
    try:
        status.update(
            status="running",
            started_at=datetime.now().isoformat(),
            message="Probing video file...",
        )
        
        # Probe video metadata
        metadata = probe_video(video_path)
        if not metadata:
            status.update(status="failed", error="Failed to probe video file")
            return
        
        fps = metadata["fps"]
        total_frames = metadata["nb_frames"]
        duration = metadata["duration"]
        
        status.update(
            total_frames=total_frames,
            fps=fps,
            message=f"Video: {duration:.0f}s @ {fps}fps, {total_frames} frames",
        )
        
        # Load detectors based on mode
        yolo_detector = None
        novelty_detector = None
        
        if detection_mode in ["yolo", "both"]:
            status.update(message="Loading YOLO model...")
            yolo_detector = PersonDetector()
            device = yolo_detector.load()
            status.update(message=f"YOLO model loaded ({device})")
        
        if detection_mode in ["novelty", "both"]:
            status.update(message="Loading novelty detector...")
            novelty_detector = NoveltyDetector()
            novelty_detector.load()
            status.update(message="Novelty detector loaded")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Process frames
        status.update(message="Extracting and detecting...")
        detections = []
        start_time = time.time()
        # Effective threshold used by the segment builder (must match what
        # build_segments uses, so the "detections" count reflects real segments)
        if detection_mode in ["novelty", "both"]:
            effective_min_confidence = novelty_min_confidence if novelty_min_confidence is not None else config.NOVELTY_CONFIDENCE
        else:
            effective_min_confidence = min_confidence if min_confidence is not None else config.YOLO_CONFIDENCE
        detection_count = 0  # Running counter instead of O(n) sum
        last_progress_time = start_time
        last_progress_frame = 0
        
        with FrameExtractor(video_path, fps, total_frames) as extractor:
            batch_size = config.YOLO_BATCH_SIZE
            frame_count = 0
            
            for batch in extractor.frames_batched(batch_size):
                if status.is_cancelled():
                    status.update(status="cancelled", message="Cancelled by user")
                    return
                
                # Run detection on batch based on mode
                if detection_mode == "yolo":
                    batch_detections = yolo_detector.detect_batch(batch)
                elif detection_mode == "novelty":
                    batch_detections = novelty_detector.detect_batch(batch)
                else:  # both
                    yolo_detections = yolo_detector.detect_batch(batch)
                    novelty_detections = novelty_detector.detect_batch(batch)
                    # OR logic: take maximum of both
                    batch_detections = [max(y, n) for y, n in zip(yolo_detections, novelty_detections)]
                
                detections.extend(batch_detections)
                
                # Count detections in this batch (O(batch_size) not O(n))
                detection_count += sum(1 for d in batch_detections if d >= effective_min_confidence)
                
                frame_count += len(batch)
                
                # Update progress every 100 frames
                if frame_count % 100 < batch_size:
                    now = time.time()
                    
                    # Calculate instantaneous FPS (frames since last update / time since last update)
                    frames_since_last = frame_count - last_progress_frame
                    time_since_last = now - last_progress_time
                    instant_fps = frames_since_last / time_since_last if time_since_last > 0 else 0
                    
                    # Calculate cumulative FPS for ETA (more stable)
                    elapsed = now - start_time
                    cumulative_fps = frame_count / elapsed if elapsed > 0 else 0
                    
                    # Use cumulative FPS for ETA (more stable estimate)
                    remaining = (total_frames - frame_count) / cumulative_fps if cumulative_fps > 0 else None
                    
                    status.update(
                        frames_processed=frame_count,
                        progress=frame_count / total_frames if total_frames > 0 else 0,
                        fps=instant_fps,  # Show instantaneous FPS (more responsive)
                        eta_seconds=remaining,
                        detections=detection_count,
                        message=f"Processing: {frame_count}/{total_frames} frames ({instant_fps:.1f} fps)",
                    )
                    
                    last_progress_time = now
                    last_progress_frame = frame_count
        
        # Check for cancellation after detection
        if status.is_cancelled():
            status.update(status="cancelled", message="Cancelled by user")
            return
        
        # Build segments
        # Use novelty-specific settings if in novelty or both mode
        if detection_mode in ["novelty", "both"]:
            # For novelty mode, use the novelty-specific buffer and threshold
            effective_buffer = novelty_buffer_seconds if novelty_buffer_seconds is not None else config.NOVELTY_BUFFER_SECONDS
            effective_min_confidence = novelty_min_confidence if novelty_min_confidence is not None else config.NOVELTY_CONFIDENCE
        else:
            # For YOLO mode, use the standard settings
            effective_buffer = buffer_seconds
            effective_min_confidence = min_confidence
        
        status.update(message="Building segments...")
        segments, detection_info = build_segments(
            detections,
            fps=fps,
            duration=duration,
            buffer_seconds=effective_buffer,
            min_confidence=effective_min_confidence,
        )
        
        status.update(segments=segments)
        
        if not segments:
            status.update(
                status="complete",
                message="No segments detected",
                progress=1.0,
                completed_at=datetime.now().isoformat(),
            )
            return
        
        # Extract and concat video
        status.update(message=f"Extracting {len(segments)} segments...")
        video_output = VideoOutput(video_path, output_dir)
        output_path = video_output.extract_segments(
            segments,
            progress_callback=lambda cur, tot, msg: status.update(message=msg),
        )
        
        if not output_path:
            status.update(status="failed", error="Failed to extract video segments")
            return
        
        # Generate timecode report
        status.update(message="Generating timecode report...")
        report = generate_report(
            source_path=video_path,
            source_metadata=metadata,
            segments=segments,
            detection_info=detection_info,
            output_path=output_path,
            buffer_seconds=buffer_seconds or config.BUFFER_SECONDS,
            output_dir=output_dir,
            detection_mode=detection_mode,
        )
        
        # Generate annotated video with detection boxes (YOLO only)
        if detection_mode in ["yolo", "both"]:
            status.update(message="Generating annotated video with detection boxes...")
            annotated_output = AnnotatedOutput(video_path, output_dir)
            annotated_path = annotated_output.generate_annotated_video(
                segments,
                progress_callback=lambda cur, tot, msg: status.update(message=msg),
            )
        else:
            annotated_path = None
        
        # Generate edge detector annotated video (novelty mode only)
        edge_annotated_path = None
        if detection_mode in ["novelty", "both"]:
            status.update(message="Generating edge detector annotated video...")
            edge_annotated_output = EdgeAnnotatedOutput(video_path, output_dir)
            edge_annotated_path = edge_annotated_output.generate_edge_annotated_video(
                segments,
                progress_callback=lambda cur, tot, msg: status.update(message=msg),
            )
        
        # Complete
        status.update(
            status="complete",
            progress=1.0,
            output_path=output_path,
            annotated_path=annotated_path,
            edge_annotated_path=edge_annotated_path,
            report_path=os.path.join(output_dir, "timecodes.json"),
            message=f"Complete! {len(segments)} segments, {report['total_person_time_formatted']} of content",
            completed_at=datetime.now().isoformat(),
        )
        
    except Exception as e:
        traceback.print_exc()
        status.update(
            status="failed",
            error=str(e),
            message=f"Error: {str(e)}",
        )
