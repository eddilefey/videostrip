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
from frame_extractor import FrameExtractor
from segment_builder import build_segments
from video_output import VideoOutput
from timecode_report import generate_report
from sd_card import probe_video
from annotated_output import AnnotatedOutput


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
):
    """Run the full processing pipeline in a background thread.
    
    Args:
        job_id: Unique job identifier.
        video_path: Path to the source video file.
        output_dir: Directory to write output files to.
        buffer_seconds: Buffer to add around detected segments.
        min_confidence: Minimum confidence threshold to consider a detection valid.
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
        
        # Load YOLO model
        status.update(message="Loading YOLO model...")
        detector = PersonDetector()
        device = detector.load()
        status.update(message=f"Model loaded ({device})")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Process frames
        status.update(message="Extracting and detecting...")
        detections = []
        start_time = time.time()
        
        with FrameExtractor(video_path, fps, total_frames) as extractor:
            batch_size = config.YOLO_BATCH_SIZE
            frame_count = 0
            
            for batch in extractor.frames_batched(batch_size):
                if status.is_cancelled():
                    status.update(status="cancelled", message="Cancelled by user")
                    return
                
                # Run detection on batch
                batch_detections = detector.detect_batch(batch)
                detections.extend(batch_detections)
                
                frame_count += len(batch)
                
                # Update progress every 100 frames
                if frame_count % 100 < batch_size:
                    elapsed = time.time() - start_time
                    current_fps = frame_count / elapsed if elapsed > 0 else 0
                    remaining = (total_frames - frame_count) / current_fps if current_fps > 0 else None
                    
                    # Count frames with detections (confidence > 0)
                    detection_count = sum(1 for d in detections if d > 0)
                    
                    status.update(
                        frames_processed=frame_count,
                        progress=frame_count / total_frames if total_frames > 0 else 0,
                        fps=current_fps,
                        eta_seconds=remaining,
                        detections=detection_count,
                        message=f"Processing: {frame_count}/{total_frames} frames ({current_fps:.1f} fps)",
                    )
        
        # Check for cancellation after detection
        if status.is_cancelled():
            status.update(status="cancelled", message="Cancelled by user")
            return
        
        # Build segments
        status.update(message="Building segments...")
        segments, detection_info = build_segments(
            detections,
            fps=fps,
            duration=duration,
            buffer_seconds=buffer_seconds,
            min_confidence=min_confidence,
        )
        
        status.update(segments=segments)
        
        if not segments:
            status.update(
                status="complete",
                message="No person segments detected",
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
        )
        
        # Generate annotated video with detection boxes
        status.update(message="Generating annotated video with detection boxes...")
        annotated_output = AnnotatedOutput(video_path, output_dir)
        annotated_path = annotated_output.generate_annotated_video(
            segments,
            progress_callback=lambda cur, tot, msg: status.update(message=msg),
        )
        
        # Complete
        status.update(
            status="complete",
            progress=1.0,
            output_path=output_path,
            annotated_path=annotated_path,
            report_path=os.path.join(output_dir, "timecodes.json"),
            message=f"Complete! {len(segments)} segments, {report['total_person_time_formatted']} of person content",
            completed_at=datetime.now().isoformat(),
        )
        
    except Exception as e:
        traceback.print_exc()
        status.update(
            status="failed",
            error=str(e),
            message=f"Error: {str(e)}",
        )
