"""Segment builder: two-pass algorithm for building time segments.

Pass 1: Mark frames as "none", "boundary", or "detected" based on detections
Pass 2: Extract segments from marked frames
"""

from dataclasses import dataclass
from typing import Optional

import config


@dataclass
class FrameDetection:
    """Detection data for a single frame."""
    detection_type: str  # "none", "boundary", or "detected"
    confidence: float  # 0.0 to 1.0
    bounding_box: Optional[tuple] = None  # (x1, y1, x2, y2) or None


def build_segments(
    detections: list[float],
    fps: float,
    duration: float,
    buffer_seconds: float = None,
    merge_gap: float = None,
    min_confidence: float = None,
) -> tuple[list[tuple[float, float]], list[dict]]:
    """Build time segments using two-pass algorithm.
    
    Args:
        detections: List of confidence scores (0.0 to 1.0), one per frame.
                    0.0 means no person detected, 1.0 means very confident.
        fps: Frames per second of the video.
        duration: Total video duration in seconds.
        buffer_seconds: Maximum buffer to add on either side of each detection.
        merge_gap: Merge segments if gap between them is less than this.
        min_confidence: Minimum confidence threshold to consider a detection valid.
        
    Returns:
        Tuple of (segments, detection_info):
        - segments: List of (start_time, end_time) tuples in seconds, sorted by start time.
        - detection_info: List of dicts with detection details for each segment.
    """
    if buffer_seconds is None:
        buffer_seconds = config.BUFFER_SECONDS
    if merge_gap is None:
        merge_gap = config.MERGE_GAP_SECONDS
    if min_confidence is None:
        min_confidence = config.YOLO_CONFIDENCE
    
    if not detections:
        return [], []
    
    # Initialize detection array
    frame_detections = [FrameDetection("none", 0.0) for _ in range(len(detections))]
    
    # Pass 1: Mark frames
    for i, confidence in enumerate(detections):
        if confidence >= min_confidence:
            # This is a detection
            frame_detections[i].detection_type = "detected"
            frame_detections[i].confidence = confidence
            
            # Calculate buffer based on confidence
            if confidence > min_confidence:
                confidence_ratio = (confidence - min_confidence) / (1.0 - min_confidence)
                buffer_frames = int(buffer_seconds * confidence_ratio * fps)
            else:
                buffer_frames = 0
            
            # Mark boundary frames
            start_boundary = max(0, i - buffer_frames)
            end_boundary = min(len(detections) - 1, i + buffer_frames)
            
            for j in range(start_boundary, end_boundary + 1):
                if frame_detections[j].detection_type == "none":
                    frame_detections[j].detection_type = "boundary"
    
    # Pass 2: Extract segments
    segments = []
    detection_info = []
    in_segment = False
    segment_start = 0
    
    for i, detection in enumerate(frame_detections):
        if detection.detection_type != "none" and not in_segment:
            # Start of a segment
            segment_start = i
            in_segment = True
        elif detection.detection_type == "none" and in_segment:
            # End of a segment
            segment_end = i - 1
            start_time = segment_start / fps
            end_time = (segment_end + 1) / fps
            segments.append((start_time, end_time))
            
            # Record detection info for this segment
            # Find the actual "detected" frames (not just boundary) within this segment
            detected_frames = []
            for j in range(segment_start, segment_end + 1):
                if frame_detections[j].detection_type == "detected":
                    detected_frames.append(j)
            
            if detected_frames:
                # The actual detected window is from first to last "detected" frame
                actual_start = detected_frames[0] / fps
                actual_end = (detected_frames[-1] + 1) / fps
                max_confidence = max(frame_detections[j].confidence for j in detected_frames)
            else:
                # Fallback: use segment boundaries
                actual_start = start_time
                actual_end = end_time
                max_confidence = 0.0
            
            detection_info.append({
                "segment_index": len(segments),
                "actual_start": actual_start,
                "actual_end": actual_end,
                "max_confidence": max_confidence,
                "detected_frame_count": len(detected_frames),
            })
            
            in_segment = False
    
    # Close any open segment
    if in_segment:
        segment_end = len(frame_detections) - 1
        start_time = segment_start / fps
        end_time = (segment_end + 1) / fps
        segments.append((start_time, end_time))
        
        # Record detection info for this segment
        detected_frames = []
        for j in range(segment_start, segment_end + 1):
            if frame_detections[j].detection_type == "detected":
                detected_frames.append(j)
        
        if detected_frames:
            actual_start = detected_frames[0] / fps
            actual_end = (detected_frames[-1] + 1) / fps
            max_confidence = max(frame_detections[j].confidence for j in detected_frames)
        else:
            actual_start = start_time
            actual_end = end_time
            max_confidence = 0.0
        
        detection_info.append({
            "segment_index": len(segments),
            "actual_start": actual_start,
            "actual_end": actual_end,
            "max_confidence": max_confidence,
            "detected_frame_count": len(detected_frames),
        })
    
    # Merge overlapping/adjacent segments
    merged = merge_overlapping(segments, merge_gap)
    
    # Re-index detection info to match merged segments
    # (This is a simplification - in practice, merged segments may contain multiple detection_info entries)
    # For now, we'll just return the original detection_info
    
    return merged, detection_info


def merge_overlapping(
    segments: list[tuple[float, float]],
    merge_gap: float = None,
) -> list[tuple[float, float]]:
    """Merge overlapping or adjacent segments.
    
    Args:
        segments: List of (start, end) tuples.
        merge_gap: Merge if gap between segments is less than this.
        
    Returns:
        Merged list of (start, end) tuples, sorted by start time.
    """
    if merge_gap is None:
        merge_gap = config.MERGE_GAP_SECONDS
    
    if not segments:
        return []
    
    # Sort by start time
    sorted_segs = sorted(segments, key=lambda s: s[0])
    
    merged = [sorted_segs[0]]
    for start, end in sorted_segs[1:]:
        last_start, last_end = merged[-1]
        
        # Merge if overlapping or gap is small enough
        if start <= last_end + merge_gap:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    
    return merged


def format_timecode(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm timecode.
    
    Args:
        seconds: Time in seconds.
        
    Returns:
        Formatted timecode string.
    """
    if seconds < 0:
        seconds = 0
    
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def format_duration(seconds: float) -> str:
    """Format seconds as a human-readable duration string.
    
    Args:
        seconds: Duration in seconds.
        
    Returns:
        Formatted duration string (e.g., "1:23:45" or "23:45" or "45s").
    """
    if seconds < 0:
        seconds = 0
    
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    elif minutes > 0:
        return f"{minutes}:{secs:02d}"
    else:
        return f"{secs}s"
