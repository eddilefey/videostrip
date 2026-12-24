"""Timecode report generator.

Generates JSON and human-readable text reports listing all in/out timecodes
used in the output file, so users can manually verify which time windows
were extracted from the source footage.
"""

import json
import os
from datetime import datetime
from typing import Optional

from segment_builder import format_timecode, format_duration


def generate_report(
    source_path: str,
    source_metadata: dict,
    segments: list[tuple[float, float]],
    detection_info: list[dict],
    output_path: str,
    buffer_seconds: float,
    output_dir: str,
    detection_mode: str = "yolo",
) -> dict:
    """Generate timecode report in JSON and text formats.
    
    Args:
        source_path: Path to the source video file.
        source_metadata: Dict with duration, fps, width, height, codec, size_gb, nb_frames.
        segments: List of (start_time, end_time) tuples in seconds.
        detection_info: List of dicts with detection details for each segment.
        output_path: Path to the output video file.
        buffer_seconds: Maximum buffer applied to each segment.
        output_dir: Directory to write report files to.
        detection_mode: Detection mode used ("yolo", "novelty", or "both").
        
    Returns:
        Dict with the report data.
    """
    # Build segment details
    segment_details = []
    total_person_time = 0.0
    
    for i, (start, end) in enumerate(segments):
        # Use detection info to get the actual detected window
        if i < len(detection_info):
            info = detection_info[i]
            detected_start = info["actual_start"]
            detected_end = info["actual_end"]
            max_confidence = info["max_confidence"]
            detected_frame_count = info["detected_frame_count"]
        else:
            # Fallback: use segment boundaries
            detected_start = start
            detected_end = end
            max_confidence = 0.0
            detected_frame_count = 0
        
        duration = end - start
        total_person_time += duration
        
        segment_details.append({
            "index": i + 1,
            "detected_start": round(detected_start, 3),
            "detected_end": round(detected_end, 3),
            "output_start": round(start, 3),
            "output_end": round(end, 3),
            "output_timecode_in": format_timecode(start),
            "output_timecode_out": format_timecode(end),
            "detected_timecode_in": format_timecode(detected_start),
            "detected_timecode_out": format_timecode(detected_end),
            "duration": round(duration, 3),
            "duration_formatted": format_duration(duration),
            "max_confidence": round(max_confidence, 3),
            "detected_frame_count": detected_frame_count,
        })
    # Build report
    report = {
        "generated_at": datetime.now().isoformat(),
        "source_file": source_path,
        "source_duration": source_metadata.get("duration", 0),
        "source_duration_formatted": format_duration(source_metadata.get("duration", 0)),
        "source_fps": source_metadata.get("fps", 0),
        "source_resolution": f"{source_metadata.get('width', 0)}x{source_metadata.get('height', 0)}",
        "source_codec": source_metadata.get("codec", ""),
        "source_size_gb": source_metadata.get("size_gb", 0),
        "buffer_seconds": buffer_seconds,
        "detection_mode": detection_mode,
        "total_segments": len(segments),
        "total_person_time": round(total_person_time, 3),
        "total_person_time_formatted": format_duration(total_person_time),
        "output_file": output_path,
        "output_size_gb": round(os.path.getsize(output_path) / (1024**3), 2) if os.path.exists(output_path) else 0,
        "segments": segment_details,
    }
    
    # Write JSON report
    json_path = os.path.join(output_dir, "timecodes.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    
    # Write text report
    txt_path = os.path.join(output_dir, "timecodes.txt")
    with open(txt_path, "w") as f:
        f.write(_format_text_report(report))
    
    return report


def _format_text_report(report: dict) -> str:
    """Format the report as human-readable text."""
    lines = []
    lines.append("=" * 70)
    lines.append("VideoStrip Report")
    lines.append("=" * 70)
    lines.append("")
    lines.append(f"Generated: {report['generated_at']}")
    lines.append(f"Source: {report['source_file']}")
    lines.append(f"Duration: {report['source_duration_formatted']}")
    lines.append(f"FPS: {report['source_fps']}")
    lines.append(f"Resolution: {report['source_resolution']}")
    lines.append(f"Codec: {report['source_codec']}")
    lines.append(f"Source size: {report['source_size_gb']} GB")
    lines.append(f"Detection Mode: {report.get('detection_mode', 'yolo')}")
    lines.append(f"Max Buffer: {report['buffer_seconds']}s")
    lines.append("")
    lines.append(f"Total segments: {report['total_segments']}")
    lines.append(f"Total person time: {report['total_person_time_formatted']}")
    lines.append(f"Output file: {report['output_file']}")
    lines.append(f"Output size: {report['output_size_gb']} GB")
    lines.append("")
    lines.append("-" * 70)
    lines.append("Segments (in/out timecodes from source footage):")
    lines.append("-" * 70)
    lines.append("")
    
    if not report["segments"]:
        lines.append("  (no segments detected)")
    else:
        lines.append(f"  {'#':>3} | {'In Timecode':>15} | {'Out Timecode':>15} | {'Duration':>10} | {'Detected Window':>30}")
        lines.append(f"  {'---':>3}-+-{'-'*15}-+-{'-'*15}-+-{'-'*10}-+-{'-'*30}")
        
        for seg in report["segments"]:
            lines.append(
                f"  {seg['index']:>3} | "
                f"{seg['output_timecode_in']:>15} | "
                f"{seg['output_timecode_out']:>15} | "
                f"{seg['duration_formatted']:>10} | "
                f"{seg['detected_timecode_in']} - {seg['detected_timecode_out']}"
            )
    
    lines.append("")
    lines.append("=" * 70)
    lines.append("End of report")
    lines.append("=" * 70)
    
    return "\n".join(lines)
