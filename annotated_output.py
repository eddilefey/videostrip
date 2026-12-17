"""Annotated video output: generates a video with detection boxes and scores overlaid.

This creates a second video file identical to the trimmed output, but with
YOLO detection boxes and confidence scores drawn on each frame.
"""

import os
import subprocess
import tempfile
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

import config


class AnnotatedOutput:
    """Generates annotated video with detection boxes overlaid."""
    
    def __init__(self, source_path: str, output_dir: str):
        self.source_path = source_path
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self._model = None
    
    def _load_model(self):
        """Load YOLO model."""
        if self._model is None:
            self._model = YOLO(config.YOLO_MODEL)
            # Move to GPU if available
            import torch
            if torch.cuda.is_available():
                self._model.to("cuda")
    
    def generate_annotated_video(
        self,
        segments: list[tuple[float, float]],
        progress_callback=None,
    ) -> Optional[str]:
        """Generate annotated video with detection boxes.
        
        Args:
            segments: List of (start_time, end_time) tuples in seconds.
            progress_callback: Optional callback(current, total, message) for progress.
            
        Returns:
            Path to the annotated output file, or None if generation failed.
        """
        if not segments:
            return None
        
        self._load_model()
        
        # Create output path
        output_path = os.path.join(self.output_dir, "video_annotated.mp4")
        
        # Open source video
        cap = cv2.VideoCapture(self.source_path)
        if not cap.isOpened():
            print(f"Error: Could not open video {self.source_path}")
            return None
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print(f"Error: Could not create output video {output_path}")
            cap.release()
            return None
        
        # Process each segment
        total_frames = sum(int((end - start) * fps) for start, end in segments)
        processed_frames = 0
        
        for seg_idx, (start, end) in enumerate(segments):
            if progress_callback:
                progress_callback(seg_idx + 1, len(segments), 
                                f"Processing segment {seg_idx + 1}/{len(segments)}")
            
            # Seek to start time
            cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
            
            # Process frames until end time
            end_ms = end * 1000
            while True:
                current_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                if current_ms >= end_ms:
                    break
                
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Run detection
                results = self._model(frame, conf=config.YOLO_CONFIDENCE,
                                     classes=[config.PERSON_CLASS_ID], verbose=False)
                
                # Calculate timecode for this frame
                timecode_seconds = current_ms / 1000.0
                hours = int(timecode_seconds // 3600)
                minutes = int((timecode_seconds % 3600) // 60)
                seconds = timecode_seconds % 60
                timecode = f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"
                
                # Draw detection boxes and timecode
                annotated_frame = self._draw_detections(frame, results[0], timecode)
                
                # Write frame
                out.write(annotated_frame)
                processed_frames += 1
        
        # Cleanup
        cap.release()
        out.release()
        
        if progress_callback:
            progress_callback(1, 1, "Annotated video complete")
        
        return output_path
    
    def _draw_detections(self, frame: np.ndarray, results, timecode: str = "") -> np.ndarray:
        """Draw detection boxes, scores, and timecode on frame.
        
        Args:
            frame: Input frame (BGR format)
            results: YOLO results object
            timecode: Timecode string to display in bottom right corner
            
        Returns:
            Annotated frame with boxes, scores, and timecode drawn
        """
        annotated = frame.copy()
        
        # Draw boxes
        for box in results.boxes:
            # Get box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Get confidence score
            conf = float(box.conf[0])
            
            # Draw box (green)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label background
            label = f"person {conf*100:.0f}%"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (x1, y1 - label_h - 10), (x1 + label_w, y1), (0, 255, 0), -1)
            
            # Draw label text (black)
            cv2.putText(annotated, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # Draw timecode in bottom right corner
        if timecode:
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.0
            thickness = 2
            
            # Get text size
            (text_w, text_h), _ = cv2.getTextSize(timecode, font, font_scale, thickness)
            
            # Position in bottom right with some padding
            x = annotated.shape[1] - text_w - 20
            y = annotated.shape[0] - 20
            
            # Draw background rectangle for better readability
            cv2.rectangle(annotated, (x - 5, y - text_h - 5), (x + text_w + 5, y + 5), (0, 0, 0), -1)
            
            # Draw timecode text (white)
            cv2.putText(annotated, timecode, (x, y), font, font_scale, (255, 255, 255), thickness)
        
        return annotated
    
    def get_output_size(self, output_path: str) -> int:
        """Get the size of the output file in bytes."""
        if os.path.exists(output_path):
            return os.path.getsize(output_path)
        return 0
