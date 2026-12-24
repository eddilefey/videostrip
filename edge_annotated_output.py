"""Edge detector annotated video output: generates a video showing edge detection results.

This creates a separate video file showing:
- Raw edge detection output
- Background model (what MOG2 considers "background")
- Novelty signal (what's classified as novel motion vs dampened)
- Visual distinction between dampened repetitive motion and detected novel motion
- Timecode overlay in the bottom right
"""

import os
import cv2
import numpy as np
from typing import Optional

import config
from novelty_detector import NoveltyDetector


class EdgeAnnotatedOutput:
    """Generates annotated video showing edge detection and novelty analysis."""
    
    def __init__(self, source_path: str, output_dir: str):
        self.source_path = source_path
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self._novelty_detector = None
    
    def _load_detector(self):
        """Load novelty detector."""
        if self._novelty_detector is None:
            self._novelty_detector = NoveltyDetector()
            self._novelty_detector.load()
    
    def generate_edge_annotated_video(
        self,
        segments: list[tuple[float, float]],
        progress_callback=None,
    ) -> Optional[str]:
        """Generate annotated video showing edge detection results.
        
        Args:
            segments: List of (start_time, end_time) tuples in seconds.
            progress_callback: Optional callback(current, total, message) for progress.
            
        Returns:
            Path to the annotated output file, or None if generation failed.
        """
        if not segments:
            return None
        
        self._load_detector()
        
        # Create output path
        output_path = os.path.join(self.output_dir, "video_edge_annotated.mp4")
        
        # Open source video
        cap = cv2.VideoCapture(self.source_path)
        if not cap.isOpened():
            print(f"Error: Could not open video {self.source_path}")
            return None
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create video writer with split-screen dimensions (2x width + label bar height)
        # Split-screen: original (left) + edge visualization (right)
        # Plus 40px label bar at top
        output_width = width * 2
        output_height = height + 40  # Add space for label bar
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (output_width, output_height))
        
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
                
                # Run novelty detection and get visualization data
                annotated_frame = self._create_edge_visualization(frame)
                
                # Calculate timecode for this frame
                timecode_seconds = current_ms / 1000.0
                hours = int(timecode_seconds // 3600)
                minutes = int((timecode_seconds % 3600) // 60)
                seconds = timecode_seconds % 60
                timecode = f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"
                
                # Draw timecode
                annotated_frame = self._draw_timecode(annotated_frame, timecode)
                
                # Write frame
                out.write(annotated_frame)
                processed_frames += 1
        
        # Cleanup
        cap.release()
        out.release()
        
        if progress_callback:
            progress_callback(1, 1, "Edge annotated video complete")
        
        return output_path
    
    def _create_edge_visualization(self, frame: np.ndarray) -> np.ndarray:
        """Create visualization showing original image alongside edge detection and novelty analysis.
        
        Creates a split-screen view:
        - Left side: Original frame (unmodified)
        - Right side: Edge detection visualization with novelty overlay
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            Annotated frame with split-screen visualization
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply background subtraction
        fg_mask = self._novelty_detector._bg_subtractor.apply(gray)
        
        # Remove shadows
        fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)[1]
        
        # Apply morphological operations
        kernel = np.ones((5, 5), np.uint8)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        # Apply Canny edge detection
        edges = cv2.Canny(fg_mask, 50, 150)
        
        # Calculate novelty score
        novelty_score = self._novelty_detector.detect_novelty(frame)
        
        # Create edge visualization overlay on original frame
        visualization = frame.copy()
        
        # Overlay edges in bright green on the original image
        # This preserves the original image while showing edge data
        edge_overlay = visualization.copy()
        edge_overlay[edges > 0] = [0, 255, 0]  # Bright green for edges
        
        # Blend edges with original image (subtle overlay)
        visualization = cv2.addWeighted(visualization, 0.7, edge_overlay, 0.3, 0)
        
        # Color code based on novelty score
        if novelty_score > config.NOVELTY_CONFIDENCE:
            # Novel motion detected - highlight with red overlay on motion areas
            overlay = visualization.copy()
            overlay[fg_mask > 0] = [0, 0, 255]  # Red for novel motion
            visualization = cv2.addWeighted(visualization, 0.6, overlay, 0.4, 0)
        elif novelty_score > 0.1:
            # Dampened repetitive motion - subtle yellow tint on motion areas
            overlay = visualization.copy()
            overlay[fg_mask > 0] = [0, 255, 255]  # Yellow for dampened motion
            visualization = cv2.addWeighted(visualization, 0.8, overlay, 0.2, 0)
        
        # Create split-screen: left = original, right = edge visualization
        h, w = frame.shape[:2]
        
        # Original frame (left side)
        original = frame.copy()
        
        # Edge visualization (right side)
        edge_vis = visualization.copy()
        
        # Concatenate horizontally
        combined = np.hstack([original, edge_vis])
        
        # Add labels
        label_height = 40
        label_bar = np.zeros((label_height, w * 2, 3), dtype=np.uint8)
        label_bar[:] = [40, 40, 40]  # Dark gray background
        
        # Add text labels
        cv2.putText(label_bar, "ORIGINAL", (w // 2 - 60, 28),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(label_bar, "EDGE DETECTION", (w + w // 2 - 100, 28),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Add novelty score to the right side
        score_text = f"Novelty: {novelty_score:.2f}"
        cv2.putText(label_bar, score_text, (w + w // 2 - 80, 28),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Combine label bar with video
        final = np.vstack([label_bar, combined])
        
        return final
    
    def _draw_timecode(self, frame: np.ndarray, timecode: str) -> np.ndarray:
        """Draw timecode in bottom right corner.
        
        Args:
            frame: Input frame
            timecode: Timecode string to display
            
        Returns:
            Frame with timecode drawn
        """
        annotated = frame.copy()
        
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