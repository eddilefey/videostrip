"""Frame extraction pipeline.

Extracts frames from video files using OpenCV (faster than FFmpeg pipe for this use case).
"""

import cv2
import numpy as np
from typing import Generator, Optional

import config


class FrameExtractor:
    """Extracts frames from a video file using OpenCV."""
    
    def __init__(self, video_path: str, fps: float, total_frames: int):
        self.video_path = video_path
        self.fps = fps
        self.total_frames = total_frames
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_width = 0
        self._frame_height = 0
    
    def __enter__(self):
        self._cap = cv2.VideoCapture(self.video_path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video: {self.video_path}")
        
        self._frame_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._frame_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
    
    def close(self):
        """Close the video capture."""
        if self._cap:
            self._cap.release()
            self._cap = None
    
    def frames(self) -> Generator[np.ndarray, None, None]:
        """Yield frames as numpy arrays (BGR format)."""
        if self._cap is None:
            raise RuntimeError("Video not opened. Use as context manager.")
        
        while True:
            ret, frame = self._cap.read()
            if not ret:
                break
            yield frame
    
    def frames_batched(self, batch_size: int) -> Generator[list[np.ndarray], None, None]:
        """Yield batches of frames.
        
        Args:
            batch_size: Number of frames per batch
            
        Yields:
            Lists of numpy arrays
        """
        batch = []
        for frame in self.frames():
            batch.append(frame)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
    
    @property
    def frame_width(self) -> int:
        return self._frame_width
    
    @property
    def frame_height(self) -> int:
        return self._frame_height
