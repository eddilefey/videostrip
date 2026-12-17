"""YOLOv8n person detection module.

Handles model loading, GPU inference, and batch processing.
"""

import numpy as np
from typing import Optional

import config


class PersonDetector:
    """Wraps YOLOv8n for person detection with caution-biased settings."""
    
    def __init__(self):
        self._model = None
        self._device = config.YOLO_DEVICE
    
    def load(self):
        """Load the YOLO model. Downloads weights on first use."""
        from ultralytics import YOLO
        
        # Check if CUDA is available, fall back to CPU
        import torch
        if self._device == "cuda" and not torch.cuda.is_available():
            self._device = "cpu"
        
        self._model = YOLO(config.YOLO_MODEL)
        self._model.to(self._device)
        return self._device
    
    @property
    def device(self) -> str:
        return self._device
    
    def detect_batch(self, frames: list[np.ndarray]) -> list[float]:
        """Run person detection on a batch of frames.
        
        Args:
            frames: List of numpy arrays (BGR format, as from OpenCV)
            
        Returns:
            List of confidence scores (0.0 to 1.0), one per frame.
            0.0 means no person detected, 1.0 means very confident.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        results = self._model(
            frames,
            conf=config.YOLO_CONFIDENCE,
            iou=config.YOLO_IOU,
            imgsz=config.YOLO_IMG_SIZE,
            device=self._device,
            verbose=False,
            classes=[config.PERSON_CLASS_ID],  # Only detect person class
        )
        
        # Extract detection results - return max confidence per frame
        detections = []
        for result in results:
            if len(result.boxes) > 0:
                # Get the highest confidence detection
                max_conf = max(float(box.conf[0]) for box in result.boxes)
                detections.append(max_conf)
            else:
                detections.append(0.0)
        
        return detections
    
    def detect_single(self, frame: np.ndarray) -> bool:
        """Run person detection on a single frame.
        
        Args:
            frame: numpy array (BGR format)
            
        Returns:
            True if person detected
        """
        return self.detect_batch([frame])[0]
    
    def get_model_info(self) -> dict:
        """Return info about the loaded model."""
        if self._model is None:
            return {"loaded": False, "device": None}
        
        import torch
        info = {
            "loaded": True,
            "device": self._device,
            "model": config.YOLO_MODEL,
            "confidence_threshold": config.YOLO_CONFIDENCE,
            "batch_size": config.YOLO_BATCH_SIZE,
        }
        if self._device == "cuda":
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / (1024**3), 1
            )
        return info
