"""Edge-based novelty detection module.

Detects significant events (motion, lights changing) while filtering
repetitive background motion (trees, water, clouds) using adaptive
background subtraction and edge-weighted motion analysis.

Hybrid approach: Uses GPU for grayscale conversion, thresholding, and
morphological operations, while keeping MOG2 background subtraction on CPU.
"""

import numpy as np
import cv2
import torch
from typing import Optional
import config


class NoveltyDetector:
    """Detects novel events using background subtraction and edge analysis.
    
    Hybrid approach: Uses GPU for grayscale conversion, thresholding, and
    morphological operations, while keeping MOG2 background subtraction on CPU.
    """
    
    def __init__(self):
        self._bg_subtractor = None
        self._motion_history = []
        self._history_size = config.NOVELTY_HISTORY_SIZE
        self._frame_count = 0  # Total frames seen (for warmup, not capped)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._use_gpu = self._device == "cuda"
    
    def load(self):
        """Initialize the background subtractor and GPU resources."""
        # MOG2 background subtractor (CPU - not GPU-accelerated in OpenCV)
        # history=500: Number of frames for background model
        # varThreshold=50: Squared Mahalanobis distance threshold
        # detectShadows=True: Enable shadow detection
        self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=config.NOVELTY_BG_HISTORY,
            varThreshold=config.NOVELTY_VAR_THRESHOLD,
            detectShadows=config.NOVELTY_DETECT_SHADOWS
        )
        
        if self._use_gpu:
            print(f"NoveltyDetector: Using GPU acceleration ({self._device})")
        else:
            print(f"NoveltyDetector: Using CPU (GPU not available)")
        
        return True
    
    def detect_novelty(self, frame: np.ndarray) -> float:
        """Detect novelty in a single frame.
        
        Hybrid approach: Uses GPU for grayscale conversion, thresholding, and
        morphological operations, while keeping MOG2 background subtraction on CPU.
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            Novelty score (0.0 to 1.0), where 1.0 is highly novel
        """
        if self._bg_subtractor is None:
            raise RuntimeError("Detector not loaded. Call load() first.")
        
        # Downscale before analysis: the novelty score is a fraction of
        # frame area, which is scale-invariant. Working at reduced
        # resolution makes MOG2 (CPU) and GPU transfers much cheaper.
        max_width = config.NOVELTY_MAX_WIDTH
        if frame.shape[1] > max_width:
            scale = max_width / frame.shape[1]
            frame = cv2.resize(
                frame, (max_width, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA
            )
        
        if self._use_gpu:
            # GPU-accelerated path
            return self._detect_novelty_gpu(frame)
        else:
            # CPU fallback path
            return self._detect_novelty_cpu(frame)
    
    def _detect_novelty_gpu(self, frame: np.ndarray) -> float:
        """GPU-accelerated novelty detection.
        
        Uses GPU for grayscale conversion, thresholding, and morphological operations.
        MOG2 background subtraction remains on CPU (not GPU-accelerated in OpenCV).
        """
        # Convert to grayscale on GPU
        frame_tensor = torch.from_numpy(frame).to(self._device)
        
        # Convert BGR to grayscale on GPU
        # BGR -> RGB -> grayscale using luminosity method
        b, g, r = frame_tensor[..., 2], frame_tensor[..., 1], frame_tensor[..., 0]
        gray_tensor = 0.299 * r + 0.587 * g + 0.114 * b
        gray = gray_tensor.cpu().numpy().astype(np.uint8)
        
        # Apply background subtraction (CPU - MOG2 not GPU-accelerated)
        fg_mask = self._bg_subtractor.apply(gray)
        
        # Remove shadows and apply morphological operations on GPU
        fg_tensor = torch.from_numpy(fg_mask).to(self._device)
        
        # Threshold: remove shadows (shadow pixels have value 127 in MOG2)
        fg_tensor = (fg_tensor > 200).float() * 255.0
        
        # Morphological operations on GPU
        # Opening (erode then dilate) to remove noise, closing to fill holes
        kernel_size = 5
        fg_tensor = self._morphological_operation_gpu(fg_tensor, kernel_size, 'erode')
        fg_tensor = self._morphological_operation_gpu(fg_tensor, kernel_size, 'dilate')
        fg_tensor = self._morphological_operation_gpu(fg_tensor, kernel_size, 'dilate')
        fg_tensor = self._morphological_operation_gpu(fg_tensor, kernel_size, 'erode')
        
        # Calculate motion area on GPU
        motion_area = (fg_tensor > 0).float().mean().item()
        
        # Apply temporal regularization to dampen repetitive motion
        novelty_score = self._apply_temporal_regularization(motion_area)
        
        return novelty_score
    
    def _morphological_operation_gpu(self, tensor: torch.Tensor, kernel_size: int, operation: str) -> torch.Tensor:
        """Perform morphological operation on GPU using pooling.
        
        Dilation is a max filter, erosion is a min filter. These map exactly
        onto F.max_pool2d / F.min_pool2d with a square kernel and no stride.
        
        Args:
            tensor: Input tensor (H, W)
            kernel_size: Size of the kernel
            operation: 'dilate' or 'erode'
            
        Returns:
            Result tensor
        """
        # Add batch and channel dimensions for pooling
        input_tensor = tensor.unsqueeze(0).unsqueeze(0)
        
        if operation == 'dilate':
            result = torch.nn.functional.max_pool2d(
                input_tensor, kernel_size=kernel_size, stride=1, padding=kernel_size // 2
            )
        else:  # erode
            # Erosion = negative of max-pool of negative (min_pool2d not in older torch)
            result = -torch.nn.functional.max_pool2d(
                -input_tensor, kernel_size=kernel_size, stride=1, padding=kernel_size // 2
            )
        
        return result.squeeze(0).squeeze(0)
    
    def _detect_novelty_cpu(self, frame: np.ndarray) -> float:
        """CPU-based novelty detection (fallback).
        
        Uses OpenCV for all operations.
        """
        # Convert to grayscale for faster processing
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply background subtraction
        fg_mask = self._bg_subtractor.apply(gray)
        
        # Remove shadows (shadow pixels have value 127 in MOG2)
        fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)[1]
        
        # Apply morphological operations to clean up mask
        kernel = np.ones((5, 5), np.uint8)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        # Calculate raw motion score based on foreground area
        # This is the fraction of the frame that has motion
        motion_area = np.sum(fg_mask > 0) / fg_mask.size
        
        # Apply temporal regularization to dampen repetitive motion
        novelty_score = self._apply_temporal_regularization(motion_area)
        
        return novelty_score
    
    def detect_batch(self, frames: list[np.ndarray]) -> list[float]:
        """Run novelty detection on a batch of frames.
        
        Args:
            frames: List of numpy arrays (BGR format)
            
        Returns:
            List of novelty scores (0.0 to 1.0), one per frame.
        """
        return [self.detect_novelty(frame) for frame in frames]
    
    def _apply_temporal_regularization(self, current_score: float) -> float:
        """Apply temporal regularization to filter repetitive motion.
        
        The key insight: repetitive motion (trees, water) has a consistent
        baseline level of motion area. Novel events (curtains, lights) cause
        a SPIKE above that baseline. We detect the spike, not the absolute level.
        
        Guards against over-detection:
        - Warmup: the MOG2 background model needs frames to learn. Until
          enough history is available we score 0.0 (the model's early
          foreground output is dominated by the scene, not real motion).
        - Absolute floor: a spike only counts if the motion area exceeds
          NOVELTY_MIN_MOTION_AREA, so tiny noise fluctuations on a stable
          baseline never score.
        
        Args:
            current_score: Current motion area score
            
        Returns:
            Regularized novelty score (0.0 to 1.0)
        """
        # Add to history
        self._motion_history.append(current_score)
        
        # Keep only recent history
        if len(self._motion_history) > self._history_size:
            self._motion_history.pop(0)
        
        self._frame_count += 1
        
        # During warmup, the background model is still learning - its
        # foreground output is unreliable. Score 0 until it stabilizes.
        if self._frame_count < config.NOVELTY_WARMUP_FRAMES:
            return 0.0
        
        # Absolute floor: motion must be meaningful in the frame
        if current_score < config.NOVELTY_MIN_MOTION_AREA:
            return 0.0
        
        # Calculate baseline (median of recent history) - this represents
        # the "normal" level of repetitive motion
        baseline = np.median(self._motion_history)
        
        # Calculate robust spread using MAD (Median Absolute Deviation)
        # This is more robust than variance for this purpose
        mad = np.median(np.abs(np.array(self._motion_history) - baseline))
        
        # If the current score is significantly above the baseline,
        # it's likely a novel event (spike detection)
        # Use a conservative threshold: 5 * MAD above baseline.
        # When motion is very stable (MAD ~ 0), the threshold collapses
        # to the baseline and tiny noise spikes pass it, so we enforce a
        # minimum relative rise (2x baseline) as well.
        threshold = max(baseline + 5 * mad, baseline * 2)
        
        if current_score > threshold and threshold > 0:
            # Novel event detected - score proportional to how far above threshold
            # Scale so that 2x the threshold gives a score of ~0.8
            novelty = (current_score - threshold) / threshold
            return min(1.0, novelty * 0.8)
        else:
            # At or below threshold - repetitive/normal motion
            # No score for moderate variations, only clear spikes
            return 0.0
    
    def get_model_info(self) -> dict:
        """Return info about the loaded model."""
        if self._bg_subtractor is None:
            return {"loaded": False}
        
        return {
            "loaded": True,
            "method": "MOG2 + Canny",
            "history": config.NOVELTY_BG_HISTORY,
            "var_threshold": config.NOVELTY_VAR_THRESHOLD,
            "detect_shadows": config.NOVELTY_DETECT_SHADOWS,
        }