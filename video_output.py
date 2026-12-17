"""FFmpeg output module: extract segments and concat to final output.

Uses stream copy (-c copy) for fast extraction. Cuts align to keyframes,
which is acceptable given our generous buffer.
"""

import os
import subprocess
import tempfile
from typing import Optional

import config


class VideoOutput:
    """Handles extracting video segments and concatenating them."""
    
    def __init__(self, source_path: str, output_dir: str):
        self.source_path = source_path
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def extract_segments(
        self,
        segments: list[tuple[float, float]],
        progress_callback=None,
    ) -> Optional[str]:
        """Extract segments from source video and concat to output file.
        
        Args:
            segments: List of (start_time, end_time) tuples in seconds.
            progress_callback: Optional callback(current, total, message) for progress.
            
        Returns:
            Path to the output file, or None if extraction failed.
        """
        if not segments:
            return None
        
        # Create a temp directory for intermediate segment files
        with tempfile.TemporaryDirectory(prefix="videostrip_") as tmpdir:
            # Extract each segment
            segment_files = []
            for i, (start, end) in enumerate(segments):
                seg_path = os.path.join(tmpdir, f"segment_{i:04d}.mp4")
                
                # Use -ss before -i for fast seeking
                # -c copy = stream copy (no re-encode)
                # -avoid_negative_ts 1 = handle timestamp issues at cut points
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-ss", f"{start:.6f}",
                    "-to", f"{end:.6f}",
                    "-i", self.source_path,
                    "-c", "copy",
                    "-avoid_negative_ts", "1",
                    "-map", "0:v:0",  # Video stream only (skip data/metadata streams)
                    "-an" if i > 0 else "-map",  # Only copy audio from first segment
                ]
                
                # Actually, let's map both video and audio for all segments
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-ss", f"{start:.6f}",
                    "-to", f"{end:.6f}",
                    "-i", self.source_path,
                    "-c", "copy",
                    "-avoid_negative_ts", "1",
                    "-map", "0:v:0",
                    "-map", "0:a:0?",  # Audio if present, optional
                    seg_path
                ]
                
                try:
                    # Calculate timeout based on segment duration
                    # For stream copy, we need roughly 1 second per second of video
                    # Plus some overhead for seeking and I/O
                    segment_duration = end - start
                    timeout = max(600, int(segment_duration * 2))  # At least 10 min, 2x segment duration
                    
                    subprocess.run(
                        cmd,
                        check=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=timeout,
                    )
                    segment_files.append(seg_path)
                    
                    if progress_callback:
                        progress_callback(i + 1, len(segments), f"Extracted segment {i+1}/{len(segments)}")
                        
                except subprocess.CalledProcessError as e:
                    # Log error but continue with other segments
                    print(f"Warning: Failed to extract segment {i} ({start:.2f}-{end:.2f}): {e.stderr.decode()[:200]}")
                    continue
                except subprocess.TimeoutExpired:
                    print(f"Warning: Timeout extracting segment {i} ({start:.2f}-{end:.2f})")
                    continue
            
            if not segment_files:
                return None
            
            # Concat all segments
            output_path = os.path.join(self.output_dir, "video_trimmed.mp4")
            return self._concat_segments(segment_files, output_path, progress_callback)
    
    def _concat_segments(
        self,
        segment_files: list[str],
        output_path: str,
        progress_callback=None,
    ) -> Optional[str]:
        """Concatenate segment files into a single output file.
        
        Uses the concat demuxer with stream copy.
        """
        # Create concat list file
        concat_list_path = output_path + ".txt"
        with open(concat_list_path, "w") as f:
            for seg_file in segment_files:
                # Escape single quotes in path
                escaped_path = seg_file.replace("'", "'\\''")
                f.write(f"file '{escaped_path}'\n")
        
        cmd = [
            "ffmpeg",
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", concat_list_path,
            "-c", "copy",
            output_path
        ]
        
        try:
            subprocess.run(
                cmd,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=600,  # 10 min for concat
            )
            
            if progress_callback:
                progress_callback(1, 1, "Concatenated output file")
            
            # Clean up concat list
            os.remove(concat_list_path)
            
            return output_path
            
        except subprocess.CalledProcessError as e:
            print(f"Error concatenating segments: {e.stderr.decode()[:500]}")
            # Clean up
            if os.path.exists(concat_list_path):
                os.remove(concat_list_path)
            return None
    
    def get_output_size(self, output_path: str) -> int:
        """Get the size of the output file in bytes."""
        if os.path.exists(output_path):
            return os.path.getsize(output_path)
        return 0
