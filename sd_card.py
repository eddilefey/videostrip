"""SD card / USB media detection and video file discovery."""

import os
import subprocess
from typing import Optional

import config


def _parse_size(size_str: str) -> float:
    """Parse human-readable size string like '238.5G' to bytes."""
    if not size_str:
        return 0.0
    
    size_str = size_str.strip().upper()
    multipliers = {
        'K': 1024,
        'M': 1024**2,
        'G': 1024**3,
        'T': 1024**4,
    }
    
    if size_str[-1] in multipliers:
        return float(size_str[:-1]) * multipliers[size_str[-1]]
    return float(size_str)


def find_mounted_media() -> list[dict]:
    """Find all mounted removable media (SD cards, USB drives).
    
    Returns a list of dicts with keys: mount_point, device, filesystem, size_gb, label
    """
    results = []
    try:
        # Use lsblk to find removable/external devices
        output = subprocess.check_output(
            ["lsblk", "-o", "NAME,SIZE,TYPE,MOUNTPOINT,FSTYPE,RM", "-J"],
            text=True, timeout=5
        )
        import json
        data = json.loads(output)
        
        def walk_block(devices):
            for dev in devices:
                children = dev.get("children", [])
                if children:
                    walk_block(children)
                else:
                    mountpoint = dev.get("mountpoint", "")
                    removable = dev.get("rm", False)
                    fstype = dev.get("fstype", "")
                    
                    # Only include removable media or known media paths
                    # Skip swap, system partitions, and root filesystem
                    skip_filesystems = {"swap", "vfat"}  # Skip swap and EFI partition
                    skip_mounts = {"[SWAP]", "/", "/boot", "/boot/efi"}
                    
                    if mountpoint and mountpoint not in skip_mounts and fstype not in skip_filesystems:
                        # Include if removable OR mounted under /media, /run/media, or /mnt
                        is_media_path = any(mountpoint.startswith(p) for p in ["/media", "/run/media", "/mnt"])
                        if removable or is_media_path:
                            size_bytes = _parse_size(dev.get("size", "0"))
                            results.append({
                                "device": f"/dev/{dev['name']}",
                                "mount_point": mountpoint,
                                "filesystem": fstype,
                                "size_gb": round(size_bytes / (1024**3), 1),
                                "label": "",
                                "removable": removable,
                            })
        
        walk_block(data.get("blockdevices", []))
    except (subprocess.SubprocessError, json.JSONDecodeError, KeyError):
        pass
    
    # Also scan known media paths for any mounts we might have missed
    for base_path in config.MEDIA_PATHS:
        if os.path.isdir(base_path):
            for entry in os.listdir(base_path):
                full_path = os.path.join(base_path, entry)
                if os.path.isdir(full_path) and os.path.ismount(full_path):
                    # Check if already in results
                    if not any(r["mount_point"] == full_path for r in results):
                        results.append({
                            "device": "",
                            "mount_point": full_path,
                            "filesystem": "",
                            "size_gb": 0,
                            "label": entry,
                            "removable": True,
                        })
    
    return results


def find_video_files(mount_point: str) -> list[dict]:
    """Find all video files under a mount point.
    
    Returns a list of dicts with keys: path, name, size_gb, relative_path
    """
    results = []
    for root, dirs, files in os.walk(mount_point):
        # Skip System Volume Information and other hidden dirs
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext in config.VIDEO_EXTENSIONS:
                full_path = os.path.join(root, fname)
                try:
                    size_bytes = os.path.getsize(full_path)
                except OSError:
                    size_bytes = 0
                results.append({
                    "path": full_path,
                    "name": fname,
                    "size_gb": round(size_bytes / (1024**3), 2),
                    "relative_path": os.path.relpath(full_path, mount_point),
                })
    
    # Sort by size descending (largest files first)
    results.sort(key=lambda x: x["size_gb"], reverse=True)
    return results


def probe_video(file_path: str) -> Optional[dict]:
    """Probe a video file and return metadata.
    
    Returns dict with: duration, fps, width, height, codec, size_gb, nb_frames
    Returns None if probing fails.
    """
    try:
        output = subprocess.check_output(
            [
                "ffprobe", "-v", "quiet",
                "-print_format", "json",
                "-show_format",
                "-show_streams",
                "-select_streams", "v:0",
                file_path
            ],
            text=True, timeout=30
        )
        import json
        data = json.loads(output)
        
        stream = data["streams"][0]
        format_info = data["format"]
        
        # Parse frame rate
        fps_str = stream.get("avg_frame_rate", "0/0")
        if "/" in fps_str:
            num, den = fps_str.split("/")
            fps = float(num) / float(den) if float(den) > 0 else 25.0
        else:
            fps = float(fps_str)
        
        duration = float(format_info.get("duration", stream.get("duration", 0)))
        nb_frames = int(stream.get("nb_frames", 0))
        
        return {
            "duration": duration,
            "fps": fps,
            "width": int(stream.get("width", 0)),
            "height": int(stream.get("height", 0)),
            "codec": stream.get("codec_name", ""),
            "size_gb": round(int(format_info.get("size", 0)) / (1024**3), 2),
            "nb_frames": nb_frames,
        }
    except (subprocess.SubprocessError, json.JSONDecodeError, KeyError, IndexError, ValueError):
        return None
