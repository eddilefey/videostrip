#!/bin/bash

# Re-encode video_trimmed files to H.264 with CRF 28
# Finds files matching *video_trimmed.mp4 and outputs *_video_trimmed_reencoded.mp4

set -e  # Exit on error

echo "Re-encoding video_trimmed files..."
echo "==============================="

# Find all files matching *video_trimmed.mp4
files=$(find . -maxdepth 1 -name "*video_trimmed.mp4" -type f)

if [ -z "$files" ]; then
    echo "No video_trimmed.mp4 files found in current directory."
    exit 0
fi

# Process each file
for input_file in $files; do
    # Generate output filename
    # Remove .mp4 extension and add _reencoded.mp4
    output_file="${input_file%.mp4}_reencoded.mp4"
    
    echo ""
    echo "Processing: $input_file"
    echo "Output:     $output_file"
    
    # Re-encode with H.264, CRF 28, medium preset
    ffmpeg -y -i "$input_file" \
        -c:v libx264 \
        -preset medium \
        -crf 28 \
        -c:a aac \
        -b:a 128k \
        "$output_file"
    
    if [ $? -eq 0 ]; then
        echo "✓ Success: $output_file"
    else
        echo "✗ Failed: $input_file"
    fi
done

echo ""
echo "==============================="
echo "Re-encoding complete!"
