#!/usr/bin/env python3
"""
Batch Human Segmentation Script

Processes multiple image directories through human_segmentation.py.
Automatically derives output paths by replacing 'images' with 'human_masks' in the input path.

Usage:
    python batch_human_segmentation.py path1 path2 path3 ...

    # Or with a file containing paths (one per line):
    python batch_human_segmentation.py --from-file paths.txt

    # With additional options passed to human_segmentation.py:
    python batch_human_segmentation.py path1 path2 --detection_interval 30 --save_visualization

Examples:
    python batch_human_segmentation.py \
        "${DROPBOX}/cobot_datasets/mayo_mcap/20251201_demcap/WF1_0_12012025_billboard/images/nav_front_d455_color_image_compressed" \
        "${DROPBOX}/cobot_datasets/mayo_mcap/20251201_demcap/WF1_0_12012025_billboard/images/nav_rear_d455_color_image_compressed"
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path


def derive_output_path(input_path: str) -> str:
    """
    Derive output path by replacing 'images' with 'human_masks' in the input path.

    Example:
        Input:  .../WF1_0_12012025_billboard/images/nav_front_d455_color_image_compressed
        Output: .../WF1_0_12012025_billboard/human_masks/nav_front_d455_color_image_compressed
    """
    path = Path(input_path)
    parts = list(path.parts)

    # Find and replace 'images' with 'human_masks'
    for i, part in enumerate(parts):
        if part == 'images':
            parts[i] = 'human_masks'
            break
    else:
        # If 'images' not found, append '_human_masks' to the input path
        return str(path) + '_human_masks'

    return str(Path(*parts))


def expand_path(path: str) -> str:
    """Expand environment variables and user home in path."""
    return os.path.expandvars(os.path.expanduser(path))


def run_segmentation(input_dir: str, output_dir: str, extra_args: list) -> bool:
    """
    Run human_segmentation.py on a single input directory.

    Returns True if successful, False otherwise.
    """
    script_dir = Path(__file__).parent
    script_path = script_dir / "human_segmentation.py"

    cmd = [
        sys.executable,
        str(script_path),
        "--input_dir", input_dir,
        "--output_dir", output_dir,
    ] + extra_args

    print(f"\n{'='*80}")
    print(f"Processing: {input_dir}")
    print(f"Output to:  {output_dir}")
    print(f"{'='*80}\n")

    try:
        result = subprocess.run(cmd, check=True)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"Error processing {input_dir}: {e}")
        return False
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return False


def load_paths_from_file(filepath: str) -> list:
    """Load input paths from a file (one path per line)."""
    paths = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            # Skip empty lines and comments
            if line and not line.startswith('#'):
                paths.append(line)
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Batch process multiple directories through human_segmentation.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        "input_dirs",
        nargs="*",
        help="Input directories containing image frames"
    )
    parser.add_argument(
        "--from-file",
        type=str,
        help="Read input paths from a file (one path per line)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be processed without actually running"
    )

    # Pass-through arguments for human_segmentation.py
    parser.add_argument("--sam2_checkpoint", type=str)
    parser.add_argument("--sam2_config", type=str)
    parser.add_argument("--grounding_model", type=str)
    parser.add_argument("--detection_interval", type=int)
    parser.add_argument("--box_threshold", type=float)
    parser.add_argument("--text_threshold", type=float)
    parser.add_argument("--iou_threshold", type=float)
    parser.add_argument("--save_visualization", action="store_true")
    parser.add_argument("--video_fps", type=int)

    args = parser.parse_args()

    # Collect input directories
    input_dirs = list(args.input_dirs) if args.input_dirs else []

    if args.from_file:
        input_dirs.extend(load_paths_from_file(args.from_file))

    if not input_dirs:
        parser.error("No input directories specified. Use positional arguments or --from-file")

    # Build extra arguments to pass through
    extra_args = []
    if args.sam2_checkpoint:
        extra_args.extend(["--sam2_checkpoint", args.sam2_checkpoint])
    if args.sam2_config:
        extra_args.extend(["--sam2_config", args.sam2_config])
    if args.grounding_model:
        extra_args.extend(["--grounding_model", args.grounding_model])
    if args.detection_interval:
        extra_args.extend(["--detection_interval", str(args.detection_interval)])
    if args.box_threshold:
        extra_args.extend(["--box_threshold", str(args.box_threshold)])
    if args.text_threshold:
        extra_args.extend(["--text_threshold", str(args.text_threshold)])
    if args.iou_threshold:
        extra_args.extend(["--iou_threshold", str(args.iou_threshold)])
    if args.save_visualization:
        extra_args.append("--save_visualization")
    if args.video_fps:
        extra_args.extend(["--video_fps", str(args.video_fps)])

    # Process each directory
    results = []
    total = len(input_dirs)

    print(f"\nBatch Human Segmentation")
    print(f"Processing {total} directories\n")

    for i, input_dir in enumerate(input_dirs, 1):
        # Expand environment variables
        input_dir = expand_path(input_dir)
        output_dir = derive_output_path(input_dir)

        print(f"[{i}/{total}] {Path(input_dir).name}")

        if args.dry_run:
            print(f"  Input:  {input_dir}")
            print(f"  Output: {output_dir}")
            results.append((input_dir, True))
            continue

        # Validate input directory
        if not os.path.isdir(input_dir):
            print(f"  ERROR: Input directory does not exist: {input_dir}")
            results.append((input_dir, False))
            continue

        success = run_segmentation(input_dir, output_dir, extra_args)
        results.append((input_dir, success))

    # Print summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")

    successful = sum(1 for _, success in results if success)
    failed = total - successful

    for input_dir, success in results:
        status = "OK" if success else "FAILED"
        print(f"  [{status}] {Path(input_dir).name}")

    print(f"\nTotal: {total}, Successful: {successful}, Failed: {failed}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
