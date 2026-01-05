#!/usr/bin/env python3
"""Grounded-SAM-2 inference for videos and image sequences.

This script uses Grounding DINO + SAM2 to generate object masks from videos or image folders.
It can detect objects that appear in any frame, not just the first frame.

Usage:
    # Process video
    python grounded_sam2_video.py --input video.mp4 \
                                   --prompt "hand. bottle." \
                                   --output_dir outputs/video_masks

    # Process image folder
    python grounded_sam2_video.py --input path/to/images/ \
                                   --prompt "person. car." \
                                   --output_dir outputs/sequence_masks

Requirements:
    - Grounded-SAM-2 package installed: uv pip install -e packages/Grounded-SAM-2
    - Grounding DINO installed: uv pip install --no-build-isolation -e packages/Grounded-SAM-2/grounding_dino
    - Model checkpoints downloaded (see README)
"""
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import json

import cv2
import numpy as np
from params_proto import proto


@proto.prefix
@dataclass
class Config:
    """Configuration for Grounded-SAM-2 video inference."""

    # Input/output
    input: Optional[str] = None  # Video file or image folder path
    prompt: str = "object."  # Text prompt for grounding (e.g., "hand. bottle. cup.")
    output_dir: str = "outputs/grounded_sam2_video"  # Output directory for masks

    # Model checkpoints
    sam2_checkpoint: str = "./packages/Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt"
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml"  # Relative to sam2 package
    gdino_config: str = "./packages/Grounded-SAM-2/grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py"
    gdino_checkpoint: str = "./packages/Grounded-SAM-2/gdino_checkpoints/groundingdino_swint_ogc.pth"

    # Detection parameters
    box_threshold: float = 0.35  # Box confidence threshold
    text_threshold: float = 0.25  # Text confidence threshold
    device: str = "cuda"  # Device to use (cuda or cpu)

    # Processing parameters
    detection_interval: int = 10  # Run detection every N frames (1 = every frame)
    max_frames: Optional[int] = None  # Maximum frames to process (None = all)
    start_frame: int = 0  # Starting frame number

    # Output options
    save_masks: bool = True  # Save individual mask PNGs per frame
    save_visualization: bool = True  # Save visualization video with colored masks
    save_metadata: bool = True  # Save JSON metadata with detections


def initialize_models(config: Config):
    """Initialize Grounded-SAM-2 models.

    Args:
        config: Configuration

    Returns:
        Tuple of (video_predictor, grounding_model, device)
    """
    # Add Grounded-SAM-2 to path
    SCRIPT_DIR = Path(__file__).parent.parent.absolute()
    GROUNDED_SAM2_DIR = SCRIPT_DIR / "packages" / "Grounded-SAM-2"
    sys.path.insert(0, str(GROUNDED_SAM2_DIR))

    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from grounding_dino.groundingdino.util.inference import load_model

    print("\n[Initializing Models]")

    # Check device availability
    device = config.device
    if device == "cuda" and not torch.cuda.is_available():
        print("  Warning: CUDA not available, falling back to CPU")
        device = "cpu"

    print(f"  Using device: {device}")

    # Validate checkpoint paths
    sam2_checkpoint_path = Path(config.sam2_checkpoint)
    gdino_checkpoint_path = Path(config.gdino_checkpoint)
    gdino_config_path = Path(config.gdino_config)

    if not sam2_checkpoint_path.exists():
        raise FileNotFoundError(
            f"SAM2 checkpoint not found: {sam2_checkpoint_path}\n"
            f"Please download it from: https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt"
        )

    if not gdino_checkpoint_path.exists():
        raise FileNotFoundError(
            f"Grounding DINO checkpoint not found: {gdino_checkpoint_path}\n"
            f"Please download it from: https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
        )

    if not gdino_config_path.exists():
        raise FileNotFoundError(
            f"Grounding DINO config not found: {gdino_config_path}\n"
            f"Please install Grounding DINO: uv pip install --no-build-isolation -e packages/Grounded-SAM-2/grounding_dino"
        )

    # Build SAM2 image predictor (we use frame-by-frame approach)
    print(f"  Loading SAM2 Image Predictor...")
    sam2_model = build_sam2(config.sam2_config, str(sam2_checkpoint_path), device=device)
    image_predictor = SAM2ImagePredictor(sam2_model)

    # Build Grounding DINO model
    print(f"  Loading Grounding DINO...")
    grounding_model = load_model(
        model_config_path=str(gdino_config_path),
        model_checkpoint_path=str(gdino_checkpoint_path),
        device=device,
    )

    # Enable optimizations for GPU
    if device == "cuda":
        torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    print("  Models initialized successfully!")
    return image_predictor, grounding_model, device


def load_frames(input_path: Path, config: Config) -> Tuple[List[np.ndarray], dict]:
    """Load frames from video or image folder.

    Args:
        input_path: Path to video file or image folder
        config: Configuration

    Returns:
        Tuple of (frames, metadata)
    """
    frames = []
    metadata = {
        "input_path": str(input_path),
        "input_type": None,
        "total_frames": 0,
        "fps": None,
        "width": None,
        "height": None,
    }

    if input_path.is_file():
        # Load video file
        print(f"\n[Loading Video: {input_path.name}]")
        cap = cv2.VideoCapture(str(input_path))

        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        metadata["input_type"] = "video"
        metadata["fps"] = fps
        metadata["width"] = width
        metadata["height"] = height

        print(f"  Video info: {width}x{height} @ {fps:.2f}fps, {total_frames} frames")

        # Read frames
        frame_idx = 0
        max_frames = config.max_frames if config.max_frames else total_frames

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx < config.start_frame:
                frame_idx += 1
                continue

            if frame_idx >= config.start_frame + max_frames:
                break

            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
            frame_idx += 1

        cap.release()
        metadata["total_frames"] = len(frames)
        print(f"  Loaded {len(frames)} frames (from frame {config.start_frame})")

    elif input_path.is_dir():
        # Load image folder
        print(f"\n[Loading Image Folder: {input_path}]")

        # Find all image files
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
        image_files = sorted([
            f for f in input_path.iterdir()
            if f.suffix.lower() in image_extensions
        ])

        if not image_files:
            raise ValueError(f"No image files found in: {input_path}")

        print(f"  Found {len(image_files)} images")

        # Apply frame range
        start = config.start_frame
        end = config.start_frame + (config.max_frames if config.max_frames else len(image_files))
        image_files = image_files[start:end]

        # Load images
        for img_path in image_files:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"  Warning: Failed to load {img_path.name}, skipping")
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            frames.append(img_rgb)

        metadata["input_type"] = "image_folder"
        metadata["total_frames"] = len(frames)
        if frames:
            metadata["height"], metadata["width"] = frames[0].shape[:2]
        metadata["fps"] = 30.0  # Default for image sequences

        print(f"  Loaded {len(frames)} images")

    else:
        raise ValueError(f"Input path must be a video file or image folder: {input_path}")

    return frames, metadata


def detect_objects_in_frame(
    frame: np.ndarray,
    prompt: str,
    grounding_model,
    config: Config,
    device: str,
) -> dict:
    """Detect objects in a single frame using Grounding DINO.

    Args:
        frame: RGB frame image
        prompt: Text prompt for grounding
        grounding_model: Grounding DINO model
        config: Configuration
        device: Device to use

    Returns:
        Dictionary with detections
    """
    import torch
    from torchvision.ops import box_convert
    from grounding_dino.groundingdino.util.inference import predict
    from PIL import Image
    import torchvision.transforms as T

    h, w, _ = frame.shape

    # Convert frame to PIL Image and transform for Grounding DINO
    pil_image = Image.fromarray(frame)
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    image_transformed = transform(pil_image)

    # Run Grounding DINO to detect objects
    boxes, confidences, labels = predict(
        model=grounding_model,
        image=image_transformed,
        caption=prompt,
        box_threshold=config.box_threshold,
        text_threshold=config.text_threshold,
        device=device,
    )

    # If no detections, return empty results
    if len(boxes) == 0:
        return {
            "num_objects": 0,
            "boxes": np.array([]),
            "labels": [],
            "confidences": [],
        }

    # Process boxes (convert from cxcywh to xyxy format)
    boxes = boxes * torch.Tensor([w, h, w, h])
    input_boxes = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy()

    return {
        "num_objects": len(labels),
        "boxes": input_boxes,  # (n, 4) array [x1, y1, x2, y2]
        "labels": labels,  # List of strings
        "confidences": confidences.numpy().tolist(),  # List of floats
    }


def process_video(
    frames: List[np.ndarray],
    prompt: str,
    image_predictor,
    grounding_model,
    config: Config,
    device: str,
) -> List[dict]:
    """Process video frames with Grounded-SAM-2.

    Args:
        frames: List of RGB frame images
        prompt: Text prompt for grounding
        image_predictor: SAM2 image predictor
        grounding_model: Grounding DINO model
        config: Configuration
        device: Device to use

    Returns:
        List of results per frame
    """
    print(f"\n{'=' * 80}")
    print("PROCESSING FRAMES")
    print(f"{'=' * 80}")

    all_results = []
    total_frames = len(frames)

    # Track all unique objects detected across frames
    all_detected_labels = set()

    for frame_idx, frame in enumerate(frames):
        print(f"\n[Frame {frame_idx + 1}/{total_frames}]")

        # Run detection on this frame if it's a detection frame
        should_detect = (frame_idx % config.detection_interval == 0)

        if should_detect:
            print(f"  Running Grounding DINO with prompt: '{prompt}'")
            detections = detect_objects_in_frame(
                frame=frame,
                prompt=prompt,
                grounding_model=grounding_model,
                config=config,
                device=device,
            )

            if detections["num_objects"] > 0:
                print(f"  Detected {detections['num_objects']} objects: {detections['labels']}")
                all_detected_labels.update(detections["labels"])

                # Generate masks with SAM2
                print(f"  Generating masks with SAM2...")
                image_predictor.set_image(frame)
                masks, scores, logits = image_predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=detections["boxes"],
                    multimask_output=False,
                )

                # Convert mask shape to (n, H, W)
                if masks.ndim == 4:
                    masks = masks.squeeze(1)

                print(f"  Generated {len(masks)} masks")
            else:
                print(f"  No objects detected")
                masks = np.array([])
                scores = np.array([])
        else:
            # Skip detection for this frame
            detections = {
                "num_objects": 0,
                "boxes": np.array([]),
                "labels": [],
                "confidences": [],
            }
            masks = np.array([])
            scores = np.array([])

        # Store results
        frame_result = {
            "frame_idx": frame_idx,
            "frame": frame,
            "num_objects": detections["num_objects"],
            "masks": masks,  # (n, H, W) boolean array
            "boxes": detections["boxes"],  # (n, 4) array [x1, y1, x2, y2]
            "labels": detections["labels"],  # List of strings
            "confidences": detections["confidences"],  # List of floats
            "detected_this_frame": should_detect,
        }

        all_results.append(frame_result)

    print(f"\n  Unique objects detected across all frames: {sorted(all_detected_labels)}")
    return all_results


def save_results(
    results: List[dict],
    metadata: dict,
    output_dir: Path,
    config: Config,
):
    """Save masks, visualizations, and metadata.

    Args:
        results: List of frame results
        metadata: Video metadata
        output_dir: Output directory
        config: Configuration
    """
    print(f"\n{'=' * 80}")
    print("SAVING RESULTS")
    print(f"{'=' * 80}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Create output subdirectories
    masks_dir = output_dir / "masks"
    vis_dir = output_dir / "visualizations"

    if config.save_masks:
        masks_dir.mkdir(parents=True, exist_ok=True)

    # Prepare visualization video writer
    vis_writer = None
    if config.save_visualization and results:
        vis_dir.mkdir(parents=True, exist_ok=True)
        vis_path = vis_dir / "visualization.mp4"
        fps = metadata.get("fps", 30.0)
        h, w = results[0]["frame"].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        vis_writer = cv2.VideoWriter(str(vis_path), fourcc, fps, (w, h))
        print(f"\n[Creating Visualization Video]")
        print(f"  Output: {vis_path}")
        print(f"  Resolution: {w}x{h} @ {fps:.2f}fps")

    # Process each frame
    metadata_records = []

    for result in results:
        frame_idx = result["frame_idx"]
        frame = result["frame"]
        masks = result["masks"]
        boxes = result["boxes"]
        labels = result["labels"]
        confidences = result["confidences"]
        num_objects = result["num_objects"]

        # Save individual masks
        if config.save_masks and num_objects > 0:
            frame_masks_dir = masks_dir / f"frame_{frame_idx:06d}"
            frame_masks_dir.mkdir(parents=True, exist_ok=True)

            for i, (mask, label) in enumerate(zip(masks, labels)):
                # Ensure mask is 2D
                if mask.ndim > 2:
                    mask = mask.squeeze()

                # Convert boolean mask to uint8 (0 or 255)
                mask_img = (mask.astype(np.uint8) * 255)

                # Save mask
                mask_filename = f"{i:02d}_{label}.png"
                mask_path = frame_masks_dir / mask_filename
                cv2.imwrite(str(mask_path), mask_img)

        # Create visualization frame
        if vis_writer is not None:
            vis_frame = frame.copy()

            if num_objects > 0:
                # Draw masks with different colors
                for i, mask in enumerate(masks):
                    # Ensure mask is 2D and boolean
                    if mask.ndim > 2:
                        mask = mask.squeeze()
                    mask_bool = mask.astype(bool)

                    # Generate color for this mask
                    np.random.seed(hash(labels[i]) % (2**32))
                    color = np.random.randint(0, 255, 3).tolist()

                    # Create colored mask
                    colored_mask = np.zeros_like(vis_frame)
                    for c in range(3):
                        colored_mask[:, :, c][mask_bool] = color[c]

                    # Blend with image
                    vis_frame = cv2.addWeighted(vis_frame, 0.7, colored_mask, 0.3, 0)

                # Draw boxes and labels
                for i, (box, label, conf) in enumerate(zip(boxes, labels, confidences)):
                    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])

                    # Use same color as mask
                    np.random.seed(hash(label) % (2**32))
                    color = np.random.randint(0, 255, 3).tolist()

                    # Draw box
                    cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)

                    # Draw label
                    label_text = f"{label} {conf:.2f}"
                    (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(vis_frame, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
                    cv2.putText(
                        vis_frame,
                        label_text,
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                    )

            # Add frame number
            cv2.putText(
                vis_frame,
                f"Frame {frame_idx}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
            )

            # Write frame (convert RGB to BGR)
            vis_writer.write(cv2.cvtColor(vis_frame, cv2.COLOR_RGB2BGR))

        # Collect metadata
        if config.save_metadata:
            frame_meta = {
                "frame_idx": frame_idx,
                "num_objects": num_objects,
                "detected_this_frame": result["detected_this_frame"],
                "detections": [
                    {
                        "label": label,
                        "confidence": conf,
                        "box": box.tolist(),
                    }
                    for label, conf, box in zip(labels, confidences, boxes)
                ] if num_objects > 0 else []
            }
            metadata_records.append(frame_meta)

    # Close video writer
    if vis_writer is not None:
        vis_writer.release()
        print(f"  Visualization video saved!")

    # Save metadata JSON
    if config.save_metadata:
        metadata_path = output_dir / "metadata.json"
        full_metadata = {
            "video_info": metadata,
            "config": {
                "prompt": config.prompt,
                "box_threshold": config.box_threshold,
                "text_threshold": config.text_threshold,
                "detection_interval": config.detection_interval,
            },
            "frames": metadata_records,
            "summary": {
                "total_frames": len(results),
                "frames_with_detections": sum(1 for r in results if r["num_objects"] > 0),
                "total_detections": sum(r["num_objects"] for r in results),
            }
        }

        with open(metadata_path, 'w') as f:
            json.dump(full_metadata, f, indent=2)

        print(f"\n[Metadata Saved]")
        print(f"  Path: {metadata_path}")

    if config.save_masks:
        print(f"\n[Masks Saved]")
        print(f"  Path: {masks_dir}")

    print(f"\n  All results saved to: {output_dir}")


@proto.cli
def main():
    """Run Grounded-SAM-2 inference on video or image sequence."""
    config = Config()

    # Validate input
    if not config.input:
        print("Error: No input specified. Use --input path/to/video.mp4 or --input path/to/images/")
        print("\nExample usage:")
        print("  python grounded_sam2_video.py --input video.mp4 --prompt 'hand. bottle.'")
        print("  python grounded_sam2_video.py --input images/ --prompt 'person. car.'")
        sys.exit(1)

    input_path = Path(config.input)
    if not input_path.exists():
        print(f"Error: Input path does not exist: {input_path}")
        sys.exit(1)

    print(f"\nGROUNDED-SAM-2 VIDEO INFERENCE")
    print(f"Input: {input_path}")
    print(f"Prompt: {config.prompt}")
    print(f"Output directory: {config.output_dir}")
    print(f"Detection interval: every {config.detection_interval} frame(s)")
    print(f"Box threshold: {config.box_threshold}")
    print(f"Text threshold: {config.text_threshold}")

    # Load frames
    frames, metadata = load_frames(input_path, config)

    if not frames:
        print("Error: No frames loaded")
        sys.exit(1)

    # Initialize models
    image_predictor, grounding_model, device = initialize_models(config)

    # Process frames
    results = process_video(
        frames=frames,
        prompt=config.prompt,
        image_predictor=image_predictor,
        grounding_model=grounding_model,
        config=config,
        device=device,
    )

    # Save results
    output_dir = Path(config.output_dir)
    save_results(results, metadata, output_dir, config)

    # Print summary
    print(f"\n{'=' * 80}")
    print("PROCESSING COMPLETE")
    print(f"{'=' * 80}")
    print(f"Processed {len(results)} frames")

    frames_with_detections = sum(1 for r in results if r["num_objects"] > 0)
    total_detections = sum(r["num_objects"] for r in results)

    print(f"Frames with detections: {frames_with_detections}/{len(results)}")
    print(f"Total object instances detected: {total_detections}")

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
