#!/usr/bin/env python3
"""Simple local Grounded-SAM-2 inference for object mask generation.

This script uses Grounding DINO + SAM2 locally to generate object masks from images.

Usage:
    python grounded_sam2_local.py --images path/to/image1.jpg path/to/image2.jpg \
                                   --prompt "hand. bottle." \
                                   --output_dir outputs/masks

Requirements:
    - Grounded-SAM-2 package installed: uv pip install -e packages/Grounded-SAM-2
    - Grounding DINO installed: uv pip install --no-build-isolation -e packages/Grounded-SAM-2/grounding_dino
    - Model checkpoints downloaded (see README)
"""
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from params_proto import proto


@proto.prefix
@dataclass
class Config:
    """Configuration for Grounded-SAM-2 inference."""

    # Input/output
    images: Optional[str] = None  # Comma-separated image paths or glob pattern
    prompt: str = "object."  # Text prompt for grounding (e.g., "hand. bottle. cup.")
    output_dir: str = "outputs/grounded_sam2"  # Output directory for masks and visualizations

    # Model checkpoints
    sam2_checkpoint: str = "./packages/Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt"
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml"  # Relative to sam2 package
    gdino_config: str = "./packages/Grounded-SAM-2/grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py"
    gdino_checkpoint: str = "./packages/Grounded-SAM-2/gdino_checkpoints/groundingdino_swint_ogc.pth"

    # Inference parameters
    box_threshold: float = 0.35  # Box confidence threshold
    text_threshold: float = 0.25  # Text confidence threshold
    device: str = "cuda"  # Device to use (cuda or cpu)

    # Output options
    save_masks: bool = True  # Save individual mask PNGs
    save_visualization: bool = True  # Save visualization with colored masks
    save_masked_objects: bool = False  # Save individual cropped objects


def initialize_models(config: Config):
    """Initialize Grounded-SAM-2 models.

    Args:
        config: Configuration

    Returns:
        Tuple of (image_predictor, grounding_model, device)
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

    # Build SAM2 image predictor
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


def process_image(
    image_path: Path,
    prompt: str,
    image_predictor,
    grounding_model,
    config: Config,
    device: str,
) -> dict:
    """Process a single image with Grounded-SAM-2.

    Args:
        image_path: Path to input image
        prompt: Text prompt for grounding
        image_predictor: SAM2 image predictor
        grounding_model: Grounding DINO model
        config: Configuration
        device: Device to use

    Returns:
        Dictionary with results
    """
    import torch
    from torchvision.ops import box_convert
    from grounding_dino.groundingdino.util.inference import predict, load_image as gdino_load_image

    print(f"\n[Processing {image_path.name}]")

    # Load image using Grounding DINO's load_image
    image_source, image_transformed = gdino_load_image(str(image_path))
    h, w, _ = image_source.shape

    # Run Grounding DINO to detect objects
    print(f"  Running Grounding DINO with prompt: '{prompt}'")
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
        print(f"  No objects detected")
        return {
            "image_path": str(image_path),
            "image": image_source,
            "num_objects": 0,
            "masks": [],
            "boxes": [],
            "labels": [],
            "confidences": [],
        }

    print(f"  Detected {len(boxes)} objects: {labels}")

    # Process boxes for SAM2 (convert from cxcywh to xyxy format)
    boxes = boxes * torch.Tensor([w, h, w, h])
    input_boxes = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy()

    # Generate masks with SAM2
    print(f"  Generating masks with SAM2...")
    image_predictor.set_image(image_source)
    masks, scores, logits = image_predictor.predict(
        point_coords=None,
        point_labels=None,
        box=input_boxes,
        multimask_output=False,
    )

    # Convert mask shape to (n, H, W)
    if masks.ndim == 4:
        masks = masks.squeeze(1)

    print(f"  Generated {len(masks)} masks")

    return {
        "image_path": str(image_path),
        "image": image_source,
        "num_objects": len(labels),
        "masks": masks,  # (n, H, W) boolean array
        "boxes": input_boxes,  # (n, 4) array [x1, y1, x2, y2]
        "labels": labels,  # List of strings
        "confidences": confidences.numpy().tolist(),  # List of floats
    }


def save_results(results: dict, output_dir: Path, config: Config):
    """Save masks and visualizations.

    Args:
        results: Results from process_image
        output_dir: Output directory
        config: Configuration
    """
    image_path = Path(results["image_path"])
    image = results["image"]
    masks = results["masks"]
    boxes = results["boxes"]
    labels = results["labels"]
    confidences = results["confidences"]
    num_objects = results["num_objects"]

    if num_objects == 0:
        print(f"  No objects to save")
        return

    # Create output subdirectories
    image_name = image_path.stem
    masks_dir = output_dir / "masks" / image_name
    vis_dir = output_dir / "visualizations"
    objects_dir = output_dir / "objects" / image_name

    if config.save_masks:
        masks_dir.mkdir(parents=True, exist_ok=True)
    if config.save_visualization:
        vis_dir.mkdir(parents=True, exist_ok=True)
    if config.save_masked_objects:
        objects_dir.mkdir(parents=True, exist_ok=True)

    # Save individual masks as PNGs
    if config.save_masks:
        print(f"  Saving {num_objects} mask PNGs to {masks_dir}")
        for i, (mask, label) in enumerate(zip(masks, labels)):
            # Ensure mask is 2D
            if mask.ndim > 2:
                mask = mask.squeeze()

            # Convert boolean mask to uint8 (0 or 255)
            mask_img = (mask.astype(np.uint8) * 255)

            # Save mask
            mask_filename = f"{i:02d}_{label}.png"
            mask_path = masks_dir / mask_filename
            cv2.imwrite(str(mask_path), mask_img)

    # Save visualization with colored masks and labels
    if config.save_visualization:
        print(f"  Saving visualization to {vis_dir}")
        vis_image = image.copy()

        # Draw masks with different colors
        for i, mask in enumerate(masks):
            # Ensure mask is 2D and boolean
            if mask.ndim > 2:
                mask = mask.squeeze()
            mask_bool = mask.astype(bool)

            # Generate color for this mask
            np.random.seed(i)
            color = np.random.randint(0, 255, 3).tolist()

            # Create colored mask
            colored_mask = np.zeros_like(vis_image)
            for c in range(3):
                colored_mask[:, :, c][mask_bool] = color[c]

            # Blend with image
            vis_image = cv2.addWeighted(vis_image, 0.7, colored_mask, 0.3, 0)

        # Draw boxes and labels
        for i, (box, label, conf) in enumerate(zip(boxes, labels, confidences)):
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])

            # Use same color as mask
            np.random.seed(i)
            color = np.random.randint(0, 255, 3).tolist()

            # Draw box
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)

            # Draw label
            label_text = f"{i}: {label} {conf:.2f}"
            (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(vis_image, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
            cv2.putText(
                vis_image,
                label_text,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        # Save visualization
        vis_filename = f"{image_name}_visualization.jpg"
        vis_path = vis_dir / vis_filename
        cv2.imwrite(str(vis_path), cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))

    # Save individual cropped objects
    if config.save_masked_objects:
        print(f"  Saving {num_objects} masked objects to {objects_dir}")
        for i, (mask, box, label) in enumerate(zip(masks, boxes, labels)):
            # Ensure mask is 2D
            if mask.ndim > 2:
                mask = mask.squeeze()

            # Crop to bounding box
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            cropped_image = image[y1:y2, x1:x2].copy()
            cropped_mask = mask[y1:y2, x1:x2]

            # Apply mask (set background to white)
            masked_object = cropped_image.copy()
            masked_object[~cropped_mask] = 255

            # Save masked object
            object_filename = f"{i:02d}_{label}.png"
            object_path = objects_dir / object_filename
            cv2.imwrite(str(object_path), cv2.cvtColor(masked_object, cv2.COLOR_RGB2BGR))

    print(f"  Results saved successfully!")


@proto.cli
def main():
    """Run Grounded-SAM-2 inference on images."""
    config = Config()

    # Parse image paths
    if not config.images:
        print("Error: No images specified. Use --images path/to/image.jpg")
        print("\nExample usage:")
        print("  python grounded_sam2_local.py --images image.jpg --prompt 'hand. bottle.'")
        print("  python grounded_sam2_local.py --images 'images/*.jpg' --prompt 'object.'")
        sys.exit(1)

    # Get image paths (support glob patterns and comma-separated paths)
    image_paths = []
    for pattern in config.images.split(","):
        pattern = pattern.strip()

        # Handle absolute vs relative paths
        if Path(pattern).is_absolute():
            # For absolute paths, use Path.glob on the root
            p = Path(pattern)
            if '*' in pattern or '?' in pattern:
                # It's a glob pattern - extract parent and pattern
                parent = Path(*[part for part in p.parts if '*' not in part and '?' not in part])
                relative_pattern = str(p.relative_to(parent)) if parent != p else pattern
                paths = list(parent.glob(relative_pattern))
            else:
                # It's a direct path
                paths = [p] if p.exists() and p.is_file() else []
        else:
            # For relative paths, use current directory
            paths = list(Path().glob(pattern))
            if not paths:
                # Try as direct path
                p = Path(pattern)
                if p.exists() and p.is_file():
                    paths = [p]

        image_paths.extend(paths)

    if not image_paths:
        print(f"Error: No images found matching pattern: {config.images}")
        sys.exit(1)

    print(f"\nGROUNDED-SAM-2 LOCAL INFERENCE")
    print(f"Images: {len(image_paths)} files")
    print(f"Prompt: {config.prompt}")
    print(f"Output directory: {config.output_dir}")
    print(f"Box threshold: {config.box_threshold}")
    print(f"Text threshold: {config.text_threshold}")

    # Initialize models
    image_predictor, grounding_model, device = initialize_models(config)

    # Create output directory
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process each image
    print(f"\n{'=' * 80}")
    print("PROCESSING IMAGES")
    print(f"{'=' * 80}")

    all_results = []
    for image_path in image_paths:
        try:
            # Process image
            results = process_image(
                image_path=image_path,
                prompt=config.prompt,
                image_predictor=image_predictor,
                grounding_model=grounding_model,
                config=config,
                device=device,
            )

            all_results.append(results)

            # Save results
            save_results(results, output_dir, config)

        except Exception as e:
            import traceback
            print(f"  Error processing {image_path}: {e}")
            traceback.print_exc()
            continue

    # Print summary
    print(f"\n{'=' * 80}")
    print("PROCESSING COMPLETE")
    print(f"{'=' * 80}")
    print(f"Processed {len(all_results)} images")

    total_objects = sum(r["num_objects"] for r in all_results)
    print(f"Total objects detected: {total_objects}")

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
