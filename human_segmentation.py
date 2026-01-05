#!/usr/bin/env python3
"""
Human Segmentation Script for Grounded-SAM-2

This script detects and tracks all humans across an image sequence,
outputting binary masks where black pixels represent humans.

Usage:
    python human_segmentation.py --input_dir <path_to_images> --output_dir <path_to_output>

Features:
    - Detects humans in the first frame and tracks them across all frames
    - Periodically re-detects to catch humans appearing in later frames
    - Outputs binary masks (black = human, white = background)
    - Optimized for both quality and speed
"""

import os
import argparse
import cv2
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import copy

from sam2.build_sam import build_sam2_video_predictor, build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

from utils.mask_dictionary_model import MaskDictionaryModel, ObjectInfo


def parse_args():
    parser = argparse.ArgumentParser(description="Human Segmentation with Grounded-SAM-2")
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Input directory containing image frames")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for binary masks")
    parser.add_argument("--sam2_checkpoint", type=str,
                        default="./checkpoints/sam2.1_hiera_large.pt",
                        help="Path to SAM2 checkpoint")
    parser.add_argument("--sam2_config", type=str,
                        default="configs/sam2.1/sam2.1_hiera_l.yaml",
                        help="Path to SAM2 config")
    parser.add_argument("--grounding_model", type=str,
                        default="IDEA-Research/grounding-dino-tiny",
                        help="Grounding DINO model ID")
    parser.add_argument("--detection_interval", type=int, default=15,
                        help="Interval (in frames) to re-run human detection for new humans")
    parser.add_argument("--box_threshold", type=float, default=0.3,
                        help="Box threshold for Grounding DINO")
    parser.add_argument("--text_threshold", type=float, default=0.25,
                        help="Text threshold for Grounding DINO")
    parser.add_argument("--iou_threshold", type=float, default=0.5,
                        help="IOU threshold for matching existing tracks")
    parser.add_argument("--save_visualization", action="store_true",
                        help="Save visualization with colored masks overlay and output video")
    parser.add_argument("--video_fps", type=int, default=30,
                        help="FPS for output visualization video (default: 30)")
    return parser.parse_args()


def setup_environment():
    """Setup CUDA environment for optimal performance"""
    torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()

    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_models(args, device):
    """Load all required models"""
    print("Loading models...")

    # Load SAM2 video predictor and image predictor
    video_predictor = build_sam2_video_predictor(args.sam2_config, args.sam2_checkpoint)
    sam2_image_model = build_sam2(args.sam2_config, args.sam2_checkpoint, device=device)
    image_predictor = SAM2ImagePredictor(sam2_image_model)

    # Load Grounding DINO
    processor = AutoProcessor.from_pretrained(args.grounding_model)
    grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(
        args.grounding_model
    ).to(device)

    print("Models loaded successfully!")
    return video_predictor, image_predictor, processor, grounding_model


def get_frame_names(input_dir):
    """Get sorted list of image frame names"""
    valid_extensions = [".jpg", ".jpeg", ".JPG", ".JPEG", ".png", ".PNG", ".bmp", ".BMP"]
    frame_names = [
        p for p in os.listdir(input_dir)
        if os.path.splitext(p)[-1] in valid_extensions
    ]

    # Try to sort numerically first, fall back to alphabetical
    try:
        frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))
    except ValueError:
        frame_names.sort()

    return frame_names


def detect_humans(image, processor, grounding_model, device, box_threshold, text_threshold):
    """
    Detect humans in an image using Grounding DINO
    Returns: boxes tensor, labels list
    """
    # Text prompt for human detection (must be lowercase and end with a dot)
    text_prompt = "person."

    inputs = processor(images=image, text=text_prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = grounding_model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[image.size[::-1]]
    )

    return results[0]["boxes"], results[0]["labels"]


def get_masks_from_boxes(image_predictor, image, boxes):
    """
    Get segmentation masks from bounding boxes using SAM2 image predictor
    """
    image_predictor.set_image(np.array(image.convert("RGB")))

    if boxes.shape[0] == 0:
        return None, None

    masks, scores, logits = image_predictor.predict(
        point_coords=None,
        point_labels=None,
        box=boxes,
        multimask_output=False,
    )

    # Normalize mask dimensions
    if masks.ndim == 2:
        masks = masks[None]
    elif masks.ndim == 4:
        masks = masks.squeeze(1)

    return masks, scores


def save_binary_mask(masks_dict, output_path, height, width):
    """
    Save combined binary mask where black (0) = human, white (255) = background
    """
    # Start with white background
    binary_mask = np.ones((height, width), dtype=np.uint8) * 255

    # Set human regions to black
    for obj_id, obj_info in masks_dict.items():
        mask = obj_info.mask
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()
        binary_mask[mask > 0] = 0

    cv2.imwrite(output_path, binary_mask)


def create_visualization_frame(image_path, masks_dict):
    """
    Create visualization frame with colored mask overlay
    Returns the overlay image (numpy array)
    """
    image = cv2.imread(image_path)
    overlay = image.copy()

    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
        (128, 0, 0), (0, 128, 0), (0, 0, 128),
    ]

    for idx, (obj_id, obj_info) in enumerate(masks_dict.items()):
        mask = obj_info.mask
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()

        color = colors[obj_id % len(colors)]
        overlay[mask > 0] = color

    result = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)
    return result


def process_frames(args, video_predictor, image_predictor, processor, grounding_model,
                   frame_names, device):
    """
    Process all frames with human detection and tracking
    """
    input_dir = args.input_dir
    output_dir = args.output_dir
    step = args.detection_interval

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Storage for visualization frames (frame_idx -> frame_image)
    vis_frames = {} if args.save_visualization else None

    # Initialize video predictor state
    inference_state = video_predictor.init_state(
        video_path=input_dir,
        offload_video_to_cpu=True,
        async_loading_frames=True
    )

    sam2_masks = MaskDictionaryModel()
    objects_count = 0

    # Get image dimensions from first frame
    first_image = Image.open(os.path.join(input_dir, frame_names[0]))
    img_width, img_height = first_image.size

    print(f"Processing {len(frame_names)} frames...")
    print(f"Image size: {img_width}x{img_height}")
    print(f"Detection interval: every {step} frames")

    # Process frames in chunks
    for start_frame_idx in tqdm(range(0, len(frame_names), step), desc="Processing chunks"):
        img_path = os.path.join(input_dir, frame_names[start_frame_idx])
        image = Image.open(img_path)
        image_base_name = os.path.splitext(frame_names[start_frame_idx])[0]

        mask_dict = MaskDictionaryModel(
            promote_type="mask",
            mask_name=f"mask_{image_base_name}.npy"
        )

        # Detect humans in current frame
        boxes, labels = detect_humans(
            image, processor, grounding_model, device,
            args.box_threshold, args.text_threshold
        )

        if boxes.shape[0] > 0:
            # Get segmentation masks
            masks, scores = get_masks_from_boxes(image_predictor, image, boxes.cpu().numpy())

            if masks is not None:
                # Add to mask dictionary
                mask_dict.add_new_frame_annotation(
                    mask_list=torch.tensor(masks).to(device),
                    box_list=torch.tensor(boxes.cpu().numpy()),
                    label_list=labels
                )

                # Update masks with tracking (match with existing objects)
                objects_count = mask_dict.update_masks(
                    tracking_annotation_dict=sam2_masks,
                    iou_threshold=args.iou_threshold,
                    objects_count=objects_count
                )
        else:
            # No detections, use previous masks
            mask_dict = sam2_masks

        # Handle case with no detections
        if len(mask_dict.labels) == 0:
            # Save empty masks for this chunk
            end_idx = min(start_frame_idx + step, len(frame_names))
            for frame_idx in range(start_frame_idx, end_idx):
                frame_base_name = os.path.splitext(frame_names[frame_idx])[0]
                output_path = os.path.join(output_dir, f"{frame_base_name}.png")
                # Save white image (no humans)
                empty_mask = np.ones((img_height, img_width), dtype=np.uint8) * 255
                cv2.imwrite(output_path, empty_mask)

                if args.save_visualization:
                    original = cv2.imread(os.path.join(input_dir, frame_names[frame_idx]))
                    vis_frames[frame_idx] = original
            continue

        # Reset video predictor and add masks
        video_predictor.reset_state(inference_state)

        for object_id, object_info in mask_dict.labels.items():
            video_predictor.add_new_mask(
                inference_state,
                start_frame_idx,
                object_id,
                object_info.mask,
            )

        # Propagate tracking
        video_segments = {}
        for out_frame_idx, out_obj_ids, out_mask_logits in video_predictor.propagate_in_video(
            inference_state,
            max_frame_num_to_track=step,
            start_frame_idx=start_frame_idx
        ):
            frame_masks = MaskDictionaryModel()

            for i, out_obj_id in enumerate(out_obj_ids):
                out_mask = (out_mask_logits[i] > 0.0)
                object_info = ObjectInfo(
                    instance_id=out_obj_id,
                    mask=out_mask[0],
                    class_name=mask_dict.get_target_class_name(out_obj_id)
                )
                object_info.update_box()
                frame_masks.labels[out_obj_id] = object_info

                frame_masks.mask_height = out_mask.shape[-2]
                frame_masks.mask_width = out_mask.shape[-1]

            video_segments[out_frame_idx] = frame_masks
            sam2_masks = copy.deepcopy(frame_masks)

        # Save masks for this chunk
        for frame_idx, frame_masks_info in video_segments.items():
            frame_base_name = os.path.splitext(frame_names[frame_idx])[0]
            output_path = os.path.join(output_dir, f"{frame_base_name}.png")

            save_binary_mask(
                frame_masks_info.labels,
                output_path,
                frame_masks_info.mask_height,
                frame_masks_info.mask_width
            )

            if args.save_visualization:
                vis_frame = create_visualization_frame(
                    os.path.join(input_dir, frame_names[frame_idx]),
                    frame_masks_info.labels
                )
                vis_frames[frame_idx] = vis_frame

    # Create visualization video if requested
    if args.save_visualization and len(vis_frames) > 0:
        video_path = os.path.join(output_dir, "visualization.mp4")

        # Get dimensions from first frame
        first_frame = vis_frames[min(vis_frames.keys())]
        height, width = first_frame.shape[:2]

        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(video_path, fourcc, args.video_fps, (width, height))

        print(f"Creating visualization video with {len(vis_frames)} frames...")
        for frame_idx in tqdm(sorted(vis_frames.keys()), desc="Writing video"):
            video_writer.write(vis_frames[frame_idx])

        video_writer.release()
        print(f"Visualization video saved to: {video_path}")

    print(f"\nProcessing complete!")
    print(f"Total unique humans tracked: {objects_count}")
    print(f"Output masks saved to: {output_dir}")


def main():
    args = parse_args()

    # Validate input directory
    if not os.path.isdir(args.input_dir):
        raise ValueError(f"Input directory does not exist: {args.input_dir}")

    # Setup environment
    device = setup_environment()
    print(f"Using device: {device}")

    # Load models
    video_predictor, image_predictor, processor, grounding_model = load_models(args, device)

    # Get frame names
    frame_names = get_frame_names(args.input_dir)
    if len(frame_names) == 0:
        raise ValueError(f"No valid image files found in: {args.input_dir}")

    print(f"Found {len(frame_names)} frames")

    # Process frames
    process_frames(
        args, video_predictor, image_predictor, processor, grounding_model,
        frame_names, device
    )


if __name__ == "__main__":
    main()
