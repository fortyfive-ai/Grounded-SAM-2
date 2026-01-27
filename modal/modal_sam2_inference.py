#!/usr/bin/env python3
"""Modal app for Grounded-SAM-2 inference on remote GPUs.

This app provides an inference endpoint for object detection and video tracking
using Grounded-SAM-2 (Grounding DINO + SAM2) running on Modal's GPU infrastructure.
"""
from pathlib import Path
from typing import List
import modal
from pydantic import BaseModel

# Modal image configuration
SCRIPT_DIR = Path(__file__).parent.absolute()

# Model checkpoints URLs (for downloading)
SAM2_CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt"
GDINO_CHECKPOINT_URL = "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"

# Container directories
CACHE_DIR = "/cache"
CHECKPOINTS_DIR = "/checkpoints"
GDINO_CHECKPOINTS_DIR = "/gdino_checkpoints"

# Create Modal volumes for caching
cache_volume = modal.Volume.from_name("grounded-sam2-cache", create_if_missing=True)
checkpoints_volume = modal.Volume.from_name("grounded-sam2-checkpoints", create_if_missing=True)

# Build the container image with all dependencies
# Use NVIDIA CUDA devel image with CUDA toolkit for compiling CUDA extensions
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04",
        add_python="3.10"
    )
    .entrypoint([])  # Remove verbose logging
    .apt_install(
        "git",
        "wget",
        "build-essential",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "libxrender-dev",
        "libgomp1",
        "libgl1",
    )
    # Install Grounded-SAM-2 dependencies
    .pip_install(
        "transformers",
        "addict",
        "yapf",
        "timm",
        "numpy",
        "opencv-python-headless",
        "supervision>=0.22.0",
        "pycocotools",
        "pydantic",
        "fastapi",
    )
    # Clone SAM2 repository
    .run_commands(
        "cd /tmp && git clone https://github.com/facebookresearch/sam2.git",
    )
    # Install SAM2 (which will install torch/torchvision)
    .run_commands(
        "cd /tmp/sam2 && pip install -e .",
    )
    # Install pre-built groundingdino package from PyPI
    .pip_install("groundingdino-py")
)

app = modal.App("grounded-sam2-inference", image=image)


# Pydantic models for API requests and responses
class DetectionRequest(BaseModel):
    """Request model for object detection in first frame."""
    frame_base64: str
    text_prompt: str = "hand. object."
    box_threshold: float = 0.35
    text_threshold: float = 0.25


class DetectionResponse(BaseModel):
    """Response model for object detection."""
    num_objects: int
    labels: List[str]
    boxes: List[List[float]]  # [[x1, y1, x2, y2], ...]
    confidences: List[float]
    masks_base64: List[str]  # PNG-encoded masks


class VideoTrackingRequest(BaseModel):
    """Request model for video object tracking."""
    frames_base64: List[str]  # List of base64-encoded frame JPEGs
    text_prompt: str = "hand. object."
    box_threshold: float = 0.35
    text_threshold: float = 0.25


class FrameSegments(BaseModel):
    """Segments for a single frame."""
    frame_idx: int
    object_ids: List[int]
    masks_base64: List[str]  # PNG-encoded masks for each object


class VideoTrackingResponse(BaseModel):
    """Response model for video tracking."""
    num_objects: int
    labels: List[str]
    confidences: List[float]
    frame_segments: List[FrameSegments]


with image.imports():
    import io
    import base64
    import cv2
    import numpy as np
    import torch
    from torchvision.ops import box_convert

    # SAM2 imports
    from sam2.build_sam import build_sam2_video_predictor, build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    # Grounding DINO imports
    from groundingdino.util.inference import (
        load_model,
        predict,
        load_image as gdino_load_image,
    )

    from fastapi import FastAPI
    from fastapi.responses import JSONResponse


@app.cls(
    gpu="A100",
    volumes={
        CACHE_DIR: cache_volume,
        CHECKPOINTS_DIR: checkpoints_volume,
    },
    timeout=3600,
    scaledown_window=300,
)
class GroundedSAM2Service:
    """Service for Grounded-SAM-2 inference on Modal GPUs."""

    @modal.enter()
    def initialize_models(self):
        """Initialize models on container startup."""
        import urllib.request

        print("[Initializing Models on Modal GPU]")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  Using device: {device}")

        # Download checkpoints if not already present
        sam2_checkpoint = Path(CHECKPOINTS_DIR) / "sam2.1_hiera_large.pt"
        if not sam2_checkpoint.exists():
            print(f"  Downloading SAM2 checkpoint to {sam2_checkpoint}...")
            sam2_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(SAM2_CHECKPOINT_URL, sam2_checkpoint)
            checkpoints_volume.commit()

        gdino_checkpoint = Path(GDINO_CHECKPOINTS_DIR) / "groundingdino_swint_ogc.pth"
        if not gdino_checkpoint.exists():
            print(f"  Downloading Grounding DINO checkpoint to {gdino_checkpoint}...")
            gdino_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(GDINO_CHECKPOINT_URL, gdino_checkpoint)
            checkpoints_volume.commit()

        # Paths to config files - find the groundingdino package installation
        import groundingdino
        gdino_package_path = Path(groundingdino.__file__).parent
        gdino_config = str(gdino_package_path / "config" / "GroundingDINO_SwinT_OGC.py")

        # SAM2 config (relative path from sam2 package)
        sam2_config = "configs/sam2.1/sam2.1_hiera_l.yaml"

        # Build SAM2 video predictor
        print(f"  Loading SAM2 Video Predictor...")
        self.video_predictor = build_sam2_video_predictor(
            sam2_config,
            str(sam2_checkpoint),
            device=device
        )

        # Build SAM2 image predictor
        print(f"  Loading SAM2 Image Predictor...")
        sam2_image_model = build_sam2(sam2_config, str(sam2_checkpoint), device=device)
        self.image_predictor = SAM2ImagePredictor(sam2_image_model)

        # Build Grounding DINO model
        print(f"  Loading Grounding DINO...")
        self.grounding_model = load_model(
            model_config_path=gdino_config,
            model_checkpoint_path=str(gdino_checkpoint),
            device=device,
        )

        self.device = device

        # Enable GPU optimizations
        if device == "cuda":
            torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
            if torch.cuda.get_device_properties(0).major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True

        print("  Models initialized successfully!")

    def _decode_frame(self, frame_base64: str) -> np.ndarray:
        """Decode base64-encoded JPEG to RGB numpy array."""
        frame_bytes = base64.b64decode(frame_base64)
        frame_array = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame_bgr = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return frame_rgb

    def _encode_mask(self, mask: np.ndarray) -> str:
        """Encode boolean mask to base64-encoded PNG."""
        # Ensure mask is 2D by squeezing all singleton dimensions
        while mask.ndim > 2:
            mask = mask.squeeze()

        # If still not 2D after squeezing, there might be an issue
        if mask.ndim != 2:
            raise RuntimeError(f"Mask must be 2D after squeezing, got shape: {mask.shape}")

        # Convert boolean mask to uint8 image (0 or 255)
        mask_img = (mask.astype(np.uint8) * 255)

        # Encode as PNG
        encode_params = [cv2.IMWRITE_PNG_COMPRESSION, 1]
        result = cv2.imencode('.png', mask_img, encode_params)

        # cv2.imencode returns (success, encoded_array)
        if not result[0]:
            raise RuntimeError(f"Failed to encode mask to PNG. Mask shape: {mask_img.shape}, dtype: {mask_img.dtype}")

        # encoded_array is a numpy array with shape (n, 1), flatten and convert to bytes
        encoded_bytes = result[1].tobytes()
        return base64.b64encode(encoded_bytes).decode('utf-8')

    def _detect_objects_impl(
        self,
        request: DetectionRequest
    ) -> DetectionResponse:
        """Internal implementation of object detection.

        This is a helper method that can be called from other methods.
        """
        import time
        import tempfile

        start_time = time.time()
        print(f"[TIMING] Starting detect_objects_first_frame")

        # Decode frame
        decode_start = time.time()
        frame_rgb = self._decode_frame(request.frame_base64)
        h, w = frame_rgb.shape[:2]
        print(f"[TIMING] Frame decode took {time.time() - decode_start:.3f}s")

        # Save to temp file for Grounding DINO (it expects file path)
        io_start = time.time()
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(tmp.name, frame_bgr)
            tmp_path = tmp.name
        print(f"[TIMING] Temp file I/O took {time.time() - io_start:.3f}s")

        try:
            # Load image for Grounding DINO
            load_start = time.time()
            image_source, image_transformed = gdino_load_image(tmp_path)
            print(f"[TIMING] Image loading took {time.time() - load_start:.3f}s")

            # Run Grounding DINO
            gdino_start = time.time()
            print(f"[TIMING] Starting Grounding DINO inference...")
            boxes, confidences, labels = predict(
                model=self.grounding_model,
                image=image_transformed,
                caption=request.text_prompt,
                box_threshold=request.box_threshold,
                text_threshold=request.text_threshold,
                device=self.device,
            )
            print(f"[TIMING] Grounding DINO inference took {time.time() - gdino_start:.3f}s")

            # Check if we got detections
            if len(boxes) == 0:
                print(f"[TIMING] No detections found. Total time: {time.time() - start_time:.3f}s")
                return DetectionResponse(
                    num_objects=0,
                    labels=[],
                    boxes=[],
                    confidences=[],
                    masks_base64=[],
                )

            # Convert boxes from cxcywh to xyxy format
            convert_start = time.time()
            boxes = boxes * torch.Tensor([w, h, w, h])
            input_boxes = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy()
            print(f"[TIMING] Box conversion took {time.time() - convert_start:.3f}s")

            # Generate masks with SAM2
            sam2_start = time.time()
            print(f"[TIMING] Starting SAM2 mask generation for {len(input_boxes)} objects...")
            self.image_predictor.set_image(image_source)
            masks, scores, logits = self.image_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_boxes,
                multimask_output=False,
            )
            print(f"[TIMING] SAM2 mask generation took {time.time() - sam2_start:.3f}s")

            # Process masks
            process_start = time.time()
            if masks.ndim == 4:
                masks = masks.squeeze(1)

            # Encode masks to base64
            encode_start = time.time()
            masks_base64 = [self._encode_mask(mask) for mask in masks]
            print(f"[TIMING] Mask encoding took {time.time() - encode_start:.3f}s")
            print(f"[TIMING] Mask processing took {time.time() - process_start:.3f}s")

            print(f"[TIMING] Total detection time: {time.time() - start_time:.3f}s")
            return DetectionResponse(
                num_objects=len(labels),
                labels=labels,
                boxes=input_boxes.tolist(),
                confidences=confidences.numpy().tolist(),
                masks_base64=masks_base64,
            )

        finally:
            # Clean up temp file
            cleanup_start = time.time()
            Path(tmp_path).unlink(missing_ok=True)
            print(f"[TIMING] Cleanup took {time.time() - cleanup_start:.3f}s")

    @modal.method()
    def detect_objects_first_frame(
        self,
        request: DetectionRequest
    ) -> DetectionResponse:
        """Detect objects in a single frame using Grounding DINO + SAM2.

        Args:
            request: Detection request with frame and parameters

        Returns:
            Detection results with masks, boxes, labels, and confidences
        """
        return self._detect_objects_impl(request)

    @modal.method()
    def track_objects_in_video(
        self,
        request: VideoTrackingRequest,
    ) -> VideoTrackingResponse:
        """Track objects through a video sequence.

        Args:
            request: Video tracking request with frames and parameters

        Returns:
            Tracking results with per-frame masks and object IDs
        """
        import tempfile
        import shutil
        import time

        video_start = time.time()
        print(f"\n[TIMING VIDEO] Starting track_objects_in_video")
        print(f"[TIMING VIDEO] Received {len(request.frames_base64)} frames")

        # Create temp directory for frames
        temp_dir = tempfile.mkdtemp()

        try:
            # Decode and save frames
            decode_start = time.time()
            frame_paths = []
            for i, frame_b64 in enumerate(request.frames_base64):
                frame_rgb = self._decode_frame(frame_b64)
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

                frame_path = Path(temp_dir) / f"{i:05d}.jpg"
                cv2.imwrite(str(frame_path), frame_bgr)
                frame_paths.append(frame_path)
            print(f"[TIMING VIDEO] Frame decoding/saving took {time.time() - decode_start:.3f}s")

            # Initialize video predictor with frames
            init_start = time.time()
            inference_state = self.video_predictor.init_state(video_path=temp_dir)
            print(f"[TIMING VIDEO] Video predictor init took {time.time() - init_start:.3f}s")

            # Detect objects in first frame
            detection_start = time.time()
            first_frame_b64 = request.frames_base64[0]
            detection_result = self._detect_objects_impl(
                DetectionRequest(
                    frame_base64=first_frame_b64,
                    text_prompt=request.text_prompt,
                    box_threshold=request.box_threshold,
                    text_threshold=request.text_threshold,
                )
            )
            print(f"[TIMING VIDEO] First frame detection took {time.time() - detection_start:.3f}s")

            if detection_result.num_objects == 0:
                print(f"[TIMING VIDEO] No objects detected. Total time: {time.time() - video_start:.3f}s")
                return VideoTrackingResponse(
                    num_objects=0,
                    labels=[],
                    confidences=[],
                    frame_segments=[],
                )

            # Register objects with video predictor
            register_start = time.time()
            for obj_idx, box in enumerate(detection_result.boxes, start=1):
                self.video_predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=0,
                    obj_id=obj_idx,
                    box=box,
                )
            print(f"[TIMING VIDEO] Object registration took {time.time() - register_start:.3f}s")

            # Propagate through video
            propagate_start = time.time()
            print(f"[TIMING VIDEO] Starting video propagation for {detection_result.num_objects} objects across {len(request.frames_base64)} frames...")
            video_segments = {}
            for out_frame_idx, out_obj_ids, out_mask_logits in self.video_predictor.propagate_in_video(inference_state):
                video_segments[out_frame_idx] = {
                    out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                    for i, out_obj_id in enumerate(out_obj_ids)
                }
            propagate_time = time.time() - propagate_start
            print(f"[TIMING VIDEO] Video propagation took {propagate_time:.3f}s ({len(request.frames_base64) / propagate_time:.1f} fps)")

            # Encode results
            encode_start = time.time()
            frame_segments = []
            for frame_idx in sorted(video_segments.keys()):
                segments = video_segments[frame_idx]
                masks_b64 = [
                    self._encode_mask(segments[obj_id])
                    for obj_id in sorted(segments.keys())
                ]
                frame_segments.append(FrameSegments(
                    frame_idx=frame_idx,
                    object_ids=sorted(segments.keys()),
                    masks_base64=masks_b64,
                ))
            print(f"[TIMING VIDEO] Result encoding took {time.time() - encode_start:.3f}s")

            total_time = time.time() - video_start
            print(f"[TIMING VIDEO] Total video tracking time: {total_time:.3f}s ({len(request.frames_base64) / total_time:.1f} fps)")

            return VideoTrackingResponse(
                num_objects=detection_result.num_objects,
                labels=detection_result.labels,
                confidences=detection_result.confidences,
                frame_segments=frame_segments,
            )

        finally:
            # Clean up temp directory
            cleanup_start = time.time()
            shutil.rmtree(temp_dir, ignore_errors=True)
            print(f"[TIMING VIDEO] Cleanup took {time.time() - cleanup_start:.3f}s")


@app.function(
    gpu="A100",
    volumes={
        CACHE_DIR: cache_volume,
        CHECKPOINTS_DIR: checkpoints_volume,
    },
    timeout=3600,
    scaledown_window=300,
)
@modal.asgi_app()
def web_app():
    """FastAPI web endpoint for HTTP-based inference."""
    fastapi_app = FastAPI(title="Grounded-SAM-2 Inference")
    service = GroundedSAM2Service()

    @fastapi_app.post("/segment", response_model=DetectionResponse)
    async def segment(request: DetectionRequest):
        """Detect and segment objects in a single image via HTTP."""
        result = service.detect_objects_first_frame.local(request)
        return result

    return fastapi_app


# Local entrypoint for testing
@app.local_entrypoint()
def test():
    """Test the service with a dummy frame."""
    import base64

    # Create a test frame (black image)
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    _, encoded = cv2.imencode('.jpg', test_frame)
    frame_b64 = base64.b64encode(encoded.tobytes()).decode('utf-8')

    # Test detection
    service = GroundedSAM2Service()
    request = DetectionRequest(
        frame_base64=frame_b64,
        text_prompt="hand. object.",
    )

    result = service.detect_objects_first_frame.remote(request)
    print(f"Detected {result.num_objects} objects")
    print(f"Labels: {result.labels}")
