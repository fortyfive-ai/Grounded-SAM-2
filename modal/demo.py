#!/usr/bin/env python3
"""
Grounded SAM2 Interactive Segmentation Demo

This script provides both GUI and command-line interfaces for object detection
and segmentation using Grounded SAM2 via Modal.

Usage:
    # Launch GUI (default)
    python examples/demo.py

    # Launch GUI explicitly
    python examples/demo.py --gui

    # Command-line mode
    python examples/demo.py --image path/to/image.jpg --prompt "hand. bottle. cup."

GUI Features:
    - Drag & drop image files
    - Interactive prompt input
    - Adjustable detection thresholds
    - Real-time status updates
    - Automatic result visualization
"""
import base64
import cv2
import numpy as np
from pathlib import Path
from pydantic import BaseModel
import tkinter as tk
from tkinter import ttk, filedialog
from tkinterdnd2 import DND_FILES, TkinterDnD
import threading
from PIL import Image, ImageTk

import modal
from modal_sam2_inference import DetectionRequest
from params_proto import proto


def encode_image(image_path: str) -> str:
    """Encode an image file to base64 JPEG string."""
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Encode as JPEG
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    success, encoded = cv2.imencode('.jpg', img, encode_params)
    if not success:
        raise RuntimeError("Failed to encode image")

    return base64.b64encode(encoded.tobytes()).decode('utf-8')


def decode_mask(mask_base64: str) -> np.ndarray:
    """Decode base64 PNG mask to boolean numpy array."""
    mask_bytes = base64.b64decode(mask_base64)
    mask_array = np.frombuffer(mask_bytes, dtype=np.uint8)
    mask_img = cv2.imdecode(mask_array, cv2.IMREAD_GRAYSCALE)
    return mask_img > 0  # Convert to boolean


def visualize_masks(image_path: str, masks: list, labels: list, boxes: list, confidences: list) -> np.ndarray:
    """Create a visualization with colored masks overlaid on the image.

    Args:
        image_path: Path to the original image
        masks: List of boolean mask arrays
        labels: List of object labels
        boxes: List of bounding boxes [x1, y1, x2, y2]
        confidences: List of confidence scores

    Returns:
        Visualization image with colored masks and labels
    """
    # Read original image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    vis_img = img.copy()

    # Generate random colors for each object
    colors = []
    for i in range(len(masks)):
        np.random.seed(i)  # Use seed for consistent colors
        color = np.random.randint(0, 255, 3).tolist()
        colors.append(color)

    # Draw masks
    for mask, color in zip(masks, colors):
        # Create colored mask
        colored_mask = np.zeros_like(vis_img)
        for c in range(3):
            colored_mask[:, :, c][mask] = color[c]

        # Blend with original image
        vis_img = cv2.addWeighted(vis_img, 0.7, colored_mask, 0.3, 0)

    # Draw boxes and labels
    for i, (label, box, conf, color) in enumerate(zip(labels, boxes, confidences, colors)):
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])

        # Draw bounding box
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)

        # Draw label
        label_text = f"#{i+1} {label} {conf:.2f}"
        cv2.putText(
            vis_img,
            label_text,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )

    return vis_img


class SegmentationGUI:
    """GUI application for interactive object segmentation."""

    def __init__(self):
        self.root = TkinterDnD.Tk()
        self.root.title("Fortyfive Labs")
        self.root.geometry("600x500")

        self.image_path = None
        self.service = None
        self.setup_ui()

    def setup_ui(self):
        """Setup the GUI layout."""
        # Main container
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Title
        title = ttk.Label(main_frame, text="Interactive Segmentation",
                         font=('Helvetica', 16, 'bold'))
        title.grid(row=0, column=0, columnspan=2, pady=(0, 20))

        # Image drop zone
        drop_frame = ttk.LabelFrame(main_frame, text="1. Select Image", padding="10")
        drop_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))

        self.drop_label = ttk.Label(drop_frame,
                                    text="Drag & Drop Image Here",
                                    relief="solid",
                                    padding="40",
                                    font=('Helvetica', 11),
                                    background="#f0f0f0",
                                    anchor="center")
        self.drop_label.grid(row=0, column=0, sticky=(tk.W, tk.E))

        # Enable drag and drop
        self.drop_label.drop_target_register(DND_FILES)
        self.drop_label.dnd_bind('<<Drop>>', self.on_drop)
        self.drop_label.bind('<Button-1>', self.browse_file)

        # Prompt input
        prompt_frame = ttk.LabelFrame(main_frame, text="2. Enter Detection Prompt", padding="10")
        prompt_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))

        ttk.Label(prompt_frame, text="Prompt:").grid(
            row=0, column=0, sticky=tk.W, pady=(0, 5))

        self.prompt_entry = ttk.Entry(prompt_frame, width=50)
        self.prompt_entry.insert(0, "white keyboard.")
        self.prompt_entry.grid(row=1, column=0, sticky=(tk.W, tk.E))

        # Process button
        self.process_btn = ttk.Button(main_frame, text="3. Process Image",
                                      command=self.process_image, state="disabled")
        self.process_btn.grid(row=3, column=0, columnspan=2, pady=(10, 10))

        # Status/log area
        log_frame = ttk.LabelFrame(main_frame, text="Status", padding="10")
        log_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))

        self.log_text = tk.Text(log_frame, height=8, width=60, state='disabled', wrap=tk.WORD)
        self.log_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        scrollbar = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.log_text['yscrollcommand'] = scrollbar.set

        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(4, weight=1)
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        drop_frame.columnconfigure(0, weight=1)
        prompt_frame.columnconfigure(0, weight=1)

        self.log("Ready! Drag an image or click to browse.")

    def log(self, message):
        """Add a message to the log area."""
        self.log_text.configure(state='normal')
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state='disabled')
        self.root.update()

    def on_drop(self, event):
        """Handle file drop event."""
        # Get the dropped file path (remove {} if present)
        file_path = event.data.strip('{}')
        self.load_image(file_path)

    def browse_file(self, event=None):
        """Open file browser dialog."""
        file_path = filedialog.askopenfilename(
            title="Select Image File",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]
        )
        if file_path:
            self.load_image(file_path)

    def load_image(self, file_path):
        """Load and validate image file."""
        if not Path(file_path).exists():
            self.log(f"Error: File not found: {file_path}")
            return

        self.image_path = file_path
        self.drop_label.configure(text=f"✓ {Path(file_path).name}")
        self.process_btn.configure(state="normal")
        self.log(f"✓ Image loaded: {Path(file_path).name}")

    def process_image(self):
        """Process the image in a background thread."""
        if not self.image_path:
            self.log("Error: No image selected")
            return

        prompt = self.prompt_entry.get().strip()
        if not prompt:
            self.log("Error: Please enter a detection prompt")
            return

        # Disable button during processing
        self.process_btn.configure(state="disabled")
        self.log("\n" + "=" * 60)
        self.log("Starting segmentation...")

        # Run in background thread to keep UI responsive
        thread = threading.Thread(target=self._process_thread,
                                 args=(self.image_path, prompt))
        thread.daemon = True
        thread.start()

    def _process_thread(self, image_path, prompt):
        """Background thread for processing."""
        try:
            # Step 1: Connect to Modal
            self.log("[1/5] Connecting to Remote Service...")
            if self.service is None:
                GroundedSAM2ServiceCls = modal.Cls.from_name("grounded-sam2-inference", "GroundedSAM2Service")
                self.service = GroundedSAM2ServiceCls()
            self.log("      ✓ Connected to Server!")

            # Step 2: Encode image
            self.log("[2/5] Encoding image...")
            image_b64 = encode_image(image_path)
            self.log(f"      ✓ Image encoded ({len(image_b64) / 1024:.1f} KB)")

            # Step 3: Run inference
            self.log("[3/5] Running inference on Remote GPU...")
            request = DetectionRequest(
                frame_base64=image_b64,
                text_prompt=prompt,
                box_threshold=0.35,  # Default threshold
                text_threshold=0.25,  # Default threshold
            )

            result = self.service.detect_objects_first_frame.remote(request)
            self.log(f"      ✓ Detected {result.num_objects} objects: {result.labels}")

            if result.num_objects == 0:
                self.log("\n⚠️  No objects detected. Try adjusting the prompt or thresholds.")
                self.process_btn.configure(state="normal")
                return

            # Step 4: Create visualization
            self.log("[4/5] Creating visualization...")
            masks = [decode_mask(mask_b64) for mask_b64 in result.masks_base64]
            vis_img = visualize_masks(
                image_path,
                masks,
                result.labels,
                result.boxes,
                result.confidences
            )
            self.log("      ✓ Visualization created")

            # Step 5: Save and display
            self.log("[5/5] Saving output...")
            output_path = Path("outputs/demo_output.jpg")
            output_path.parent.mkdir(parents=True, exist_ok=True)

            vis_img_bgr = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_path), vis_img_bgr)
            self.log(f"      ✓ Saved to {output_path}")

            self.log("=" * 60)
            self.log("✓ SEGMENTATION COMPLETE!")
            self.log(f"\nDetected objects:")
            for i, (label, conf) in enumerate(zip(result.labels, result.confidences), 1):
                self.log(f"  #{i}: {label} (confidence: {conf:.2f})")

            # Display result
            self._display_result(vis_img_bgr, Path(image_path).name)

        except Exception as e:
            self.log(f"\n✗ Error: {str(e)}")
        finally:
            self.process_btn.configure(state="normal")

    def _display_result(self, image_bgr, title):
        """Display the result in a Tkinter window (thread-safe)."""
        # Schedule display on the main thread
        self.root.after(0, self._show_result_window, image_bgr, title)

    def _show_result_window(self, image_bgr, title):
        """Show result in a new Tkinter window (must run on main thread)."""
        try:
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

            # Convert to PIL Image
            pil_image = Image.fromarray(image_rgb)

            # Resize if too large
            max_width = 1200
            max_height = 900
            img_width, img_height = pil_image.size

            if img_width > max_width or img_height > max_height:
                ratio = min(max_width / img_width, max_height / img_height)
                new_width = int(img_width * ratio)
                new_height = int(img_height * ratio)
                pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)

            # Create new window
            result_window = tk.Toplevel(self.root)
            result_window.title(f"Result - {title}")

            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(pil_image)

            # Create label to display image
            label = tk.Label(result_window, image=photo)
            label.image = photo  # Keep a reference
            label.pack()

            # Add close button
            close_btn = ttk.Button(result_window, text="Close",
                                   command=result_window.destroy)
            close_btn.pack(pady=10)

        except Exception as e:
            self.log(f"✗ Error displaying result: {str(e)}")

    def run(self):
        """Start the GUI event loop."""
        self.root.mainloop()


@proto.cli
def main(
    image: str = None,  # Path to input image (optional in GUI mode)
    prompt: str = None,  # Text prompt for objects to detect (optional in GUI mode)
    output: str = "outputs/demo_output.jpg",  # Path to save output visualization
    box_threshold: float = 0.35,  # Box confidence threshold
    text_threshold: float = 0.25,  # Text confidence threshold
    no_display: bool = False,  # Don't display the result window
    gui: bool = False,  # Launch GUI mode
):
    # GUI mode
    if gui or (image is None and prompt is None):
        app = SegmentationGUI()
        app.run()
        return

    # Command-line mode - validate input
    if image is None:
        print("Error: --image argument is required (or use --gui for GUI mode)")
        return

    if not Path(image).exists():
        print(f"Error: Image file not found: {image}")
        return

    if prompt is None:
        prompt = "hand. bottle."

    # Step 1: Connect to Modal service
    print("[1/5] Connecting to Remote Service...")
    try:
        # Connect to the deployed Modal service
        GroundedSAM2ServiceCls = modal.Cls.from_name("grounded-sam2-inference", "GroundedSAM2Service")
        service = GroundedSAM2ServiceCls()
        print("      ✓ Connected to Server!")
    except Exception as e:
        print(f"      ✗ Failed to connect to Server: {e}")
        print("\nMake sure the Server service is deployed:")
        return

    # Step 2: Encode image
    print("[2/5] Encoding image...")
    try:
        image_b64 = encode_image(image)
        print(f"      ✓ Image encoded ({len(image_b64) / 1024:.1f} KB)")
    except Exception as e:
        print(f"      ✗ Failed to encode image: {e}")
        return

    # Step 3: Send to Modal for inference
    print("[3/5] Running inference on Remote GPU...")
    try:
        request = DetectionRequest(
            frame_base64=image_b64,
            text_prompt=prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )

        result = service.detect_objects_first_frame.remote(request)
        print(f"      ✓ Detected {result.num_objects} objects: {result.labels}")
    except Exception as e:
        print(f"      ✗ Inference failed: {e}")
        return

    if result.num_objects == 0:
        print("\n⚠️  No objects detected. Try adjusting the prompt or thresholds.")
        return

    # Step 4: Decode masks and create visualization
    print("[4/5] Creating visualization...")
    try:
        masks = [decode_mask(mask_b64) for mask_b64 in result.masks_base64]
        vis_img = visualize_masks(
            image,
            masks,
            result.labels,
            result.boxes,
            result.confidences
        )
        print(f"      ✓ Visualization created")
    except Exception as e:
        print(f"      ✗ Visualization failed: {e}")
        return

    # Step 5: Save output
    print("[5/5] Saving output...")
    try:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        vis_img_bgr = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path), vis_img_bgr)
        print(f"      ✓ Saved to {output_path}")
    except Exception as e:
        print(f"      ✗ Failed to save output: {e}")
        return

    print("=" * 80)
    print("✓ DEMO COMPLETE!")
    print(f"\nDetected objects:")
    for i, (label, conf) in enumerate(zip(result.labels, result.confidences), 1):
        print(f"  #{i}: {label} (confidence: {conf:.2f})")

    # Display result in a window
    if not no_display:
        # Create a window with the image name as title
        window_name = f"Segmentation Result - {Path(image).name}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        # Resize window to fit screen if image is too large
        screen_height = 1080  # Assume 1080p display
        img_height, img_width = vis_img_bgr.shape[:2]
        if img_height > screen_height * 0.8:
            scale = (screen_height * 0.8) / img_height
            new_width = int(img_width * scale)
            new_height = int(img_height * scale)
            cv2.resizeWindow(window_name, new_width, new_height)

        cv2.imshow(window_name, vis_img_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
