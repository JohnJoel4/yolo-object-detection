import os
import time

import spaces  # Import before torch for Hugging Face ZeroGPU compatibility.
import gradio as gr
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from ultralytics import YOLO


MODEL_REPO = "Ultralytics/YOLOv8"
MODEL_FILE = "yolov8n.pt"
MAX_IMAGE_PIXELS = 16_000_000
MAX_IMAGE_SIDE = 6000

WEIGHTS_PATH = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
MODEL = YOLO(WEIGHTS_PATH)

# ZeroGPU registers and offloads the model when it is moved to CUDA at startup.
# The scheduler attaches the real GPU only while a decorated handler is running.
MODEL.to("cuda" if torch.cuda.is_available() else "cpu")

DEVICE_LABEL = (
    "Hugging Face ZeroGPU"
    if os.environ.get("SPACES_ZERO_GPU")
    else ("CUDA GPU" if torch.cuda.is_available() else "CPU")
)

COLUMNS = ["Class", "Confidence", "X1", "Y1", "X2", "Y2"]

SAMPLE_IMAGES = [
    ("examples/bus.jpg", "Bus & pedestrians"),
    ("examples/zidane.jpg", "Football sideline"),
    ("examples/boats.jpg", "Harbor boats"),
    ("examples/airport.jpg", "Airport aircraft"),
]


def validate_image(image: Image.Image) -> Image.Image:
    """Reject oversized images before running model inference."""
    if image is None:
        raise gr.Error("Choose an image first.")

    image = image.convert("RGB")
    width, height = image.size

    if width > MAX_IMAGE_SIDE or height > MAX_IMAGE_SIDE:
        raise gr.Error(
            f"Image dimensions are too large ({width}×{height}). "
            f"Each side must be {MAX_IMAGE_SIDE}px or less."
        )

    pixel_count = width * height
    if pixel_count > MAX_IMAGE_PIXELS:
        raise gr.Error(
            f"This image has {pixel_count:,} pixels. "
            f"The maximum supported size is {MAX_IMAGE_PIXELS:,} pixels (16 megapixels)."
        )

    return image


def _predict(image: Image.Image, confidence: float, iou_threshold: float):
    """Run the shared YOLO inference implementation."""
    image = validate_image(image)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()
    prediction = MODEL.predict(
        source=image,
        conf=float(confidence),
        iou=float(iou_threshold),
        verbose=False,
    )[0]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000

    annotated_bgr = prediction.plot()
    annotated_image = Image.fromarray(annotated_bgr[:, :, ::-1].copy())

    rows = []
    for box in prediction.boxes:
        x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
        class_id = int(box.cls[0])
        score = float(box.conf[0])
        rows.append({
            "Class": MODEL.names[class_id],
            "Confidence": round(score, 4),
            "X1": round(x1, 1),
            "Y1": round(y1, 1),
            "X2": round(x2, 1),
            "Y2": round(y2, 1),
        })

    detections = pd.DataFrame(rows, columns=COLUMNS)
    summary = (
        f"**{len(rows)} objects detected** &nbsp;·&nbsp; "
        f"{elapsed_ms:.1f} ms &nbsp;·&nbsp; {DEVICE_LABEL}"
    )
    if not rows:
        summary = (
            f"**No objects detected at this setting** &nbsp;·&nbsp; {elapsed_ms:.1f} ms. "
            "Try another image or adjust the confidence threshold."
        )

    return annotated_image, detections, summary


def select_sample(evt: gr.SelectData):
    """Extract the gallery index in the web process; do not pickle SelectData into ZeroGPU."""
    index = evt.index
    if isinstance(index, (tuple, list)):
        index = index[0]
    if index is None or not 0 <= int(index) < len(SAMPLE_IMAGES):
        return None
    return int(index)


@spaces.GPU(duration=15)
def detect_sample(index: float, confidence: float, iou_threshold: float):
    """Run inference on a selected built-in sample image."""
    if index is None:
        raise gr.Error("Choose a sample image.")
    sample_index = int(index)
    if not 0 <= sample_index < len(SAMPLE_IMAGES):
        raise gr.Error("Invalid sample selection.")

    image_path, _label = SAMPLE_IMAGES[sample_index]
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")

    annotated, detections, summary = _predict(image, confidence, iou_threshold)
    return image, image, annotated, detections, summary


@spaces.GPU(duration=15)
def detect_upload(image: Image.Image, confidence: float, iou_threshold: float):
    """Run inference automatically when a user uploads or captures an image."""
    if image is None:
        return None, None, pd.DataFrame(columns=COLUMNS), "Choose an image to begin."

    image = validate_image(image)
    annotated, detections, summary = _predict(image, confidence, iou_threshold)
    return image, annotated, detections, summary


@spaces.GPU(duration=15)
def rerun_with_settings(image: Image.Image, confidence: float, iou_threshold: float):
    """Re-run inference after an advanced setting changes."""
    if image is None:
        return None, pd.DataFrame(columns=COLUMNS), "Choose an image to begin."

    image = validate_image(image)
    annotated, detections, summary = _predict(image, confidence, iou_threshold)
    return annotated, detections, summary


CSS = """
.gradio-container {
  max-width: 1240px !important;
  margin: 0 auto !important;
}
#page-shell {
  max-width: 1160px;
  margin: 0 auto;
  padding: 22px 24px 32px;
}
#hero h1 {
  font-size: clamp(1.65rem, 2.8vw, 2.15rem);
  letter-spacing: -0.035em;
  margin-bottom: 0.2rem;
}
#hero p {
  color: var(--body-text-color-subdued);
  font-size: 0.96rem;
}
#scope-note {
  color: var(--body-text-color-subdued);
  font-size: 0.84rem;
  margin: 0 0 10px 0;
}
#sample-gallery {
  border: 0;
  padding: 0;
  background: transparent;
}
#sample-gallery img {
  border-radius: 10px !important;
}
#sample-gallery .caption {
  font-size: 0.82rem !important;
  font-weight: 600 !important;
}
#input-panel, #result-panel {
  border: 1px solid var(--border-color-primary);
  border-radius: 14px;
  padding: 12px;
  background: var(--block-background-fill);
}
#result-status {
  color: var(--body-text-color-subdued);
  font-size: 0.88rem;
}
@media (max-width: 720px) {
  #page-shell {
    padding: 14px 10px 24px;
  }
}
"""


with gr.Blocks(
    theme=gr.themes.Soft(),
    css=CSS,
    title="YOLOv8 Object Detection",
    delete_cache=(3600, 3600),
) as demo:
    with gr.Column(elem_id="page-shell"):
        gr.Markdown(
            """
            # 🔎 YOLOv8 — Object Detection

            Choose a sample or upload an image. **Detection runs automatically.**
            """,
            elem_id="hero",
        )
        gr.Markdown(
            "Pretrained YOLOv8 Nano · 80 COCO classes · "
            "[Model limitations and details](https://huggingface.co/spaces/JohnJoelMota/yolo-object-detection#model-limitations)",
            elem_id="scope-note",
        )

        current_image = gr.State(value=None)
        sample_index = gr.Number(value=None, visible=False, precision=0, label="sample_index")

        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=300):
                gr.Markdown("**Choose a sample image**")
                sample_gallery = gr.Gallery(
                    value=SAMPLE_IMAGES,
                    label=None,
                    show_label=False,
                    columns=4,
                    rows=1,
                    height=132,
                    object_fit="cover",
                    allow_preview=False,
                    interactive=False,
                    elem_id="sample-gallery",
                )

                with gr.Group(elem_id="input-panel"):
                    gr.Markdown("**Or upload your own**")
                    input_image = gr.Image(
                        type="pil",
                        label=None,
                        show_label=False,
                        sources=["upload", "webcam"],
                        height=230,
                    )

                with gr.Accordion("Advanced settings", open=False):
                    confidence = gr.Slider(
                        minimum=0.05,
                        maximum=0.95,
                        value=0.25,
                        step=0.05,
                        label="Confidence threshold",
                    )
                    iou_threshold = gr.Slider(
                        minimum=0.10,
                        maximum=0.90,
                        value=0.70,
                        step=0.05,
                        label="NMS IoU threshold",
                    )

            with gr.Column(scale=1, min_width=300):
                with gr.Group(elem_id="result-panel"):
                    gr.Markdown("**Detection result**")
                    output_image = gr.Image(
                        type="pil",
                        label=None,
                        show_label=False,
                        height=390,
                    )
                    status = gr.Markdown(
                        "Select any sample or upload an image to see the result here.",
                        elem_id="result-status",
                    )

                with gr.Accordion("View detected objects and coordinates", open=False):
                    output_table = gr.Dataframe(
                        headers=COLUMNS,
                        datatype=["str", "number", "number", "number", "number", "number"],
                        label=None,
                        show_label=False,
                        interactive=False,
                        wrap=True,
                        max_height=260,
                    )

        # Extract the gallery index in the main process; the GPU worker receives only a number.
        sample_gallery.select(
            fn=select_sample,
            inputs=None,
            outputs=sample_index,
            show_progress="hidden",
            api_visibility="private",
        )
        sample_index.change(
            fn=detect_sample,
            inputs=[sample_index, confidence, iou_threshold],
            outputs=[input_image, current_image, output_image, output_table, status],
            show_progress="minimal",
            concurrency_limit=1,
            concurrency_id="yolo-inference",
            api_visibility="private",
        )

        input_image.input(
            fn=detect_upload,
            inputs=[input_image, confidence, iou_threshold],
            outputs=[current_image, output_image, output_table, status],
            show_progress="minimal",
            concurrency_limit=1,
            concurrency_id="yolo-inference",
            api_visibility="private",
        )

        confidence.release(
            fn=rerun_with_settings,
            inputs=[current_image, confidence, iou_threshold],
            outputs=[output_image, output_table, status],
            show_progress="hidden",
            concurrency_limit=1,
            concurrency_id="yolo-inference",
            api_visibility="private",
        )
        iou_threshold.release(
            fn=rerun_with_settings,
            inputs=[current_image, confidence, iou_threshold],
            outputs=[output_image, output_table, status],
            show_progress="hidden",
            concurrency_limit=1,
            concurrency_id="yolo-inference",
            api_visibility="private",
        )

        gr.Markdown(
            "[GitHub source](https://github.com/JohnJoel4/yolo-object-detection) "
            "· [Experiment notebook](https://github.com/JohnJoel4/yolo-object-detection/blob/main/YOLO_Object_Detection.ipynb) "
            "· [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/)",
            elem_id="scope-note",
        )


if __name__ == "__main__":
    demo.queue(
        max_size=10,
        default_concurrency_limit=1,
        api_open=False,
    ).launch(
        max_file_size="8mb",
        theme=gr.themes.Soft(),
        css=CSS,
    )
