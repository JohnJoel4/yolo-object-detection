---
title: YOLOv8 Object Detection
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "6.33.0"
python_version: "3.10"
app_file: app.py
pinned: false
short_description: Interactive pretrained YOLOv8 object detection demo
models:
  - Ultralytics/YOLOv8
tags:
  - computer-vision
  - object-detection
  - ultralytics
  - yolov8
  - gradio
---

# YOLOv8 — Pretrained Object Detection

Upload an image and explore object detection with the pretrained Ultralytics YOLOv8 Nano model.

- **Beginner-friendly article:** [What Is YOLOv8 Nano?](https://www.johnmota.com/blogs/what-is-yolov8-nano)
- **Source and notebook:** [github.com/JohnJoel4/yolo-object-detection](https://github.com/JohnJoel4/yolo-object-detection)

## Resource and abuse safeguards

- Gradio rejects uploads larger than **8 MB**.
- Temporary Gradio upload/cache files older than **1 hour** are cleaned hourly.
- The app rejects images above **16 megapixels** or with either dimension above **6,000 pixels** before inference.
- All inference events share one concurrency group, so only **one inference runs at a time**.
- The Gradio queue holds at most **10 pending events**.
- Prediction event endpoints are marked private in the Gradio API schema, and the queue is configured not to expose direct unqueued API execution.
- Inference runs on CPU, so trying the demo does not use up a visitor's ZeroGPU quota.

These controls reduce accidental overload and basic scripted abuse. They are not a complete distributed per-IP rate limiter. A strict per-IP/per-user request cap across restarts or multiple workers requires a shared rate-limit store or an upstream gateway.

## Try it

1. Click any sample-image thumbnail. Detection runs automatically.
2. Or upload/capture your own image. Detection also runs automatically.
3. Open **Advanced settings** to adjust the confidence or NMS IoU threshold. The result refreshes when you release a slider.

The quick-start gallery uses two standard Ultralytics examples: a street scene with a bus and pedestrians, and two people in suits on a sideline. Harbor and airport aerial photos are kept out of the starter gallery: at the default threshold of 0.25 the model returns no detections on either, although boats and aircraft are clearly visible. They are useful as small-object, top-down-view test cases.

### What the samples return (confidence 0.25, NMS IoU 0.70)

| Image | Detections |
|---|---|
| Street | 6: one `bus` (0.87), four `person` (0.87, 0.85, 0.83, 0.26), one `stop sign` (0.26, actually a no-parking sign) |
| Sideline | 3: two `person` (0.84, 0.82), one `tie` (0.29) |

## What you can do

- Choose from two curated sample images, upload an image, or capture one from your webcam.
- View predicted object labels and bounding boxes.
- Adjust the confidence threshold.
- Adjust the Non-Maximum Suppression (NMS) IoU threshold.
- Inspect confidence scores and bounding-box coordinates.

## Model details

- **Hugging Face model:** [Ultralytics/YOLOv8](https://huggingface.co/Ultralytics/YOLOv8)
- **Checkpoint:** YOLOv8 Nano (yolov8n.pt)
- **Task:** Object detection
- **Label set:** 80 COCO categories
- **Library:** Ultralytics
- **Framework:** PyTorch
- **Training:** This demo uses pretrained weights. It does not train or fine-tune a model.

The app downloads yolov8n.pt from the upstream Hugging Face model repository using huggingface_hub, then loads it with the Ultralytics Python API. This is an inference demo, not a model trained by this project.

**Upstream model license:** The Ultralytics/YOLOv8 model page identifies the model repository as AGPL-3.0. Review the upstream license and Ultralytics licensing terms before redistributing or using the model in a commercial application.

## Hardware

Inference runs on CPU. YOLOv8 Nano is small enough for that, and it avoids the ZeroGPU run limit that blocked anonymous visitors after a few detections when each run requested a GPU. The Space can stay on ZeroGPU hardware: ZeroGPU refuses to start without a `spaces.GPU` function, so the app declares a placeholder that is never called.

## Try the experiment

1. Select the street or sideline sample. Detection starts automatically.
2. Upload your own image to run inference automatically.
3. Open Advanced settings to change the confidence and NMS IoU thresholds; the output refreshes when the slider is released.
4. Compare the detected classes, confidence scores, bounding boxes, and inference time.

Change one setting at a time so you can connect each parameter to the observed output. A single image is useful for learning the interface, but it is not enough to measure model accuracy.

## Important: what this model can and cannot detect

This checkpoint recognizes only the **80 object categories in the COCO label set**. It is not a general-purpose image understanding system and is not trained to label every visible object.

For example, **flags, buildings, skyscrapers, logos, and landmarks are not dedicated COCO detection classes**. The model may still detect supported objects in those scenes (such as people, cars, boats, or clocks), but it will not return a dedicated “flag” or “building” label.

Changing the confidence threshold only filters predictions among the supported classes. It cannot add new categories or make the model learn an unsupported object. For open-vocabulary detection with custom text prompts, see [Ultralytics YOLO-World](https://docs.ultralytics.com/models/yolo-world/).

See the [full COCO class list](https://docs.ultralytics.com/datasets/detect/coco).

## Other limitations

- Confidence scores are not guaranteed calibrated probabilities.
- Image quality, object size, occlusion, lighting, camera angle, and domain shift can affect results.
- This interactive demo is not a substitute for evaluating a model on representative, labeled data before using it in a consequential application.

## References

- [Ultralytics/YOLOv8 on Hugging Face](https://huggingface.co/Ultralytics/YOLOv8)
- [Ultralytics YOLOv8 documentation](https://docs.ultralytics.com/models/yolov8/)
- [Ultralytics YOLO architecture guide](https://docs.ultralytics.com/guides/yolo-architecture/)
- [COCO dataset](https://cocodataset.org/)
