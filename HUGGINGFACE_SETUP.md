# Hugging Face Space Setup

This repository keeps GitHub as the source of truth and mirrors only the `huggingface-space/` folder to the Hugging Face Space.

## 1. Create the Space

Open [Create a new Hugging Face Space](https://huggingface.co/new-space) and use:

- **Owner:** JohnJoelMota
- **Space name:** yolo-object-detection
- **SDK:** Gradio
- **Visibility:** Public (the demo and Space source code will be visible to everyone)

The expected Space URL is:

https://huggingface.co/spaces/JohnJoelMota/yolo-object-detection

Do not upload files manually; GitHub Actions will sync the app folder.

## 2. Choose compute

The demo runs inference on CPU, on either CPU or ZeroGPU Space hardware.

- If your account is eligible, select **ZeroGPU** in the Space hardware settings. Free personal accounts in good standing (verified email and account older than 30 days) can host up to two ZeroGPU Spaces. The app declares a placeholder `spaces.GPU` function so it can start on this hardware, but does not request a GPU for inference.
- If ZeroGPU is unavailable, CPU Basic may require a PRO/Team/Enterprise plan even though the hardware itself has no hourly cost. Check the plan shown in your account before selecting paid hardware.

See the [Spaces overview](https://huggingface.co/docs/hub/spaces-overview) and [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu).

## 3. Create a Hugging Face access token

Create a fine-grained access token with **write** permission for the Space repository:

https://huggingface.co/settings/tokens

Do not paste the token into source code, a notebook, or a chat message.

## 4. Add the token to GitHub Secrets

In the GitHub repository:

1. Open **Settings → Secrets and variables → Actions**.
2. Select **New repository secret**.
3. Set the name to `HF_TOKEN`.
4. Paste the Hugging Face access token as the value.
5. Save the secret.

## 5. Run the sync workflow

Open the repository's **Actions** tab, select **Sync Hugging Face Space**, and choose **Run workflow** on the `main` branch.

The workflow mirrors only `huggingface-space/` to the Space. Future pushes that change files in that folder automatically trigger a sync.

## 6. Verify the deployment

Open the Space URL and check that:

- The Space build completes.
- The Gradio interface loads.
- An uploaded image returns bounding boxes and a detections table.
- The confidence and NMS IoU sliders change the predictions.

The first build downloads the pretrained YOLOv8 Nano checkpoint from [Ultralytics/YOLOv8](https://huggingface.co/Ultralytics/YOLOv8). The model repository lists the upstream license as AGPL-3.0; review its terms before commercial use or redistribution.

## Repository structure

- `YOLO_Object_Detection.ipynb` — learning and experiment notebook.
- `huggingface-space/app.py` — interactive Gradio application.
- `huggingface-space/README.md` — Hugging Face Space card and documentation.
- `huggingface-space/requirements.txt` — Space dependencies.
- `.github/workflows/sync-to-hub.yml` — automatic GitHub-to-Hugging-Face sync.
