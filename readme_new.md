# Hot Heel Detector — EAF Depth Analysis

A Streamlit web app for detecting **Hot Heel** objects in Electric Arc Furnace (EAF) imagery and video, and estimating their metric depth using fine-tuned monocular depth models.

---

## About the Project

In Electric Arc Furnace steelmaking, the **hot heel** is the residual molten steel left in the furnace between heats. Accurately measuring its depth is operationally critical: too little heel risks electrode damage and arc instability; too much wastes energy and material. Traditional measurement methods are either manual, indirect, or require specialised sensors near extreme heat.

This project addresses that with a fully vision-based pipeline. A fine-tuned YOLO model detects the hot heel region from EAF camera footage; one or more fine-tuned monocular depth networks then estimate metric depth from a single image. The result is a non-contact, real-time depth estimate that can be overlaid on live or recorded video and exported for further analysis.

The app is structured as a three-step Streamlit workflow — upload, configure, results — with support for single images, batch image sets, and full video clips. All depth models are trained on domain-specific EAF imagery from the Nordost dataset to close the distribution gap between general-purpose pre-training and the harsh visual conditions inside an EAF.

---

## Models

### Detection — YOLO (Hot Heel)

| Property | Detail |
|---|---|
| Architecture | YOLO26n (Ultralytics) |
| Initialisation | COCO-pretrained `yolo26n.pt` weights (`pretrained: true`) |
| Training | 100 epochs, fine-tuned on EAF hot-heel imagery |
| Task | Object detection → bounding boxes around hot-heel regions |
| Selection strategy | Among all detected hot-heel boxes, the one whose **horizontal** centre is closest to a reference x-position. The reference is the centre of the detected `furnace_top` box when one is present, and falls back to the image horizontal midpoint otherwise |
| Confidence | User-configurable threshold (default 50 %) |

**Training results (100 epochs):**

![YOLO26n training results](assets/yolo26n_training_results.png)

**Model comparison on EAF hot-heel detection:**

| Model | Precision | Recall | F1 | mAP@50 |
|---|---|---|---|---|
| RF-DETR | 72.4 % | 48.0 % | 57.7 % | 69.7 % |
| YOLOv12n | 79.4 % | 74.3 % | 76.8 % | 74.6 % |
| **YOLO26n (ours)** | **77.1 %** | **79.7 %** | **78.4 %** | **81.4 %** |

![Model comparison chart](assets/model_comparison.png)

---

### Depth Estimation

Three depth models are supported and can be run simultaneously. All three are **metric depth** estimators (output in metres) fine-tuned on the same EAF dataset.

#### DA2 — Depth Anything V2

| Property | Detail |
|---|---|
| Base architecture | Vision Transformer (ViT-L encoder + DPT head) |
| Pre-training | Large-scale monocular depth pre-training (Depth Anything V2) |
| Fine-tune | Supervised metric depth on EAF / Nordost imagery |
| HF integration | Loaded via `AutoModelForDepthEstimation` (Hugging Face Transformers) |
| Strengths | Strong generalisation, well-tested DPT head, broad community support |
| Limitations | Single-image only; no multi-view geometry reasoning |

#### DA3 — Depth Anything 3

| Property | Detail |
|---|---|
| Base architecture | Single plain transformer (DINO encoder) with a unified depth-ray representation |
| Pre-training | Depth Anything 3 ([arXiv:2511.10647](https://arxiv.org/abs/2511.10647)) |
| Fine-tune | Supervised metric depth on EAF / Nordost imagery |
| Integration | Local source copy (`models/Depth-Anything-3/`, falling back to `models/Depth-Anything-3-main/`) via `DepthAnything3` API |
| Strengths | Improved scene understanding and boundary sharpness; supports multi-view and pose-conditioned modes |
| Limitations | Heavier than DA2; multi-view capability unused in the single-frame mode this app runs |

#### ZOE — ZoeDepth

| Property | Detail |
|---|---|
| Base architecture | MiDaS backbone + metric bin head (ZoeD_N) |
| Pre-training | NYUv2 / KITTI metric depth pre-training |
| Fine-tune | Supervised metric depth on EAF / Nordost imagery |
| Integration | Loaded via `torch.hub` (`isl-org/ZoeDepth`) |
| Strengths | Explicit metric-bin design gives reliable absolute scale; fast inference |
| Limitations | Older backbone; lower resolution features compared to ViT-based models |

Depth is predicted for the **full frame**; the detected bounding box is used afterwards to sample the resulting depth map. When multiple models are selected, depth at the hot-heel centre pixel is sampled from each and the **mean across all selected models** is reported as the final depth estimate.

---

## UI / UX Flow

```mermaid
flowchart TD
    A([User Opens App]) --> B

    subgraph S1 [Step 1 — Upload Media]
        B[Choose source]
        B --> C1[Upload Images\nJPG / PNG · single or batch]
        B --> C2[Upload Video\nMP4 / AVI]
        B --> C3[Webcam Capture]
    end

    C1 & C2 & C3 --> D

    subgraph S2 [Step 2 — Configure Models]
        D[Detection model\nYOLO · fixed]
        D --> E[Select depth models\nDA2  /  DA3  /  ZOE\none or more]
        E --> F[Set hardware target\nGPU  or  CPU]
        F --> G[Set confidence threshold\n0 – 100 %]
        G --> H{Video input?}
        H -->|Yes| I[Set time range & target FPS]
        H -->|No| J[Ready to run]
        I --> J
        J --> K[🚀 Run Inference]
    end

    K --> L

    subgraph S3 [Step 3 — View Results]
        L[Annotated output\nbounding box · per-model depth labels]
        L --> M[Depth metrics\ncenter depth · full-map min · max\nconsistency for first selected model]
        M --> N[Aggregate stats\nmean across models · device used · encoder]
        N --> O{Output type}
        O -->|Single image| P[PNG download]
        O -->|Batch images| Q[ZIP download\none PNG per image]
        O -->|Video| R[MP4 download]
        O -->|Image mode| T[Depth-distribution histogram\nper-model overlaid]
        O -->|Video mode| U[Depth-over-time line chart\nper-model traces]
    end
```

---

## Pipeline Methodology

```mermaid
flowchart TD
    A([Input — Image or Video]) --> B{Media type}
    B -->|Image / batch| C[Decode BGR frame]
    B -->|Video| D[Seek to frame timestamp\nat target FPS sampling rate]
    D --> C

    C --> E

    subgraph DET [Hot-Heel Detection]
        E[YOLO Inference\nFine-tuned · 100 epochs\nConfidence threshold applied]
        E --> F{Any hot-heel\nboxes found?}
        F -->|No| Z1([No detection — frame skipped])
        F -->|Yes| G[All candidate bounding boxes]
        G --> H[Select centermost box\nhorizontal distance from box-centre\nto furnace top centre\nfallback: image midpoint]
        H --> I[Bounding box coords\nx1 y1 x2 y2\nCentre pixel  cx  cy]
    end

    I --> J

    subgraph PRE [Preprocessing — full frame, not cropped]
        J[Resize to square input size\naspect ratio not preserved\nImageNet mean · std normalisation\nfloat32 tensor  1 × 3 × S × S\nsame pipeline for all depth models]
    end

    J --> K

    subgraph DEPTH [Metric Depth Estimation — runs for each selected model]
        K{Selected\ndepth models}
        K -->|DA2| L1[Depth Anything V2\nViT-L encoder\nDPT head\nHugging Face Transformers]
        K -->|DA3| L2[Depth Anything 3\nplain transformer · DINO encoder\ndepth-ray representation\nlocal source API]
        K -->|ZOE| L3[ZoeDepth\nMiDaS backbone\nmetric bin head ZoeD_N\ntorch.hub]
        L1 & L2 & L3 --> M[Metric depth map\nH × W float32  in metres\nBicubic-upsampled to original resolution]
    end

    M --> N

    subgraph AGG [Depth Sampling & Aggregation]
        N[Sample depth at single centre pixel  cx  cy\n→ per-model centre depth value]
        N --> O[Compute spatial consistency score\nCoefficient of Variation over ROI\nScore = 1 − min CV 1  ∈ 0–1\nfirst selected model only]
        O --> P[Aggregate across selected models\nmean centre depth\nmin · max over full depth map]
    end

    P --> Q

    subgraph OUT [Output Generation]
        Q[Annotate frame\nGreen bounding box\nPer-model colour-coded depth labels]
        Q --> R{Output mode}
        R -->|Image| S[Encode annotated PNG\nCollect per-image result dict]
        R -->|Video| T[Write annotated frames\nto MP4 via OpenCV VideoWriter]
        S --> V[Depth-distribution histogram\nPlotly · one trace per model\nall processed images overlaid]
        T --> W[Depth-over-time line chart\nPlotly · one trace per model\nx-axis = frame timestamp seconds]
        V & W --> X([Results Screen\nMetrics · Charts · Downloads])
    end
```

---

## Setup

> **Requires Python 3.13.** The venv and all pinned packages were built on Python 3.13.3.

**Step 1 — Confirm / switch to Python 3.13**

On Windows the `py` launcher selects the version:
```bash
# Start from here
py -3.13 --version
```

On macOS / Linux use `pyenv`:
```bash
pyenv install 3.13.3
pyenv local 3.13.3
python --version   # should print Python 3.13.3
```

**Step 2 — Create a virtual environment**

Windows:
```bash
py -3.13 -m venv venv
venv\Scripts\activate
```

macOS / Linux:
```bash
python3.13 -m venv venv
source venv/bin/activate
```

**Step 3 — Install app dependencies**

```bash
pip install -r requirements.txt
```

**Step 4 — Install ML model dependencies**

```bash
pip install -r models/requirements.txt
```

> Both requirement files must be installed. `requirements.txt` covers the Streamlit frontend; `models/requirements.txt` covers PyTorch, Ultralytics YOLO, Hugging Face Transformers, and OpenCV needed for inference.
>
> All packages are pinned to exact versions tested on Python 3.13.3. Installing on a different Python version may cause build failures (notably `pycolmap`, `torch`, and `opencv-python`).

---

## Run
# once everything is installed directly start from here
Activate the venv first if not already active:

Windows:
```bash
venv\Scripts\activate
```

macOS / Linux:
```bash
source venv/bin/activate
```

Then launch the app:
```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## Project Structure

```
eaf_webapp/
├── app.py                          # Entry point — page config, nav bar, screen routing
├── inference_runner.py             # Compatibility shim → re-exports inference/ public API
│
├── inference/                      # Inference package
│   ├── __init__.py                 # Public API: run_inference, run_multi_model_inference,
│   │                               #             get_video_metadata, run_video_inference,
│   │                               #             cuda_available
│   ├── constants.py                # Asset paths, colour maps, model-key mappings,
│   │                               # sys.path setup, depth_utils imports
│   ├── models.py                   # Model loading (_load_finetuned), Streamlit cache
│   │                               # (cached_yolo, cached_depth_model), predict_depth,
│   │                               # cuda_available
│   ├── helpers.py                  # extract_detection_confidence, depth_consistency
│   ├── image.py                    # run_inference (single model),
│   │                               # run_multi_model_inference (multi-model)
│   └── video.py                    # get_video_metadata, _process_frame_bgr,
│                                   # run_video_inference
│
├── ui/                             # Streamlit UI package
│   ├── __init__.py
│   ├── state.py                    # DEFAULTS, init_state, is_video, nav_to, start_over
│   ├── styles.py                   # Global CSS + inject_styles()
│   ├── components.py               # MODEL_COLORS_HEX, metric_row()
│   ├── upload_screen.py            # Step 1 — render()
│   ├── config_screen.py            # Step 2 — render() + inference dispatch
│   └── results_screen.py           # Step 3 — render() for video and image results
│
├── requirements.txt                # App dependencies (Streamlit, Pillow, Plotly)
│
└── models/
    ├── requirements.txt            # ML dependencies (PyTorch, YOLO, Transformers, cv2)
    ├── batch_inference_trained_depth.py   # Standalone CLI inference script
    │
    ├── training_depth/
    │   ├── helpers/
    │   │   ├── depth_utils.py      # Shared utilities (preprocessing, YOLO helpers)
    │   │   ├── dataset.py          # SparseDepthDataset — sparse GT depth + validity mask
    │   │   ├── losses.py           # MaskedSILogLoss, MaskedL1Loss
    │   │   └── training.py         # Training loop helpers
    │   ├── checkpoints_nordost/    # Fine-tuned Depth Anything V2 checkpoint (best.pt)
    │   ├── checkpoints_v3_nordost/ # Fine-tuned Depth Anything 3 checkpoint (best.pt)
    │   └── checkpoints_zoe_nordost/# Fine-tuned ZoeDepth checkpoint (best.pt)
    │
    ├── hotheel_yolo26_run_100epochs-2026/
    │   └── hotheel_yolo26_run_100epochs/
    │       ├── args.yaml           # Full YOLO training configuration
    │       └── weights/
    │           └── best.pt         # Fine-tuned YOLO hot-heel detection weights
    │
    ├── Depth-Anything-3-main/      # Depth Anything 3 source (local copy)
    │   └── src/depth_anything_3/   # DA3 API and model architecture
    │
    └── inference_results/          # Output directory for CLI batch inference
```

---

## Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Python / Streamlit |
| Detection | Ultralytics YOLO26n (fine-tuned, 100 epochs) |
| Depth Estimation | Depth Anything V2, Depth Anything 3, ZoeDepth (all fine-tuned on EAF imagery) |
| Vision | OpenCV, Pillow |
| ML | PyTorch, Hugging Face Transformers |
| Charts | Plotly |

---

## Project Updates

| Phase | Description | Status |
|-------|-------------|--------|
| **Phase 1** | Basic UI — three-screen Streamlit flow, step navigation, dark theme | ✅ Done |
| **Phase 2** | YOLO hot-heel detection with configurable confidence threshold | ✅ Done |
| **Phase 3** | Depth model integration — DA2 / DA3 / ZOE fine-tuned checkpoints, metric depth, progress bar, download | ✅ Done |
| **Phase 4** | Multiple simultaneous depth models with per-model comparison charts | ✅ Done |
| **Phase 5** | Video inference — frame-by-frame processing, time-range selection, depth-over-time line chart | ✅ Done |
| **Phase 6** | Code modularisation — `inference/` and `ui/` packages, compatibility shim | ✅ Done |
| **Phase 7** | Enhanced results — depth map overlay, export options, side-by-side comparison | 🔲 TBD |
