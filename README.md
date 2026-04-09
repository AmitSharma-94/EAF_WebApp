# Hot Heel Detector — EAF Depth Analysis

A Streamlit web app for detecting "Hot Heel" objects in Electric Arc Furnace imagery and estimating their metric depth using fine-tuned monocular depth models.

---

## Setup

**Step 1 — Install app dependencies**

```bash
pip install -r requirements.txt
```

**Step 2 — Install ML model dependencies**

```bash
pip install -r models/requirements.txt
```

> Both requirement files must be installed. `requirements.txt` covers the Streamlit frontend; `models/requirements.txt` covers PyTorch, Ultralytics YOLO, Hugging Face Transformers, and OpenCV needed for inference.

---

## Run

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## App Flow

1. **Upload Media** — Upload an image (JPG / PNG) or capture via webcam
2. **Configure Models** — Select depth model (DA2 / DA3 / ZOE), hardware target (GPU / CPU), and confidence threshold
3. **View Results** — See the annotated image with YOLO bounding box, metric depth at the hot-heel centre, detection confidence, depth consistency score, and inference timing

---

## Project Structure

```
eaf_webapp/
├── app.py                          # Main Streamlit application (3-screen UI)
├── inference_runner.py             # Model loading & inference pipeline (cached)
├── requirements.txt                # App dependencies (Streamlit, Pillow)
│
├── models/
│   ├── requirements.txt            # ML dependencies (PyTorch, YOLO, Transformers, cv2)
│   ├── batch_inference_trained_depth.py   # Standalone CLI inference script
│   │
│   ├── training_depth/
│   │   ├── helpers/
│   │   │   └── depth_utils.py      # Shared utilities (preprocessing, YOLO helpers, viz)
│   │   ├── checkpoints_nordost/    # Fine-tuned Depth Anything V2 checkpoint (best.pt)
│   │   ├── checkpoints_v3_nordost/ # Fine-tuned Depth Anything V3 checkpoint (best.pt)
│   │   └── checkpoints_zoe_nordost/# Fine-tuned ZoeDepth checkpoint (best.pt)
│   │
│   ├── hotheel_yolo26_run_100epochs-2026/
│   │   └── hotheel_yolo26_run_100epochs/
│   │       └── weights/
│   │           └── best.pt         # Fine-tuned YOLO hot-heel detection weights
│   │
│   ├── Depth-Anything-3-main/      # Depth Anything V3 source (local copy)
│   │   └── src/depth_anything_3/   # DA3 API and model architecture
│   │
│   └── inference_results/          # Output directory for CLI batch inference
│
└── venv/                           # Python virtual environment
```

---

## Project Updates

| Phase | Description | Status |
|-------|-------------|--------|
| **Phase 1** | Basic UI — three-screen Streamlit flow (upload → configure → results), step navigation, dark theme | ✅ Done |
| **Phase 2** | Detection Model Integration — YOLO hot-heel detection with configurable confidence threshold, real bounding boxes drawn on output | ✅ Done |
| **Phase 3** | Depth Model Integration — DA2 / DA3 / ZOE fine-tuned checkpoints, metric depth at hot-heel centre, depth range and spatial consistency score, live inference progress bar, download button | ✅ Done |
| **Phase 4** | Multiple Simultaneous Depth Models with comparison graphs | 🔲 TBD |
| **Phase 5** | Video Inference — frame-by-frame processing with video snippet range support | 🔲 TBD |
| **Phase 6** | Enhanced Results Page — depth map overlay, histogram, export options, side-by-side comparison | 🔲 TBD |

---

## Stack

- **Frontend** — Python / Streamlit
- **Detection** — Ultralytics YOLO (fine-tuned, 100 epochs)
- **Depth Estimation** — Depth Anything V2, Depth Anything V3, ZoeDepth (all fine-tuned on EAF imagery)
- **Vision** — OpenCV, Pillow
- **ML** — PyTorch, Hugging Face Transformers
