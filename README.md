# FreshVision AI – Intelligent Food Freshness Detection and Quality Inspection System

> **"Check Freshness. Ensure Quality."**

FreshVision AI is a modular, beginner-friendly B.Tech mini project built with **Python**, **TensorFlow/Keras (MobileNetV2 Transfer Learning)**, **Grad-CAM Explainable AI**, **Streamlit**, **Pandas**, and **ReportLab**.

> **IMPORTANT NOTICE:** FreshVision AI is an image-based visual freshness screening prototype for educational and quality-triage demonstration. Visual predictions cannot detect invisible spoilage, pathogens, or chemical contamination, and **cannot establish whether food is safe to eat**.

---

## 1. System Architecture

```text
+--------------------------+
|   Uploaded JPG/PNG Image |
+------------+-------------+
             |
             v
+--------------------------+
| modules/preprocessing.py | -> Validate JPG/PNG, EXIF fix, blur/brightness checks,
|                          |    resize 224x224, normalize to [-1.0, 1.0]
+------------+-------------+
             |
             v
+--------------------------+
| models/freshness_model   | -> MobileNetV2 Transfer Learning CNN
+------------+-------------+
             |
     +-------+-----------------------------+
     |                                     |
     v                                     v
+--------------------------+    +--------------------------+
| modules/prediction.py    |    | modules/gradcam.py       |
| - Food identification    |    | - GradientTape on        |
| - FRESH / ROTTEN /       |    |   'out_relu' conv layer  |
|   UNCERTAIN status       |    | - Jet heatmap overlay    |
| - Confidence & OOD guard |    | - Plain-English summary  |
+------------+-------------+    +------------+-------------+
             |                               |
             +---------------+---------------+
                             |
             +---------------+---------------+
             |                               |
             v                               v
+--------------------------+    +--------------------------+
| modules/dashboard.py     |    | modules/report_generator |
| - Log to inspection CSV  |    | - Branded PDF (ReportLab)|
| - KPIs & Plotly charts   |    | - CSV exports (Pandas)   |
+--------------------------+    +--------------------------+
```

---

## 2. Project Directory Structure

```text
FreshVision_AI/
├── app.py                      # Main 7-page Streamlit application
├── prepare_dataset.py          # Dataset validation & train/validation/test splitter
├── train_model.py              # MobileNetV2 two-stage training & evaluation script
├── evaluate_model.py           # Standalone model evaluation script
├── requirements.txt            # Python dependencies
├── README.md                   # Complete documentation
├── models/                     # Saved model & real training/evaluation artifacts
├── dataset/
│   ├── train/
│   ├── validation/
│   └── test/
├── modules/
│   ├── preprocessing.py        # Image validation, quality checks, tensor preprocessing
│   ├── prediction.py           # Model loading, probability analysis, uncertainty checks
│   ├── gradcam.py              # Grad-CAM heatmap generation & visual explanations
│   ├── dashboard.py            # CSV history persistence & KPI analytics
│   └── report_generator.py     # PDF (ReportLab) & CSV (Pandas) report creation
├── utils/
│   └── helpers.py              # Paths, thresholds, label normalization, status checks
├── reports/                    # Generated inspection history CSV & exported reports
├── tests/                      # Automated pytest unit test suite
└── assets/
    └── logo.png                # FreshVision AI logo
```

---

## 3. Installation & Setup

### Step 1: Create & Activate a Virtual Environment (Python 3.10+)

```bash
cd FreshVision_AI
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate
```

### Step 2: Install Required Libraries

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4. Dataset Sources & Preparation

Download a labelled fruit and vegetable freshness dataset from Kaggle (requires a free Kaggle account):

1. **Fruits Fresh and Rotten for Classification** (`sriramr/fruits-fresh-and-rotten-for-classification`) — Apple, Banana, Orange (Fresh & Rotten).
2. **Fresh and Stale Images of Fruits and Vegetables** (`raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables`) — Apple, Banana, Orange, Tomato, Capsicum, Bitter Gourd, etc.
3. **Fresh and Rotten Fruits & Vegetables** (`ulnnproject/fresh-and-rotten-fruits-and-vegetables`) — Supports additional produce such as Mango, Potato, Onion, Cucumber when organized into `<fresh/rotten>_<food>` folders.

### Prepare `train/`, `validation/`, and `test/` Splits

Extract the downloaded dataset into a temporary folder (e.g., `raw_dataset/`) and run:

```bash
python prepare_dataset.py --source raw_dataset --clear
```

This verifies every image file, skips corrupted files, and creates balanced 70% / 15% / 15% splits under `dataset/train/`, `dataset/validation/`, and `dataset/test/`.

---

## 5. Training & Evaluating the CNN Model

Run the two-stage MobileNetV2 transfer learning pipeline:

```bash
python train_model.py --epochs 12 --fine-tune-epochs 5 --batch-size 32
```

This generates real model artifacts in `models/`:
- `models/freshness_model.keras`
- `models/class_names.json`
- `models/training_history.json`
- `models/evaluation_metrics.json`

To re-evaluate an existing model on `dataset/test/`:

```bash
python evaluate_model.py
```

---

## 6. Running the Streamlit Application

```bash
streamlit run app.py
```

Open the URL displayed in your terminal (typically `http://localhost:8501`).

---

## 7. Testing Instructions

Run the automated unit test suite (tests image validation, preprocessing, probability/uncertainty logic, Grad-CAM overlay math, dashboard logging, and PDF/CSV report generation):

```bash
pytest -v
```

### Manual End-to-End Demo Checklist
1. **Fresh Fruit:** Upload a clear fresh apple/banana/mango -> Verify `FRESH` classification, confidence %, and Grad-CAM overlay.
2. **Rotten Fruit:** Upload a visibly bruised/moldy fruit -> Verify `ROTTEN` classification and Grad-CAM focus on spoiled spots.
3. **Fresh & Rotten Vegetables:** Test Tomato, Potato, Onion, Cucumber samples -> Verify food identification and status.
4. **Invalid Upload:** Upload a `.txt` file or corrupted `.jpg` -> Verify clean error message without crash.
5. **Unsupported Image:** Upload a non-food photo (e.g., a car or text screenshot) -> Verify low-confidence / unsupported warning instead of a forced prediction.
6. **Dashboard & Reports:** Check KPI updates in **Inspection Dashboard** and download both PDF and CSV reports in **Reports**.
