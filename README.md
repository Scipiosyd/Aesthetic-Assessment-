# Infographic Aesthetics Predictor
## Based on Harrison, Reinecke & Chang (CHI 2015)

---

## Overview

Extracts 9 visual features from infographic images and uses Ridge regression to predict aesthetic appeal on a 1–9 Likert scale. The pipeline replicates the methodology from the CHI 2015 paper using Python and scikit-learn, extended with controlled feature-group experiments and external dataset testing.

---

## Quick Start

```bash
pip install -r Requirements.txt
python run_all.py
```

`run_all.py` is the single entry point for the full pipeline. It walks through four interactive steps — training models, optionally adding new images, running the comparison, and optionally testing an extra model — with yes/no prompts at each optional step.

---

## Pipeline Overview

```
training_images/ + data.csv
         │
         ▼
 [Feature Extraction]          feature_extractor.py
  9 visual features per image
  (colour, layout, complexity)
         │
         ├──────────────────────────────────────────────┐
         ▼                                              ▼
 [Model A — Batch-Compare]                  [Models B/C/D — Experiments]
  train_model.py / batch_analyse.py          train_experiments.py
  Ridge(α=10) on extracted features          Ridge(α=1) on data.csv features
  → model_from_images.pkl                    → ridge_image.pkl
                                             → ridge_infographic.pkl
                                             → ridge_combined.pkl
         │                                              │
         └──────────────────┬───────────────────────────┘
                            ▼
              [External Image Testing]
               external_infographics/
               model_comparison.py
               Scores all external images with both models,
               prints category summaries, top/bottom 5,
               saves visual comparison report PNG
                            │
                            ▼
                  outputs/model_comparison/
                  model_comparison.csv
                  model_comparison_visual_report.png
```

---

## Project Structure

```
Aesthetic-Assessment-/
│
├── run_all.py                  ← START HERE — runs the full pipeline interactively
│
├── Core scripts
│   ├── config.py               # Shared constants and default file paths
│   ├── feature_extractor.py    # CV feature extraction (all 9 features)
│   ├── train_model.py          # Trains & compares models on data.csv → model.pkl
│   ├── batch_analyse.py        # Batch extract + retrain on training_images/ → model_from_images.pkl
│   ├── train_experiments.py    # Trains 3 Ridge models on feature subgroups → models/
│   ├── predict.py              # Predict appeal for a single image (CLI)
│   ├── visual_report.py        # Annotated visual report for one image
│   ├── batch_compare.py        # Side-by-side paper vs. extracted reports for a folder
│   ├── external_test.py        # Scores external_infographics/ with ridge_combined.pkl
│   └── model_comparison.py     # Compares both models on external_infographics/ + visual report
│
├── Data
│   ├── data.csv                # 326 infographics: paper features + mean appeal ratings
│   ├── training_images/        # 330 infographic images (named by Stimulus ID)
│   └── external_infographics/  # Curated external test set (24 images, 6 categories)
│       ├── award_winning/
│       ├── cluttered/
│       ├── experimental/
│       ├── minimalist/
│       ├── misleading/
│       ├── text_heavy/
│       └── metadata/external_infographics_metadata.csv
│
├── Models
│   ├── model.pkl               # Trained on paper's data.csv features
│   ├── model_from_images.pkl   # Trained on freshly extracted features (use for new images)
│   └── models/
│       ├── ridge_image.pkl     # Trained on image-aesthetic features only
│       ├── ridge_infographic.pkl # Trained on infographic-structural features only
│       └── ridge_combined.pkl  # Trained on all 9 features (used in model_comparison)
│
└── Outputs
    ├── comparisons/            # Per-image paper vs. extracted PNGs (batch_compare.py)
    ├── outputs/external_testing/   # external_test.py results
    ├── outputs/model_comparison/   # model_comparison.py results + visual report
    └── outputs/feature_analysis/  # Feature coefficient CSVs
```

---

## Pipeline Steps in Detail

### Step 1 — Feature Extraction (`feature_extractor.py`)

Extracts 9 visual features from each image using computer vision techniques reverse-engineered from the original Java VizWeb implementation:

| Feature | Description | Technique |
|---|---|---|
| `ImageArea` | Number of distinct graphic/image regions | XY-Cut segmentation |
| `TextGroup` | Number of horizontal text clusters | XY-Cut segmentation |
| `NonTextArea` | Proportional pixel area of non-text content | Connected components |
| `TextArea` | Proportional pixel area of text content | Connected components |
| `QuadTree` | Information density (log-scaled quadrant splits) | Quadtree decomposition |
| `Saturation` | Mean HSV saturation across all pixels | Colour model |
| `Colorfulness1` | Hasler & Suesstrunk (2003) — RGB opponent channels | Colour model |
| `Colorfulness2` | HSV chroma/hue metric | Colour model |
| `Complexity` | Total XY-cut leaf count | XY-Cut decomposition |

Scale-sensitive features (`NonTextArea`, `TextArea`, `QuadTree`) are normalised via `normalize_features()` to ensure consistency between the paper's pre-computed values and freshly extracted ones.

---

### Step 2 — Model Training

Two separate training paths produce the models used in the comparison:

#### Path A — Batch-Compare Model (`batch_analyse.py`)

Extracts features from all images in `training_images/`, matches them to ground-truth scores in `data.csv` by Stimulus ID, and trains:

```
Ridge(alpha=10) + StandardScaler  →  model_from_images.pkl
```

This model is calibrated to the extractor's output scale and is used for predicting appeal on new images.

#### Path B — Experiment Models (`train_experiments.py`)

Loads features directly from `data.csv` and trains three separate Ridge models to compare which feature group is most predictive:

| Model file | Feature group | Features used |
|---|---|---|
| `ridge_image.pkl` | Image aesthetics only | QuadTree, Saturation, Colorfulness1, Colorfulness2 |
| `ridge_infographic.pkl` | Infographic structure only | ImageArea, TextGroup, NonTextArea, TextArea, Complexity |
| `ridge_combined.pkl` | All features | All 9 features combined |

All three use `Ridge(alpha=1) + StandardScaler` and a fixed 80/20 train/test split.

---

### Step 3 — External Image Testing (`external_test.py` / `model_comparison.py`)

The 24 external infographics in `external_infographics/` are scored by the trained models. They span 6 curated categories designed to test different aesthetic properties:

| Category | Description |
|---|---|
| `award_winning` | Recognised, high-quality designs |
| `minimalist` | Clean layouts with minimal elements |
| `cluttered` | Dense, visually busy designs |
| `text_heavy` | Dominated by text content |
| `misleading` | Confusing or deceptive visual encodings |
| `experimental` | Unconventional or artistic styles |

`external_test.py` scores images using `ridge_combined.pkl` only.

`model_comparison.py` scores using **both** `model_from_images.pkl` and `ridge_combined.pkl` and produces a multi-panel visual report comparing the two.

---

### Step 4 — Visual Comparison Report (`model_comparison.py`)

Saves `outputs/model_comparison/model_comparison_visual_report.png` containing:

- **Panel A** — Per-image grouped bar chart, both model scores side by side, grouped by category
- **Panel B** — Category mean scores (horizontal grouped bars)
- **Panel C** — Score distribution violin plots with mean and standard deviation
- **Panel D** — Per-image score delta (Experiment Ridge minus Batch-Compare)

Also prints to console: overall stats table, category summaries, and top/bottom 5 infographics for each model.

---

## Running Individual Scripts

### Predict appeal for a single new image

```bash
python visual_report.py
```

Opens a file picker. Saves an annotated report PNG (image regions, feature chart, score gauge) next to the selected image. Uses `model_from_images.pkl` by default.

```bash
python predict.py --image path/to/image.png
```

Prints the predicted score to the console.

### Re-run only the external comparison

```bash
python model_comparison.py
```

Skips training (models already exist), scores all images in `external_infographics/`, and regenerates the visual report.

### Re-run only the experiment training

```bash
python train_experiments.py
```

Retrains `ridge_image.pkl`, `ridge_infographic.pkl`, and `ridge_combined.pkl` from `data.csv`.

### Generate side-by-side paper vs. extracted reports for training images

```bash
python batch_compare.py
```

For every matched image in `training_images/`, produces a PNG showing paper features (left) alongside freshly extracted features (right). Saves to `comparisons/`.

---

## Models Summary

| File | Trained on | Training script | Use for |
|---|---|---|---|
| `model.pkl` | Paper's `data.csv` features | `train_model.py` | Replicating paper results |
| `model_from_images.pkl` | Extracted features from `training_images/` | `batch_analyse.py` | Predicting appeal for new images |
| `models/ridge_image.pkl` | Image-aesthetic features from `data.csv` | `train_experiments.py` | Ablation — colour/complexity only |
| `models/ridge_infographic.pkl` | Structural features from `data.csv` | `train_experiments.py` | Ablation — layout/area only |
| `models/ridge_combined.pkl` | All 9 features from `data.csv` | `train_experiments.py` | External testing comparison |

---

## Understanding the R² Score

The pipeline achieves **CV R² ≈ 0.02–0.10** on features alone. The original paper reports **R² = 0.34**. The gap has three causes:

1. **Demographic interactions** — the paper uses Gender, Age, and Education as fixed effects interacting with colorfulness and complexity. `data.csv` contains per-infographic means, not individual ratings with demographics, so these terms cannot be reproduced.

2. **Random effects** — ParticipantID and InfographicID are modelled as random effects using `lme4` in R. Standard sklearn regression cannot partition variance this way.

3. **Individual-level data** — the paper analyses ~83,000 individual ratings. Averaging to 326 per-infographic means removes most of the variance the model was designed to explain.

The features remain directionally correct. Key findings from model coefficients:

| Feature | Effect on appeal |
|---|---|
| `NonTextArea` ↑ | Higher appeal — more visual space |
| `Colorfulness1` ↑ | Higher appeal — more chromatic variation |
| `TextArea` ↑ | Lower appeal — text-heavy designs score lower |
| `Complexity` ↑ | Lower appeal — matches paper finding |

---

## Key Findings from the Paper

| Finding | Design implication |
|---|---|
| Colorfulness > complexity for appeal | Prioritise colour over simplification |
| Higher colorfulness → higher appeal | Use saturated, varied colours |
| Females prefer more colourful, less complex | Adjust palette if targeting female audiences |
| Older viewers prefer lower complexity | Simplify for 45+ audiences |
| Higher education → dislike excessive colour/complexity | More restrained palette for academic audiences |
| Aim for low-to-medium complexity | Limit distinct text and image regions |
| Aim for medium-to-high colorfulness | Increase saturation and colour contrast |
