"""
model_comparison.py
-------------------
Single entry-point that trains both models (if not already present) and then
tests the external infographic images (external_infographics/) with each:

  "Batch-Compare Model"         — model_from_images.pkl
                                  Trained on features extracted from
                                  training_images/ with normalize_features.
                                  Ridge(alpha=10) + StandardScaler.

  "Experiment Ridge (Combined)" — models/ridge_combined.pkl
                                  Trained on data.csv ALL_FEATURES.
                                  Ridge(alpha=1)  + StandardScaler.

Each model is trained only if its .pkl file is missing.  Features are extracted
once per external image and fed into both models (with the appropriate
pre-processing each model expects).  A multi-panel visual comparison report is
saved at the end.

Usage:
    python model_comparison.py
"""

import os
import glob
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

from config import FEATURE_COLS, TARGET_COL, MODEL_FROM_IMAGES_PKL, DATA_CSV, IMAGES_FOLDER
from feature_extractor import extract_features, normalize_features


# ── Paths ─────────────────────────────────────────────────────────────────────
_HERE                 = os.path.dirname(os.path.abspath(__file__))
EXTERNAL_DATASET_DIR  = os.path.join(_HERE, "external_infographics")
METADATA_PATH         = os.path.join(_HERE, "external_infographics",
                                     "metadata",
                                     "external_infographics_metadata.csv")
BATCH_MODEL_PATH      = MODEL_FROM_IMAGES_PKL
EXPERIMENT_MODEL_PATH = os.path.join(_HERE, "models", "ridge_combined.pkl")
OUTPUT_DIR            = os.path.join(_HERE, "outputs", "model_comparison")

VALID_EXTENSIONS = ["*.png", "*.jpg", "*.jpeg", "*.webp"]

# ── Display names ─────────────────────────────────────────────────────────────
SHORT_BATCH      = "Batch-Compare Model"
SHORT_EXPERIMENT = "Experiment Ridge (Combined)"

# ── Theme (matches batch_compare.py) ─────────────────────────────────────────
_BG    = "#1a1a2e"
_PANEL = "#16213e"
_FG    = "#eaeaea"
_GREEN = "#4ade80"
_RED   = "#f87171"
_BLUE  = "#60a5fa"
_AMBER = "#fbbf24"
_SEP   = "#2a2a4a"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def score_label(score: float) -> str:
    if score < 3.0:  return "Low Appeal"
    if score < 4.5:  return "Below Average"
    if score < 5.5:  return "Average"
    if score < 7.0:  return "Above Average"
    return "High Appeal"


def load_model(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def find_images(root_dir: str) -> list:
    paths = []
    for ext in VALID_EXTENSIONS:
        paths.extend(glob.glob(os.path.join(root_dir, "**", ext), recursive=True))
    # exclude anything inside the metadata sub-folder
    paths = [p for p in paths if "metadata" not in p.replace("\\", "/").lower()]
    return sorted(paths)


def predict_score(bundle: dict, feat_dict: dict, feature_cols: list) -> float:
    X = np.array([[float(feat_dict.get(col, 0)) for col in feature_cols]])
    return float(np.clip(bundle["pipeline"].predict(X)[0], 1.0, 9.0))


# ─────────────────────────────────────────────────────────────────────────────
# Model training (run automatically when .pkl files are missing)
# ─────────────────────────────────────────────────────────────────────────────

def train_batch_compare_model() -> dict:
    """
    Trains model_from_images.pkl from training_images/ + data.csv.
    Mirrors the logic in batch_analyse.py.
    """
    from batch_analyse import load_csv, find_images as find_training_images

    print(f"\n  Training {SHORT_BATCH}...")
    print(f"    CSV    : {DATA_CSV}")
    print(f"    Images : {IMAGES_FOLDER}")

    if not os.path.isdir(IMAGES_FOLDER):
        raise FileNotFoundError(
            f"training_images/ not found at {IMAGES_FOLDER}. "
            "This folder is required to train the Batch-Compare Model."
        )

    df_csv     = load_csv(DATA_CSV)
    image_map  = find_training_images(IMAGES_FOLDER)
    common_ids = sorted(set(image_map.keys()) & set(df_csv.index))

    if not common_ids:
        raise RuntimeError(
            f"No training images matched data.csv. "
            f"Check that filenames in {IMAGES_FOLDER} contain the Stimulus ID."
        )

    print(f"    Extracting features from {len(common_ids)} matched images...")
    records = []
    for sid in common_ids:
        try:
            feats = normalize_features(extract_features(image_map[sid]))
            feats[TARGET_COL] = float(df_csv.loc[sid, TARGET_COL])
            records.append(feats)
        except Exception as e:
            print(f"    Warning: skipped ID {sid}: {e}")

    df_e = pd.DataFrame(records)
    X    = df_e[FEATURE_COLS].values
    y    = df_e[TARGET_COL].values

    # 80/20 split for R² reporting (mirrors batch_analyse.py)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe_eval = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))])
    pipe_eval.fit(X_tr, y_tr)
    test_r2  = float(r2_score(y_te, pipe_eval.predict(X_te)))
    test_mae = float(mean_absolute_error(y_te, pipe_eval.predict(X_te)))

    # Retrain on full data for the saved model
    pipe_full = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))])
    pipe_full.fit(X, y)

    bundle = {
        "pipeline":     pipe_full,
        "feature_cols": FEATURE_COLS,
        "test_r2":      test_r2,
        "test_mae":     test_mae,
    }
    with open(BATCH_MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    print(f"    Saved → {BATCH_MODEL_PATH}  (test R²={test_r2:.3f}  MAE={test_mae:.3f})")
    return bundle


def train_experiment_model() -> dict:
    """
    Trains models/ridge_combined.pkl from data.csv.
    Delegates to train_experiments.run_experiment() — same as running that script.
    """
    from train_experiments import load_data, run_experiment
    from config import ALL_FEATURES

    print(f"\n  Training {SHORT_EXPERIMENT}...")
    print(f"    CSV : {DATA_CSV}")

    df = load_data(DATA_CSV)
    run_experiment(df, ALL_FEATURES, "ALL_FEATURES", "ridge_combined.pkl")
    return load_model(EXPERIMENT_MODEL_PATH)


def ensure_models() -> None:
    """Train any model whose .pkl file is missing, then return."""
    need_batch = not os.path.exists(BATCH_MODEL_PATH)
    need_exp   = not os.path.exists(EXPERIMENT_MODEL_PATH)

    if need_batch or need_exp:
        print("\n" + "─" * 60)
        print("One or more model files are missing — training now:")
        if need_batch:
            print(f"  · {SHORT_BATCH}  ({BATCH_MODEL_PATH})")
        if need_exp:
            print(f"  · {SHORT_EXPERIMENT}  ({EXPERIMENT_MODEL_PATH})")
        print("─" * 60)

    if need_batch:
        train_batch_compare_model()
    if need_exp:
        train_experiment_model()


# ─────────────────────────────────────────────────────────────────────────────
# Visual report
# ─────────────────────────────────────────────────────────────────────────────

def generate_report(df: pd.DataFrame, output_path: str,
                    batch_r2: float | None, exp_r2: float | None) -> None:
    """
    Saves a 4-panel summary comparison PNG.

    Panel A (top, full-width)  — per-image grouped bar chart sorted by category
    Panel B (mid-left)         — category mean score comparison
    Panel C (mid-right)        — score distribution (violin)
    Panel D (bottom, full-width) — per-image score delta (Experiment – Batch)
    """
    df = df.sort_values(["category", "filename"]).reset_index(drop=True)
    n  = len(df)
    x  = np.arange(n)
    bw = 0.35

    tick_labels = [
        f"{r['filename'][:10]}\n({r['category'][:6]})"
        for _, r in df.iterrows()
    ]

    fig_w = max(24, n * 1.1)
    fig = plt.figure(figsize=(fig_w, 20), facecolor=_BG)
    gs  = GridSpec(3, 2, figure=fig,
                   height_ratios=[0.9, 0.8, 0.4],
                   hspace=0.50, wspace=0.30,
                   left=0.05, right=0.97, top=0.94, bottom=0.06)

    # ── Title ─────────────────────────────────────────────────────────────────
    batch_r2_str = f"  R²={batch_r2:.3f}" if batch_r2 is not None else ""
    exp_r2_str   = f"  R²={exp_r2:.3f}"      if exp_r2   is not None else ""
    fig.text(0.5, 0.975,
             "External Infographic Aesthetic Assessment — Model Comparison",
             ha="center", va="top", fontsize=14, color=_FG, fontweight="bold")
    fig.text(0.5, 0.958,
             f"{SHORT_BATCH}{batch_r2_str}   vs   "
             f"{SHORT_EXPERIMENT}{exp_r2_str}   ·   {n} infographics",
             ha="center", va="top", fontsize=9.5, color="#aaaaaa")

    # ── Panel A: per-image grouped bars ───────────────────────────────────────
    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_facecolor(_PANEL)
    for sp in ax_a.spines.values():
        sp.set_color(_SEP)

    ax_a.bar(x - bw / 2, df["score_batch"],      bw,
             color=_BLUE,  label=SHORT_BATCH,      zorder=2)
    ax_a.bar(x + bw / 2, df["score_experiment"],  bw,
             color=_AMBER, label=SHORT_EXPERIMENT, zorder=2)

    # vertical dividers between categories
    for idx in df.index[df["category"] != df["category"].shift()].tolist()[1:]:
        ax_a.axvline(idx - 0.5, color=_SEP, linewidth=1.5, zorder=1)

    # category banners
    for cat in df["category"].unique():
        mask = df["category"] == cat
        mid  = df.index[mask].to_numpy().mean()
        ax_a.text(mid, 9.35,
                  cat.replace("_", " ").title(),
                  ha="center", va="bottom",
                  fontsize=8, color="#aaaaaa", style="italic")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(tick_labels, fontsize=7, color=_FG,
                          rotation=30, ha="right")
    ax_a.set_ylim(0, 9.7)
    ax_a.set_ylabel("Appeal Score  (1–9)", color=_FG, fontsize=9)
    ax_a.tick_params(colors=_FG)
    ax_a.axhline(5.0, color="#555", linewidth=0.8, linestyle="--", zorder=0)
    ax_a.legend(loc="upper right", fontsize=9,
                facecolor=_PANEL, labelcolor=_FG, framealpha=0.85)
    ax_a.set_title("Per-Image Predicted Appeal Scores", color=_FG,
                   fontsize=11, pad=8)

    # ── Panel B: category mean comparison ────────────────────────────────────
    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.set_facecolor(_PANEL)
    for sp in ax_b.spines.values():
        sp.set_color(_SEP)

    cat_means = (df.groupby("category")[["score_batch", "score_experiment"]]
                   .mean()
                   .sort_values("score_batch", ascending=False))
    cat_labels = [c.replace("_", " ").title() for c in cat_means.index]
    cy = np.arange(len(cat_means))

    ax_b.barh(cy + bw / 2, cat_means["score_batch"],      bw,
              color=_BLUE,  label=SHORT_BATCH,      zorder=2)
    ax_b.barh(cy - bw / 2, cat_means["score_experiment"],  bw,
              color=_AMBER, label=SHORT_EXPERIMENT, zorder=2)
    ax_b.set_yticks(cy)
    ax_b.set_yticklabels(cat_labels, fontsize=9, color=_FG)
    ax_b.set_xlabel("Mean Appeal Score", color=_FG, fontsize=9)
    ax_b.tick_params(colors=_FG)
    ax_b.axvline(5.0, color="#555", linewidth=0.8, linestyle="--")
    ax_b.set_xlim(1, 9)
    ax_b.legend(loc="lower right", fontsize=8,
                facecolor=_PANEL, labelcolor=_FG, framealpha=0.8)
    ax_b.set_title("Category Mean Scores", color=_FG, fontsize=11, pad=8)

    # ── Panel C: score distribution (violin) ─────────────────────────────────
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.set_facecolor(_PANEL)
    for sp in ax_c.spines.values():
        sp.set_color(_SEP)

    data_b = df["score_batch"].values
    data_e = df["score_experiment"].values

    vp1 = ax_c.violinplot([data_b], positions=[1], showmedians=True)
    vp2 = ax_c.violinplot([data_e], positions=[2], showmedians=True)

    for part in vp1["bodies"]:
        part.set_facecolor(_BLUE)
        part.set_alpha(0.55)
    for part in vp2["bodies"]:
        part.set_facecolor(_AMBER)
        part.set_alpha(0.55)
    for key in ("cbars", "cmins", "cmaxes", "cmedians"):
        vp1[key].set_color(_BLUE)
        vp2[key].set_color(_AMBER)

    ax_c.set_xticks([1, 2])
    ax_c.set_xticklabels(
        [f"{SHORT_BATCH}\n(model_from_images)",
         f"{SHORT_EXPERIMENT}\n(ridge_combined)"],
        fontsize=8, color=_FG,
    )
    ax_c.set_ylabel("Appeal Score  (1–9)", color=_FG, fontsize=9)
    ax_c.tick_params(colors=_FG)
    ax_c.axhline(5.0, color="#555", linewidth=0.8, linestyle="--")
    ax_c.set_ylim(1, 9)
    ax_c.set_title("Score Distribution", color=_FG, fontsize=11, pad=8)

    for pos, data, color in [(1, data_b, _BLUE), (2, data_e, _AMBER)]:
        ax_c.text(pos, 1.2,
                  f"μ={data.mean():.2f}\nσ={data.std():.2f}",
                  ha="center", fontsize=8, color=color)

    # ── Panel D: per-image delta ──────────────────────────────────────────────
    ax_d = fig.add_subplot(gs[2, :])
    ax_d.set_facecolor(_PANEL)
    for sp in ax_d.spines.values():
        sp.set_color(_SEP)

    delta      = df["score_experiment"] - df["score_batch"]
    bar_colors = [_GREEN if v >= 0 else _RED for v in delta]
    ax_d.bar(x, delta, color=bar_colors, zorder=2)
    ax_d.axhline(0, color="#888", linewidth=1, zorder=1)

    for idx in df.index[df["category"] != df["category"].shift()].tolist()[1:]:
        ax_d.axvline(idx - 0.5, color=_SEP, linewidth=1.5, zorder=1)

    ax_d.set_xticks(x)
    ax_d.set_xticklabels(tick_labels, fontsize=7, color=_FG,
                          rotation=30, ha="right")
    ax_d.set_ylabel("Δ Score\n(Exp – Batch)", color=_FG, fontsize=8)
    ax_d.tick_params(colors=_FG)
    ax_d.legend(
        handles=[
            mpatches.Patch(color=_GREEN, label="Experiment scores higher"),
            mpatches.Patch(color=_RED,   label="Batch-Compare scores higher"),
        ],
        loc="upper right", fontsize=8,
        facecolor=_PANEL, labelcolor=_FG, framealpha=0.8,
    )
    ax_d.set_title(
        f"Score Difference:  {SHORT_EXPERIMENT}  minus  {SHORT_BATCH}",
        color=_FG, fontsize=10, pad=6,
    )

    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=_BG, edgecolor="none")
    plt.close()
    print(f"\n  Visual report saved → {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print()
    print("=" * 60)
    print("model_comparison.py — External Image Comparison")
    print(f"  {SHORT_BATCH}")
    print(f"    vs")
    print(f"  {SHORT_EXPERIMENT}")
    print("=" * 60)

    # ── Train missing models ───────────────────────────────────────────────────
    ensure_models()

    # ── Load models ────────────────────────────────────────────────────────────
    print("\nLoading models...")

    batch_bundle = load_model(BATCH_MODEL_PATH)
    exp_bundle   = load_model(EXPERIMENT_MODEL_PATH)

    # batch_compare model uses FEATURE_COLS ordering (normalize_features applied)
    batch_feat_cols = FEATURE_COLS
    # experiment model uses its own feature_cols ordering (raw features)
    exp_feat_cols   = exp_bundle["feature_cols"]

    # bundle may store R² under either key depending on which script trained it
    batch_r2 = batch_bundle.get("cv_r2") or batch_bundle.get("test_r2")
    exp_r2   = exp_bundle.get("r2")

    print(f"  {SHORT_BATCH}")
    print(f"    features : {batch_feat_cols}")
    if batch_r2 is not None:
        print(f"    R²       : {batch_r2:.3f}")

    print(f"  {SHORT_EXPERIMENT}")
    print(f"    features : {exp_feat_cols}")
    if exp_r2 is not None:
        print(f"    R²       : {exp_r2:.3f}")

    # ── Load metadata ──────────────────────────────────────────────────────────
    metadata_df = pd.read_csv(METADATA_PATH)
    print(f"\nMetadata loaded for {len(metadata_df)} external infographics.")

    # ── Find images ────────────────────────────────────────────────────────────
    image_paths = find_images(EXTERNAL_DATASET_DIR)
    print(f"Found {len(image_paths)} infographic images.")

    results = []
    n = len(image_paths)

    for i, image_path in enumerate(image_paths):
        filename = os.path.basename(image_path)
        print(f"\n[{i+1}/{n}]  {filename}")

        try:
            # batch_compare model → normalize_features applied
            raw_feats  = extract_features(image_path)
            norm_feats = normalize_features(raw_feats)

            score_batch = predict_score(batch_bundle, norm_feats, batch_feat_cols)
            # experiment model → raw features (external_test.py behaviour)
            score_exp   = predict_score(exp_bundle,   raw_feats,  exp_feat_cols)

            print(f"  {SHORT_BATCH:35s}: {score_batch:.3f}  ({score_label(score_batch)})")
            print(f"  {SHORT_EXPERIMENT:35s}: {score_exp:.3f}  ({score_label(score_exp)})")

            meta_row = metadata_df[metadata_df["filename"] == filename]
            category = meta_row.iloc[0]["category"] if len(meta_row) > 0 else "unknown"

            results.append({
                "filename":         filename,
                "category":         category,
                "score_batch":      score_batch,
                "score_experiment": score_exp,
                "delta":            score_exp - score_batch,
            })

        except Exception as e:
            print(f"  ERROR: {e}")

    if not results:
        print("\nNo results — cannot generate report.")
        return

    results_df = pd.DataFrame(results)

    # ── Console summary ────────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(results_df[["filename", "category",
                       "score_batch", "score_experiment",
                       "delta"]].to_string(index=False))

    print()
    print(f"  {'Model':<40}  {'Mean':>6}  {'Std':>6}  {'Min':>6}  {'Max':>6}")
    print(f"  {'-'*64}")
    for col, name in [("score_batch",      SHORT_BATCH),
                      ("score_experiment", SHORT_EXPERIMENT)]:
        s = results_df[col]
        print(f"  {name:<40}  {s.mean():6.3f}  {s.std():6.3f}  "
              f"{s.min():6.3f}  {s.max():6.3f}")

    # ── Category summary ───────────────────────────────────────────────────────
    for col, name in [("score_batch",      SHORT_BATCH),
                      ("score_experiment", SHORT_EXPERIMENT)]:
        print()
        print("=" * 60)
        print(f"CATEGORY SUMMARY  —  {name}")
        print("=" * 60)
        cat_summary = (
            results_df.groupby("category")[col]
            .agg(["mean", "std", "min", "max", "count"])
            .reset_index()
            .sort_values("mean", ascending=False)
        )
        cat_summary.columns = ["category", "mean", "std", "min", "max", "count"]
        print(cat_summary.to_string(index=False))

    # ── Top / bottom 5 ────────────────────────────────────────────────────────
    for col, name in [("score_batch",      SHORT_BATCH),
                      ("score_experiment", SHORT_EXPERIMENT)]:
        sorted_df = results_df.sort_values(col, ascending=False)

        print()
        print("=" * 60)
        print(f"TOP 5  —  {name}")
        print("=" * 60)
        print(sorted_df.head(5)[["filename", "category", col]]
              .to_string(index=False))

        print()
        print("=" * 60)
        print(f"BOTTOM 5  —  {name}")
        print("=" * 60)
        print(sorted_df.tail(5)[["filename", "category", col]]
              .to_string(index=False))

    # ── Save CSV ───────────────────────────────────────────────────────────────
    csv_path = os.path.join(OUTPUT_DIR, "model_comparison.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"\n  Results CSV saved → {csv_path}")

    # ── Visual report ──────────────────────────────────────────────────────────
    report_path = os.path.join(OUTPUT_DIR, "model_comparison_visual_report.png")
    print("\nGenerating visual report...")
    generate_report(results_df, report_path, batch_r2, exp_r2)

    print("\nDone.")


if __name__ == "__main__":
    main()
