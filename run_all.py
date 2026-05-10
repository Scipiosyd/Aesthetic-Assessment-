"""
run_all.py
----------
Master pipeline runner — one script to do everything:

  Step 1 — Ensure models are trained
            · model_from_images.pkl  (Batch-Compare Model)
            · models/ridge_combined.pkl  (Experiment Ridge Combined)
            Each is trained automatically if its .pkl file is missing.

  Step 2 — Optionally add more infographic images to the external test set
            Prompts yes / no; if yes, copies images into external_infographics/
            and registers them in the metadata CSV.

  Step 3 — Run the full model comparison
            Scores every image in external_infographics/, prints category and
            top/bottom summaries, and saves the visual report PNG.

  Step 4 — Optionally score all images with an extra model and produce a
            supplementary three-model comparison chart.
            Choose from models/ folder or provide a custom .pkl path.

Usage:
    python run_all.py
"""

import os
import pickle
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))

# Import shared constants and helpers from model_comparison
from model_comparison import (
    BATCH_MODEL_PATH,
    EXPERIMENT_MODEL_PATH,
    EXTERNAL_DATASET_DIR,
    METADATA_PATH,
    OUTPUT_DIR,
    SHORT_BATCH,
    SHORT_EXPERIMENT,
    _BG, _PANEL, _FG, _BLUE, _AMBER, _GREEN, _SEP,
    find_images,
    score_label,
    ensure_models,
    main as run_comparison,
)

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Train missing models
# ─────────────────────────────────────────────────────────────────────────────

def step_train_models() -> None:
    print("\n" + "=" * 60)
    print("STEP 1 — Model Training")
    print("=" * 60)

    need_batch = not os.path.exists(BATCH_MODEL_PATH)
    need_exp   = not os.path.exists(EXPERIMENT_MODEL_PATH)

    if not need_batch and not need_exp:
        print("  Both models already exist:")
        print(f"    · {SHORT_BATCH}")
        print(f"    · {SHORT_EXPERIMENT}")
        retrain = input("  Retrain them anyway? [y/N]: ").strip().lower()
        if retrain in ("y", "yes"):
            from model_comparison import train_batch_compare_model, train_experiment_model
            train_batch_compare_model()
            train_experiment_model()
        else:
            print("  Keeping existing models.")
    else:
        ensure_models()


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Optionally add more external images
# ─────────────────────────────────────────────────────────────────────────────

def step_add_images() -> None:
    print("\n" + "=" * 60)
    print("STEP 2 — Add Extra Infographic Images (optional)")
    print("=" * 60)

    answer = input("  Add more infographic images to analyse? [y/N]: ").strip().lower()
    if answer not in ("y", "yes"):
        print("  Skipping — continuing with existing images.")
        return

    # ── Get source folder ──────────────────────────────────────────────────────
    src_folder = input("  Path to folder containing your images: ").strip().strip('"').strip("'")

    if not os.path.isdir(src_folder):
        print(f"  Folder not found: {src_folder}")
        print("  Skipping image addition.")
        return

    found = [
        f for f in sorted(os.listdir(src_folder))
        if os.path.splitext(f)[1].lower() in VALID_EXTENSIONS
    ]

    if not found:
        print(f"  No supported images found in: {src_folder}")
        print(f"  (Supported: {', '.join(VALID_EXTENSIONS)})")
        print("  Skipping.")
        return

    print(f"\n  Found {len(found)} image(s):")
    for name in found:
        print(f"    · {name}")

    # ── Category name ──────────────────────────────────────────────────────────
    category_raw = input(
        "\n  Category name for these images\n"
        "  (used as the subfolder name and in results — default: custom): "
    ).strip()
    category     = category_raw if category_raw else "custom"
    category_key = category.lower().replace(" ", "_")

    # ── Copy images ────────────────────────────────────────────────────────────
    dest_folder = os.path.join(EXTERNAL_DATASET_DIR, category_key)
    os.makedirs(dest_folder, exist_ok=True)

    copied = []
    skipped = []
    for name in found:
        dest = os.path.join(dest_folder, name)
        if os.path.exists(dest):
            print(f"    · {name}  (already exists — skipped)")
            skipped.append(name)
        else:
            shutil.copy2(os.path.join(src_folder, name), dest)
            print(f"    · {name}  →  external_infographics/{category_key}/")
            copied.append(name)

    if not copied:
        print("\n  No new images were added (all already present).")
        return

    # ── Update metadata CSV ────────────────────────────────────────────────────
    meta_df = pd.read_csv(METADATA_PATH)
    existing = set(meta_df["filename"].values)

    new_rows = [
        {
            "filename":                name,
            "category":                category_key,
            "subcategory":             category_key,
            "dominant_features":       "",
            "visual_characteristics":  "",
            "expected_model_behavior": "",
            "notes":                   "added via run_all.py",
        }
        for name in copied
        if name not in existing
    ]

    if new_rows:
        meta_df = pd.concat([meta_df, pd.DataFrame(new_rows)], ignore_index=True)
        meta_df.to_csv(METADATA_PATH, index=False)
        print(f"\n  Registered {len(new_rows)} new entry/entries in metadata CSV.")

    print(f"\n  Done — {len(copied)} image(s) added to external_infographics/{category_key}/")
    if skipped:
        print(f"  ({len(skipped)} skipped — already present)")


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Run model comparison
# ─────────────────────────────────────────────────────────────────────────────

def step_model_comparison() -> None:
    print("\n" + "=" * 60)
    print("STEP 3 — Model Comparison")
    print("=" * 60)
    run_comparison()


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Optional extra model
# ─────────────────────────────────────────────────────────────────────────────

def _load_extra_model_choices() -> list:
    """Return list of (display_label, pkl_path) for models not already in comparison."""
    models_dir  = os.path.join(_HERE, "models")
    already_used = {
        os.path.basename(EXPERIMENT_MODEL_PATH),   # ridge_combined.pkl
    }
    choices = []
    if os.path.isdir(models_dir):
        for fname in sorted(os.listdir(models_dir)):
            if fname.endswith(".pkl") and fname not in already_used:
                path = os.path.join(models_dir, fname)
                try:
                    with open(path, "rb") as f:
                        b = pickle.load(f)
                    label = b.get("feature_group_name") or b.get("model_name") or fname
                    choices.append((f"{fname}  ({label})", path, b))
                except Exception:
                    choices.append((fname, path, None))
    return choices


def _score_images_with(bundle: dict) -> pd.DataFrame:
    """Score all external images with the given model bundle."""
    from feature_extractor import extract_features
    feature_cols = bundle.get("feature_cols", [])
    pipeline     = bundle["pipeline"]
    metadata_df  = pd.read_csv(METADATA_PATH)
    image_paths  = find_images(EXTERNAL_DATASET_DIR)

    rows = []
    for path in image_paths:
        filename = os.path.basename(path)
        try:
            raw   = extract_features(path)
            X     = np.array([[float(raw.get(c, 0)) for c in feature_cols]])
            score = float(np.clip(pipeline.predict(X)[0], 1.0, 9.0))
            meta  = metadata_df[metadata_df["filename"] == filename]
            cat   = meta.iloc[0]["category"] if len(meta) > 0 else "unknown"
            rows.append({"filename": filename, "category": cat, "score": score})
        except Exception as e:
            print(f"    Warning: {filename}: {e}")

    return pd.DataFrame(rows)


def _print_extra_results(df: pd.DataFrame, model_name: str) -> None:
    df_sorted = df.sort_values("score", ascending=False)

    print(f"\n{'=' * 60}")
    print(f"RESULTS — {model_name}")
    print(f"{'=' * 60}")
    print(df_sorted[["filename", "category", "score"]].to_string(index=False))

    print(f"\n{'=' * 60}")
    print(f"CATEGORY SUMMARY — {model_name}")
    print(f"{'=' * 60}")
    cat_sum = (
        df.groupby("category")["score"]
        .agg(["mean", "std", "min", "max", "count"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    print(cat_sum.to_string(index=False))

    for label, subset in [("TOP 5", df_sorted.head(5)),
                           ("BOTTOM 5", df_sorted.tail(5))]:
        print(f"\n{'=' * 60}")
        print(f"{label} — {model_name}")
        print(f"{'=' * 60}")
        print(subset[["filename", "category", "score"]].to_string(index=False))


def _save_extra_chart(extra_df: pd.DataFrame, model_name: str) -> None:
    """
    Loads the comparison CSV produced by Step 3, merges in extra model scores,
    and saves a three-model grouped bar chart PNG.
    """
    comparison_csv = os.path.join(OUTPUT_DIR, "model_comparison.csv")
    if not os.path.exists(comparison_csv):
        print("    (comparison CSV not found — skipping chart)")
        return

    base_df   = pd.read_csv(comparison_csv)
    merged    = base_df.merge(
        extra_df[["filename", "score"]].rename(columns={"score": "score_extra"}),
        on="filename", how="left",
    )
    merged    = merged.sort_values(["category", "filename"]).reset_index(drop=True)

    n   = len(merged)
    x   = np.arange(n)
    bw  = 0.25
    tick_labels = [
        f"{r['filename'][:10]}\n({r['category'][:6]})"
        for _, r in merged.iterrows()
    ]

    fig, (ax_bars, ax_delta) = plt.subplots(
        2, 1, figsize=(max(22, n * 1.1), 14),
        gridspec_kw={"height_ratios": [1, 0.4], "hspace": 0.45},
        facecolor=_BG,
    )

    # ── Three-model bar chart ──────────────────────────────────────────────────
    ax_bars.set_facecolor(_PANEL)
    for sp in ax_bars.spines.values():
        sp.set_color(_SEP)

    ax_bars.bar(x - bw,     merged["score_batch"],      bw, color=_BLUE,  label=SHORT_BATCH,      zorder=2)
    ax_bars.bar(x,          merged["score_experiment"],  bw, color=_AMBER, label=SHORT_EXPERIMENT, zorder=2)
    ax_bars.bar(x + bw,     merged["score_extra"],       bw, color=_GREEN, label=model_name,       zorder=2)

    for idx in merged.index[merged["category"] != merged["category"].shift()].tolist()[1:]:
        ax_bars.axvline(idx - 0.5, color=_SEP, linewidth=1.5, zorder=1)

    for cat in merged["category"].unique():
        mask = merged["category"] == cat
        mid  = merged.index[mask].to_numpy().mean()
        ax_bars.text(mid, 9.45, cat.replace("_", " ").title(),
                     ha="center", va="bottom", fontsize=8, color="#aaaaaa", style="italic")

    ax_bars.set_xticks(x)
    ax_bars.set_xticklabels(tick_labels, fontsize=7, color=_FG, rotation=30, ha="right")
    ax_bars.set_ylim(0, 9.8)
    ax_bars.set_ylabel("Appeal Score  (1–9)", color=_FG, fontsize=9)
    ax_bars.tick_params(colors=_FG)
    ax_bars.axhline(5.0, color="#555", linewidth=0.8, linestyle="--", zorder=0)
    ax_bars.legend(loc="upper right", fontsize=9, facecolor=_PANEL, labelcolor=_FG, framealpha=0.85)
    ax_bars.set_title(
        f"Three-Model Comparison  ·  Extra: {model_name}",
        color=_FG, fontsize=11, pad=8,
    )

    # ── Delta: extra minus batch-compare ──────────────────────────────────────
    ax_delta.set_facecolor(_PANEL)
    for sp in ax_delta.spines.values():
        sp.set_color(_SEP)

    delta      = merged["score_extra"] - merged["score_batch"]
    bar_colors = [_GREEN if v >= 0 else "#f87171" for v in delta]
    ax_delta.bar(x, delta, color=bar_colors, zorder=2)
    ax_delta.axhline(0, color="#888", linewidth=1, zorder=1)

    for idx in merged.index[merged["category"] != merged["category"].shift()].tolist()[1:]:
        ax_delta.axvline(idx - 0.5, color=_SEP, linewidth=1.5, zorder=1)

    ax_delta.set_xticks(x)
    ax_delta.set_xticklabels(tick_labels, fontsize=7, color=_FG, rotation=30, ha="right")
    ax_delta.set_ylabel("Δ Score\n(Extra – Batch)", color=_FG, fontsize=8)
    ax_delta.tick_params(colors=_FG)
    ax_delta.set_title(f"Score Difference:  {model_name}  minus  {SHORT_BATCH}",
                       color=_FG, fontsize=10, pad=6)

    safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
    out_path  = os.path.join(OUTPUT_DIR, f"extra_model_{safe_name}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=_BG, edgecolor="none")
    plt.close(fig)
    print(f"\n  Chart saved → {out_path}")


def step_extra_model() -> None:
    print("\n" + "=" * 60)
    print("STEP 4 — Extra Model (optional)")
    print("=" * 60)

    answer = input("  Score images with an extra model? [y/N]: ").strip().lower()
    if answer not in ("y", "yes"):
        print("  Skipping.")
        return

    choices = _load_extra_model_choices()

    print("\n  Available models:")
    for i, (label, _, _) in enumerate(choices, 1):
        print(f"    [{i}] {label}")
    print(f"    [{len(choices) + 1}] Custom .pkl path...")

    raw = input(f"\n  Choose [1–{len(choices) + 1}]: ").strip()
    try:
        choice = int(raw)
    except ValueError:
        print("  Invalid input — skipping.")
        return

    if choice == len(choices) + 1:
        custom_path = input("  Path to .pkl file: ").strip().strip('"').strip("'")
        if not os.path.exists(custom_path):
            print(f"  File not found: {custom_path}")
            return
        with open(custom_path, "rb") as f:
            bundle = pickle.load(f)
        model_name = os.path.splitext(os.path.basename(custom_path))[0]
    elif 1 <= choice <= len(choices):
        _, _, bundle = choices[choice - 1]
        model_name   = choices[choice - 1][0].split("  ")[0].replace(".pkl", "")
        if bundle is None:
            print("  Could not load that model — skipping.")
            return
    else:
        print("  Invalid choice — skipping.")
        return

    if not bundle.get("feature_cols"):
        print("  Model bundle has no feature_cols — cannot score images.")
        return

    print(f"\n  Scoring images with: {model_name}")
    print(f"  Features: {bundle['feature_cols']}")

    extra_df = _score_images_with(bundle)
    if extra_df.empty:
        print("  No results — skipping.")
        return

    _print_extra_results(extra_df, model_name)
    print("\n  Generating supplementary chart...")
    _save_extra_chart(extra_df, model_name)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print()
    print("=" * 60)
    print("  INFOGRAPHIC AESTHETICS — FULL PIPELINE")
    print("=" * 60)

    step_train_models()
    step_add_images()
    step_model_comparison()
    step_extra_model()

    print()
    print("=" * 60)
    print("  Pipeline complete.")
    print("=" * 60)
