"""Replication of Daneshvari et al. (2023): LBP-GLCM + XGBoost for raveling detection.

Reference:
    "Efficient LBP-GLCM texture analysis for asphalt pavement raveling detection
    using eXtreme Gradient Boost", Construction and Building Materials 401 (2023) 132731.

Compares:
    Scenario 1 (GLCM)     : RGB -> Grayscale -> GLCM (20 features) -> XGBoost
    Scenario 2 (LBP-GLCM) : RGB -> Grayscale -> LBP(N=8, R=1) -> GLCM (20 features) -> XGBoost

Evaluates:
    1) Repeated stratified 70:30 subsampling (30 runs) + Wilcoxon Signed-Rank Test (alpha=0.05)
    2) Leave-One-Section-Out CV (unseen road sections, analog of Dataset 2 in the paper)
"""

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import wilcoxon
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
META_CSV = BASE_DIR / "patches" / "metadata.csv"
OUT_DIR = BASE_DIR / "outputs"

ANGLES = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
ANGLE_LABELS = ["0", "45", "90", "135"]
PROPS = ["contrast", "correlation", "dissimilarity", "energy", "homogeneity"]
FEATURE_COLS = [f"{prop}_{ang}" for prop in PROPS for ang in ANGLE_LABELS]
N_RUNS = 30
TEST_SIZE = 0.30


def extract_glcm_features(image_u8: np.ndarray) -> np.ndarray:
    """Compute 20 GLCM features (5 properties x 4 angles) at distance d=1, 256 levels."""
    glcm = graycomatrix(
        image_u8,
        distances=[1],
        angles=ANGLES,
        levels=256,
        symmetric=True,
        normed=True,
    )
    return np.concatenate([graycoprops(glcm, prop)[0] for prop in PROPS])


def build_feature_tables(meta: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract Scenario 1 (GLCM) and Scenario 2 (LBP-GLCM) features for all patches."""
    s1_rows, s2_rows = [], []
    for rec in meta.itertuples():
        gray = np.array(Image.open(BASE_DIR / rec.rel_path).convert("L"), dtype=np.uint8)
        lbp = local_binary_pattern(gray, P=8, R=1, method="default").astype(np.uint8)
        s1_rows.append(extract_glcm_features(gray))
        s2_rows.append(extract_glcm_features(lbp))

    df1 = pd.DataFrame(s1_rows, columns=FEATURE_COLS)
    df2 = pd.DataFrame(s2_rows, columns=FEATURE_COLS)
    df1.to_csv(out_dir / "features_glcm.csv", index=False)
    df2.to_csv(out_dir / "features_lbp_glcm.csv", index=False)
    return df1, df2


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Overall (macro) and per-class binary metrics matching Table 3 of the paper."""
    return {
        "acc": accuracy_score(y_true, y_pred),
        "prec_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "rec_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "prec_0": precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        "rec_0": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "f1_0": f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "prec_1": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "rec_1": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
    }


def make_model(seed: int) -> XGBClassifier:
    """Default XGBoost binary classifier (paper uses standard XGBoost)."""
    return XGBClassifier(random_state=seed, eval_metric="logloss", n_jobs=1)


def run_repeated_subsampling(X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """30 repeated stratified 70:30 random subsampling runs (paper Sec. 3.2)."""
    splitter = StratifiedShuffleSplit(n_splits=N_RUNS, test_size=TEST_SIZE, random_state=42)
    rows = []
    for run_id, (tr, te) in enumerate(splitter.split(X, y)):
        model = make_model(seed=run_id)
        model.fit(X[tr], y[tr])
        preds = model.predict(X[te])
        rows.append(compute_metrics(y[te], preds))
    return pd.DataFrame(rows)


def run_leave_one_section_out(X: np.ndarray, y: np.ndarray, sections: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Train on 3 road sections and test on the held-out section (Dataset 2 analog)."""
    oof_pred = np.zeros_like(y)
    per_sec = []
    for sec in sorted(np.unique(sections)):
        te = sections == sec
        tr = ~te
        model = make_model(seed=42)
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        oof_pred[te] = pred
        m = compute_metrics(y[te], pred)
        per_sec.append({"section": sec, "n": int(te.sum()), **{k: round(v * 100, 2) for k, v in m.items()}})
    return oof_pred, per_sec


def plot_feature_distributions(df1: pd.DataFrame, df2: pd.DataFrame, y: np.ndarray, out_dir: Path) -> None:
    """Side-by-side mean feature distributions across the 4 angles (Figs. 10-14 analog)."""
    fig, axes = plt.subplots(len(PROPS), 2, figsize=(9, 13))
    labels = ["No-Raveling", "Raveling"]
    for row, prop in enumerate(PROPS):
        cols = [f"{prop}_{a}" for a in ANGLE_LABELS]
        for col, (df, title) in enumerate([(df1, "Scenario 1: GLCM"), (df2, "Scenario 2: LBP-GLCM")]):
            ax = axes[row, col]
            vals = df[cols].mean(axis=1).values
            parts = [vals[y == 0], vals[y == 1]]
            ax.boxplot(parts, tick_labels=labels, widths=0.5, patch_artist=True,
                       boxprops=dict(facecolor="#7fb3d5" if col == 0 else "#f0b27a", alpha=0.8))
            ax.set_ylabel(f"Mean {prop.title()}")
            if row == 0:
                ax.set_title(title)
            ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "feature_distributions.png", dpi=150)
    plt.close(fig)


def plot_scenario_comparison(r1: pd.DataFrame, r2: pd.DataFrame, out_dir: Path) -> None:
    """Boxplots comparing GLCM vs LBP-GLCM over 30 runs (Fig. 15 analog)."""
    metrics = [("acc", "Accuracy"), ("prec_macro", "Precision"), ("rec_macro", "Recall"), ("f1_macro", "F1-Score")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 4))
    for ax, (key, title) in zip(axes, metrics):
        bp = ax.boxplot([r1[key].values * 100, r2[key].values * 100], tick_labels=["GLCM", "LBP-GLCM"],
                        widths=0.5, patch_artist=True)
        bp["boxes"][0].set_facecolor("#4c78a8")
        bp["boxes"][1].set_facecolor("#f58518")
        ax.set_title(title)
        ax.set_ylim(40, 102)
        ax.set_ylabel("%")
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "scenario_comparison.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrices(y: np.ndarray, p1: np.ndarray, p2: np.ndarray, out_dir: Path, prefix: str = "LOSO", fname: str = "confusion_matrix_loso.png") -> None:
    """Confusion matrices (Fig. 16 analog)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, pred, title in [(axes[0], p1, f"{prefix}: GLCM"), (axes[1], p2, f"{prefix}: LBP-GLCM")]:
        cm = confusion_matrix(y, pred, labels=[1, 0])  # match paper layout: Raveling first
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(cm_norm, cmap="Purples", vmin=0, vmax=1)
        ax.set_xticks([0, 1], ["Raveling", "No-Raveling"])
        ax.set_yticks([0, 1], ["Raveling", "No-Raveling"])
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(title)
        for i in range(2):
            for j in range(2):
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]:.2f})", ha="center", va="center", color=color, fontsize=11)
    plt.tight_layout()
    fig.savefig(out_dir / fname, dpi=150)
    plt.close(fig)


def summarize_runs(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {
        col: {"mean": round(float(df[col].mean() * 100), 2), "sd": round(float(df[col].std(ddof=1) * 100), 2)}
        for col in df.columns
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GLCM vs LBP-GLCM + XGBoost replication.")
    parser.add_argument("--meta", type=Path, default=META_CSV, help="Path to metadata.csv")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="Output directory")
    args = parser.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.meta)
    y = meta["label"].to_numpy(dtype=int)
    sections = meta["section"].to_numpy()
    uniq_sections = sorted(np.unique(sections))
    print(f"Loaded {len(meta)} patches ({(y==1).sum()} raveling, {(y==0).sum()} no_raveling) across {uniq_sections}")

    df1, df2 = build_feature_tables(meta, out_dir)
    X1, X2 = df1.to_numpy(), df2.to_numpy()

    # 1) Paper Table 3: 30 repeated 70:30 stratified subsampling runs
    r1 = run_repeated_subsampling(X1, y)
    r2 = run_repeated_subsampling(X2, y)
    s1_sum, s2_sum = summarize_runs(r1), summarize_runs(r2)

    # Wilcoxon Signed-Rank Test comparing Scenario 1 vs Scenario 2 (alpha = 0.05)
    wsrt_f1 = wilcoxon(r2["f1_macro"].values, r1["f1_macro"].values)
    wsrt_acc = wilcoxon(r2["acc"].values, r1["acc"].values)

    print("\n=== Repeated 70:30 Subsampling (30 runs, Mean ± SD %) ===")
    for name, summ in [("Scenario 1 (GLCM)", s1_sum), ("Scenario 2 (LBP-GLCM)", s2_sum)]:
        print(
            f"{name:22s} | Acc={summ['acc']['mean']:5.2f}±{summ['acc']['sd']:4.2f} "
            f"| Prec={summ['prec_macro']['mean']:5.2f}±{summ['prec_macro']['sd']:4.2f} "
            f"| Rec={summ['rec_macro']['mean']:5.2f}±{summ['rec_macro']['sd']:4.2f} "
            f"| F1={summ['f1_macro']['mean']:5.2f}±{summ['f1_macro']['sd']:4.2f}"
        )
        print(
            f"   No-Raveling (0): Prec={summ['prec_0']['mean']:5.2f}±{summ['prec_0']['sd']:4.2f}, "
            f"Rec={summ['rec_0']['mean']:5.2f}±{summ['rec_0']['sd']:4.2f}, F1={summ['f1_0']['mean']:5.2f}±{summ['f1_0']['sd']:4.2f}"
        )
        print(
            f"   Raveling    (1): Prec={summ['prec_1']['mean']:5.2f}±{summ['prec_1']['sd']:4.2f}, "
            f"Rec={summ['rec_1']['mean']:5.2f}±{summ['rec_1']['sd']:4.2f}, F1={summ['f1_1']['mean']:5.2f}±{summ['f1_1']['sd']:4.2f}"
        )
    print(f"WSRT (LBP-GLCM vs GLCM): F1 p={wsrt_f1.pvalue:.3e} | Acc p={wsrt_acc.pvalue:.3e}")

    summary = {
        "meta_csv": str(args.meta),
        "n_patches": int(len(meta)),
        "n_raveling": int((y == 1).sum()),
        "n_no_raveling": int((y == 0).sum()),
        "repeated_70_30_30runs": {"glcm": s1_sum, "lbp_glcm": s2_sum},
        "wilcoxon": {"f1_stat": float(wsrt_f1.statistic), "f1_pvalue": float(wsrt_f1.pvalue),
                     "acc_stat": float(wsrt_acc.statistic), "acc_pvalue": float(wsrt_acc.pvalue)},
    }

    # 2) Paper Table 4 analog: Leave-One-Section-Out (when multiple sections exist)
    if len(uniq_sections) >= 2:
        p1_loso, sec1 = run_leave_one_section_out(X1, y, sections)
        p2_loso, sec2 = run_leave_one_section_out(X2, y, sections)
        loso1 = {k: round(v * 100, 2) for k, v in compute_metrics(y, p1_loso).items()}
        loso2 = {k: round(v * 100, 2) for k, v in compute_metrics(y, p2_loso).items()}
        print("\n=== Leave-One-Section-Out (Unseen Road Sections, Pooled %) ===")
        for name, m, per_sec in [("Scenario 1 (GLCM)", loso1, sec1), ("Scenario 2 (LBP-GLCM)", loso2, sec2)]:
            print(f"{name:22s} | Acc={m['acc']:5.2f} | Prec={m['prec_macro']:5.2f} | Rec={m['rec_macro']:5.2f} | F1={m['f1_macro']:5.2f}")
            for row in per_sec:
                print(f"   {row['section']:10s} (n={row['n']:3d}): Acc={row['acc']:5.2f} | F1={row['f1_macro']:5.2f} | Rec(1)={row['rec_1']:5.2f} | Rec(0)={row['rec_0']:5.2f}")
        plot_confusion_matrices(y, p1_loso, p2_loso, out_dir, prefix="LOSO", fname="confusion_matrix_loso.png")
        summary["loso_pooled"] = {"glcm": loso1, "lbp_glcm": loso2}
        summary["loso_per_section"] = {"glcm": sec1, "lbp_glcm": sec2}
    else:
        # Single-section dataset: show one fixed 70:30 split confusion matrix
        tr, te = next(StratifiedShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=42).split(X1, y))
        p1_te = make_model(seed=42).fit(X1[tr], y[tr]).predict(X1[te])
        p2_te = make_model(seed=42).fit(X2[tr], y[tr]).predict(X2[te])
        plot_confusion_matrices(y[te], p1_te, p2_te, out_dir, prefix="70:30 Split", fname="confusion_matrix_split.png")

    plot_feature_distributions(df1, df2, y, out_dir)
    plot_scenario_comparison(r1, r2, out_dir)

    (out_dir / "results_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved plots and results_summary.json -> {out_dir}")


if __name__ == "__main__":
    main()
