"""
Model-Based Collaborative Filtering (Co-Clustering) for Recipe Recommendation.
Performs 5-Fold Cross Validation with 4 evaluation metrics:
  1. RMSE (Root Mean Square Error)
  2. MAE (Mean Absolute Error)
  3. Precision@K (K=5, threshold=4.0)
  4. Recall@K (K=5, threshold=4.0)

Also runs a quick hyperparameter comparison across cluster counts,
saves evaluation charts & tables to outputs/, and trains the final model.
"""

from collections import defaultdict
import json
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from surprise import CoClustering, Dataset, Reader, accuracy
from surprise.model_selection import KFold

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

INTERACTIONS_PATH = os.path.join(DATA_DIR, "interactions_clean.csv")
MODEL_PATH = os.path.join(OUTPUT_DIR, "coclustering_model.pkl")
METRICS_JSON_PATH = os.path.join(OUTPUT_DIR, "cv_results.json")
METRICS_CSV_PATH = os.path.join(OUTPUT_DIR, "cv_results.csv")
CHART_PATH = os.path.join(OUTPUT_DIR, "evaluation_chart.png")


def precision_recall_at_k(predictions, k: int = 5, threshold: float = 4.0):
    """
    Compute average Precision@K and Recall@K across all users in a fold.
    Follows the standard Surprise / lecture definition:
      - Relevant item: true rating >= threshold
      - Recommended item: top-K items with estimated rating >= threshold
    """
    user_est_true = defaultdict(list)
    for uid, _, true_r, est, _ in predictions:
        user_est_true[uid].append((est, true_r))

    precisions = {}
    recalls = {}
    for uid, user_ratings in user_est_true.items():
        user_ratings.sort(key=lambda x: x[0], reverse=True)

        n_rel = sum((true_r >= threshold) for (_, true_r) in user_ratings)
        n_rec_k = sum((est >= threshold) for (est, _) in user_ratings[:k])
        n_rel_and_rec_k = sum(
            ((true_r >= threshold) and (est >= threshold))
            for (est, true_r) in user_ratings[:k]
        )

        precisions[uid] = n_rel_and_rec_k / n_rec_k if n_rec_k != 0 else 0.0
        recalls[uid] = n_rel_and_rec_k / n_rel if n_rel != 0 else 0.0

    avg_precision = float(np.mean(list(precisions.values())))
    avg_recall = float(np.mean(list(recalls.values())))
    return avg_precision, avg_recall


def evaluate_coclustering_cv(data, n_cltr_u: int, n_cltr_i: int, n_epochs: int = 20, n_splits: int = 5, k: int = 5):
    kf = KFold(n_splits=n_splits, random_state=42, shuffle=True)
    fold_records = []

    for fold_idx, (trainset, testset) in enumerate(kf.split(data), start=1):
        algo = CoClustering(
            n_cltr_u=n_cltr_u,
            n_cltr_i=n_cltr_i,
            n_epochs=n_epochs,
            random_state=42,
        )
        algo.fit(trainset)
        predictions = algo.test(testset)

        rmse = float(accuracy.rmse(predictions, verbose=False))
        mae = float(accuracy.mae(predictions, verbose=False))
        prec_k, rec_k = precision_recall_at_k(predictions, k=k, threshold=4.0)

        fold_records.append(
            {
                "fold": fold_idx,
                "rmse": rmse,
                "mae": mae,
                f"precision@{k}": prec_k,
                f"recall@{k}": rec_k,
            }
        )

    df_folds = pd.DataFrame(fold_records)
    summary = {
        "n_cltr_u": n_cltr_u,
        "n_cltr_i": n_cltr_i,
        "n_epochs": n_epochs,
        "rmse_mean": float(df_folds["rmse"].mean()),
        "rmse_std": float(df_folds["rmse"].std()),
        "mae_mean": float(df_folds["mae"].mean()),
        "mae_std": float(df_folds["mae"].std()),
        f"precision@{k}_mean": float(df_folds[f"precision@{k}"].mean()),
        f"precision@{k}_std": float(df_folds[f"precision@{k}"].std()),
        f"recall@{k}_mean": float(df_folds[f"recall@{k}"].mean()),
        f"recall@{k}_std": float(df_folds[f"recall@{k}"].std()),
        "folds": fold_records,
    }
    return summary


def plot_evaluation(best_summary: dict, all_summaries: list, k: int = 5) -> None:
    folds_df = pd.DataFrame(best_summary["folds"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Subplot 1: Fold-by-fold RMSE & MAE for best configuration
    x = folds_df["fold"]
    axes[0].plot(x, folds_df["rmse"], marker="o", linewidth=2, label="RMSE", color="#2563eb")
    axes[0].plot(x, folds_df["mae"], marker="s", linewidth=2, label="MAE", color="#16a34a")
    axes[0].set_title(
        f"5-Fold CV Error (Co-Clustering {best_summary['n_cltr_u']}x{best_summary['n_cltr_i']})",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].set_xlabel("Fold")
    axes[0].set_ylabel("Error (lebih kecil lebih baik)")
    axes[0].set_xticks(x)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # Subplot 2: Fold-by-fold Precision@K & Recall@K
    axes[1].plot(
        x, folds_df[f"precision@{k}"], marker="o", linewidth=2, label=f"Precision@{k}", color="#ea580c"
    )
    axes[1].plot(
        x, folds_df[f"recall@{k}"], marker="s", linewidth=2, label=f"Recall@{k}", color="#7c3aed"
    )
    axes[1].set_title(
        f"5-Fold CV Ranking Metrics (K={k}, Threshold=4.0)",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_xlabel("Fold")
    axes[1].set_ylabel("Score (lebih besar lebih baik)")
    axes[1].set_xticks(x)
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(CHART_PATH, dpi=150)
    plt.close()
    print(f"[SAVED] Evaluation chart -> {CHART_PATH}")


def main() -> None:
    print("[LOAD] Reading cleaned interactions...")
    df = pd.read_csv(INTERACTIONS_PATH)
    print(f"  Rows: {len(df):,} | Users: {df['user_id'].nunique():,} | Recipes: {df['recipe_id'].nunique():,}")

    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(df[["user_id", "recipe_id", "rating"]], reader)

    configs = [
        (3, 3),
        (5, 5),
        (10, 10),
    ]

    all_summaries = []
    for n_u, n_i in configs:
        print(f"\n[CV] Running 5-Fold Cross Validation for CoClustering(n_cltr_u={n_u}, n_cltr_i={n_i})...")
        summary = evaluate_coclustering_cv(data, n_cltr_u=n_u, n_cltr_i=n_i, n_epochs=20, n_splits=5, k=5)
        all_summaries.append(summary)
        print(
            f"  RMSE: {summary['rmse_mean']:.4f} (+/- {summary['rmse_std']:.4f}) | "
            f"MAE: {summary['mae_mean']:.4f} (+/- {summary['mae_std']:.4f}) | "
            f"Precision@5: {summary['precision@5_mean']:.4f} | "
            f"Recall@5: {summary['recall@5_mean']:.4f}"
        )

    # Pick best config by lowest RMSE
    best_summary = min(all_summaries, key=lambda s: s["rmse_mean"])
    print(
        f"\n[BEST] CoClustering(n_cltr_u={best_summary['n_cltr_u']}, n_cltr_i={best_summary['n_cltr_i']}) "
        f"-> RMSE={best_summary['rmse_mean']:.4f}, MAE={best_summary['mae_mean']:.4f}, "
        f"Precision@5={best_summary['precision@5_mean']:.4f}, Recall@5={best_summary['recall@5_mean']:.4f}"
    )

    # Save metrics JSON & CSV
    payload = {
        "dataset_stats": {
            "n_interactions": int(len(df)),
            "n_users": int(df["user_id"].nunique()),
            "n_recipes": int(df["recipe_id"].nunique()),
            "rating_mean": float(df["rating"].mean()),
            "rating_distribution": {str(int(k)): int(v) for k, v in df["rating"].value_counts().sort_index().items()},
        },
        "best_config": best_summary,
        "all_configs": all_summaries,
    }
    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[SAVED] Metrics JSON -> {METRICS_JSON_PATH}")

    pd.DataFrame(best_summary["folds"]).to_csv(METRICS_CSV_PATH, index=False)
    print(f"[SAVED] Best fold table CSV -> {METRICS_CSV_PATH}")

    plot_evaluation(best_summary, all_summaries, k=5)

    # Train final model on full dataset for UI inference
    print("\n[TRAIN] Fitting final Co-Clustering model on full dataset...")
    full_trainset = data.build_full_trainset()
    final_model = CoClustering(
        n_cltr_u=best_summary["n_cltr_u"],
        n_cltr_i=best_summary["n_cltr_i"],
        n_epochs=25,
        random_state=42,
    )
    final_model.fit(full_trainset)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(final_model, f)
    print(f"[SAVED] Trained model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
