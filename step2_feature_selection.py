# =============================================================================
# GreenEDM — Step 2: Filter-Based Feature Selection
# File: step2_feature_selection.py
# Description: Consensus feature ranking using Pearson correlation,
#              chi-square statistic, and mutual information.
#              Selects top-k=14 features for downstream training.
# =============================================================================

import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from scipy.stats import pearsonr
from sklearn.feature_selection import chi2, mutual_info_classif
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings("ignore")


# =============================================================================
# STEP 2A: PEARSON CORRELATION RANKING
# =============================================================================
def pearson_ranking(X, y, feature_names):
    print("=" * 60)
    print("STEP 2A: Pearson Correlation Ranking")
    print("=" * 60)

    correlations = []
    for i in range(X.shape[1]):
        r, p = pearsonr(X[:, i], y)
        correlations.append(abs(r))

    scores = pd.Series(correlations, index=feature_names)
    ranks  = scores.rank(ascending=False)
    print(f"  Top 10 by Pearson |r|:")
    for feat, val in scores.nlargest(10).items():
        print(f"    {feat:<35} |r| = {val:.4f}")
    return scores, ranks


# =============================================================================
# STEP 2B: CHI-SQUARE RANKING
# =============================================================================
def chisquare_ranking(X, y, feature_names):
    print("\n" + "=" * 60)
    print("STEP 2B: Chi-Square Ranking")
    print("=" * 60)

    # Chi-square requires non-negative values; clip to [0, inf]
    X_clip = np.clip(X, 0, None)
    chi_scores, p_values = chi2(X_clip, y)
    scores = pd.Series(chi_scores, index=feature_names)
    ranks  = scores.rank(ascending=False)

    sig_count = (p_values < 0.05).sum()
    print(f"  Features significant at p < 0.05: {sig_count}/{len(feature_names)}")
    print(f"  Top 10 by Chi-Square score:")
    for feat, val in scores.nlargest(10).items():
        print(f"    {feat:<35} chi2 = {val:.4f}")
    return scores, ranks


# =============================================================================
# STEP 2C: MUTUAL INFORMATION RANKING
# =============================================================================
def mutual_info_ranking(X, y, feature_names, random_state=42):
    print("\n" + "=" * 60)
    print("STEP 2C: Mutual Information Ranking")
    print("=" * 60)

    mi_scores = mutual_info_classif(X, y, random_state=random_state)
    scores    = pd.Series(mi_scores, index=feature_names)
    ranks     = scores.rank(ascending=False)

    print(f"  Top 10 by Mutual Information:")
    for feat, val in scores.nlargest(10).items():
        print(f"    {feat:<35} MI = {val:.4f}")
    return scores, ranks


# =============================================================================
# STEP 2D: CONSENSUS RANKING
# =============================================================================
def consensus_ranking(r_ranks, chi_ranks, mi_ranks, feature_names, k=14):
    print("\n" + "=" * 60)
    print("STEP 2D: Consensus Ranking — GreenEDM Filter Selection")
    print("=" * 60)

    # Normalize ranks to [0,1]
    n = len(feature_names)
    r_norm   = r_ranks   / n
    chi_norm = chi_ranks / n
    mi_norm  = mi_ranks  / n

    # Consensus score: lower = better (1 = best rank, n = worst)
    consensus = (r_norm + chi_norm + mi_norm) / 3.0
    consensus_series = pd.Series(consensus.values, index=feature_names)

    # Sort ascending (lower rank number = more important)
    ranked = consensus_series.sort_values(ascending=True)

    print(f"\n  Top {k} features selected by GreenEDM consensus ranking:")
    print(f"  {'Rank':<6} {'Feature':<40} {'Consensus Score':<18}")
    print(f"  {'-'*6} {'-'*40} {'-'*18}")
    selected_features = []
    for rank, (feat, score) in enumerate(ranked.head(k).items(), 1):
        print(f"  {rank:<6} {feat:<40} {score:.4f}")
        selected_features.append(feat)

    print(f"\n  Total features: {n}  →  Selected: {k}  (Reduction: {(n-k)/n*100:.1f}%)")
    return selected_features, ranked


# =============================================================================
# STEP 2E: VISUALIZE FEATURE IMPORTANCE
# =============================================================================
def plot_feature_importance(r_scores, chi_scores, mi_scores, selected_features, k=14):
    print("\n" + "=" * 60)
    print("STEP 2E: Plotting Feature Importance")
    print("=" * 60)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("GreenEDM — Filter-Based Feature Importance Scores", fontsize=14, fontweight="bold")

    plots = [
        (r_scores.nlargest(k),   "Pearson |r|",         "#185FA5", axes[0]),
        (chi_scores.nlargest(k), "Chi-Square Score",    "#BA7517", axes[1]),
        (mi_scores.nlargest(k),  "Mutual Information",  "#1D9E75", axes[2]),
    ]

    for scores, title, color, ax in plots:
        ax.barh(range(len(scores)), scores.values, color=color, alpha=0.75)
        ax.set_yticks(range(len(scores)))
        ax.set_yticklabels([f[:25] for f in scores.index], fontsize=9)
        ax.set_xlabel("Score", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig("greenedm_outputs/fig_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: greenedm_outputs/fig_feature_importance.png")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    import os

    print("Loading preprocessed data...")
    X_train    = np.load("greenedm_outputs/X_train.npy")
    X_test     = np.load("greenedm_outputs/X_test.npy")
    y_train    = np.load("greenedm_outputs/y_train.npy")
    y_test     = np.load("greenedm_outputs/y_test.npy")
    with open("greenedm_outputs/feature_names.pkl", "rb") as f:
        feature_names = pickle.load(f)

    print(f"X_train: {X_train.shape}, Features: {len(feature_names)}")

    # Run all three filter methods
    r_scores,   r_ranks   = pearson_ranking(X_train,   y_train, feature_names)
    chi_scores, chi_ranks = chisquare_ranking(X_train, y_train, feature_names)
    mi_scores,  mi_ranks  = mutual_info_ranking(X_train, y_train, feature_names)

    # Consensus selection — top k=14
    K = min(14, len(feature_names))
    selected_features, consensus_df = consensus_ranking(
        r_ranks, chi_ranks, mi_ranks, feature_names, k=K
    )

    # Apply selection to train/test
    feat_idx       = [feature_names.index(f) for f in selected_features]
    X_train_sel    = X_train[:, feat_idx]
    X_test_sel     = X_test[:, feat_idx]

    print(f"\n  X_train after selection: {X_train_sel.shape}")
    print(f"  X_test  after selection: {X_test_sel.shape}")
    print(f"  FLOPs reduction estimate: {(len(feature_names)-K)/len(feature_names)*100:.1f}%")

    # Plot
    plot_feature_importance(r_scores, chi_scores, mi_scores, selected_features, K)

    # Save
    np.save("greenedm_outputs/X_train_sel.npy", X_train_sel)
    np.save("greenedm_outputs/X_test_sel.npy",  X_test_sel)
    with open("greenedm_outputs/selected_features.pkl", "wb") as f:
        pickle.dump(selected_features, f)

    consensus_df.to_csv("greenedm_outputs/consensus_ranking.csv")
    print("\n  Saved: X_train_sel, X_test_sel, selected_features, consensus_ranking.csv")

    print("\n" + "=" * 60)
    print("STEP 2 COMPLETE")
    print(f"  Selected {K} features from {len(feature_names)}")
    print("  Next: Run step3_model_compression.py")
    print("=" * 60)
