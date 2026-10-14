"""
Wilcoxon Signed-Rank Test for Statistical Significance
=======================================================

Compares ROID-AI (evaluations_results) vs Anime Interp (anime_interp_results)
across 4 metrics: PSNR, SSIM, LPIPS, and CD (Chamfer Distance).

Configuration:
  - Test:        Wilcoxon Signed-Rank Test (one-tailed)
  - Confidence:  95% (α = 0.05)
  - Scope:       All rows (whole category, regardless of level)

Alternative Hypotheses (ROID-AI is expected to be better):
  - PSNR:  ROID-AI > Anime Interp  (higher is better)
  - SSIM:  ROID-AI > Anime Interp  (higher is better)
  - LPIPS: ROID-AI < Anime Interp  (lower is better)
  - CD:    ROID-AI < Anime Interp  (lower is better)

Usage:
  python wilcoxon_test.py ROID_CSV ANIME_CSV                    # raw p-values only
  python wilcoxon_test.py ROID_CSV ANIME_CSV --holm             # also apply Holm correction
  python wilcoxon_test.py ROID_CSV ANIME_CSV --effect           # also report effect sizes
  python wilcoxon_test.py ROID_CSV ANIME_CSV --holm --effect    # both features together
"""

import os
import sys
import io
import argparse
import math
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon, rankdata
from scipy.stats import norm as scipy_norm

# Force UTF-8 output on Windows to handle special characters
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────
ALPHA = 0.05  # Significance level

# Metrics to test and their expected direction for ROID-AI being "better"
# "greater" → ROID-AI > Anime Interp (higher is better)
# "less"    → ROID-AI < Anime Interp (lower is better)
METRICS = {
    "psnr":    {"label": "PSNR",                "direction": "greater"},
    "ssim":    {"label": "SSIM",                "direction": "greater"},
    "lpips":   {"label": "LPIPS",               "direction": "less"},
    "chamfer": {"label": "CD (Chamfer Distance)", "direction": "less"},
}


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────
def load_and_validate(path: str) -> pd.DataFrame:
    """Load a CSV and validate that it contains all required columns."""
    if not os.path.isfile(path):
        print(f"[ERROR] File not found: {path}")
        sys.exit(1)

    df = pd.read_csv(path)
    missing = [col for col in ["clip", *METRICS] if col not in df.columns]
    if missing:
        print(f"[ERROR] Missing columns in {os.path.basename(path)}: {missing}")
        sys.exit(1)

    # A killed metric_evaluation run leaves a half-written row, then re-scores that clip on resume
    df = df.dropna(subset=list(METRICS)).drop_duplicates("clip", keep="last")
    return df[["clip", *METRICS]]


def run_wilcoxon_test(
    roid_ai_values: np.ndarray,
    anime_values: np.ndarray,
    direction: str,
) -> tuple:
    """
    Run the Wilcoxon Signed-Rank Test (one-tailed).

    Parameters
    ----------
    roid_ai_values : array-like
        Metric values from ROID-AI.
    anime_values : array-like
        Metric values from Anime Interp.
    direction : str
        "greater" if ROID-AI is expected to have higher values,
        "less" if ROID-AI is expected to have lower values.

    Returns
    -------
    statistic : float
        The Wilcoxon test statistic.
    p_value : float
        One-tailed p-value.
    """
    # d = ROID-AI - Anime Interp
    d = roid_ai_values - anime_values

    # scipy's wilcoxon `alternative` param:
    #   "greater" → median of d > 0 (ROID-AI values are larger)
    #   "less"    → median of d < 0 (ROID-AI values are smaller)
    stat, p_value = wilcoxon(d, alternative=direction, zero_method="wilcox")

    return stat, p_value


def orient_differences(roid_vals: np.ndarray, anime_vals: np.ndarray,
                       direction: str) -> np.ndarray:
    """
    Compute oriented differences so that POSITIVE = ROID-AI is better.

    For "greater" metrics (PSNR, SSIM):  d = roid - anime  (higher is better)
    For "less" metrics (LPIPS, CD):      d = anime - roid  (lower is better)
    """
    if direction == "greater":
        return roid_vals - anime_vals
    else:
        return anime_vals - roid_vals


def compute_rank_biserial(d_oriented: np.ndarray) -> float:
    """
    Compute the rank-biserial correlation from oriented differences.

    Drops zero differences (consistent with zero_method="wilcox"), then
    ranks the absolute nonzero differences with average ranks for ties.

    r = (W+ - W-) / (W+ + W-)   ∈ [-1, +1]; positive = ROID-AI better.
    """
    # Drop zero differences
    nonzero_mask = d_oriented != 0
    d_nz = d_oriented[nonzero_mask]

    if len(d_nz) == 0:
        return 0.0

    # Rank absolute values (average method for ties)
    ranks = rankdata(np.abs(d_nz), method="average")

    w_plus = np.sum(ranks[d_nz > 0])
    w_minus = np.sum(ranks[d_nz < 0])
    denom = w_plus + w_minus

    if denom == 0:
        return 0.0

    return (w_plus - w_minus) / denom


def rank_biserial_label(r: float) -> str:
    """Return a magnitude label for |r|."""
    abs_r = abs(r)
    if abs_r < 0.1:
        return "negligible"
    elif abs_r < 0.3:
        return "small"
    elif abs_r < 0.5:
        return "medium"
    else:
        return "large"


def compute_hodges_lehmann(d_oriented: np.ndarray, alpha: float) -> tuple:
    """
    Compute the Hodges-Lehmann median difference and a one-sided lower
    confidence bound.

    Parameters
    ----------
    d_oriented : array-like
        Oriented differences (positive = ROID-AI better).
        Includes zero differences (standard HL estimator).
    alpha : float
        Significance level (e.g. 0.05).

    Returns
    -------
    hl_median : float
        Hodges-Lehmann point estimate (median of Walsh averages).
    ci_lower : float
        Lower bound of a one-sided 95% CI, i.e. the interval [lower, +inf).

    Notes
    -----
    The one-sided 95% lower bound equals the lower end of a 90% two-sided
    interval, because 1 - alpha on one side corresponds to 1 - 2*alpha
    two-sided symmetry.

    The Walsh averages are (d_i + d_j) / 2  for all i <= j.
    We use the normal approximation to locate the confidence-bound index k.
    """
    n = len(d_oriented)

    # Compute all Walsh averages vectorized using upper-triangle indices
    # (i <= j, so we use the upper triangle including the diagonal)
    idx_i, idx_j = np.triu_indices(n)
    walsh = (d_oriented[idx_i] + d_oriented[idx_j]) / 2.0

    # HL point estimate = median of Walsh averages
    hl_median = float(np.median(walsh))

    # One-sided lower confidence bound via normal approximation
    # The one-sided 95% lower bound equals the lower end of a 90%
    # two-sided interval (alpha_one_sided = alpha, so z = z_{1-alpha}).
    mean_w = n * (n + 1) / 4.0
    sd_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = scipy_norm.ppf(1.0 - alpha)
    # C_alpha is a 1-based order statistic (Hollander & Wolfe), so index C_alpha - 1
    k = max(int(math.floor(mean_w - z * sd_w)), 1)

    ci_lower = float(np.partition(walsh, k - 1)[k - 1])

    return hl_median, ci_lower


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Wilcoxon Signed-Rank Test: ROID-AI vs Anime Interp"
    )
    parser.add_argument(
        "roid_csv",
        help="Path to the ROID-AI results CSV file.",
    )
    parser.add_argument(
        "anime_csv",
        help="Path to the Anime Interp results CSV file.",
    )
    parser.add_argument(
        "--holm",
        action="store_true",
        help="Apply Holm correction for multiple comparisons across the 4 metrics.",
    )
    parser.add_argument(
        "--effect",
        action="store_true",
        help="Report effect sizes (rank-biserial r and Hodges-Lehmann median diff with 95%% one-sided CI).",
    )
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # Load data
    df_roid = load_and_validate(args.roid_csv)
    df_anime = load_and_validate(args.anime_csv)

    # Pair rows by clip name; results.csv is in scoring order, not test-set order
    paired = df_roid.merge(df_anime, on="clip", suffixes=("_roid", "_anime"))
    if len(paired) == 0:
        print("[ERROR] No clips in common between the two files.")
        sys.exit(1)
    if len(paired) != len(df_roid) or len(paired) != len(df_anime):
        print(
            f"[WARNING] Only {len(paired)} clips are in both files "
            f"(ROID-AI {len(df_roid)}, Anime Interp {len(df_anime)}); "
            "testing the common clips only."
        )

    n_samples = len(paired)

    # ── Print header ─────────────────────────────────────────────────
    print("=" * 72)
    print("  Wilcoxon Signed-Rank Test Results")
    print("  ROID-AI  vs  Anime Interp")
    print("=" * 72)
    print(f"  Confidence Level : 95% (alpha = {ALPHA})")
    print(f"  Test Type        : One-tailed")
    print(f"  Sample Size (N)  : {n_samples}")
    print(f"  Zero Method      : wilcox (zero differences discarded)")
    if args.holm:
        print(f"  Multiple Comparison : Holm ({len(METRICS)} tests)")
    else:
        print(f"  Multiple Comparison : None")
    if args.effect:
        print(f"  Effect Size      : Rank-biserial + Hodges-Lehmann (one-sided 95% CI)")
    else:
        print(f"  Effect Size      : None")
    print("=" * 72)
    print()

    # ── Run tests ────────────────────────────────────────────────────
    results = []

    for col, cfg in METRICS.items():
        label = cfg["label"]
        direction = cfg["direction"]

        roid_vals = paired[f"{col}_roid"].values.astype(float)
        anime_vals = paired[f"{col}_anime"].values.astype(float)

        stat, p_value = run_wilcoxon_test(roid_vals, anime_vals, direction)

        significant = p_value < ALPHA

        # Compute descriptive stats
        mean_roid = np.mean(roid_vals)
        mean_anime = np.mean(anime_vals)
        mean_diff = mean_roid - mean_anime

        if direction == "greater":
            h_a = f"ROID-AI > Anime Interp ({label})"
        else:
            h_a = f"ROID-AI < Anime Interp ({label})"

        result_dict = {
            "metric": label,
            "column": col,
            "direction": direction,
            "h_a": h_a,
            "mean_roid": mean_roid,
            "mean_anime": mean_anime,
            "mean_diff": mean_diff,
            "statistic": stat,
            "p_value": p_value,
            "significant": significant,
        }

        # Effect sizes (only when --effect is passed)
        if args.effect:
            d_oriented = orient_differences(roid_vals, anime_vals, direction)
            r_rb = compute_rank_biserial(d_oriented)
            hl_median, ci_lower = compute_hodges_lehmann(d_oriented, ALPHA)
            result_dict["r_rb"] = r_rb
            result_dict["r_rb_label"] = rank_biserial_label(r_rb)
            result_dict["hl_median"] = hl_median
            result_dict["ci_lower"] = ci_lower

        results.append(result_dict)

    # ── Holm correction (only when --holm is passed) ─────────────────
    if args.holm:
        from statsmodels.stats.multitest import multipletests

        p_raw = [r["p_value"] for r in results]
        reject, p_adjusted, _, _ = multipletests(p_raw, alpha=ALPHA, method="holm")

        for r, p_adj, rej in zip(results, p_adjusted, reject):
            r["p_holm"] = p_adj
            r["significant_holm"] = bool(rej)

    # ── Display results ──────────────────────────────────────────────
    for r in results:
        sig_str = "✓ SIGNIFICANT" if r["significant"] else "✗ NOT significant"

        header = f"--- {r['metric']} {'-' * (60 - len(r['metric']))}---"
        print(header)
        print(f"|  Ha : {r['h_a']}")
        print(f"|")
        print(f"|  Mean ROID-AI      : {r['mean_roid']:.6f}")
        print(f"|  Mean Anime Interp : {r['mean_anime']:.6f}")
        print(f"|  Mean Difference   : {r['mean_diff']:+.6f}")
        print(f"|")
        print(f"|  W-statistic       : {r['statistic']:.2f}")
        print(f"|  p-value           : {r['p_value']:.6e}")
        if args.holm:
            print(f"|  p-holm            : {r['p_holm']:.6e}")
        print(f"|  alpha             : {ALPHA}")
        print(f"|")
        print(f"|  Result            : {sig_str}")
        if args.holm:
            holm_str = (
                "✓ SIGNIFICANT (Holm)"
                if r["significant_holm"]
                else "✗ NOT significant (Holm)"
            )
            print(f"|  Holm Result       : {holm_str}")
        if args.effect:
            # Effect size block (positive = ROID-AI better orientation)
            print(f"|")
            print(f"|  Rank-biserial r   : {r['r_rb']:+.4f} ({r['r_rb_label']})")
            print(f"|  HL median diff    : {r['hl_median']:+.6e}")
            print(f"|  95% one-sided CI  : [{r['ci_lower']:.6e}, +inf)")
            print(f"|  (positive = ROID-AI better)")
        print(f"{'=' * 68}")
        print()

    # ── Summary table ────────────────────────────────────────────────
    print("=" * 72)
    print("  SUMMARY")
    print("=" * 72)

    if args.holm and args.effect:
        # Full table: Holm + Effect columns
        # Split into two sub-tables to keep it readable
        # Table 1: core stats + Holm
        print("  [Test Results]")
        print(
            f"  {'Metric':<25} {'W-stat':>12} {'p-value':>14} "
            f"{'Result':>15} {'p-holm':>14} {'Holm Result':>17}"
        )
        print(
            f"  {'-'*25} {'-'*12} {'-'*14} "
            f"{'-'*15} {'-'*14} {'-'*17}"
        )
        for r in results:
            sig_str = "Significant" if r["significant"] else "Not Signif."
            holm_sig = "Significant" if r["significant_holm"] else "Not Signif."
            print(
                f"  {r['metric']:<25} {r['statistic']:>12.2f} "
                f"{r['p_value']:>14.6e} {sig_str:>15} "
                f"{r['p_holm']:>14.6e} {holm_sig:>17}"
            )
        print()
        # Table 2: effect sizes
        print("  [Effect Sizes]  (positive = ROID-AI better)")
        print(
            f"  {'Metric':<25} {'r':>8} {'HL diff':>14} {'CI lower':>14}"
        )
        print(
            f"  {'-'*25} {'-'*8} {'-'*14} {'-'*14}"
        )
        for r in results:
            print(
                f"  {r['metric']:<25} {r['r_rb']:>+8.4f} "
                f"{r['hl_median']:>+14.6e} {r['ci_lower']:>14.6e}"
            )

    elif args.holm:
        # Extended table with Holm columns
        print(
            f"  {'Metric':<25} {'W-stat':>12} {'p-value':>14} "
            f"{'Result':>15} {'p-holm':>14} {'Holm Result':>17}"
        )
        print(
            f"  {'-'*25} {'-'*12} {'-'*14} "
            f"{'-'*15} {'-'*14} {'-'*17}"
        )
        for r in results:
            sig_str = "Significant" if r["significant"] else "Not Signif."
            holm_sig = "Significant" if r["significant_holm"] else "Not Signif."
            print(
                f"  {r['metric']:<25} {r['statistic']:>12.2f} "
                f"{r['p_value']:>14.6e} {sig_str:>15} "
                f"{r['p_holm']:>14.6e} {holm_sig:>17}"
            )

    elif args.effect:
        # Table with effect size columns
        print(
            f"  {'Metric':<25} {'W-stat':>12} {'p-value':>14} "
            f"{'Result':>15} {'r':>8} {'HL diff':>14} {'CI lower':>14}"
        )
        print(
            f"  {'-'*25} {'-'*12} {'-'*14} "
            f"{'-'*15} {'-'*8} {'-'*14} {'-'*14}"
        )
        for r in results:
            sig_str = "Significant" if r["significant"] else "Not Signif."
            print(
                f"  {r['metric']:<25} {r['statistic']:>12.2f} "
                f"{r['p_value']:>14.6e} {sig_str:>15} "
                f"{r['r_rb']:>+8.4f} {r['hl_median']:>+14.6e} "
                f"{r['ci_lower']:>14.6e}"
            )

    else:
        # Original table (unchanged)
        print(f"  {'Metric':<25} {'W-stat':>12} {'p-value':>14} {'Result':>15}")
        print(f"  {'-'*25} {'-'*12} {'-'*14} {'-'*15}")
        for r in results:
            sig_str = "Significant" if r["significant"] else "Not Signif."
            print(
                f"  {r['metric']:<25} {r['statistic']:>12.2f} "
                f"{r['p_value']:>14.6e} {sig_str:>15}"
            )

    print("=" * 72)

    # Footnotes
    if args.holm:
        print()
        print(f"  p-holm = Holm-adjusted p-value; family = {len(METRICS)} metrics.")
    if args.effect:
        print()
        print("  r = rank-biserial correlation (positive = ROID-AI better).")
        print("  HL diff = Hodges-Lehmann median difference (positive = ROID-AI better).")
        print("  CI lower = lower bound of one-sided 95% CI [CI lower, +inf) for the HL diff.")


if __name__ == "__main__":
    main()
