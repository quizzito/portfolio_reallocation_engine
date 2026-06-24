"""
optimizer.py
Portfolio Reallocation Engine: Multi-Armed Bandit with Thompson Sampling
and Mean-Variance optimization for programmatic budget allocation.

Core Mechanics:
  - Fits logarithmic saturation curves per platform from rolling data.
  - Uses Thompson Sampling (Beta-conjugate on Bernoulli revenue efficiency)
    to estimate each platform's expected marginal return.
  - Identifies channels below the dynamic MER safety threshold.
  - Calculates delta budgets (ΔB) to subtract from lagging channels
    and routes capital to highest-upside channels.
  - Freezes a randomized 10% control group from any adjustments.
"""

import numpy as np
import pandas as pd
import yaml
import logging
from pathlib import Path
from scipy.optimize import curve_fit
from dataclasses import dataclass, field
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent.parent / "config" / "settings.yaml"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"

with open(CONFIG_PATH, "r") as f:
    CONFIG = yaml.safe_load(f)

OPT_CFG = CONFIG["optimizer"]
BUDGET_CFG = CONFIG["budget"]
N_THOMPSON_SAMPLES = OPT_CFG["thompson_samples"]
CONTROL_PCT = OPT_CFG["control_group_pct"]
MER_FLOOR = OPT_CFG["efficiency_floor_mer"]
TOTAL_DAILY_BUDGET = BUDGET_CFG["total_daily"]


# ─── Data Classes ──────────────────────────────────────────────────────────────

@dataclass
class PlatformState:
    """Holds the current optimization state for a single ad platform."""
    name: str
    current_budget: float
    alpha_hat: float = 0.0            # Fitted saturation α
    beta_hat: float = 0.0             # Fitted saturation β
    marginal_roi_7d: float = 0.0      # Latest 7-day rolling ROI
    blended_mer: float = 0.0          # Latest blended MER for context
    thompson_expected_roi: float = 0.0
    is_control: bool = False           # True = frozen from adjustments
    delta_budget: float = 0.0         # Signed adjustment in USD (+ = gain, - = cut)
    saturation_percentile: float = 0.0  # Where on the curve this platform sits (0–1)


@dataclass
class OptimizationResult:
    """Captures the full output of one optimization cycle."""
    date: str
    region: str
    platform_states: list[PlatformState] = field(default_factory=list)
    total_budget_reallocated: float = 0.0
    control_campaigns: list[str] = field(default_factory=list)
    recommendation_log: list[str] = field(default_factory=list)


# ─── Saturation Curve Fitting ──────────────────────────────────────────────────

def log_saturation(x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """Y = alpha * ln(beta * X + 1)"""
    return alpha * np.log(beta * x + 1)


def fit_saturation_curve(
    spend_series: np.ndarray,
    revenue_series: np.ndarray,
    platform_name: str
) -> tuple[float, float]:
    """
    Fits logarithmic saturation parameters (α, β) from historical
    spend → revenue pairs using non-linear least squares.

    Falls back to config priors if insufficient data or fit fails.
    """
    try:
        if len(spend_series) < 5:
            raise ValueError("Insufficient data for curve fitting.")

        # Bounds: alpha in (0, 1e6), beta in (1e-6, 1.0)
        p0 = [10000, 0.001]
        bounds = ([0, 1e-7], [1e6, 1.0])

        popt, _ = curve_fit(
            log_saturation,
            spend_series,
            revenue_series,
            p0=p0,
            bounds=bounds,
            maxfev=5000
        )
        alpha_hat, beta_hat = popt
        logger.debug(f"[{platform_name}] Curve fit: α={alpha_hat:.1f}, β={beta_hat:.6f}")
        return float(alpha_hat), float(beta_hat)

    except Exception as e:
        logger.warning(f"[{platform_name}] Curve fit failed ({e}). Using config priors.")
        priors = CONFIG["platforms"].get(platform_name, {"alpha": 9000, "beta": 0.001})
        return float(priors["alpha"]), float(priors["beta"])


# ─── Thompson Sampling ─────────────────────────────────────────────────────────

def thompson_sample_roi(
    marginal_roi_7d: float,
    n_samples: int = N_THOMPSON_SAMPLES
) -> float:
    """
    Thompson Sampling using a Normal approximation of the ROI posterior.

    We model each platform's ROI as a Gaussian:
        μ  = observed 7-day marginal ROI
        σ  = 20% of |μ| (calibrated uncertainty; tighter = more exploitation)

    We draw N samples from this posterior and return the mean of the
    top quartile — an optimistic-but-bounded estimate that encourages
    exploration of channels with positive variance.

    Args:
        marginal_roi_7d: Observed rolling 7-day ROI for the platform.
        n_samples:       Number of Monte Carlo samples.

    Returns:
        Thompson-estimated expected ROI (scalar).
    """
    mu = marginal_roi_7d
    sigma = max(abs(mu) * 0.20, 0.05)   # At least 5% σ floor to prevent collapse

    samples = np.random.normal(mu, sigma, n_samples)
    # Return mean of top 25% of samples (UCB-like optimism)
    top_quartile = np.percentile(samples, 75)
    return float(top_quartile)


# ─── Saturation Percentile ─────────────────────────────────────────────────────

def compute_saturation_percentile(
    current_spend: float,
    alpha: float,
    beta: float,
    max_spend: float = 100_000
) -> float:
    """
    Estimates where on the saturation curve the current spend level sits.

    Percentile = marginal_revenue(current_spend) / marginal_revenue(max_spend)

    A score close to 0 = early on the curve (high marginal upside).
    A score close to 1 = deep saturation (low marginal upside).
    """
    current_revenue = log_saturation(np.array([current_spend]), alpha, beta)[0]
    max_revenue = log_saturation(np.array([max_spend]), alpha, beta)[0]
    return float(np.clip(current_revenue / max_revenue, 0.0, 1.0))


# ─── Control Group Assignment ──────────────────────────────────────────────────

def assign_control_group(campaign_ids: list[str], seed: int = 42) -> set[str]:
    """
    Randomly freezes CONTROL_PCT of campaigns as a holdout group.
    Frozen campaigns receive zero budget adjustments this cycle.

    Seeded for reproducibility within a given optimization run.
    """
    rng = np.random.default_rng(seed)
    n_control = max(1, int(len(campaign_ids) * CONTROL_PCT))
    control_set = set(rng.choice(campaign_ids, size=n_control, replace=False))
    logger.info(f"[Control Group] {len(control_set)} / {len(campaign_ids)} campaigns frozen.")
    return control_set


# ─── Delta Budget Calculation ──────────────────────────────────────────────────

def calculate_delta_budgets(
    platform_states: list[PlatformState]
) -> list[PlatformState]:
    """
    Identifies underperforming channels (ROI < MER floor) and
    reallocates their surplus budget to channels with the highest
    marginal upside (lowest saturation percentile).

    Reallocation Algorithm:
      1. Identify "losers": platforms where thompson_expected_roi < MER_FLOOR - 1
         (i.e., blended MER equivalent is below the safety threshold).
      2. Calculate ΔB for each loser = 20% of current budget (graduated cut).
      3. Identify "winners": platforms with saturation_percentile < 0.5.
      4. Distribute freed capital to winners weighted by inverse saturation score.
      5. Skip any control-group platforms in both winner and loser pools.

    Budget conservation: Σ(all ΔB) = 0  (closed-loop reallocation).
    """
    active = [p for p in platform_states if not p.is_control]
    
    # Flag losers: ROI converts to MER as ROI + 1
    losers = [p for p in active if (p.thompson_expected_roi + 1) < MER_FLOOR]
    winners = [p for p in active if p.saturation_percentile < 0.50 and p not in losers]

    total_freed = 0.0

    for loser in losers:
        cut = loser.current_budget * 0.20   # Graduated 20% cut
        loser.delta_budget = -round(cut, 2)
        total_freed += cut
        logger.info(
            f"[REALLOCATE] Cut {loser.name}: -${cut:,.2f} "
            f"(7d ROI={loser.thompson_expected_roi:.2%}, "
            f"sat={loser.saturation_percentile:.2f})"
        )

    if total_freed == 0 or not winners:
        logger.info("[REALLOCATE] No reallocation needed. All channels above threshold.")
        return platform_states

    # Distribute to winners: weight by inverse saturation (lower sat = more budget)
    inverse_sat_scores = np.array([1 - p.saturation_percentile for p in winners])
    weights = inverse_sat_scores / inverse_sat_scores.sum()

    for winner, weight in zip(winners, weights):
        gain = total_freed * weight
        winner.delta_budget = round(gain, 2)
        logger.info(
            f"[REALLOCATE] Boost {winner.name}: +${gain:,.2f} "
            f"(sat={winner.saturation_percentile:.2f}, weight={weight:.2%})"
        )

    # Verify budget conservation
    net_delta = sum(p.delta_budget for p in platform_states)
    if abs(net_delta) > 0.01:
        logger.warning(f"[REALLOCATE] Budget conservation check FAILED: net ΔB = ${net_delta:.2f}")
    else:
        logger.info(f"[REALLOCATE] Budget conservation verified: net ΔB = ${net_delta:.4f}")

    return platform_states


# ─── Main Optimizer ────────────────────────────────────────────────────────────

def run_optimizer(
    rolling_df: pd.DataFrame,
    campaign_ids: Optional[list[str]] = None,
    target_date: Optional[str] = None,
) -> list[OptimizationResult]:
    """
    Runs one optimization cycle per date × region slice.

    Steps per slice:
      1. Filter rolling metrics to the most recent available window.
      2. Fit saturation curves per platform.
      3. Thompson-sample each platform's expected ROI.
      4. Compute saturation percentile.
      5. Assign control group.
      6. Calculate delta budgets (ΔB).
      7. Package into OptimizationResult.

    Args:
        rolling_df:   Output of pipeline.compute_rolling_metrics()
        campaign_ids: Full list of campaign IDs (for control group seeding)
        target_date:  If set, only optimize for this date (YYYY-MM-DD).
                      Otherwise, optimize the latest date available.

    Returns:
        List of OptimizationResult objects, one per region.
    """
    if target_date:
        eval_date = pd.Timestamp(target_date)
    else:
        eval_date = rolling_df["date"].max()

    logger.info(f"\n{'='*60}")
    logger.info(f"OPTIMIZER CYCLE — Date: {eval_date.date()}")
    logger.info(f"{'='*60}")

    # Synthetic campaign ID pool if not provided
    if campaign_ids is None:
        campaign_ids = [f"CMP-{i:05d}" for i in range(1, 201)]

    control_set = assign_control_group(campaign_ids)
    results = []

    for region in rolling_df["region"].unique():
        region_df = rolling_df[
            (rolling_df["date"] == eval_date) &
            (rolling_df["region"] == region)
        ].copy()

        if region_df.empty:
            logger.warning(f"No data for {region} on {eval_date.date()}. Skipping.")
            continue

        # Historical data for curve fitting: last 30 days
        history_df = rolling_df[
            (rolling_df["region"] == region) &
            (rolling_df["date"] <= eval_date) &
            (rolling_df["date"] >= eval_date - pd.Timedelta(days=30))
        ]

        result = OptimizationResult(
            date=str(eval_date.date()),
            region=region,
            control_campaigns=list(control_set),
        )

        platform_states = []

        for _, row in region_df.iterrows():
            platform = row["platform"]

            # Historical spend and attributed revenue for curve fitting
            platform_history = history_df[history_df["platform"] == platform]
            spend_arr = platform_history["total_spend"].values
            revenue_arr = platform_history["attributed_revenue"].values \
                if "attributed_revenue" in platform_history.columns \
                else platform_history["total_spend"].values * 2  # fallback

            alpha_hat, beta_hat = fit_saturation_curve(spend_arr, revenue_arr, platform)

            current_budget = row["total_spend"]
            marginal_roi_7d = row.get("marginal_roi_7d", row.get("marginal_roi_7d", 0.5))
            
            expected_roi = thompson_sample_roi(marginal_roi_7d)
            sat_pct = compute_saturation_percentile(current_budget, alpha_hat, beta_hat)

            # Control group: is any campaign in this platform's pool frozen?
            platform_campaigns = [c for c in campaign_ids if hash(platform + c) % 10 == 0]
            is_control = bool(set(platform_campaigns) & control_set)

            state = PlatformState(
                name=platform,
                current_budget=current_budget,
                alpha_hat=alpha_hat,
                beta_hat=beta_hat,
                marginal_roi_7d=marginal_roi_7d,
                thompson_expected_roi=expected_roi,
                saturation_percentile=sat_pct,
                is_control=is_control,
            )
            platform_states.append(state)

        # Run delta budget calculation
        platform_states = calculate_delta_budgets(platform_states)
        result.platform_states = platform_states
        result.total_budget_reallocated = sum(
            abs(p.delta_budget) for p in platform_states if p.delta_budget > 0
        )

        # Build human-readable recommendation log
        for p in platform_states:
            new_budget = p.current_budget + p.delta_budget
            log_line = (
                f"[{region}] {p.name.upper()}: "
                f"Budget ${p.current_budget:,.0f} → ${new_budget:,.0f} "
                f"(ΔB={p.delta_budget:+,.0f}) | "
                f"Thompson ROI={p.thompson_expected_roi:.2%} | "
                f"Sat={p.saturation_percentile:.2f} | "
                f"{'🔒 CONTROL' if p.is_control else '✅ ACTIVE'}"
            )
            result.recommendation_log.append(log_line)
            logger.info(log_line)

        logger.info(
            f"[{region}] Total Reallocated: ${result.total_budget_reallocated:,.2f}"
        )
        results.append(result)

    return results


# ─── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    rolling_df = pd.read_parquet(PROCESSED_DIR / "rolling_metrics.parquet")
    results = run_optimizer(rolling_df)

    print("\n" + "="*60)
    print("OPTIMIZATION SUMMARY")
    print("="*60)
    for r in results:
        print(f"\nDate: {r.date} | Region: {r.region}")
        print(f"  Total Reallocated: ${r.total_budget_reallocated:,.2f}")
        print(f"  Control Campaigns: {len(r.control_campaigns)} frozen")
        for line in r.recommendation_log:
            print(f"  {line}")