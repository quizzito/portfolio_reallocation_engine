"""
generate_data.py
Generates a 90-day synthetic marketing dataset with realistic
saturation curves, tracking discrepancy, seasonality, and noise.
"""

import numpy as np
import pandas as pd
import yaml
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ─── Load Config ───────────────────────────────────────────────────────────────

CONFIG_PATH = Path(__file__).parent.parent / "config" / "settings.yaml"

with open(CONFIG_PATH, "r") as f:
    CONFIG = yaml.safe_load(f)

SIM = CONFIG["simulation"]
PLATFORM_PARAMS = CONFIG["platforms"]
BUDGET = CONFIG["budget"]

# ─── Saturation Curve ──────────────────────────────────────────────────────────

def log_saturation(spend: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """
    Logarithmic saturation model: Y = alpha * ln(beta * X + 1)
    
    Models the law of diminishing returns:
      - At low spend, marginal revenue is high.
      - At high spend, each additional dollar buys progressively less.
    
    Args:
        spend:  Array of daily spend values in USD.
        alpha:  Scaling coefficient (platform revenue ceiling proxy).
        beta:   Sensitivity parameter (how quickly saturation is reached).
    
    Returns:
        Array of attributed revenue values.
    """
    return alpha * np.log(beta * spend + 1)


# ─── Ad Platform Data ──────────────────────────────────────────────────────────

def generate_platform_data() -> pd.DataFrame:
    """
    Generates a synthetic Ad Platform dataset (Meta, Google, TikTok)
    with daily spend, impressions, clicks, and native_conversions.
    
    Injects:
      - Logarithmic saturation on conversion yield
      - Weekly seasonality (+20% on weekends)
      - Gaussian noise (±8%)
      - 20% platform over-reporting uplift on native_conversions
        to simulate multi-touch attribution inflation
    """
    np.random.seed(42)
    
    start = pd.Timestamp(SIM["start_date"])
    dates = pd.date_range(start, periods=SIM["days"], freq="D")
    regions = SIM["regions"]
    platforms = list(PLATFORM_PARAMS.keys())
    
    records = []
    campaign_counter = 1

    for date in dates:
        day_of_week = date.dayofweek  # 0=Monday, 6=Sunday
        weekend_boost = 1.20 if day_of_week >= 5 else 1.0

        for region in regions:
            for platform in platforms:
                params = PLATFORM_PARAMS[platform]
                alpha = params["alpha"]
                beta = params["beta"]

                # Allocate spend: roughly equal split with ±15% variation
                base_spend = (BUDGET["total_daily"] / (len(regions) * len(platforms)))
                spend_variation = np.random.uniform(0.85, 1.15)
                spend = base_spend * spend_variation

                # Impressions: CPM ~$8 average
                cpm = np.random.uniform(6.0, 12.0)
                impressions = int((spend / cpm) * 1000)

                # Clicks: CTR 1.5–3.5%
                ctr = np.random.uniform(0.015, 0.035)
                clicks = int(impressions * ctr)

                # Attributed revenue via saturation curve
                revenue_attributed = log_saturation(
                    np.array([spend]), alpha, beta
                )[0]

                # Native conversions at ~$55 AOV with weekend boost + noise
                aov = np.random.uniform(48, 65)
                noise = np.random.normal(1.0, 0.08)
                base_conversions = (revenue_attributed / aov) * weekend_boost * noise

                # Platform over-reporting: +15–25% inflation (multi-touch overlap)
                overreport_factor = np.random.uniform(1.15, 1.25)
                native_conversions = max(0, int(base_conversions * overreport_factor))

                records.append({
                    "date": date,
                    "region": region,
                    "platform": platform,
                    "campaign_id": f"CMP-{campaign_counter:05d}",
                    "spend": round(spend, 2),
                    "impressions": impressions,
                    "clicks": clicks,
                    "native_conversions": native_conversions,
                })
                campaign_counter += 1

    df = pd.DataFrame(records)
    logger.info(f"[generate_data] Ad platform records: {len(df):,}")
    return df


# ─── Internal Financials Data ──────────────────────────────────────────────────

def generate_financials_data() -> pd.DataFrame:
    """
    Generates a synthetic Internal Financials dataset (Shopify/Stripe/ERP).
    
    Revenue is the ground-truth figure: ~80% of what ad platforms claim
    in aggregate (accounting for multi-touch over-attribution).
    COGS is set at 42% of gross revenue, typical for DTC e-commerce.
    """
    np.random.seed(99)

    start = pd.Timestamp(SIM["start_date"])
    dates = pd.date_range(start, periods=SIM["days"], freq="D")
    regions = SIM["regions"]
    
    records = []

    for date in dates:
        day_of_week = date.dayofweek
        weekend_boost = 1.18 if day_of_week >= 5 else 1.0

        for region in regions:
            # Baseline revenue per region per day (ERP ground truth)
            base_revenue = np.random.uniform(28000, 42000)
            noise = np.random.normal(1.0, 0.06)
            gross_revenue = base_revenue * weekend_boost * noise

            # AOV ~$58 → derive order count
            aov = np.random.uniform(52, 68)
            order_count = int(gross_revenue / aov)

            # COGS: 42% of gross revenue
            cogs = gross_revenue * 0.42

            records.append({
                "date": date,
                "region": region,
                "gross_revenue": round(gross_revenue, 2),
                "order_count": order_count,
                "cogs": round(cogs, 2),
            })

    df = pd.DataFrame(records)
    logger.info(f"[generate_data] Financials records: {len(df):,}")
    return df


# ─── Save to Disk ──────────────────────────────────────────────────────────────

def main():
    output_dir = Path(__file__).parent.parent / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Generating Ad Platform data...")
    platform_df = generate_platform_data()
    platform_path = output_dir / "ad_platform_data.parquet"
    platform_df.to_parquet(platform_path, index=False)
    logger.info(f"Saved: {platform_path}")

    logger.info("Generating Internal Financials data...")
    financials_df = generate_financials_data()
    financials_path = output_dir / "financials_data.parquet"
    financials_df.to_parquet(financials_path, index=False)
    logger.info(f"Saved: {financials_path}")

    logger.info("Data generation complete.")
    return platform_df, financials_df


if __name__ == "__main__":
    main()