"""
pipeline.py
Cleans, merges, and enriches the raw ad platform and financials data.

Outputs:
  - Blended MER (Marketing Efficiency Ratio) per day/region
  - Rolling 3-day and 7-day Marginal CPA and ROI per platform
"""

import pandas as pd
import numpy as np
import duckdb
import yaml
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent.parent / "config" / "settings.yaml"
RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

with open(CONFIG_PATH, "r") as f:
    CONFIG = yaml.safe_load(f)

WINDOWS = CONFIG["optimizer"]["rolling_windows"]


# ─── Load Raw Data ─────────────────────────────────────────────────────────────

def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("Loading raw data from parquet files...")
    platform_df = pd.read_parquet(RAW_DIR / "ad_platform_data.parquet")
    financials_df = pd.read_parquet(RAW_DIR / "financials_data.parquet")
    
    platform_df["date"] = pd.to_datetime(platform_df["date"])
    financials_df["date"] = pd.to_datetime(financials_df["date"])

    logger.info(f"Platform rows: {len(platform_df):,} | Financials rows: {len(financials_df):,}")
    return platform_df, financials_df


# ─── Clean & Aggregate ─────────────────────────────────────────────────────────

def aggregate_platform(platform_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate platform data from campaign-level to date × region × platform.
    This is the canonical pre-merge shape before joining to ERP financials.
    """
    agg = platform_df.groupby(["date", "region", "platform"], as_index=False).agg(
        total_spend=("spend", "sum"),
        total_impressions=("impressions", "sum"),
        total_clicks=("clicks", "sum"),
        total_native_conversions=("native_conversions", "sum"),
    )
    
    # Derived: Click-Through Rate and native CPA
    agg["ctr"] = agg["total_clicks"] / agg["total_impressions"].replace(0, np.nan)
    agg["native_cpa"] = agg["total_spend"] / agg["total_native_conversions"].replace(0, np.nan)

    logger.info(f"Aggregated platform shape: {agg.shape}")
    return agg


def merge_with_financials(
    platform_agg: pd.DataFrame,
    financials_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge aggregated platform data with ERP financials on date + region.
    
    The resulting frame is the unified view that dissolves platform silos.
    Each row = one platform's contribution within a date × region slice,
    with the true ERP revenue attached for un-siloed MER calculation.
    
    Note: ERP revenue is duplicated across platforms within the same
    date × region slice; the denominator (spend) remains platform-specific
    to support per-channel efficiency scoring.
    """
    merged = pd.merge(
        platform_agg,
        financials_df,
        on=["date", "region"],
        how="left"
    )
    
    null_financials = merged["gross_revenue"].isna().sum()
    if null_financials > 0:
        logger.warning(f"{null_financials} rows have no matching financials — filling forward.")
        merged[["gross_revenue", "order_count", "cogs"]] = (
            merged[["gross_revenue", "order_count", "cogs"]].fillna(method="ffill")
        )
    
    logger.info(f"Merged frame shape: {merged.shape}")
    return merged


# ─── Blended MER Calculation ───────────────────────────────────────────────────

def compute_blended_mer(merged_df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes the daily Blended Marketing Efficiency Ratio:

        Blended MER = Σ(Gross Revenue) / Σ(Total Ad Spend)

    This is the cross-platform, un-siloed efficiency signal.
    Platform-native ROAS figures are intentionally excluded here —
    they inflate apparent efficiency via over-attribution.

    The ERP revenue is deduplicated per date × region before summing.
    """
    # Deduplicated ERP revenue (one true revenue figure per date × region)
    erp_daily = merged_df.groupby(["date", "region"], as_index=False).agg(
        gross_revenue=("gross_revenue", "first"),    # dedup: same value per date/region
        order_count=("order_count", "first"),
        cogs=("cogs", "first"),
        total_spend_all_platforms=("total_spend", "sum"),
    )

    # Blended MER
    erp_daily["blended_mer"] = (
        erp_daily["gross_revenue"] / erp_daily["total_spend_all_platforms"]
    )
    erp_daily["gross_profit"] = erp_daily["gross_revenue"] - erp_daily["cogs"]
    erp_daily["gross_margin_pct"] = erp_daily["gross_profit"] / erp_daily["gross_revenue"]

    logger.info(
        f"Mean Blended MER: {erp_daily['blended_mer'].mean():.2f} | "
        f"Min: {erp_daily['blended_mer'].min():.2f} | "
        f"Max: {erp_daily['blended_mer'].max():.2f}"
    )
    return erp_daily


# ─── Rolling Marginal Efficiency ───────────────────────────────────────────────

def compute_rolling_metrics(merged_df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes rolling Marginal CPA and ROI per platform over
    configurable windows (default: 3-day and 7-day).

    Marginal CPA:
        Rolling sum of spend / rolling sum of ERP-derived order_count
        (using platform's proportional share of orders)

    Marginal ROI:
        Rolling sum of platform_revenue_share / rolling sum of spend - 1
        where platform_revenue_share = gross_revenue * (platform_spend / total_spend)
    """
    # First: attach total spend per date × region to compute platform share
    platform_spend_totals = merged_df.groupby(
        ["date", "region"]
    )["total_spend"].transform("sum")
    
    merged_df = merged_df.copy()
    merged_df["spend_share"] = merged_df["total_spend"] / platform_spend_totals.replace(0, np.nan)
    
    # Attributed revenue and orders based on proportional spend share
    merged_df["attributed_revenue"] = merged_df["gross_revenue"] * merged_df["spend_share"]
    merged_df["attributed_orders"] = merged_df["order_count"] * merged_df["spend_share"]

    result_dfs = []

    for platform, group in merged_df.groupby("platform"):
        group = group.sort_values("date").copy()

        for window in WINDOWS:
            label = f"{window}d"

            group[f"rolling_spend_{label}"] = (
                group["total_spend"].rolling(window, min_periods=1).sum()
            )
            group[f"rolling_orders_{label}"] = (
                group["attributed_orders"].rolling(window, min_periods=1).sum()
            )
            group[f"rolling_revenue_{label}"] = (
                group["attributed_revenue"].rolling(window, min_periods=1).sum()
            )

            group[f"marginal_cpa_{label}"] = (
                group[f"rolling_spend_{label}"] /
                group[f"rolling_orders_{label}"].replace(0, np.nan)
            )
            group[f"marginal_roi_{label}"] = (
                group[f"rolling_revenue_{label}"] /
                group[f"rolling_spend_{label}"].replace(0, np.nan)
            ) - 1

        result_dfs.append(group)

    rolling_df = pd.concat(result_dfs, ignore_index=True)
    logger.info(f"Rolling metrics computed. Shape: {rolling_df.shape}")
    return rolling_df


# ─── DuckDB Spot-Check Query ───────────────────────────────────────────────────

def duckdb_sanity_check(merged_df: pd.DataFrame, erp_daily: pd.DataFrame):
    """
    Runs a quick DuckDB in-memory SQL audit to confirm:
    1. No double-counting in MER denominator.
    2. Tracking discrepancy ratio: native_conversions vs ERP orders.
    """
    con = duckdb.connect()
    con.register("merged", merged_df)
    con.register("erp", erp_daily)

    logger.info("\n[DuckDB Audit] Top 5 rows of Blended MER:")
    result = con.execute("""
        SELECT
            date,
            region,
            ROUND(gross_revenue, 2)              AS erp_revenue,
            ROUND(total_spend_all_platforms, 2)  AS total_spend,
            ROUND(blended_mer, 3)                AS blended_mer
        FROM erp
        ORDER BY date DESC, region
        LIMIT 5
    """).df()
    print(result.to_string(index=False))

    logger.info("\n[DuckDB Audit] Tracking Discrepancy — Platform vs ERP (last 7 days):")
    discrepancy = con.execute("""
        SELECT
            m.platform,
            SUM(m.total_native_conversions)   AS platform_reported_convs,
            SUM(e.order_count)                AS erp_actual_orders,
            ROUND(
                SUM(m.total_native_conversions)::FLOAT /
                NULLIF(SUM(e.order_count), 0),
                3
            )                                 AS overreport_ratio
        FROM merged m
        JOIN erp e USING (date, region)
        WHERE m.date >= (SELECT MAX(date) - INTERVAL '7 days' FROM merged)
        GROUP BY m.platform
        ORDER BY overreport_ratio DESC
    """).df()
    print(discrepancy.to_string(index=False))

    con.close()


# ─── Main Pipeline Entry Point ─────────────────────────────────────────────────

def run_pipeline() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    platform_df, financials_df = load_raw_data()

    platform_agg = aggregate_platform(platform_df)
    merged_df = merge_with_financials(platform_agg, financials_df)
    erp_daily = compute_blended_mer(merged_df)
    rolling_df = compute_rolling_metrics(merged_df)

    duckdb_sanity_check(merged_df, erp_daily)

    # Persist processed outputs
    erp_daily.to_parquet(PROCESSED_DIR / "blended_mer.parquet", index=False)
    rolling_df.to_parquet(PROCESSED_DIR / "rolling_metrics.parquet", index=False)
    logger.info("Pipeline complete. Processed data saved.")

    return merged_df, erp_daily, rolling_df


if __name__ == "__main__":
    run_pipeline()