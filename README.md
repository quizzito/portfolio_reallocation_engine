# Portfolio Reallocation Engine

> Programmatic, cross-platform media budget allocation using Multi-Armed Bandit optimization and real-time API execution.

Replaces manual media buying with a closed-loop engine that runs daily:
**ingest → reconcile → optimize → activate.**

---

## The Problem It Solves

Ad platforms (Meta, Google, TikTok) each report their own ROAS — inflated by 15–30% due to multi-touch attribution overlap. Human media buyers make allocation decisions against three self-serving stories, three days late. This engine replaces that process with a single source of truth (your ERP) and a mathematically principled reallocation algorithm that runs at 6 AM before anyone opens a spreadsheet.

---

## Architecture

```
generate_data.py  →  pipeline.py  →  optimizer.py  →  activation.py
      |                   |                |                 |
 90-day synthetic    Blended MER +    Delta budgets      API calls to
 ad + ERP data      rolling CPA/ROI   per platform     Meta/Google/TikTok
```

---

## Repository Structure

```
portfolio_reallocation_engine/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── config/
│   └── settings.yaml          # All tunable parameters
│
├── data/
│   ├── raw/                   # generate_data.py output (gitignored)
│   └── processed/             # pipeline.py output (gitignored)
│
├── src/
│   ├── generate_data.py       # 90-day synthetic dataset: saturation + noise + seasonality
│   ├── pipeline.py            # Merge, Blended MER, rolling 3d/7d CPA & ROI
│   ├── optimizer.py           # MAB Thompson Sampling + ΔB reallocation engine
│   └── activation.py         # Mock Meta / Google / TikTok API calls
│
└── logs/
    └── api_calls.jsonl        # Append-only audit trail (gitignored)
```

---

## Setup

**Requirements:** Python 3.11+

```bash
git clone https://github.com/your-org/portfolio_reallocation_engine
cd portfolio_reallocation_engine

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\Activate.ps1       # Windows PowerShell

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Run

Execute in order. Each script reads from the previous step's output.

```bash
python src/generate_data.py    # → data/raw/*.parquet
python src/pipeline.py         # → data/processed/*.parquet
python src/optimizer.py        # → prints delta budget recommendations
python src/activation.py       # → prints mock API payloads (dry run)
```

**Expected output from activation.py:**
```
======================================================================
  ACTIVATION ENGINE — DRY RUN MODE
======================================================================

  Region: US-East | Date: 2024-03-31
  Reallocating: $1,200.00

----------------------------------------------------------------------
  [DRY RUN] META GRAPH API — POST /v19.0/META-07391
----------------------------------------------------------------------
{
    "campaign_id": "META-07391",
    "daily_budget": 914000,
    "bid_strategy": "LOWEST_COST_WITH_MIN_ROAS",
    "roas_average_floor": 2.95,
    ...
}

  [CONTROL] TIKTOK — Budget frozen at $4,800.00

======================================================================
  ACTIVATION COMPLETE — 2 API calls executed.
======================================================================
```

---

## Key Configuration (`config/settings.yaml`)

| Parameter | Default | Description |
|---|---|---|
| `budget.total_daily` | `50000` | Total daily spend pool across all platforms (USD) |
| `optimizer.efficiency_floor_mer` | `1.5` | Blended MER below which a channel gets cut |
| `optimizer.control_group_pct` | `0.10` | % of campaigns frozen for incrementality measurement |
| `optimizer.rolling_windows` | `[3, 7]` | Rolling window sizes for CPA/ROI calculation (days) |
| `optimizer.thompson_samples` | `1000` | Monte Carlo draws per Thompson Sampling cycle |
| `platforms.meta.alpha` | `12000` | Saturation curve scaling coefficient for Meta |
| `platforms.meta.beta` | `0.0008` | Saturation sensitivity for Meta (lower = saturates slower) |

Tune `alpha` and `beta` per platform to match your actual observed CPMs and revenue yield.

---

## How the Optimizer Works

**Signal:** Blended MER = `Σ(ERP Revenue) / Σ(Total Ad Spend)` — the single un-siloed efficiency number derived from your actual financial data, not platform-reported conversions.

**Model:** Each platform is treated as a financial asset with a logarithmic return curve `Y = α·ln(β·X + 1)`. The optimizer fits this curve daily from rolling 30-day history.

**Decision:** Thompson Sampling draws from each platform's posterior ROI distribution and returns the top-quartile estimate. Platforms below the MER floor get a 20% graduated budget cut. Freed capital flows to channels lowest on their saturation curve (highest marginal upside), weighted by inverse saturation score.

**Control:** 10% of campaigns are randomly frozen each cycle. Their performance serves as the continuous holdout baseline — the only credible way to measure whether the engine is actually driving incremental revenue.

---

## Going Live

1. Store real API credentials in `.env` (never commit this file)

```bash
META_ACCESS_TOKEN=your_token_here
GOOGLE_ADS_DEVELOPER_TOKEN=your_token_here
GOOGLE_ADS_CUSTOMER_ID=your_customer_id
TIKTOK_ACCESS_TOKEN=your_token_here
```

2. Replace stub functions in `activation.py` with authenticated SDK clients:
   - Meta: `facebook-business` Python SDK
   - Google: `google-ads` Python client library
   - TikTok: `python-tiktok` or direct `requests` with Access-Token header

3. Flip the dry-run flag:

```python
activate_from_optimizer_results(results, is_dry_run=False)
```

4. Schedule via cron or Airflow:

```bash
# Run daily at 6 AM
0 6 * * * cd /path/to/project && source .venv/bin/activate && python src/optimizer.py && python src/activation.py
```

---

## Extending the Engine

| Extension | Where |
|---|---|
| Add Pinterest / Snapchat | `generate_data.py` + `activation.py` |
| Replace synthetic with live API pulls | `generate_data.py` → swap with platform API ingestion |
| Add Slack/email alerts on large reallocations | `optimizer.py` → add alert hook in `calculate_delta_budgets()` |
| Persist results to a database | `optimizer.py` → write `OptimizationResult` to PostgreSQL/BigQuery |
| Visualize MER trends | `pipeline.py` → add matplotlib chart export |

---

## Dependencies

```
pandas==2.2.2        # Data manipulation
numpy==1.26.4        # Numerical operations
scipy==1.13.0        # Curve fitting (saturation model)
duckdb==0.10.3       # In-process SQL audits
PyYAML==6.0.1        # Config management
pyarrow==16.1.0      # Parquet I/O
requests==2.31.0     # HTTP (production API calls)
matplotlib==3.9.0    # Optional charting
scikit-learn==1.4.2  # Optional ML extensions
```

---

## Known Limitations

- Saturation curves are fit on synthetic data. In production, fit on 90+ days of real spend/revenue pairs per platform.
- Thompson Sampling uses a Normal posterior approximation. For higher-stakes deployments, consider a full Bayesian update with conjugate Beta priors on conversion probability.
- The 20% graduated cut is a conservative default. Adjust in `calculate_delta_budgets()` based on your campaign learning period sensitivity.
- Control group assignment is seeded per run. For longitudinal experiments, persist the seed and control set to a database across cycles.

---

## License

MIT. Not financial advice. Validate all budget decisions against your own business constraints before going live.