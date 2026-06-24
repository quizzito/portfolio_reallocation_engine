"""
activation.py
Mock API Activation Layer — simulates programmatic POST calls to
Meta Graph API and Google Ads API with the optimizer's budget deltas.

In production, replace stub functions with authenticated HTTP clients
using official SDKs:
  - Meta: facebook-business Python SDK
  - Google: google-ads Python client library
"""

import json
import time
import logging
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent.parent / "config" / "settings.yaml"
LOG_DIR = Path(__file__).parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

with open(CONFIG_PATH, "r") as f:
    CONFIG = yaml.safe_load(f)


# ─── API Response Stub ─────────────────────────────────────────────────────────

@dataclass
class MockAPIResponse:
    status_code: int
    platform: str
    payload: dict
    timestamp: str
    success: bool
    message: str


# ─── Meta Graph API Stub ───────────────────────────────────────────────────────

def post_meta_budget_update(
    campaign_id: str,
    new_daily_budget_usd: float,
    target_roas: float,
    region: str,
    is_dry_run: bool = True
) -> MockAPIResponse:
    """
    Simulates a POST to Meta Graph API to update a campaign's daily budget
    and target ROAS bid constraint.

    Real endpoint (production):
        POST https://graph.facebook.com/v19.0/{campaign_id}
            ?access_token={ACCESS_TOKEN}
        Body: {"daily_budget": <cents>, "bid_strategy": "LOWEST_COST_WITH_MIN_ROAS",
               "roas_average_floor": <floor>}

    Args:
        campaign_id:           Meta campaign ID string.
        new_daily_budget_usd:  New daily budget in USD.
        target_roas:           Target ROAS floor (e.g. 2.5 = 250% return).
        region:                Geographic targeting context.
        is_dry_run:            If True, logs only (no real HTTP call).
    """
    # Meta API requires budget in cents (integer)
    budget_cents = int(new_daily_budget_usd * 100)

    payload = {
        "campaign_id": campaign_id,
        "daily_budget": budget_cents,
        "bid_strategy": "LOWEST_COST_WITH_MIN_ROAS",
        "roas_average_floor": round(target_roas, 2),
        "targeting": {"geo_locations": {"regions": [region]}},
        "effective_status": "ACTIVE",
        "updated_by": "portfolio_reallocation_engine_v1",
        "timestamp_utc": datetime.utcnow().isoformat(),
    }

    _log_api_call("META GRAPH API", "POST", f"/v19.0/{campaign_id}", payload, is_dry_run)

    # Simulate network latency
    if not is_dry_run:
        time.sleep(0.12)

    return MockAPIResponse(
        status_code=200,
        platform="meta",
        payload=payload,
        timestamp=datetime.utcnow().isoformat(),
        success=True,
        message=f"Campaign {campaign_id} budget updated to ${new_daily_budget_usd:,.2f}/day"
    )


# ─── Google Ads API Stub ───────────────────────────────────────────────────────

def post_google_budget_update(
    campaign_id: str,
    new_daily_budget_usd: float,
    target_cpa_usd: float,
    target_roas: float,
    region: str,
    is_dry_run: bool = True
) -> MockAPIResponse:
    """
    Simulates a POST to Google Ads API (REST) to update budget and
    target CPA / ROAS bid constraints.

    Real endpoint (production):
        PATCH https://googleads.googleapis.com/v16/customers/{customer_id}/campaigns/{campaign_id}
        Headers: {"developer-token": ..., "Authorization": "Bearer <token>"}
        Body: CampaignBudget + BiddingStrategy resource patch

    Args:
        campaign_id:           Google Ads campaign ID.
        new_daily_budget_usd:  New daily budget in USD.
        target_cpa_usd:        Target Cost Per Acquisition in USD.
        target_roas:           Target Return on Ad Spend (multiplier, e.g. 3.0).
        region:                Geographic targeting label for logging.
        is_dry_run:            If True, logs only.
    """
    # Google Ads API uses micros (1 USD = 1,000,000 micros)
    budget_micros = int(new_daily_budget_usd * 1_000_000)
    cpa_micros = int(target_cpa_usd * 1_000_000)

    payload = {
        "resource_name": f"customers/1234567890/campaigns/{campaign_id}",
        "campaign_budget": {
            "amount_micros": budget_micros,
            "delivery_method": "STANDARD",
        },
        "bidding_strategy_type": "TARGET_ROAS",
        "target_roas": {
            "target_roas": round(target_roas, 4),
        },
        "target_cpa": {
            "target_cpa_micros": cpa_micros,
        },
        "geo_target_type": "PRESENCE",
        "geo_targets": [region],
        "updated_by": "portfolio_reallocation_engine_v1",
        "timestamp_utc": datetime.utcnow().isoformat(),
    }

    _log_api_call("GOOGLE ADS API", "PATCH", f"/v16/campaigns/{campaign_id}", payload, is_dry_run)

    if not is_dry_run:
        time.sleep(0.15)

    return MockAPIResponse(
        status_code=200,
        platform="google",
        payload=payload,
        timestamp=datetime.utcnow().isoformat(),
        success=True,
        message=f"Campaign {campaign_id} budget=${new_daily_budget_usd:,.2f}, "
                f"tCPA=${target_cpa_usd:.2f}, tROAS={target_roas:.2f}"
    )


# ─── TikTok Ads API Stub ───────────────────────────────────────────────────────

def post_tiktok_budget_update(
    campaign_id: str,
    new_daily_budget_usd: float,
    bid_price_usd: float,
    region: str,
    is_dry_run: bool = True
) -> MockAPIResponse:
    """
    Simulates a POST to TikTok Ads API to update campaign budget and bid.

    Real endpoint (production):
        POST https://business-api.tiktok.com/open_api/v1.3/campaign/update/
        Headers: {"Access-Token": <token>}
    """
    payload = {
        "advertiser_id": "7000000000000000001",
        "campaign_id": campaign_id,
        "budget": round(new_daily_budget_usd, 2),
        "budget_mode": "BUDGET_MODE_DAY",
        "bid_price": round(bid_price_usd, 2),
        "bid_type": "BID_TYPE_CUSTOM",
        "operation_status": "ENABLE",
        "updated_by": "portfolio_reallocation_engine_v1",
        "timestamp_utc": datetime.utcnow().isoformat(),
    }

    _log_api_call("TIKTOK ADS API", "POST", "/v1.3/campaign/update/", payload, is_dry_run)

    if not is_dry_run:
        time.sleep(0.10)

    return MockAPIResponse(
        status_code=200,
        platform="tiktok",
        payload=payload,
        timestamp=datetime.utcnow().isoformat(),
        success=True,
        message=f"Campaign {campaign_id} budget=${new_daily_budget_usd:,.2f}/day"
    )


# ─── Logger Utility ────────────────────────────────────────────────────────────

def _log_api_call(
    platform: str,
    method: str,
    endpoint: str,
    payload: dict,
    is_dry_run: bool
):
    """Prints a formatted terminal log for each API call simulation."""
    mode = "DRY RUN" if is_dry_run else "LIVE"
    border = "─" * 70
    print(f"\n{border}")
    print(f"  [{mode}] {platform} — {method} {endpoint}")
    print(f"{border}")
    print(json.dumps(payload, indent=4))
    print(f"{border}\n")

    # Persist to log file
    log_entry = {
        "mode": mode,
        "platform": platform,
        "method": method,
        "endpoint": endpoint,
        "payload": payload
    }
    log_path = LOG_DIR / "api_calls.jsonl"
    with open(log_path, "a") as f:
        f.write(json.dumps(log_entry) + "\n")


# ─── Activation Orchestrator ───────────────────────────────────────────────────

def activate_from_optimizer_results(optimizer_results: list, is_dry_run: bool = True):
    """
    Takes the output of optimizer.run_optimizer() and fires the appropriate
    mock API call for each platform × region combination.

    Budget and bid parameters are derived from:
        new_budget = current_budget + delta_budget
        target_roas = thompson_expected_roi + 1
        target_cpa = new_budget / (estimated_daily_conversions + 1)
    """
    responses = []
    
    print("\n" + "="*70)
    print(f"  ACTIVATION ENGINE — {'DRY RUN MODE' if is_dry_run else '⚠️  LIVE MODE'}")
    print("="*70)

    for result in optimizer_results:
        region = result.region
        date = result.date
        
        print(f"\n📍 Region: {region} | Date: {date}")
        print(f"   Reallocating: ${result.total_budget_reallocated:,.2f}")

        for p in result.platform_states:
            if p.is_control:
                print(f"\n   🔒 {p.name.upper()} — CONTROL GROUP: Budget frozen at ${p.current_budget:,.2f}")
                continue

            new_budget = max(p.current_budget + p.delta_budget, 0)
            target_roas = max(p.thompson_expected_roi + 1, 1.0)
            # Rough CPA estimate: assume 1 conversion per $50 spend
            est_daily_conversions = new_budget / 50
            target_cpa = new_budget / max(est_daily_conversions, 1)
            
            mock_campaign_id = f"{'META' if p.name=='meta' else 'GOOG' if p.name=='google' else 'TKTK'}-{hash(region+date+p.name) % 100000:05d}"

            if p.name == "meta":
                resp = post_meta_budget_update(
                    campaign_id=mock_campaign_id,
                    new_daily_budget_usd=new_budget,
                    target_roas=target_roas,
                    region=region,
                    is_dry_run=is_dry_run,
                )
            elif p.name == "google":
                resp = post_google_budget_update(
                    campaign_id=mock_campaign_id,
                    new_daily_budget_usd=new_budget,
                    target_cpa_usd=target_cpa,
                    target_roas=target_roas,
                    region=region,
                    is_dry_run=is_dry_run,
                )
            elif p.name == "tiktok":
                bid_price = target_cpa * 0.8  # Slightly below CPA for headroom
                resp = post_tiktok_budget_update(
                    campaign_id=mock_campaign_id,
                    new_daily_budget_usd=new_budget,
                    bid_price_usd=bid_price,
                    region=region,
                    is_dry_run=is_dry_run,
                )
            else:
                logger.warning(f"Unknown platform: {p.name}. Skipping activation.")
                continue

            print(f"   ✅ {resp.platform.upper()}: {resp.message}")
            responses.append(resp)

    print(f"\n{'='*70}")
    print(f"  ACTIVATION COMPLETE — {len(responses)} API calls executed.")
    print(f"{'='*70}\n")
    return responses


# ─── Standalone Demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Standalone demo: generates synthetic optimizer results and fires mock APIs.
    In production, import run_optimizer from optimizer.py and pass its output here.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    from optimizer import PlatformState, OptimizationResult

    # Synthesize a representative optimizer result for demo
    demo_states = [
        PlatformState(
            name="meta",
            current_budget=8200.00,
            alpha_hat=12000, beta_hat=0.0008,
            marginal_roi_7d=1.85,
            thompson_expected_roi=1.95,
            saturation_percentile=0.38,
            is_control=False,
            delta_budget=+940.00,
        ),
        PlatformState(
            name="google",
            current_budget=10500.00,
            alpha_hat=9500, beta_hat=0.0010,
            marginal_roi_7d=0.60,
            thompson_expected_roi=0.65,
            saturation_percentile=0.81,
            is_control=False,
            delta_budget=-1200.00,
        ),
        PlatformState(
            name="tiktok",
            current_budget=4800.00,
            alpha_hat=7000, beta_hat=0.0015,
            marginal_roi_7d=2.10,
            thompson_expected_roi=2.22,
            saturation_percentile=0.22,
            is_control=True,
            delta_budget=0.00,   # Frozen
        ),
    ]

    demo_result = OptimizationResult(
        date="2024-03-31",
        region="US-East",
        platform_states=demo_states,
        total_budget_reallocated=1200.00,
        control_campaigns=["CMP-00042", "CMP-00089"],
        recommendation_log=[],
    )

    activate_from_optimizer_results([demo_result], is_dry_run=True)