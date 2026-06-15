#!/usr/bin/env python3
"""Deterministic synthetic-data generator for the Software Architect (ML) take-home.

Emits four CSVs that mimic DriveX's lead → recommendation → conversion funnel over a
perishable, location-bound, one-of-a-kind two-wheeler inventory:

    vehicles.csv   one physical unit per row (listed / sold lifecycle)
    leads.csv      a buyer captured as a lead
    events.csv     a lead's interactions with units (view/inquiry/test_ride/financing)
    outcomes.csv   whether (and which unit) a lead converted on, with a delayed timestamp

The data has *latent structure* so a real model can beat a popularity baseline:
region/store proximity, price-band affinity, brand affinity, and unit recency all push
conversion probability up, on top of noise. Labels are delayed (offline-store style).

Deterministic: fixed RNG seed → identical output every run. No third-party deps
(stdlib only) so every candidate can run it.

Usage:
    python generate.py [--out DIR] [--seed N] [--scale FLOAT]
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from datetime import datetime, timedelta
from pathlib import Path

# --- Domain vocab -----------------------------------------------------------------

REGIONS = ["BLR", "CHN", "HYD", "PUN", "DEL", "KOL"]
BRANDS = ["TVS", "Honda", "Bajaj", "Hero", "Yamaha", "Royal Enfield", "Suzuki"]
# model -> (brand, base_price INR). Royal Enfield skews premium; commuters skew cheap.
MODELS = {
    "Jupiter": ("TVS", 78_000),
    "Apache RTR": ("TVS", 105_000),
    "Activa": ("Honda", 82_000),
    "Shine": ("Honda", 74_000),
    "Pulsar": ("Bajaj", 98_000),
    "Platina": ("Bajaj", 58_000),
    "Splendor": ("Hero", 62_000),
    "FZ": ("Yamaha", 112_000),
    "Classic 350": ("Royal Enfield", 178_000),
    "Hunter 350": ("Royal Enfield", 152_000),
    "Access": ("Suzuki", 84_000),
}
BUDGET_BANDS = ["budget", "mid", "premium"]  # < 80k, 80k–130k, > 130k
SOURCES = ["marketplace", "inquiry_form", "test_ride_booking", "financing_lead"]
EVENT_TYPES = ["view", "inquiry", "test_ride", "financing"]

EPOCH = datetime(2025, 1, 1)  # fixed; no wall-clock so the run is reproducible


def price_band(price: int) -> str:
    if price < 80_000:
        return "budget"
    if price <= 130_000:
        return "mid"
    return "premium"


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# --- Generators -------------------------------------------------------------------


def gen_vehicles(rng: random.Random, n: int) -> list[dict]:
    rows = []
    for i in range(n):
        model = rng.choice(list(MODELS))
        brand, base = MODELS[model]
        year = rng.randint(2016, 2024)
        km = rng.randint(3_000, 60_000)
        # price degrades with age + km, plus condition noise
        age = 2025 - year
        price = int(base * (0.92 ** age) * (1 - km / 400_000) * rng.uniform(0.9, 1.08))
        price = max(35_000, price // 500 * 500)
        listed_offset = rng.randint(0, 120)  # days after EPOCH
        listed_at = EPOCH + timedelta(days=listed_offset, hours=rng.randint(0, 23))
        # ~55% of units sell within the window; sale comes 1–40 days after listing
        if rng.random() < 0.55:
            sold_at = listed_at + timedelta(days=rng.randint(1, 40))
        else:
            sold_at = None
        rows.append(
            {
                "vehicle_id": f"V{i:06d}",
                "brand": brand,
                "model": model,
                "year": year,
                "km": km,
                "price": price,
                "price_band": price_band(price),
                "region": rng.choice(REGIONS),
                "store_id": f"S{rng.randint(0, 149):03d}",
                "listed_at": listed_at.isoformat(),
                "sold_at": sold_at.isoformat() if sold_at else "",
            }
        )
    return rows


def gen_leads(rng: random.Random, n: int) -> list[dict]:
    rows = []
    for i in range(n):
        created = EPOCH + timedelta(days=rng.randint(5, 150), hours=rng.randint(0, 23))
        rows.append(
            {
                "lead_id": f"L{i:06d}",
                "created_at": created.isoformat(),
                "region": rng.choice(REGIONS),
                "budget_band": rng.choices(BUDGET_BANDS, weights=[0.45, 0.4, 0.15])[0],
                # latent brand affinity — not exposed as a feature, only via events
                "_pref_brand": rng.choice(BRANDS),
                "source": rng.choice(SOURCES),
                "returning": int(rng.random() < 0.22),
            }
        )
    return rows


def _affinity_score(lead: dict, v: dict) -> float:
    """Latent propensity that a lead engages with / buys a unit. Drives both events
    and outcomes so the signal is learnable but noisy."""
    s = 0.0
    s += 1.3 if v["region"] == lead["region"] else -1.1          # location-bound
    s += 1.0 if v["price_band"] == lead["budget_band"] else -0.6  # budget fit
    s += 0.9 if v["brand"] == lead["_pref_brand"] else 0.0        # brand affinity
    s += 0.4 * lead["returning"]                                  # returning buyers convert more
    return s


def gen_events_and_outcomes(
    rng: random.Random, leads: list[dict], vehicles: list[dict]
) -> tuple[list[dict], list[dict]]:
    by_region: dict[str, list[dict]] = {}
    for v in vehicles:
        by_region.setdefault(v["region"], []).append(v)

    events: list[dict] = []
    outcomes: list[dict] = []

    for lead in leads:
        created = datetime.fromisoformat(lead["created_at"])
        # candidate units: in-region, already listed at lead time, not yet sold then
        pool = [
            v
            for v in by_region.get(lead["region"], [])
            if datetime.fromisoformat(v["listed_at"]) <= created
            and (not v["sold_at"] or datetime.fromisoformat(v["sold_at"]) > created)
        ]
        if not pool:
            outcomes.append(_outcome(lead, None, created))
            continue

        scored = sorted(pool, key=lambda v: _affinity_score(lead, v) + rng.gauss(0, 0.7), reverse=True)
        n_browse = min(len(scored), rng.randint(3, 10))
        browsed = scored[:n_browse]

        # Emit funnel events per browsed unit. Track which unit got the deepest
        # engagement — that's the realistic candidate to convert on (at most one).
        best_unit = None
        best_base = -math.inf
        test_rode = set()
        for rank, v in enumerate(browsed):
            base = _affinity_score(lead, v)
            t = created + timedelta(hours=rng.randint(0, 72) + rank)
            events.append(_event(lead, v, "view", t))
            if rng.random() < sigmoid(base - 2.5):
                events.append(_event(lead, v, "inquiry", t + timedelta(hours=rng.randint(1, 24))))
                if rng.random() < sigmoid(base - 1.5):
                    events.append(_event(lead, v, "test_ride", t + timedelta(days=rng.randint(1, 5))))
                    test_rode.add(v["vehicle_id"])
                if lead["source"] == "financing_lead" or rng.random() < 0.2:
                    events.append(_event(lead, v, "financing", t + timedelta(days=rng.randint(1, 6))))
            if base > best_base:
                best_base, best_unit = base, v

        # A lead converts on AT MOST its best-matched unit. Single Bernoulli trial so
        # the overall rate stays realistic (~10–15%); a test ride raises the odds.
        converted_on = None
        if best_unit is not None:
            boost = 0.8 if best_unit["vehicle_id"] in test_rode else 0.0
            if rng.random() < sigmoid(best_base - 5.0 + boost):
                converted_on = best_unit

        outcomes.append(_outcome(lead, converted_on, created))

    return events, outcomes


def _event(lead: dict, v: dict, etype: str, ts: datetime) -> dict:
    return {
        "lead_id": lead["lead_id"],
        "vehicle_id": v["vehicle_id"],
        "event_type": etype,
        "ts": ts.isoformat(),
    }


def _outcome(lead: dict, v: dict | None, created: datetime) -> dict:
    if v is None:
        return {
            "lead_id": lead["lead_id"],
            "vehicle_id": "",
            "converted": 0,
            "converted_at": "",
        }
    # offline-store conversions land days later — delayed label
    delay = timedelta(days=random.randint(2, 21))  # noqa: intentional module rng below
    return {
        "lead_id": lead["lead_id"],
        "vehicle_id": v["vehicle_id"],
        "converted": 1,
        "converted_at": (created + delay).isoformat(),
    }


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).parent), help="output directory")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed (deterministic)")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply default row counts")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    random.seed(args.seed)  # _outcome uses the module rng for label delay

    n_vehicles = int(25_000 * args.scale)
    n_leads = int(40_000 * args.scale)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    vehicles = gen_vehicles(rng, n_vehicles)
    leads = gen_leads(rng, n_leads)
    events, outcomes = gen_events_and_outcomes(rng, leads, vehicles)

    write_csv(
        out / "vehicles.csv",
        vehicles,
        ["vehicle_id", "brand", "model", "year", "km", "price", "price_band", "region", "store_id", "listed_at", "sold_at"],
    )
    # drop the latent _pref_brand before writing — it's not an observable feature
    write_csv(
        out / "leads.csv",
        leads,
        ["lead_id", "created_at", "region", "budget_band", "source", "returning"],
    )
    write_csv(out / "events.csv", events, ["lead_id", "vehicle_id", "event_type", "ts"])
    write_csv(out / "outcomes.csv", outcomes, ["lead_id", "vehicle_id", "converted", "converted_at"])

    conv = sum(o["converted"] for o in outcomes)
    print(f"wrote {len(vehicles):,} vehicles, {len(leads):,} leads, {len(events):,} events, {len(outcomes):,} outcomes")
    print(f"conversion rate: {conv / len(outcomes):.1%}  ->  {out}/")


if __name__ == "__main__":
    main()
