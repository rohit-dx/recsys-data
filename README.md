# Synthetic dataset — Lead Recommendation & Scoring

This repo generates a small, **deterministic** dataset for the **DriveX Software Architect
take-home** (the ML integration plan and the recommendation-endpoint code slice). It mimics
DriveX's funnel: a **lead** interacts with **vehicles** (one-of-a-kind, perishable,
location-bound inventory) and may **convert** — days later, offline-store style.

It's synthetic and intentionally simple. It exists so every candidate works on comparable
data without us shipping production records. You may use a different/real dataset instead —
if you do, say why in your writeup.

## Run it

```bash
python generate.py              # full size: ~25k vehicles, ~40k leads
python generate.py --scale 0.1  # 10% — fast for iteration
python generate.py --seed 7     # different draw, still deterministic
python generate.py --out ./data # write the CSVs somewhere other than the repo root
```

Stdlib only — no dependencies to run the generator. (You'll want pandas/sklearn etc. for
your *model*, of course.) Same seed → identical CSVs every time. Defaults: seed `42`,
overall conversion rate ~18%. The four CSVs are git-ignored — regenerate them, don't commit
them.

## Files & schema

### `vehicles.csv` — inventory (one physical unit per row)

| Column       | Type            | Notes                                                            |
|--------------|-----------------|------------------------------------------------------------------|
| `vehicle_id` | string (PK)     | `V000123`                                                        |
| `brand`      | string          | TVS, Honda, Bajaj, Hero, Yamaha, Royal Enfield, Suzuki           |
| `model`      | string          | e.g. `Activa`, `Classic 350`                                     |
| `year`       | int             | 2016–2024                                                        |
| `km`         | int             | odometer reading                                                 |
| `price`      | int (INR)       | degrades with age/km + condition noise                           |
| `price_band` | enum            | `budget` (<80k) / `mid` (80–130k) / `premium` (>130k)            |
| `region`     | enum            | BLR, CHN, HYD, PUN, DEL, KOL                                     |
| `store_id`   | string          | `S042` — the store physically holding the unit                  |
| `listed_at`  | ISO-8601        | when the unit went live                                          |
| `sold_at`    | ISO-8601 or ""  | when it sold and left inventory; empty = still available         |

### `leads.csv` — a captured buyer

| Column        | Type        | Notes                                                       |
|---------------|-------------|-------------------------------------------------------------|
| `lead_id`     | string (PK) | `L000123`                                                   |
| `created_at`  | ISO-8601    | when the lead was captured                                  |
| `region`      | enum        | lead's region (buyers are location-bound)                   |
| `budget_band` | enum        | `budget` / `mid` / `premium`                                |
| `source`      | enum        | `marketplace` / `inquiry_form` / `test_ride_booking` / `financing_lead` |
| `returning`   | 0/1         | has bought / engaged before                                 |

### `events.csv` — lead × vehicle interactions

| Column       | Type     | Notes                                                  |
|--------------|----------|--------------------------------------------------------|
| `lead_id`    | string   | FK → leads                                             |
| `vehicle_id` | string   | FK → vehicles                                          |
| `event_type` | enum     | `view` → `inquiry` → `test_ride` → `financing` (funnel)|
| `ts`         | ISO-8601 | event time (always ≥ the lead's `created_at`)          |

### `outcomes.csv` — the label (one row per lead)

| Column         | Type           | Notes                                                    |
|----------------|----------------|----------------------------------------------------------|
| `lead_id`      | string (FK)    | one row per lead                                          |
| `vehicle_id`   | string or ""   | the unit converted on; empty if no conversion            |
| `converted`    | 0/1            | the label                                                |
| `converted_at` | ISO-8601 or "" | **delayed** — lands 2–21 days after the lead was created |

## What's baked in (and what isn't)

The generator embeds **latent structure** so a real model beats a popularity/recency
baseline — but it does *not* hand you the answer:

- **Location matters** — a lead mostly engages with and converts on in-`region` units.
- **Budget fit matters** — `budget_band` alignment between lead and unit raises propensity.
- **Brand affinity** — each lead has a hidden preferred brand, **observable only through
  its events**, not as a column. Reconstructing it is part of the modeling work.
- **Funnel depth predicts conversion** — a `test_ride` on a unit is a strong signal.
- **Recency / availability** — units listed before the lead and not yet sold are eligible.

Two things to respect (they're the point of the exercise):

- **Delayed labels.** `converted_at` is days after `created_at`. A time-respecting split must
  not leak post-prediction events or labels. Don't train on the future.
- **Perishable, location-bound inventory.** At serving time you rank only units that are
  available and in-region *as of now* — `sold_at` and `region` are hard filters, not features
  to be learned around.
