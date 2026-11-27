"""Pace-first racers ("**"): new racers brought up on time-based scoring
(evolve.pace_parts: race pace in seconds against the scripted driver, clean
passes and places as racecraft seconds, incidents costed in equivalent
seconds) instead of place points.  They join the stable like any racer and
race everyone, but are flagged: "**" after the name, a gold glow on the car,
a card note.

    python -m ai.pacebreed create [--generations 50] [--workers 3]   # the starter squad, trained one by one
    python -m ai.pacebreed report                                    # pace, racecraft, incidents per racer
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import evolve, stable

# The starter squad: different personalities and cars, so the breed is not one driver.
SQUAD = [
    {"name": "Velocity Vic", "aggression": 0.5, "caution": 0.5,
     "traits": {"top_speed": 4, "accel": 3, "handling": 3, "braking": 2, "weight": "medium"}},
    {"name": "Apex Ada", "aggression": 0.3, "caution": 0.7,
     "traits": {"top_speed": 3, "accel": 3, "handling": 4, "braking": 2, "weight": "light"}},
    {"name": "Momentum Max", "aggression": 0.7, "caution": 0.3,
     "traits": {"top_speed": 3, "accel": 4, "handling": 2, "braking": 3, "weight": "heavy"}},
]


def partners() -> list[dict]:
    """Scripted cars, itself, and every trained racer in the stable: the
    breed learns to race the population it will meet."""
    return [p for p in stable.partner_options(stable.STABLE_DIR) if p["kind"] in ("scripted", "self", "file")]


def create_squad(generations: int = stable.TRAINING_BUDGET) -> list[Path]:
    """Register the squad (skipping names already in the stable)."""
    stable.STABLE_DIR.mkdir(parents=True, exist_ok=True)
    have = {stable.load(d)["name"] for d in stable.list_racers(stable.STABLE_DIR, include_dead=True)}
    made = []
    for s in SQUAD:
        if s["name"] in have:
            continue
        ps = [p for p in partners() if p["kind"] != "self"]       # nothing of its own yet
        made.append(stable.create(stable.STABLE_DIR, s["name"], s["aggression"], s["caution"], ps, generations,
                                  traits=s["traits"], breed=stable.PACE_BREED))
    return made


def squad_dirs() -> list[Path]:
    return [d for d in stable.list_racers(stable.STABLE_DIR, include_dead=True) if stable.is_pace_breed(d)]


def report_rows() -> list[dict]:
    """Per pace-first racer, its latest training averages (seconds per
    minute of racing): pace, racecraft, incidents and overall."""
    rows = []
    for d in squad_dirs():
        h = [e for e in stable.history(d) if "pace_s" in (e.get("training") or {})]
        if not h:
            rows.append({"name": stable.load(d)["name"], "gen": 0})
            continue
        t = h[-1]["training"]
        rows.append({"name": stable.load(d)["name"], "gen": len(stable.history(d)), "pace": t["pace_s"],
                     "craft": t["craft_s"], "incidents": t["incidents_s"],
                     "overall": t["pace_s"] + t["craft_s"] - t["incidents_s"],
                     "lap": stable.pace(h[-1]["exam"]) if h[-1].get("exam") else None})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ai.pacebreed", description="Pace-first (**) racers")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create", help="create the starter squad and train each in turn (resumable)")
    c.add_argument("--generations", type=int, default=stable.TRAINING_BUDGET)
    c.add_argument("--workers", type=int, default=3)
    sub.add_parser("report", help="pace, racecraft and incidents (s per minute) for each ** racer")
    args = ap.parse_args(argv)
    from . import migrate
    migrate.ensure()
    if args.cmd == "create":
        for d in create_squad(args.generations):
            print(f"created {stable.shown_name(stable.load(d))}", flush=True)
        for d in squad_dirs():
            if not stable.needs_training(d):
                continue
            name = stable.shown_name(stable.load(d))
            print(f"training {name} ...", flush=True)

            def show(e, name=name):
                t = e.get("training") or {}
                extra = (f"  pace {t['pace_s']:+.2f}  racecraft {t['craft_s']:+.2f}  incidents {t['incidents_s']:.2f}"
                         if "pace_s" in t else "")
                print(f"  {name} gen {e['gen']} best {e['best']:.2f}{extra}", flush=True)
            stable.train(d, workers=args.workers, on_generation=show)
    for r in report_rows():
        if not r["gen"]:
            print(f"{r['name']} **: not trained yet")
        else:
            print(f"{r['name']} **  gen {r['gen']}: pace {r['pace']:+.2f}  racecraft {r['craft']:+.2f}  "
                  f"incidents {r['incidents']:.2f}  overall {r['overall']:+.2f}  (s per minute of racing)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
