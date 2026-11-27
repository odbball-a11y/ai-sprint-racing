"""Weakness-led Upskilling (phase 2; phase 1 is the Scouting Report in
ai/assess.py).  The second Upskill style, beside the usual one where you set
the personality, partners and focus yourself.

The racer's Scouting Report names its weaknesses: measures that are reliable
and clearly worse than the field (assess.field).  Each measure is trained by
some of the curriculum's stages (`TRAINS`); the plan weights those stages by
how far down the field the racer is on each weakness (`plan`).  Training is a
normal upskill round (same budget, same personality scoring, carries on from
the current brain), except that `LESSON_SHARE` of its training races are
lessons drawn from the plan (`lesson`); the rest stay normal racing so that
what it already does well is not forgotten.  Lessons start a little easier
and reach full difficulty by the end of the round (`EASE_START`).

When the round ends the racer is scouted again on the same battery (`after`)
and the round keeps the before and after values of each target measure, so
the card can say whether the weakness really moved (beyond the measure's own
run-to-run noise).

    python -m ai.upskill plan NAME                 # what it would train, nothing is changed
    python -m ai.upskill run NAME [--generations 20] [--workers 3]
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
from pathlib import Path

import numpy as np

from . import academy, assess, curriculum, evolve, stable

LESSON_SHARE = 0.6        # share of training races that are weakness lessons
MAX_TARGETS = 4           # the worst few weaknesses only: a round cannot fix everything
EASE_START = 0.5          # lessons start this much easier and reach full difficulty by the end

# Scouting measures no curriculum stage trains yet (named weaknesses there are reported, not trained).
UNTRAINED: dict = {
    # No greasy tracks in the championship (user: "Remove greasy track lessons - we don't have a
    # greasy track in championship"): Scouting still reports these, FIX WEAKNESSES skips them.
    "grip_pace": "no greasy tracks in the championship",
    "grip_offtrack": "no greasy tracks in the championship",
}

# Which curriculum stages train each Scouting measure.
TRAINS = {
    "pace": ["control-2", "control-3", "control-4", "grip-2", "grip-3", "grip-4"],
    "lap_spread": ["control-2", "control-4", "grip-4"],
    "offtrack": ["control-1", "control-2", "control-3", "control-4"],
    "walls_per_min": ["control-3", "grip-1", "grip-4"],
    "solo_damage": ["control-3", "grip-1", "grip-4"],
    "traffic_pace": ["racecraft-1", "racecraft-3", "racecraft-4"],      # hangs back: learn to catch cars first
    "pass_share": ["racecraft-1", "racecraft-3", "racecraft-4", "racecraft-5", "racecraft-6", "racecraft-8"],
    "forced_passes": ["racecraft-3", "racecraft-5", "racecraft-6", "racecraft-7"],
    "overtake_caused": ["racecraft-1", "racecraft-2", "racecraft-5", "racecraft-7"],
    "places_lost": ["racecraft-9"],
    "weaves": ["racecraft-9"],
    "traffic_caused": ["racecraft-2", "racecraft-8"],
    "tailgate": ["racecraft-2"],
    "traffic_damage": ["racecraft-1", "racecraft-2", "racecraft-8"],
    "race_place": ["racecraft-10", "racecraft-8"],
    # Tyre management (curriculum.TYRE_STAGES): protecting the tyres, not driving on worn ones
    # (user: "MAINLY I WANT THE TRAINING TO BE 'PROTECT TYRES' RATHER THAN DRIVE WITH BAD TYRES").
    # Fade comes from wear, so it gets the same lessons.  Second design: new tyres only (tyres-2 and
    # tyres-3 start on worn tyres and are not planned).
    "tyre_wear": ["tyres-1", "tyres-4"],
    "tyre_fade": ["tyres-1", "tyres-4"],
    "race_damage": ["racecraft-10", "racecraft-8"],
    "recover_time": ["recovery-1", "recovery-2", "recovery-3", "recovery-4", "adverse-1"],
    "recover_walls": ["recovery-2", "recovery-3", "recovery-4"],
    "unseen_pace": ["control-4", "grip-4"],
    "unseen_pass": ["racecraft-4", "racecraft-5", "racecraft-8"],
}


class NoPlan(ValueError):
    """Weakness-led training is not possible yet (the message says why)."""


# ------------------------------------------------------------------ the plan

def report_of(racer_dir) -> dict:
    """The racer's row in the scouted field, checked to be about its current
    brain (a report from before its latest training is out of date)."""
    racer_dir = Path(racer_dir)
    f = assess.path(racer_dir.name)
    field_file = assess.OUT / "field.json"
    if not f.exists() or not field_file.exists():
        raise NoPlan("No Scouting Report yet: scout this racer first.")
    brain = stable.brain_file(racer_dir)
    if brain is not None and Path(brain).stat().st_mtime > f.stat().st_mtime:
        raise NoPlan("Its Scouting Report is older than its latest training: scout it again first.")
    report = json.loads(field_file.read_text())["report"].get(racer_dir.name)
    if report is None:
        raise NoPlan("Its Scouting Report is not in the field yet: scout it again first.")
    return report


def plan(racer_dir) -> dict:
    """{"targets": [weak measures, worst first], "stages": {stage id: weight}}.
    Only measures the report names as weaknesses (reliable, clearly worse
    than the field) are trained."""
    rows = report_of(racer_dir)["rows"]
    weak = sorted((r for r in rows if r["tag"] == "weakness" and r["key"] in TRAINS),
                  key=lambda r: r["percentile"])[:MAX_TARGETS]
    if not weak:
        raise NoPlan("Its Scouting Report shows no clear weaknesses: use the normal Upskill.")
    stages: dict = {}
    for r in weak:
        need = 1.0 - r["percentile"]                 # bottom of the field: the most work
        ids = TRAINS[r["key"]]
        for sid in ids:
            stages[sid] = stages.get(sid, 0.0) + need / len(ids)
    total = sum(stages.values())
    return {"targets": [{k: r[k] for k in ("key", "label", "area", "unit", "value", "percentile", "noise")}
                        for r in weak],
            "stages": {sid: round(w / total, 4) for sid, w in sorted(stages.items())},
            "scouted": datetime.datetime.fromtimestamp(assess.path(Path(racer_dir).name).stat().st_mtime)
                               .strftime("%Y-%m-%d %H:%M")}


def describe(p: dict) -> list[str]:
    """Plain lines for the screen: what will be trained and why."""
    out = []
    for t in p["targets"]:
        out.append(f"{t['label']}  (better than {t['percentile']:.0%} of the field)")
    return out


def stage_titles(p: dict, top: int = 6) -> list[str]:
    ranked = sorted(p["stages"].items(), key=lambda kv: -kv[1])[:top]
    return [f"{curriculum.BY_ID[sid]['title']} ({w:.0%})" for sid, w in ranked]


# ----------------------------------------------------------------- training

def lesson(config: dict, gen: int, start: int, rng) -> dict:
    """A training race drawn from the plan's stages, easier at first
    (`EASE_START`) and at full difficulty by the end of the round."""
    p = config["academy_weakness"]
    ids = list(p["stages"])
    w = np.array([p["stages"][i] for i in ids], dtype=float)
    sid = ids[int(rng.choice(len(ids), p=w / w.sum()))]
    total = max(1, int(config.get("academy_generations") or 1))
    ease = EASE_START * max(0.0, 1.0 - (gen - start) / total)
    st = curriculum.BY_ID[sid]
    v = st["make"](rng, ease, p.get("ctx"))
    rivals, rival_cars = academy.training_rivals(config, v["rivals"])
    return {"track": v["track"], "slot": v["slot"], "rivals": rivals, "rival_cars": rival_cars,
            "car": config.get("car") if isinstance(config.get("car"), dict) else None,
            "seconds": min(v["seconds"], 70.0), "lesson": st["kind"], "challenge": sid, "extra": st["extra"],
            "start": v.get("start"), "grip": v.get("grip"), "tyres": v.get("tyres"), "wear": v.get("wear"),
            "target_laps": curriculum.target_laps(st, v, p.get("ctx"))}


def start(racer_dir, generations: int, aggression: float | None = None, caution: float | None = None,
          partners: list[dict] | None = None) -> dict:
    """Add a weakness-led upskill round to the racer (trained by
    stable.train, like any round).  Personality and partners stay as they
    are unless given.  Returns the plan."""
    racer_dir = Path(racer_dir)
    p = plan(racer_dir)
    p["before"] = {t["key"]: t["value"] for t in p["targets"]}
    racer = stable.load(racer_dir)
    last = racer["versions"][-1]
    stable.upskill(racer_dir, racer["aggression"] if aggression is None else aggression,
                   racer["caution"] if caution is None else caution,
                   last["partners"] if partners is None else partners, generations, None, weakness=p)
    return p


def ensure_ctx(racer_dir) -> dict:
    """The round's lap-pace baseline (lesson rivals are set from the racer's
    own pace), measured once from the brain the round starts from.  Done when
    training starts, not when the round is added, as it takes a few seconds."""
    racer_dir = Path(racer_dir)
    racer = stable.load(racer_dir)
    p = racer["versions"][-1]["weakness"]
    if not p.get("ctx"):
        from .brain import align
        w = stable.brain(racer_dir)
        w, arch = align(w, stable.arch_for_vector(w, stable.graduate()["arch"]))
        if stable.hands_of(racer):
            arch = dict(arch, hands=stable.hands_of(racer))
        p["ctx"] = curriculum.measure(w, arch, stable.traits_of(racer_dir))
        stable.save(racer_dir, racer)
    return p


def after(racer_dir, workers: int = 3, log=print) -> dict | None:
    """Scout the racer again after a finished weakness round and keep the
    target measures' new values with the round.  None if the latest round is
    not a finished weakness round, or was already re-scouted."""
    racer_dir = Path(racer_dir)
    racer = stable.load(racer_dir)
    v = racer["versions"][-1]
    p = v.get("weakness")
    left = stable.progress(racer_dir)
    if not p or p.get("after") is not None or left["done"] < left["target"]:
        return None
    log(f"{racer['name']}: scouting again after its weakness training ...")
    assess.assess(racer["name"], workers, log)
    report = assess.field()["report"][racer_dir.name]
    now = {r["key"]: r for r in report["rows"]}
    result = {}
    for t in p["targets"]:
        row = now.get(t["key"])
        if row is None:
            continue
        result[t["key"]] = {"before": t["value"], "after": row["value"], "percentile": row["percentile"],
                            "verdict": verdict(t, row["value"])}
    racer = stable.load(racer_dir)                   # fresh: scouting takes a few minutes
    racer["versions"][-1]["weakness"]["after"] = result
    stable.save(racer_dir, racer)
    return result


def verdict(target: dict, value: float) -> str:
    """'better' / 'worse' when the change is more than twice the measure's
    noise for a mean of two runs (both reports are), otherwise 'no clear change'."""
    better_low = assess.BY_KEY[target["key"]][4] == "low"
    change = value - target["value"]
    if abs(change) <= 2 * target.get("noise", 0.0) + 1e-9:
        return "no clear change"
    return "better" if (change < 0) == better_low else "worse"


def summary(version: dict) -> list[str]:
    """Lines for the training history: targets and, once re-scouted, what moved."""
    p = version.get("weakness")
    if not p:
        return []
    done = p.get("after") or {}
    out = []
    for t in p["targets"]:
        a = done.get(t["key"])
        if a:
            out.append(f"{t['label']}: {_fmt(t, a['before'])} -> {_fmt(t, a['after'])} ({a['verdict']})")
        else:
            out.append(f"{t['label']}: {_fmt(t, t['value'])} (not re-scouted yet)")
    return out


def _fmt(t: dict, v: float) -> str:
    if t.get("unit") == "%":
        return f"{v:.0%}"
    if t.get("unit") == "x":
        return f"{v:.3f}"
    return f"{v:.2f}{t.get('unit') or ''}"


# ----------------------------------------------------------------------- cli

def _racer_dir(name: str) -> Path:
    for d in stable.list_racers(stable.STABLE_DIR) if stable.STABLE_DIR.exists() else []:
        if name.lower() in (stable.load(d)["name"].lower(), d.name):
            return d
    raise SystemExit(f"no stable racer called {name!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ai.upskill", description="Weakness-led Upskilling")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="show what a weakness round would train (changes nothing)")
    p.add_argument("racer")
    r = sub.add_parser("run", help="add a weakness round, train it, then scout again")
    r.add_argument("racer")
    r.add_argument("--generations", type=int, default=20)
    r.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)
    from . import migrate
    migrate.ensure()
    d = _racer_dir(args.racer)
    try:
        if args.cmd == "plan":
            pl = plan(d)
            print("Weaknesses to train:\n  " + "\n  ".join(describe(pl)))
            print("Lessons:\n  " + "\n  ".join(stage_titles(pl, top=20)))
            return 0
        if stable.progress(d)["done"] >= stable.progress(d)["target"]:
            start(d, args.generations)
    except NoPlan as e:
        print(e)
        return 1
    stable.train(d, workers=args.workers,
                 on_generation=lambda e: print(f"gen {e['gen']} best {e['best']:.2f}", flush=True))
    for line in summary(stable.load(d)["versions"][-1]) if after(d, args.workers) is not None else []:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
