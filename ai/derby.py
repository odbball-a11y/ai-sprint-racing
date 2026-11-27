"""Racing-quality derby: does a racer make good racing against equals?

Six copies of one brain (one checkpoint of a racer, each copy with the racer's
own car and hands) race each other, so speed cancels out and what is left is
the racing: on every championship track, short rolling-start races, each
from a slightly different grid (academy._nudge), as identical brains from
identical starts would race identically.  Per race:

  clean     clean passes per car (evolve.RaceStats: no contact, not passed straight back)
  passes    all passes per car
  battle    share of the time a car is within BATTLE_SECONDS of the car ahead
  contacts  car-to-car incidents per car (touches of the same two cars within
            INCIDENT_GAP seconds are one incident)
  walls     barrier incidents per car (the same way)
  dnf       share of cars that did not finish
  pace      distance covered while racing, as a share of LAP_SECONDS pace
  slow      how far the cars fell below evolve.PACE_FLOOR of that pace (per car)

Battling only counts while the car behind is moving (MOVING speed): parked
cars sit close together but are not racing.

score = clean + battle - 0.5 contacts - 2 dnf - 5 slow (per race, then averaged; `se` is
its standard error over races).  A checkpoint races better than another when
its score is higher by more than two standard errors (`better`).

The physics are whatever the process runs (NARMING_PHYSICS, sim/options.py):
full_physics_pipeline.py runs it under full physics.

    python -m ai.derby RACER_ID [--versions 4,8,12] [--workers 6]
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from . import championship, evolve, stable  # noqa: F401

FIELD = 6
LAPS = 3
RACES_PER_TRACK = 12
BATTLE_SECONDS = 1.0
INCIDENT_GAP = 1.0
MOVING = 5.0
WEIGHTS = {"clean": 1.0, "battle": 1.0, "contacts": -0.5, "dnf": -2.0, "slow": -5.0}
KEYS = ("clean", "passes", "battle", "contacts", "walls", "dnf", "pace", "slow")


def checkpoint(racer_dir, index: int) -> Path:
    """The brain a racer had at the end of version `index` (0-based)."""
    vdir = stable.version_dir(racer_dir, index)
    return evolve.gen_path(vdir, evolve.list_generations(vdir)[-1])


def driver(racer_dir, file, label: str):
    from sim import cartraits

    from .brain import NeuralDriver
    with np.load(file) as data:
        w = data["pop"][0].astype(np.float64)
    d = NeuralDriver(w, stable.arch_of(racer_dir, w), label)
    d.car_params = cartraits.params_for(stable.traits_of(racer_dir))
    return d


def race(job) -> dict:
    """One derby race; the measures above for the whole field."""
    racer_dir, file, track, seed, laps, field = job
    from sim import race as race_module
    from sim import tuning
    from sim.race import Race
    drivers = [driver(racer_dir, file, f"Copy {k + 1}") for k in range(field)]
    r = Race(track, list(enumerate(drivers)), laps=laps, seed=seed, rolling=True)
    world = r.world
    from .academy import _nudge
    _nudge(world, seed + 1)              # identical brains: only different starts make different races
    stats = [evolve.RaceStats(world, me=i) for i in range(field)]
    close = pairs = 0
    covered = [0.0] * field              # distance each car covered while racing
    racing = [0] * field                 # ticks each car was racing (not finished)
    before = None
    last: dict = {}                      # (car, car) or (car,) -> tick of the last touch
    contacts = walls = 0
    gap_ticks = int(INCIDENT_GAP * tuning.TICK_RATE)
    limit = int(120 * laps * tuning.TICK_RATE)
    while r.phase != race_module.FINISHED and world.tick < limit:
        events = r.step()
        if r.phase == race_module.COUNTDOWN:
            continue
        for s in stats:
            s.on_tick(events)
        now = [world.race_progress(c) for c in world.cars]
        if before is not None:
            for i, c in enumerate(world.cars):
                if not c.finished:
                    covered[i] += max(-50.0, min(50.0, now[i] - before[i]))
                    racing[i] += 1
        before = now
        for e in events:
            if e[0] in ("car", "wall"):
                key = tuple(sorted(e[1:3])) if e[0] == "car" else (e[1],)
                if world.tick - last.get(key, -10 ** 9) > gap_ticks:
                    if e[0] == "car":
                        contacts += 1
                    else:
                        walls += 1
                last[key] = world.tick
        if world.tick % evolve.DECISION_TICKS == 0:
            order = [i for i in world.standings() if not (world.cars[i].finished or world.cars[i].retired)]
            for ahead, behind in zip(order, order[1:]):
                gap = world.race_progress(world.cars[ahead]) - world.race_progress(world.cars[behind])
                pairs += 1
                moving = world.cars[behind].speed > MOVING
                close += moving and gap / max(world.cars[behind].speed, 5.0) < BATTLE_SECONDS
    finished = [row["finished"] for row in r.results()]
    ref = world.track.length / evolve.LAP_SECONDS.get(track, evolve.DEFAULT_SECONDS / 2)   # distance per second
    pace = [min(1.0, covered[i] / (ref * racing[i] / tuning.TICK_RATE)) if racing[i] else 1.0 for i in range(field)]
    return {"track": track,
            "clean": sum(s.clean_passes for s in stats) / field,
            "passes": sum(s.overtakes for s in stats) / field,
            "battle": close / pairs if pairs else 0.0,
            "contacts": contacts / field,
            "walls": walls / field,
            "dnf": 1.0 - sum(map(bool, finished)) / field,
            "pace": sum(pace) / field,
            "slow": sum(max(0.0, evolve.PACE_FLOOR - x) for x in pace) / field}


def score_of(row: dict) -> float:
    return sum(w * row.get(k, 0.0) for k, w in WEIGHTS.items())


def laps_for(track: str, seconds: float | None) -> int:
    """LAPS, or as many laps as make about `seconds` of racing on `track`."""
    if not seconds:
        return LAPS
    return max(1, round(seconds / evolve.LAP_SECONDS.get(track, evolve.DEFAULT_SECONDS / 2)))


def run(racer_dir, file, workers: int = 3, seed: int = 0, seconds: float | None = None,
        field: int = FIELD) -> dict:
    """The derby for one checkpoint: mean measures, score and its standard error.
    `seconds`: long races (about that long on every track, for tyre wear) instead of LAPS laps."""
    jobs = [(str(racer_dir), str(file), t, seed * 1000 + 31 * k + n, laps_for(t, seconds), field)
            for n, t in enumerate(championship.TRACK_ORDER) for k in range(RACES_PER_TRACK)]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            rows = pool.map(race, jobs)
    else:
        rows = [race(j) for j in jobs]
    scores = [score_of(r) for r in rows]
    out = {k: round(float(np.mean([r.get(k, 0.0) for r in rows])), 3) for k in KEYS}
    out["score"] = round(float(np.mean(scores)), 3)
    out["se"] = round(float(np.std(scores, ddof=1) / math.sqrt(len(scores))), 3)
    out["races"] = len(rows)
    if seconds:
        out["seconds"] = seconds
    out["field"] = field
    return out


def better(a: dict, b: dict) -> bool:
    """Whether derby result `a` beats `b` by more than two standard errors."""
    return a["score"] - b["score"] > 2.0 * math.hypot(a["se"], b["se"])


def text(d: dict) -> str:
    return (f"score {d['score']:.2f} +- {d['se']:.2f}: clean passes {d['clean']:.2f}, battling {d['battle']:.0%}, "
            f"contacts {d['contacts']:.2f}, walls {d['walls']:.2f}, DNF {d['dnf']:.0%}"
            + (f", pace {d['pace']:.0%}" if "pace" in d else "") + f" (per car, {d['races']} "
            f"{d.get('field', FIELD)}-car races"
            + (f" of ~{d['seconds']:.0f} s)" if d.get("seconds") else ")"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("racer")
    ap.add_argument("--versions", help="comma-separated version numbers (1-based); default the latest")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)
    d = stable.STABLE_DIR / args.racer
    count = len(stable.load(d)["versions"])
    picks = [int(v) for v in args.versions.split(",")] if args.versions else [count]
    for v in picks:
        print(f"v{v}: {text(run(d, checkpoint(d, v - 1), args.workers))}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
