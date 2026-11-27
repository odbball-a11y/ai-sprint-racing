"""Track school: watch a car learn one track, generation by generation.

A practice copy: the chosen driver (a stable racer, a house rival or the
graduate) is copied into `trackschool/<driver>-<track>/` (git-ignored) and
trained there for pure speed on that one track: solo laps only (driving
school, never racing school), its track notes free to change.  The real
racer, its training budget and its form are never touched.

The game runs `python -m ai.trackschool DIR --workers N` in the background
and, while each generation trains, shows the best driver of the last one
lapping (`game/trackschool_screen.py`).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np

from sim import cartraits

from . import evolve, migrate, stable
from .brain import arch_for_vector, fit_genomes, with_notes

DIR = evolve.PROJECT / "trackschool"
POPULATION = 60          # smallish, so generations come every few seconds
ELITES = 4
# On the GPU (NARMING_GPU=1) a whole generation's solo drives run at once, and 300 cost
# about the same time as 60 (user: "more versions of car in training ... bigger population").
GPU_POPULATION = 300
GPU_ELITES = 10
LAPS = 3                 # laps per stint and per training drive (user: "number of laps ... up to 20")
MAX_LAPS = 20
GENERATIONS = 100000     # runs until stopped
NEVER = 10 ** 9          # racing school never starts
HEARTBEAT = 60.0         # seconds without the game touching "alive" before training stops itself


class Stopped(Exception):
    pass


def touch(run_dir) -> None:
    """The watching screen calls this every second or so."""
    (Path(run_dir) / "alive").touch()


def watcher_gone(run_dir) -> bool:
    alive = Path(run_dir) / "alive"
    return alive.exists() and time.time() - alive.stat().st_mtime > HEARTBEAT


def options(root: Path | None = None) -> list[dict]:
    """Drivers that can go to track school: the graduate, the house rivals and
    every trained racer in the stable (retired ones and legends too)."""
    out = [{"key": "graduate", "name": "The graduate", "traits": None, "livery": None}]
    for card in stable.house_rivals():
        out.append({"key": f"house:{card['id']}", "name": card["name"], "traits": card.get("traits"),
                    "livery": card.get("livery")})
    for d in stable.list_racers(root, include_dead=True) if root else []:
        if stable.brain_file(d) is None or stable.is_breeding(d) or stable.is_house_stud(d):
            continue                              # (a house stud is its house rival, listed above)
        racer = stable.load(d)
        out.append({"key": f"racer:{d}", "name": racer["name"], "traits": racer.get("traits"),
                    "livery": stable.livery_of(d) if hasattr(stable, "livery_of") else racer.get("livery")})
    return out


def _source(key: str) -> tuple[np.ndarray, dict]:
    """(population to start from, arch) for an option key."""
    grad = stable.graduate()
    if key == "graduate":
        pop = evolve.load_pop_file(str(stable.GRADUATE.with_suffix(".npz")))
        return pop, arch_for_vector(pop[0], grad["arch"])
    if key.startswith("house:"):
        rid = key[6:]
        card = next(c for c in stable.house_rivals() if c["id"] == rid)
        with np.load(stable.RIVALS_DIR / f"{rid}.npz") as data:
            pop = data["pop"][:1].astype(np.float64)
        return pop, arch_for_vector(pop[0], card.get("arch") or grad["arch"])
    racer_dir = Path(key[6:])
    with np.load(stable.brain_file(racer_dir)) as data:
        pop = data["pop"][:1].astype(np.float64)
    return pop, arch_for_vector(pop[0], grad["arch"])


def folder(option: dict, track: str, upskill: bool = False) -> Path:
    """A driver's practice folder for a track (an upskill has its own, so it never
    carries on from, or wipes, the ordinary practice there; so has the Full Physics
    stable, whose graduate and rules differ: it once could resume the other's session)."""
    slug = re.sub(r"[^a-z0-9]+", "-", option["name"].lower()).strip("-") or "driver"
    full = "-full" if stable.full_physics() else ""
    return DIR / f"{slug}-{track}{full}{'-upskill' if upskill else ''}"


def existing(option: dict, track: str) -> int | None:
    """The last generation of an earlier session for this driver and track."""
    run_dir = folder(option, track)
    if not (run_dir / "school.json").exists() or meta(run_dir).get("key") != option["key"]:
        return None
    gens = evolve.list_generations(run_path(run_dir))
    return gens[-1] if gens else None


def start(option: dict, track: str, fresh: bool = False, laps: int = LAPS,
          physics: dict | None = None, hands: dict | None = None, upskill: dict | None = None) -> Path:
    """A practice copy of `option` for `track`; returns its folder.  An
    earlier session for the same driver and track carries on where it
    stopped, unless `fresh`.  It trains (from now on, when carrying on) over
    `laps` laps under `physics` (sim/options.py switches; the game passes its
    Options screen's), with `hands` (ai/hands.py: the Options AI-hands switches,
    `options.training_hands()`; a stable racer brought up with hands keeps its own)."""
    run_dir = folder(option, track, upskill=bool(upskill))
    laps = max(1, min(MAX_LAPS, int(laps)))
    if upskill:                                # a watched upskill always starts from the racer as it is
        fresh = True
    if not fresh and existing(option, track) is not None:
        info = meta(run_dir)
        info.update(laps=laps, physics=dict(physics or {}), hands=own_hands(option, hands))
        (run_dir / "school.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        return run_dir
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    pop, arch = _source(option["key"])
    arch = with_notes(arch)
    pop = fit_genomes(pop, arch)
    np.savez_compressed(run_dir / "start.npz", pop=pop.astype(np.float32))
    info = {"name": option["name"], "key": option["key"], "track": track, "arch": arch,
            "traits": option.get("traits"), "livery": option.get("livery"), "laps": laps,
            "physics": dict(physics or {}), "hands": own_hands(option, hands)}
    if upskill:                                # {"racer": dir, "generations": cap} (stable.WATCHED)
        info["upskill"] = {"racer": str(upskill["racer"]), "generations": int(upskill["generations"])}
        info["seconds"] = stable.WATCH_SECONDS     # it trains on drives as long as the watched run
    (run_dir / "school.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return run_dir


def upskill_left(run_dir) -> int | None:
    """Generations an upskill copy may still train (None: not an upskill)."""
    cap = meta(run_dir).get("upskill")
    if not cap:
        return None
    done = evolve.list_generations(run_path(run_dir)) if run_path(run_dir).exists() else []
    return max(0, int(cap["generations"]) - len(done))


def save_upskill(run_dir, gen: int | None = None) -> dict:
    """An upskill copy's trained brain becomes the racer's next version, using the
    generations it trained from the racer's budget (stable.add_watched_version).  The
    generation saved is its fastest clean test lap unless `gen` is given."""
    info = meta(run_dir)
    cap = info.get("upskill")
    if not cap:
        raise ValueError("this is not an upskill")
    pick = _pick(run_dir, gen)
    used = len(evolve.list_generations(run_path(run_dir)))
    done = stable.add_watched_version(cap["racer"], run_path(run_dir), pick["gen"], used,
                                      {"by": "track_school", "track": info["track"], "focus": info["track"],
                                       "laps": info.get("laps"), "lap": pick["lap"]})
    return dict(done, lap=pick["lap"])


def best_generation(run_dir) -> dict | None:
    """The generation whose best driver set the fastest clean test lap:
    {"gen", "lap", "damage"} (None before the first generation)."""
    track = meta(run_dir)["track"]
    best = None
    for h in evolve.load_history(run_path(run_dir)):
        e = h["exam"].get(track, {})
        lap = e.get("solo_best_lap")
        if lap and e.get("solo_damage", 1.0) <= 0.05 and (best is None or lap < best["lap"]):
            best = {"gen": h["gen"], "lap": lap, "damage": e.get("solo_damage", 0.0)}
    return best


def can_save(info: dict) -> bool:
    """A house rival's or a stable racer's copy can become its championship
    driver (the graduate's cannot: it never races)."""
    return info["key"].startswith(("house:", "racer:"))


def save(run_dir, gen: int | None = None) -> dict:
    """Make the trained copy the championship driver of the car it came from."""
    if meta(run_dir)["key"].startswith("racer:"):
        return save_to_racer(run_dir, gen)
    return save_to_house(run_dir, gen)


def _pick(run_dir, gen):
    pick = best_generation(run_dir) if gen is None else {"gen": gen, "lap": None}
    if pick is None:
        raise ValueError("no generation has a clean test lap yet")
    return pick


def save_to_racer(run_dir, gen: int | None = None) -> dict:
    """The trained copy becomes the stable racer's brain, as a new version
    (its earlier versions stay).  Track school is extra training: it does not
    use the racer's training budget, and the racer is marked with a *."""
    from datetime import datetime
    from . import rating
    info = meta(run_dir)
    racer_dir = Path(info["key"][6:])
    if not stable.can_race(racer_dir):
        raise ValueError(f"{info['name']} no longer races")
    left = stable.progress(racer_dir)
    if left["done"] < left["target"]:
        raise ValueError(f"{info['name']} still has training to finish ({left['done']} of {left['target']})")
    pick = _pick(run_dir, gen)
    src = run_path(run_dir)
    racer = stable.load(racer_dir)
    last = racer["versions"][-1]
    version = {"run": f"v{len(racer['versions']) + 1}", "generations": 0,
               "aggression": last.get("aggression", racer["aggression"]), "caution": last.get("caution", racer["caution"]),
               "partners": [], "track": info["track"], "focus": info["track"],
               "track_school": {"track": info["track"], "gen": pick["gen"], "lap": pick["lap"]}}
    dest = racer_dir / version["run"]
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copy(src / "config.json", dest / "config.json")
    shutil.copy(evolve.gen_path(src, pick["gen"]), evolve.gen_path(dest, pick["gen"]))
    hist = [h for h in evolve.load_history(src) if h["gen"] <= pick["gen"]]
    (dest / "history.json").write_text(json.dumps(hist), encoding="utf-8")
    racer["versions"].append(version)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    racer.setdefault("track_school", []).append({"track": info["track"], "gen": pick["gen"], "lap": pick["lap"],
                                                 "date": stamp})
    stable.save(racer_dir, racer)
    rating.loosen(racer_dir.parent, f"racer:{racer['id']}")
    return {"name": racer["name"], "gen": pick["gen"], "lap": pick["lap"], "backup": None}


def save_to_house(run_dir, gen: int | None = None) -> dict:
    """Make the trained copy of a house rival the house rival itself.  The
    old one is kept in house/rivals/old/.  Uses `gen`, or the generation with
    the fastest clean test lap.  Returns {"name", "gen", "lap", "backup"}."""
    from datetime import datetime
    from . import rating
    info = meta(run_dir)
    if not info["key"].startswith("house:"):
        raise ValueError("only a house rival's copy can become the house car")
    rid = info["key"][6:]
    pick = _pick(run_dir, gen)
    best = evolve.load_generation(run_path(run_dir), pick["gen"])["pop"][:1].astype(np.float32)
    rivals = stable.RIVALS_DIR
    card = json.loads((rivals / f"{rid}.json").read_text(encoding="utf-8"))
    old = rivals / "old"
    old.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = old / f"{rid}-{stamp}"
    shutil.copy(rivals / f"{rid}.npz", backup.with_suffix(".npz"))
    shutil.copy(rivals / f"{rid}.json", backup.with_suffix(".json"))
    np.savez_compressed(rivals / f"{rid}.npz", pop=best)
    card["arch"] = info["arch"]
    card["generations"] = card.get("generations", 0) + pick["gen"]
    card.setdefault("track_school", []).append({"track": info["track"], "gen": pick["gen"], "lap": pick["lap"],
                                                "date": stamp})
    (rivals / f"{rid}.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    rating.loosen(stable.STABLE_DIR, f"house:{rid}")          # it has changed: let its rating move faster
    return {"name": card["name"], "gen": pick["gen"], "lap": pick["lap"], "backup": str(backup)}


def save_as_new(run_dir, name: str, gen: int | None = None, root: Path | None = None) -> Path:
    """The trained copy becomes a NEW stable racer called `name` (user: "allow us to save
    but we have to rename it so it's a new racer"), from any driver, retired or dead ones
    too.  Uses `gen`, or the generation with the fastest clean test lap.  A stable racer's
    copy keeps its earlier versions, car and personality (as Race Academy's promote); a
    house rival's or the graduate's starts with this one brain.  Trained with AI hands, the
    new racer keeps them (it always drives with them).  The original is untouched."""
    from datetime import date, datetime
    from . import livery as liveries, rating
    root = Path(root or stable.STABLE_DIR)
    name = name.strip()
    if not name:
        raise ValueError("the new racer needs a name")
    if any(stable.load(d)["name"].lower() == name.lower() for d in stable.list_racers(root, include_dead=True)):
        raise ValueError(f"there is already a racer called {name}")
    info = meta(run_dir)
    pick = _pick(run_dir, gen)
    src = run_path(run_dir)
    new_dir = root / stable.slug(name, root)
    taken = stable._taken_liveries(root)
    key = info["key"]
    if key.startswith("racer:"):
        shutil.copytree(Path(key[6:]), new_dir, ignore=shutil.ignore_patterns("train.log", "*-discarded", "*-parked"))
        racer = stable.load(new_dir)
        for k in ("academy", "status", "retired_at", "retired_reason", "breedings", "breeding", "certificate",
                  "house_stud", "track_school", "race_academy", "died", "died_at", "death_cause"):
            racer.pop(k, None)
        last = racer["versions"][-1]
        aggression, caution = last.get("aggression", racer["aggression"]), last.get("caution", racer["caution"])
        copied_from = racer["id"]
    else:
        new_dir.mkdir(parents=True)
        card = next((c for c in stable.house_rivals() if f"house:{c['id']}" == key), {})
        aggression, caution = card.get("aggression", 0.5), card.get("caution", 0.5)
        racer = {"traits": info.get("traits") or cartraits.default(), "versions": [],
                 "aggression": aggression, "caution": caution}
        copied_from = key
    racer.update(id=new_dir.name, name=name, created=date.today().isoformat(), parents=[], copied_from=copied_from,
                 career={"races": 0, "wins": 0, "podiums": 0, "best_laps": {}}, livery=liveries.assign(taken))
    if info.get("hands"):
        racer["hands"] = dict(info["hands"])
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    school = {"track": info["track"], "gen": pick["gen"], "lap": pick["lap"], "from": info["name"],
              "laps": info.get("laps"), "physics": info.get("physics") or {}}
    version = {"run": f"v{len(racer['versions']) + 1}", "generations": 0, "aggression": aggression,
               "caution": caution, "partners": [], "track": info["track"], "focus": info["track"],
               "track_school": school}
    dest = new_dir / version["run"]
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copy(src / "config.json", dest / "config.json")
    shutil.copy(evolve.gen_path(src, pick["gen"]), evolve.gen_path(dest, pick["gen"]))
    hist = [h for h in evolve.load_history(src) if h["gen"] <= pick["gen"]]
    (dest / "history.json").write_text(json.dumps(hist), encoding="utf-8")
    racer["versions"].append(version)
    racer["track_school"] = [dict(school, date=stamp)]
    stable.save(new_dir, racer)
    rating.loosen(root, f"racer:{racer['id']}")
    return new_dir


def meta(run_dir) -> dict:
    return json.loads((Path(run_dir) / "school.json").read_text(encoding="utf-8"))


def load_start(run_dir) -> np.ndarray:
    """The driver the copy started from (its best, if a whole population)."""
    with np.load(Path(run_dir) / "start.npz") as data:
        return data["pop"][0].astype(np.float64)


def run_path(run_dir) -> Path:
    """The evolve run inside a school folder."""
    return Path(run_dir) / "run"


def car_params(run_dir):
    traits = meta(run_dir).get("traits")
    return cartraits.params_for(traits or cartraits.default())


def drive_seconds(track: str, laps: int) -> float:
    """A training drive long enough for `laps` laps at the scripted car's pace (the tyres
    then wear as they do over the stint's laps)."""
    return round(laps * evolve.LAP_SECONDS.get(track, 20.0) + 2.0, 1)


def own_hands(option: dict, hands: dict | None) -> dict | None:
    """The hands the copy trains with: the Options ones, else a stable racer's own."""
    if hands:
        return dict(hands)
    if option["key"].startswith("racer:"):
        return stable.hands_of(stable.load(Path(option["key"][6:])))
    return dict(stable.FULL_HANDS) if stable.full_physics() else None


def arch_of(info: dict) -> dict:
    """The copy's arch with its hands (user: "the AI hands options ... need to be" carried
    into track school training): it trains, and is watched, with them."""
    arch = {k: v for k, v in info["arch"].items() if k != "hands"}
    return dict(arch, hands=dict(info["hands"])) if info.get("hands") else arch


def settings(info: dict) -> dict:
    """(population, elites, solo seconds, physics) the session trains with now."""
    gpu = evolve.use_gpu()
    laps = int(info.get("laps") or LAPS)
    seconds = float(info["seconds"]) if info.get("seconds") else drive_seconds(info["track"], laps)
    return {"population": GPU_POPULATION if gpu else POPULATION, "elites": GPU_ELITES if gpu else ELITES,
            "solo_seconds": {info["track"]: seconds},
            "physics": dict(info.get("physics") or {})}


def train(run_dir, workers: int = 0, generations: int = GENERATIONS, on_generation=None) -> Path:
    """Train the copy for speed on its track until stopped (resumable).  Carrying on, it
    takes the session's laps and physics as they are now, and the population for the GPU or
    not: the run's settings are rewritten, and the drivers breed on under them."""
    info = meta(run_dir)
    now = settings(info)
    config_file = run_path(run_dir) / "config.json"
    if config_file.exists():
        config = json.loads(config_file.read_text(encoding="utf-8"))
        config.update(population=now["population"], elites=now["elites"], solo_seconds=now["solo_seconds"],
                      arch=arch_of(info))
        config.pop("physics", None)
        if now["physics"]:
            config["physics"] = now["physics"]
        config_file.write_text(json.dumps(config, indent=1), encoding="utf-8")

    def each(entry):
        if on_generation:
            on_generation(entry)
        if watcher_gone(run_dir):               # the game quit or crashed: do not train for ever
            raise Stopped
    left = upskill_left(run_dir)
    if left is not None:                        # an upskill: no further than its cap
        generations = min(generations, left)
        if generations <= 0:
            return run_path(run_dir)
    return evolve.train(run="run", root=Path(run_dir), generations=generations, population=now["population"],
                        elites=now["elites"], seed=7, physics=now["physics"] or None,
                        solo_seconds=now["solo_seconds"], tracks=[info["track"]], exam_tracks=[info["track"]],
                        phase2_from=NEVER, driving_school=True, arch=arch_of(info),
                        start_file=str(Path(run_dir) / "start.npz"), notes=True,
                        car=info.get("traits") or cartraits.default(), workers=workers,
                        on_generation=each, log=print, name=f"{info['name']} (track school)",
                        record_laps=False)       # a practice copy's laps are not a real car's: no lap records


def main() -> None:
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "save":
        ap = argparse.ArgumentParser(description="Make a track-school copy the championship driver of its car.")
        ap.add_argument("cmd")
        ap.add_argument("dir")
        ap.add_argument("--gen", type=int, default=None, help="generation to use (default: fastest clean test lap)")
        args = ap.parse_args()
        migrate.ensure()
        done = save(args.dir, args.gen)
        lap = f", test lap {done['lap']:.2f} s" if done["lap"] else ""
        kept = f" The old one is kept as {done['backup']}.*" if done["backup"] else " Its earlier versions are kept."
        print(f"{done['name']} now races as track-school generation {done['gen']}{lap}.{kept}")
        return
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--generations", type=int, default=GENERATIONS)
    args = ap.parse_args()
    migrate.ensure()
    try:
        train(args.dir, workers=args.workers, generations=args.generations,
              on_generation=lambda e: print(f"gen {e['gen']}: best {e['best']:.3f}", flush=True))
    except Stopped:
        print("nobody is watching any more: stopped", flush=True)


if __name__ == "__main__":
    main()
