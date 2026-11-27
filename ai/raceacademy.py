"""Race Academy: watch a 10-lap race while the cars in it train.

Pick a track and six cars (stable racers, house rivals, the graduate), and
switch training on for any of them.  Each car is a practice copy kept in
`raceacademy/session/car<k>/` (git-ignored); the real racers and house rivals
are never touched.

While a race runs, every training car trains in the background (one process
each, `python -m ai.raceacademy train SESSION --car K`): short races on this
track against the other five cars as they are in the race being watched (the
brains they drive now, each in its own car), scored as the championship is, with
each car's aggression and caution nudging it (CHAMP_WEIGHTS, champ_weights).
Brains only change between races:
when the race ends training stops, and in the next race each training car
drives the best brain of its newest generation, however many generations it
managed during the race.  A car that does not train keeps its brain.

Any trained car can be promoted to the championship under a new name
(`promote`): a new stable racer, so the original is kept.
"""
from __future__ import annotations

import argparse
import datetime
import json
import shutil
import time
from pathlib import Path

import numpy as np

from sim import cartraits, tuning

from . import evolve, stable, trackschool
from .brain import align, fit_senses, n_weights, with_notes, fit_genomes

DIR = evolve.PROJECT / "raceacademy"
SESSION = DIR / "session"
NEXT = DIR / "next.json"   # a prepared setup the setup screen opens with (then the last session's)
FIELD = 6                 # cars unless more are chosen (a championship's field)
MAX_FIELD = tuning.MAX_RACE_CARS
MAX_TRAINING = 6          # cars training at once: each is a process of its own
EXTRA_TRACKS = ["national2x"]      # offered on their own; ALL TRACKS stays the championship's five
LAPS_ON = {"national2x": 5}        # its lap is 2.4x National's: five laps, as on the Race screen
RACE_LAPS = 10            # the race you watch
TRAIN_LAPS = RACE_LAPS    # each training race: about this many laps of the track.  As long as the
                          # watched race (user): with 3-lap practice the tyres never wore out in
                          # training, so Knew_Clementine (Esses, 1,003 generations) never learned to
                          # save them and finished none of 64 ten-lap races (tyres gone by lap ~4)
TRAIN_RACES = 2           # training races per generation (different grid places)
POPULATION = 40
ELITES = 4
SOLO_SHARE = 0.1
GENERATIONS = 100000      # trains until the race ends
HEARTBEAT = 60.0          # seconds without the game touching "alive": training stops itself
# Training scoring: the championship, and nothing else (user: "The Race Academy A&C is useless,
# so remove it ... should only have the Championship version that works").  Championship points
# for the place, distance worth much, light capped contact and damage costs; a wrecked car
# carries on as in a real race, and training races last 10 scripted laps.  The earlier A+C and
# SECONDS choices are gone (on A+C the graduate trained slower and raced worse); a session
# saved with them trains on the championship from its next race (`prepare`).
SCORING = "champ"          # recorded with saved brains
# Measured on the graduate (15 races each, 10-lap length): A+C charged 0.525 a contact with no
# limit (14 a race = -7.5 points, more than twice a win), so its slower later brain outscored
# the start brain by 8 points although the start brain placed better.  These are a balanced
# car's (sliders 0.5 / 0.5); CHAMP_NUDGE moves a few of them with the car's own sliders.
CHAMP_WEIGHTS = {"place": [10.0, 7.0, 5.0, 3.0, 2.0, 1.0],     # championship.POINTS
                 "laps": 2.0, "damage": 0.5, "fault": 0.05, "fault_cap": 8.0, "walls": 0.0,
                 "overtake": 0.0, "passed": 0.0, "draft": 0.0, "bonus_overtake": 0.0, "bonus_passed": 0.0,
                 "bonus_draft": 0.0, "clean_pass": 0.25, "reach": 0.0, "attack_contact": 0.0}
# The personality layer (user: "A & C ... the basis of the cars personality so id like it to
# flow through them ... helps both but they maintain their personalities.  Careful though we
# dont want to lose the benefits").  Places, distance and the rest above are every car's; only
# these move, and only gently: (at 0, at 0.5, at 1) of the slider, straight lines between.
#   aggression  the reward for a clean overtake, the cost of being overtaken
#   caution     the cost of damage and of each collision at the car's own fault ("blame",
#               sim/contacts.py's front-of-car rule, counted up to BLAME_CAP)
CHAMP_NUDGE = {"aggression": {"clean_pass": (0.10, 0.25, 0.75), "passed": (0.0, 0.0, 0.20)},
               "caution": {"damage": (0.25, 0.5, 1.25), "blame": (0.0, 0.0, 0.12)}}
BLAME_CAP = 20.0


def champ_weights(car: dict) -> dict:
    """Championship race weights for a car's own sliders; a balanced car's are CHAMP_WEIGHTS."""
    p = car.get("personality") or BALANCED
    w = dict(CHAMP_WEIGHTS)
    for slider, terms in CHAMP_NUDGE.items():
        at = min(1.0, max(0.0, float(p.get(slider, 0.5))))
        for key, points in terms.items():
            value = round(float(np.interp(at, (0.0, 0.5, 1.0), points)), 4)
            if value != w.get(key, 0.0):
                w[key] = value
    if w.get("blame"):
        w["blame_cap"] = BLAME_CAP
    return w
BALANCED = {"aggression": 0.5, "caution": 0.5}     # a car with no sliders of its own (the graduate)


class Stopped(Exception):
    pass


# ------------------------------------------------------------- the session

def options(root: Path | None = None) -> list[dict]:
    """Cars that can race in the academy (as Track School)."""
    return trackschool.options(root)


def personality(option: dict) -> dict:
    """A car's own sliders: a stable racer's newest version, a house rival's
    card; the graduate has none (balanced).  "passing": "strict" when the racer
    was brought up on strict passing rewards."""
    key = option["key"]
    if key.startswith("racer:"):
        racer = stable.load(Path(key[6:]))
        last = racer["versions"][-1] if racer.get("versions") else {}
        out = {"aggression": last.get("aggression", racer.get("aggression", 0.5)),
               "caution": last.get("caution", racer.get("caution", 0.5))}
        if racer.get("passing") == "strict":
            out["passing"] = "strict"
        return out
    if key.startswith("house:"):
        card = next((c for c in stable.house_rivals() if c["id"] == key[6:]), {})
        return {"aggression": card.get("aggression", 0.5), "caution": card.get("caution", 0.5)}
    return dict(BALANCED)


def _source(option: dict) -> tuple[np.ndarray, dict]:
    """(brain, arch) for an option; a stable racer keeps its hands."""
    pop, arch = trackschool._source(option["key"])
    if option["key"].startswith("racer:"):
        arch = stable.arch_of(Path(option["key"][6:]), pop[0])
    return pop[0], arch


def car_dir(session, k: int) -> Path:
    return Path(session) / f"car{k}"


def run_path(session, k: int) -> Path:
    return car_dir(session, k) / "run"


def meta(session) -> dict:
    return json.loads((Path(session) / "session.json").read_text(encoding="utf-8"))


def _write_meta(session, info: dict) -> None:
    (Path(session) / "session.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


def start(picks: list[dict], train: list, track: str, session: Path | None = None,
          upskill: dict | None = None) -> Path:
    """A new session: practice copies of the six `picks` for `track`, and
    which of them `train` (True / False per car).  The replaced session is kept
    in "past" (`archive`)."""
    if not 2 <= len(picks) <= MAX_FIELD:
        raise ValueError(f"Race Academy takes 2 to {MAX_FIELD} cars (not {len(picks)})")
    if sum(map(bool, train)) > MAX_TRAINING:
        raise ValueError(f"at most {MAX_TRAINING} cars can train at once")
    session = Path(session or SESSION)
    if session.exists():                    # the replaced session is kept, in "past" (archive)
        archive(session)
    session.mkdir(parents=True)
    cars = []
    for k, (option, on) in enumerate(zip(picks, train)):
        w, arch = _source(option)
        arch = with_notes(arch)
        w = fit_genomes(w[None, :], arch)[0]
        d = car_dir(session, k)
        d.mkdir()
        np.savez_compressed(d / "start.npz", pop=w[None, :].astype(np.float32))
        np.savez_compressed(d / "current.npz", pop=w[None, :].astype(np.float32))
        cars.append({"name": option["name"], "key": option["key"], "traits": option.get("traits"),
                     "livery": option.get("livery"), "arch": arch, "train": bool(on), "gen": 0,
                     "personality": personality(option),
                     "gens": [0]})
    tracks = all_tracks() if track == ALL else list(track) if isinstance(track, (list, tuple)) else [track]
    if upskill and len(tracks) > 1:              # a watched upskill on every track (user: "should start at a
        import random                            # random track, as they are training at them all"): the
        random.shuffle(tracks)                   # 3-minute races go round them in a random order
    if upskill:                              # {"car": k, "racer": dir, "generations": cap} (stable.WATCHED)
        k = int(upskill.get("car", 0))
        if not cars[k]["train"]:
            raise ValueError("the racer being upskilled must train")
        cars[k]["upskill"] = {"racer": str(upskill["racer"]), "generations": int(upskill["generations"])}
        if upskill.get("grid"):                  # the racer's starting place in the watched races
            cars[k]["upskill"]["grid"] = int(upskill["grid"])
    meta_ = {"track": tracks[0], "cars": cars, "race": 1, "physics": None,
             "profile": stable.PROFILE}         # whose house rivals "house:<id>" are (ai/stable.py PROFILES)
    if upskill:                                  # watched upskill: timed races (stable.WATCH_SECONDS)
        meta_["seconds"] = stable.WATCH_SECONDS
    if len(tracks) > 1:
        meta_["tracks"] = tracks                 # races rotate over them; training covers them all
    _write_meta(session, meta_)
    return session


# All tracks (user: "an option to train across all tracks ... training is on all tracks,
# but the races rotate across the tracks chosen"): session "tracks" lists them, "track"
# is the coming race's (tracks[(race - 1) % n]); each training generation races every
# track once (TRAIN_RACES on one track), so a generation costs more.
ALL = "all"


def all_tracks() -> list[str]:
    """The five training tracks.  National stays unseen in training (user: "National should
    remain an unseen training track, but rotate into the championship as currently")."""
    from .championship import TRACK_ORDER
    return list(TRACK_ORDER)


def track_choices() -> list[str]:
    """The setup screen's tracks: each of the five, the extra ones, then ALL."""
    return all_tracks() + EXTRA_TRACKS + [ALL]


def race_laps(track: str) -> int:
    """Laps of the watched race on `track`."""
    return LAPS_ON.get(track, RACE_LAPS)


def training_tracks(info: dict) -> list[str]:
    """The tracks a session trains on: all of its rotation, else its one track."""
    return list(info.get("tracks") or [info["track"]])


def track_label(info: dict) -> str:
    """'Speedway', or 'all 5 tracks, Speedway now' for a rotation."""
    name = stable.TRACK_NAMES.get(info["track"], info["track"])
    return f"all {len(info['tracks'])} tracks, {name} now" if info.get("tracks") else name


def standard_seconds(track: str) -> float:
    """A training race's standard length: about TRAIN_LAPS scripted laps."""
    return evolve.LAP_SECONDS.get(track, evolve.DEFAULT_SECONDS / 2) * LAPS_ON.get(track, TRAIN_LAPS)


def derby_settings(info: dict) -> dict:
    """Training races: 10 scripted laps long (a timed session, a watched upskill, keeps its
    own length), one per track in a rotation, and a wrecked car carries on ("limp")."""
    tracks = training_tracks(info)
    if info.get("seconds"):
        seconds = float(info["seconds"])
    elif len(tracks) == 1:
        seconds = standard_seconds(tracks[0])
    else:
        seconds = {t: standard_seconds(t) for t in tracks}
    return {"races_per_track": TRAIN_RACES if len(tracks) == 1 else 1, "seconds": seconds, "limp": True}


# Past sessions (user: "keep academy sessions" - restarting twice had replaced the night's
# 141 races, when only one "-previous" was kept).  Every replaced session moves to
# raceacademy/past/<date_time>_<track>_<N>races/, whole except its training runs' older
# generation files (about 270 KB each, thousands a night): each run keeps config.json,
# history.json and its newest generation, so the results, logs and brains all stay.
PAST = "past"
KEEP_GENS = 1


def archive(session, past: Path | None = None) -> Path:
    """Move `session` into the past sessions (named by when it last raced, its track and
    races run) and drop all but its runs' newest generation files.  Returns the new place."""
    session = Path(session)
    past = Path(past) if past else session.parent / PAST
    try:
        info = meta(session)
        track = ALL if info.get("tracks") else info.get("track", "track")
        races = len(info.get("history") or [])
        when = (session / "session.json").stat().st_mtime
    except (OSError, ValueError):
        track, races, when = "unknown", 0, session.stat().st_mtime
    stamp = datetime.datetime.fromtimestamp(when).strftime("%Y-%m-%d_%H%M")
    base = f"{stamp}_{track}_{races}races"
    target, n = past / base, 2
    while target.exists():
        target, n = past / f"{base}_{n}", n + 1
    past.mkdir(parents=True, exist_ok=True)
    shutil.move(str(session), str(target))
    for run in target.glob("car*/run"):
        gens = sorted(run.glob("gen_*.npz"))
        for old in gens[:-KEEP_GENS] if KEEP_GENS else gens:
            old.unlink()
    return target


def past_sessions(root: Path | None = None) -> list[Path]:
    """The kept past sessions, newest first."""
    past = Path(root or DIR) / PAST
    return sorted((d for d in past.iterdir() if (d / "session.json").exists()), reverse=True) if past.exists() else []


def resumable(session=None) -> dict | None:
    """The session left off (user: "can I reuse the cars from the end of the last academy"):
    {track, race, races, training, gens, physics} when it has raced or trained, else None."""
    session = Path(session or SESSION)
    try:
        info = meta(session)
    except (OSError, ValueError):
        return None
    races = len(info.get("history") or [])
    gens = [c["gen"] for c in info["cars"] if c["train"]]
    if not races and not any(gens):
        return None
    return {"track": info["track"], "label": track_label(info), "race": info["race"], "races": races,
            "training": len(gens),
            "gens": gens, "physics": info.get("physics")}


def save_setup(keys: list[str], train: list, track: str, path: Path | None = None) -> Path:
    """Prepare the setup screen's choices (option keys of the six cars, which
    train, track) for the next time it opens."""
    path = Path(path or NEXT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"track": track, "cars": [{"key": k, "train": bool(t)}
                                                         for k, t in zip(keys, train)]}, indent=1),
                    encoding="utf-8")
    return path


def setup_choice(session: Path | None = None, path: Path | None = None) -> dict | None:
    """What the setup screen opens with: a prepared setup (NEXT), else the last
    session's track, cars and which trained; None for neither."""
    path, session = Path(path or NEXT), Path(session or SESSION)
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        info = meta(session)
        return {"track": ALL if info.get("tracks") else info["track"],
                "cars": [{"key": c["key"], "train": c["train"]} for c in info["cars"]]}
    except (OSError, ValueError, KeyError):
        return None


def brain(session, k: int) -> np.ndarray:
    """The brain car `k` drives in the current race."""
    return evolve.load_pop_file(str(car_dir(session, k) / "current.npz"))[0].astype(np.float64)


def grid(info: dict) -> list[int]:
    """Each car's grid slot (0 = pole) in the watched race, in car order.  Car k starts k-th,
    except an upskilled racer given another starting place (upskill "grid", 1 = pole): it
    takes that place and the cars it passed over move up one."""
    n = len(info["cars"])
    order = list(range(n))
    for k, car in enumerate(info["cars"]):
        place = (car.get("upskill") or {}).get("grid")
        if place:
            order.remove(k)
            order.insert(min(max(int(place), 1), n) - 1, k)
    return [order.index(k) for k in range(n)]


def driver(session, k: int):
    """Car `k` as a Driver for the race being watched."""
    from .brain import NeuralDriver
    info = meta(session)["cars"][k]
    d = NeuralDriver(brain(session, k), info["arch"], info["name"])
    d.car_params = cartraits.params_for(info.get("traits") or cartraits.default())
    d.livery = info.get("livery")
    return d


def _fits(vector: np.ndarray, arch: dict) -> bool:
    """Whether a rival's brain can drive in the learner's training races
    (evolve rewires partner brains to the learner's network)."""
    vector = fit_senses(vector, arch)
    if len(vector) < n_weights(arch):
        vector = align(vector, arch)[0]
    return len(vector) >= n_weights(arch)


def partners_for(session, k: int) -> list[dict]:
    """The other cars of the race, as car `k`'s training partners."""
    info = meta(session)
    arch = info["cars"][k]["arch"]
    out = []
    for j, other in enumerate(info["cars"]):
        if j == k:
            continue
        f = car_dir(session, j) / "current.npz"
        traits = other.get("traits") or cartraits.default()
        try:
            ok = _fits(brain(session, j), arch)
        except Exception:                       # noqa: BLE001 - a brain that cannot be rewired
            ok = False
        # Each partner drives with its OWN hands, as it trained and races (it once raced its
        # training field without them: brains trained with a reaction delay drove badly,
        # the field fell apart and an A+C learner "won" by crawling 3 laps in 140 s).
        out.append({"name": other["name"], "kind": "file", "file": str(f), "traits": traits,
                    "hands": (other.get("arch") or {}).get("hands")} if ok else
                   {"name": other["name"], "kind": "scripted", "traits": traits})
    return out


def bring_up_to_date(session) -> int:
    """A session made before the drivers' inputs changed (brain.INPUT_VERSIONS):
    rewire its brains and training runs to the current inputs (new inputs at
    zero strength).  Done by the game before the trainers start, so the
    trainers never upgrade files at the same time.  Returns files changed."""
    from . import migrate
    from .brain import INPUT_VERSION, input_version, upgrade
    info = meta(session)
    changed = 0
    for k, car in enumerate(info["cars"]):
        if input_version(car["arch"]) == INPUT_VERSION:
            continue
        old = car["arch"]
        for name in ("start.npz", "current.npz"):
            f = car_dir(session, k) / name
            w, arch = upgrade(evolve.load_pop_file(str(f)), old)
            np.savez_compressed(f, pop=w.astype(np.float32))
            changed += 1
        car["arch"] = arch
        if (run_path(session, k) / "config.json").exists():
            changed += migrate._upgrade_run(run_path(session, k))
    if changed:
        _write_meta(session, info)
    return changed


RACE_TIME_RACES = 5        # training races last as long as the median finish of the last few watched races


def race_seconds(info: dict, track: str | None = None) -> float | None:
    """The usual length of a watched race (`watched_limit`): the median finishing time of the cars that finished
    the last RACE_TIME_RACES watched races (user: tyre saving; training races used to stop
    at LAP_SECONDS x laps = 140 s at Speedway while the real 10 laps took 160-250 s on
    worn tyres, so training never met the last laps, where the tyre cliff bites).  Never
    shorter than that standard length; None before any race (the standard length)."""
    track = track or info["track"]
    races = [h for h in (info.get("history") or []) if h.get("track", info["track"]) == track]
    times = [sum(lt) for h in races[-RACE_TIME_RACES:]
             for lt, done in zip(h.get("lap_times") or [], h.get("finished") or []) if done and lt]
    if not times:
        return None
    return round(max(standard_seconds(track), float(np.median(times))), 1)


MAX_RACE_FACTOR = 2.0     # a watched race is cut off at this many times its usual length


def watched_limit(info: dict, track: str | None = None) -> float:
    """Seconds a watched race may run: MAX_RACE_FACTOR x its usual length (the recent median
    finish, or the standard length before any race)."""
    track = track or info["track"]
    standard = evolve.LAP_SECONDS.get(track, evolve.DEFAULT_SECONDS / 2) * race_laps(track)
    return round(MAX_RACE_FACTOR * max(standard, race_seconds(info, track) or 0.0), 1)


def prepare(session, physics: dict | None = None) -> None:
    """Before a race: each training car's partners become the field of this race."""
    bring_up_to_date(session)
    info = meta(session)
    info["physics"] = physics
    _write_meta(session, info)
    for k, car in enumerate(info["cars"]):
        if not car["train"]:
            continue
        cfg = run_path(session, k) / "config.json"
        if cfg.exists():                         # a run carries on; its field is this race's
            config = json.loads(cfg.read_text(encoding="utf-8"))
            config["partners"] = partners_for(session, k)
            config["physics"] = physics or {}
            config.setdefault("derby", {})["laps"] = TRAIN_LAPS     # older sessions practised 3 laps
            config["derby"].pop("limp", None)
            config["derby"].update(derby_settings(info), scoring=SCORING)     # a session saved on the old
            config["race_weights"] = champ_weights(car)                       # choices moves over here
            config["tracks"] = config["exam_tracks"] = training_tracks(info)
            cfg.write_text(json.dumps(config, indent=1), encoding="utf-8")


# ------------------------------------------------------------- progress
# User: "metrics after each race that show how the racers are improving ... race
# results data and the data from the training ... small infographics for each car".
# Every watched race now keeps, per car, its lap times and racecraft (RaceTracker),
# and per training car a summary of the round of training before it.

class RaceTracker:
    """Racecraft of every car in the watched race (evolve.RaceStats each), plus
    skidding and off-track time sampled 30 times a second, while it races."""

    def __init__(self, world):
        from .evolve import RaceStats
        self.world = world
        self.stats = [RaceStats(world, me=k) for k in range(len(world.cars))]
        self.samples = [0] * len(world.cars)
        self.sliding = [0] * len(world.cars)
        self.offtrack = [0] * len(world.cars)

    def on_tick(self, events, racing: bool) -> None:
        if not racing:
            return
        sample = self.world.tick % 4 == 0
        for k, car in enumerate(self.world.cars):
            if car.finished or car.retired:
                continue
            self.stats[k].on_tick(events)
            if sample:
                self.samples[k] += 1
                self.sliding[k] += bool(car.sliding)
                self.offtrack[k] += car.surface != 0

    def summary(self) -> list[dict]:
        out = []
        for k, st in enumerate(self.stats):
            n = max(1, self.samples[k])
            out.append({"slide": round(self.sliding[k] / n, 4), "offtrack": round(self.offtrack[k] / n, 4),
                        "walls": st.walls, "fault": st.fault, "suffered": st.suffered,
                        "overtakes": st.overtakes, "passed": st.passed, "clean_passes": st.clean_passes,
                        "damage": round(self.world.cars[k].damage, 4)})
        return out


def lap_figures(lap_times: list[float] | None) -> dict:
    """Average lap, consistency (spread of laps 2+, s) and tyre fade (last 3 laps v laps 2-4, s)."""
    laps = [t for t in (lap_times or []) if t]
    if not laps:
        return {"avg_lap": None, "spread": None, "fade": None}
    flying = laps[1:] if len(laps) > 2 else laps
    mean = sum(flying) / len(flying)
    spread = (sum((t - mean) ** 2 for t in flying) / len(flying)) ** 0.5 if len(flying) > 1 else None
    fade = (sum(laps[-3:]) / 3 - sum(laps[1:4]) / 3) if len(laps) >= 7 else None
    return {"avg_lap": round(sum(laps) / len(laps), 3), "spread": round(spread, 3) if spread is not None else None,
            "fade": round(fade, 3) if fade is not None else None}


def training_round(session, k: int, after: int, upto: int) -> dict | None:
    """What car k's training did between the race it drove generation `after` in and now
    (generations after+1 .. upto): its last generation's scores, exam and training averages."""
    rows = [h for h in evolve.load_history(run_path(session, k)) if after < h["gen"] <= upto]
    if not rows:
        return None
    last = rows[-1]
    exam = next(iter((last.get("exam") or {}).values()), {}) or {}
    tr = last.get("training") or {}
    return {"gens": upto - after, "gen": last["gen"], "best": last.get("best"), "mean": last.get("mean"),
            "start_best": rows[0].get("best"),
            "exam_lap": exam.get("solo_best_lap"), "exam_slide": exam.get("solo_slide"),
            "exam_jitter": exam.get("solo_jitter"), "exam_laps": exam.get("solo_laps"),
            "place": tr.get("place"), "damage": tr.get("damage"), "clean_passes": tr.get("clean_passes"),
            "fault": tr.get("fault")}


def finish(session, results: list[dict] | None = None, stats: list[dict] | None = None) -> list[dict]:
    """After a race: each training car takes the best brain of its newest
    generation for the next race.  `results` (Race.results()) go into the
    session's history: per race, each car's place, best lap and the
    generation it drove.  Returns [{"name", "gens", "total"}] per car."""
    info = meta(session)
    if results:
        by_car = {row["car"]: row for row in results}
        info.setdefault("history", []).append({
            "race": info["race"], "track": info["track"], **({"rotation": True} if info.get("tracks") else {}),
            "places": [by_car[k]["place"] if k in by_car else None for k in range(len(info["cars"]))],
            "finished": [bool(by_car[k]["finished"]) if k in by_car else False for k in range(len(info["cars"]))],
            "best_laps": [by_car[k]["best_lap"] if k in by_car else None for k in range(len(info["cars"]))],
            "gens": [c["gen"] for c in info["cars"]],
            "wear": [by_car[k].get("wear") if k in by_car else None for k in range(len(info["cars"]))],
            "wear_per_lap": [by_car[k].get("wear_per_lap") if k in by_car else None
                             for k in range(len(info["cars"]))],
            "train": [bool(c["train"]) for c in info["cars"]],
            "lap_times": [[round(t, 3) for t in by_car[k].get("lap_times") or []] if k in by_car else []
                          for k in range(len(info["cars"]))],
            "cars": [dict(lap_figures(by_car[k].get("lap_times") if k in by_car else None),
                          **(stats[k] if stats and k < len(stats) else {}),
                          **((by_car[k].get("contacts") or {}) if k in by_car else {}))   # sim/contacts.py
                     for k in range(len(info["cars"]))],
            "training": [training_round(session, k, c["gen"], (evolve.list_generations(run_path(session, k)) or
                                                               [c["gen"]])[-1]) if c["train"] else None
                         for k, c in enumerate(info["cars"])]})
        info["last_trace"] = [by_car[k].get("wear_trace") if k in by_car else None for k in range(len(info["cars"]))]
    out = []
    for k, car in enumerate(info["cars"]):
        gens = evolve.list_generations(run_path(session, k)) if car["train"] else []
        newest = car["gen"]
        for gen in reversed(gens) if car["train"] else []:   # training may still be running:
            if gen <= car["gen"]:                            # the newest FINISHED generation
                break
            try:
                w = evolve.load_generation(run_path(session, k), gen)["pop"][:1].astype(np.float32)
            except (OSError, ValueError, EOFError, KeyError):
                continue                                     # still being written: the one before
            np.savez_compressed(car_dir(session, k) / "current.npz", pop=w)
            newest = gen
            break
        made = newest - car["gen"]
        car["gen"] = newest
        car["gens"].append(newest)
        out.append({"name": car["name"], "gens": made, "total": newest, "train": car["train"]})
    info["race"] += 1
    if info.get("tracks"):                       # a rotation: the next race's track
        info["track"] = info["tracks"][(info["race"] - 1) % len(info["tracks"])]
    _write_meta(session, info)
    return out


# ------------------------------------------------------------- training

def touch(session) -> None:
    (Path(session) / "alive").touch()


def watcher_gone(session) -> bool:
    alive = Path(session) / "alive"
    return alive.exists() and time.time() - alive.stat().st_mtime > HEARTBEAT


def train(session, k: int, workers: int = 0, generations: int = GENERATIONS, on_generation=None) -> Path:
    """Train car `k` against this race's field until stopped (resumable)."""
    info = meta(session)
    car = info["cars"][k]
    track = info["track"]

    def each(entry):
        if on_generation:
            on_generation(entry)
        if watcher_gone(session):
            raise Stopped
    run = run_path(session, k)
    left = upskill_left(session, k)
    if left is not None:                        # a watched upskill: no further than its cap
        generations = min(generations, left)
        if generations <= 0:
            return run
    return evolve.train(run=run.name, root=run.parent, generations=generations, population=POPULATION,
                        elites=ELITES, seed=11 + k, tracks=training_tracks(info), exam_tracks=training_tracks(info), phase2_from=1,
                        arch=car["arch"], start_file=str(car_dir(session, k) / "start.npz"), notes=True,
                        car=car.get("traits") or cartraits.default(), workers=workers,
                        partners=partners_for(session, k), solo_share=SOLO_SHARE,
                        race_weights=champ_weights(car),
                        derby={"fixed_field": True, "scoring": SCORING, "laps": TRAIN_LAPS,
                               **derby_settings(info)},
                        physics=info.get("physics") or None, on_generation=each, log=print,
                        name=f"{car['name']} (race academy)", record_laps=False)


# ------------------------------------------------------------- promotion

def upskill_left(session, k: int) -> int | None:
    """Generations car `k` may still train as a watched upskill (None: not one)."""
    cap = meta(session)["cars"][k].get("upskill")
    if not cap:
        return None
    run = run_path(session, k)
    done = evolve.list_generations(run) if run.exists() else []
    return max(0, int(cap["generations"]) - len(done))


def take_newest(session, k: int) -> int:
    """Car `k` drives its newest finished generation's best from now on, while its training
    may still be running (watched upskills: training goes on in the background, user: "the
    visual is just a nice watch").  A generation file still being written is skipped.
    Returns the generation it now drives (0: none yet)."""
    info = meta(session)
    car = info["cars"][k]
    run = run_path(session, k)
    for gen in reversed(evolve.list_generations(run) if run.exists() else []):
        if gen <= car["gen"]:
            break
        try:
            w = evolve.load_generation(run, gen)["pop"][:1].astype(np.float32)
        except (OSError, ValueError, EOFError, KeyError):
            continue                               # still being written: the one before
        np.savez_compressed(car_dir(session, k) / "current.npz", pop=w)
        car["gen"] = gen
        car["gens"].append(gen)
        _write_meta(session, info)
        break
    return car["gen"]


def next_race(session) -> None:
    """On to the next race number (and the rotation's next track), brains unchanged."""
    info = meta(session)
    info["race"] += 1
    if info.get("tracks"):
        info["track"] = info["tracks"][(info["race"] - 1) % len(info["tracks"])]
    _write_meta(session, info)


def can_save_upskill(session, k: int) -> bool:
    car = meta(session)["cars"][k]
    return bool(car.get("upskill")) and not car["upskill"].get("saved") and car["gen"] > 0


def save_upskill(session, k: int) -> dict:
    """Car `k`'s brain in the race just run becomes the upskilled racer's next version,
    using the generations it trained (stable.add_watched_version)."""
    info = meta(session)
    car = info["cars"][k]
    if not can_save_upskill(session, k):
        raise ValueError(f"{car['name']} has nothing to save yet" if not car.get("upskill", {}).get("saved")
                         else f"{car['name']}'s upskill is already saved")
    run = run_path(session, k)
    used = len(evolve.list_generations(run))
    tracks = training_tracks(info)
    done = stable.add_watched_version(car["upskill"]["racer"], run, car["gen"], used,
                                      {"by": "race_academy", "track": info["track"],
                                       "focus": tracks[0] if len(tracks) == 1 else None, "tracks": tracks,
                                       "scoring": SCORING})
    car["upskill"]["saved"] = True
    _write_meta(session, info)
    return done


def house_dir(info: dict) -> Path:
    """The house-rival folder of the stable the session was set up in."""
    return evolve.PROJECT / stable.PROFILES[info.get("profile") or "classic"]["rivals"]


def can_make_house(session, k: int) -> bool:
    """A trained copy of a house rival can become that house rival."""
    info = meta(session)
    car = info["cars"][k]
    return (car["train"] and car["gen"] > 0 and car["key"].startswith("house:")
            and (house_dir(info) / f"{car['key'][6:]}.json").exists())


def make_house_rival(session, k: int) -> dict:
    """Car `k`'s brain in the race just run becomes its house rival's brain (user: "train the
    full physics house rivals on Race Academy, then promote their trained brains to full physics
    house rivals").  The old brain and card are kept in <rivals>/old/.  Returns {"name", "gen",
    "backup"}."""
    from . import rating
    info = meta(session)
    car = info["cars"][k]
    if not can_make_house(session, k):
        raise ValueError(f"{car['name']} is not a trained house rival")
    rid = car["key"][6:]
    rivals = house_dir(info)
    card = json.loads((rivals / f"{rid}.json").read_text(encoding="utf-8"))
    old = rivals / "old"
    old.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = old / f"{rid}-{stamp}"
    shutil.copy(rivals / f"{rid}.npz", backup.with_suffix(".npz"))
    shutil.copy(rivals / f"{rid}.json", backup.with_suffix(".json"))
    w = evolve.load_pop_file(str(car_dir(session, k) / "current.npz"))[:1].astype(np.float32)
    np.savez_compressed(rivals / f"{rid}.npz", pop=w)
    hands = (card.get("arch") or {}).get("hands")
    card["arch"] = dict(car["arch"])
    if hands and not card["arch"].get("hands"):
        card["arch"]["hands"] = hands                  # it keeps the hands it races with
    card["generations"] = int(card.get("generations") or 0) + int(car["gen"])
    card.setdefault("race_academy", []).append({"gen": car["gen"], "tracks": training_tracks(info),
                                                "scoring": SCORING, "physics": info.get("physics"),
                                                "date": stamp})
    (rivals / f"{rid}.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    root = evolve.PROJECT / stable.PROFILES[info.get("profile") or "classic"]["stable"]
    rating.loosen(root, f"house:{rid}")                # it has changed: let its rating move faster
    return {"name": card["name"], "gen": car["gen"], "backup": str(backup)}


def can_promote(session, k: int) -> bool:
    car = meta(session)["cars"][k]
    return car["train"] and car["gen"] > 0


def promote(session, k: int, name: str, root: Path | None = None) -> Path:
    """Car `k`'s brain in the race just run becomes a new stable racer called
    `name`, ready for championships.  A stable racer's copy keeps its history
    (its earlier versions, car, hands and personality); a house rival's or the
    graduate's starts a new racer with this one brain.  The original is untouched."""
    from . import livery as liveries, rating
    root = Path(root or stable.STABLE_DIR)
    name = name.strip()
    if not name:
        raise ValueError("the new racer needs a name")
    if any(stable.load(d)["name"].lower() == name.lower() for d in stable.list_racers(root, include_dead=True)):
        raise ValueError(f"there is already a racer called {name}")
    info = meta(session)
    car = info["cars"][k]
    if not can_promote(session, k):
        raise ValueError(f"{car['name']} has not trained yet")
    src = run_path(session, k)
    gen = car["gen"]
    new_dir = root / stable.slug(name, root)
    taken = stable._taken_liveries(root)
    if car["key"].startswith("racer:"):
        shutil.copytree(Path(car["key"][6:]), new_dir,
                        ignore=shutil.ignore_patterns("train.log", "*-discarded", "*-parked"))
        racer = stable.load(new_dir)
        for key in ("academy", "status", "retired_at", "retired_reason", "breedings", "breeding", "certificate",
                    "house_stud", "track_school", "race_academy"):
            racer.pop(key, None)
        last = racer["versions"][-1]
        aggression, caution = last.get("aggression", racer["aggression"]), last.get("caution", racer["caution"])
        copied_from = racer["id"]
    else:
        new_dir.mkdir(parents=True)
        own = car.get("personality") or BALANCED
        aggression, caution = own["aggression"], own["caution"]
        racer = {"traits": car.get("traits") or cartraits.default(), "versions": [],
                 "aggression": aggression, "caution": caution}
        if own.get("passing"):
            racer["passing"] = own["passing"]
        copied_from = car["key"]
    racer.update(id=new_dir.name, name=name, created=datetime.date.today().isoformat(), parents=[], copied_from=copied_from,
                 career={"races": 0, "wins": 0, "podiums": 0, "best_laps": {}},
                 livery=liveries.assign(taken))
    # The hands the brain learned with go with it (user: "anyone racing in Stable - Full physics must
    # have hands and the input delay").  They were lost here: Chunkz and Rupert_Racer RA, copied from
    # house rivals trained with hands, raced with instant inputs and locked their wheels all the time.
    learned = (json.loads((src / "config.json").read_text()).get("arch") or {}).get("hands")
    if learned and not racer.get("hands"):
        racer["hands"] = dict(learned)
    version = {"run": f"v{len(racer['versions']) + 1}", "generations": 0, "aggression": aggression,
               "caution": caution, "partners": [], "track": info["track"], "focus": info["track"],
               "race_academy": {"track": info["track"], "gen": gen, "from": car["name"],
                                "scoring": SCORING}}
    dest = new_dir / version["run"]
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copy(src / "config.json", dest / "config.json")
    w = evolve.load_pop_file(str(car_dir(session, k) / "current.npz"))
    np.savez_compressed(evolve.gen_path(dest, gen), pop=w.astype(np.float32))
    hist = [h for h in evolve.load_history(src) if h["gen"] <= gen]
    (dest / "history.json").write_text(json.dumps(hist), encoding="utf-8")
    racer["versions"].append(version)
    racer["race_academy"] = {"from": car["name"], "track": info["track"], "gen": gen,
                             "date": datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}
    stable.save(new_dir, racer)
    rating.loosen(root, f"racer:{racer['id']}")
    return new_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("session")
    ap.add_argument("--car", type=int, required=True)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--generations", type=int, default=GENERATIONS)
    args = ap.parse_args()
    # No migrate.ensure() here: several trainers start at once and would rewrite
    # the same files together (they crashed on house/graduate.json).  The game
    # upgrades everything when it starts, and the session in `prepare`.
    try:
        train(args.session, args.car, workers=args.workers, generations=args.generations,
              on_generation=lambda e: print(f"gen {e['gen']}: best {e['best']:.3f}", flush=True))
    except Stopped:
        print("nobody is watching any more: stopped", flush=True)


if __name__ == "__main__":
    main()
