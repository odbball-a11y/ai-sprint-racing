"""Neuroevolution in two phases: driving school, then racing school.

Each generation is a population of neural-network drivers.  Every driver is
tested, the best survive, and the next generation is bred from mutated copies
of the good ones.

Phase 1, driving school: the whole population drives the track at once as
ghosts (no contact between cars).  Score = distance covered in a fixed time,
less damage.  It ends when the champion laps every track cleanly; that
generation is the "base driver".

Phase 2, racing school: every driver runs several real four-car races per
generation, with collisions, damage and drafting, from every grid position.
All drivers in a generation face the same races, so they are compared fairly.
Rivals start as scripted cars, then include the driver's own recent
champions (self-play) and a hall of fame of older ones.  Score = finishing
place, distance, damage and collisions it caused; optionally, early on, small
bonuses for overtakes, not being overtaken and time in the draft, fading out.

Everything is seeded: the same settings and seed give the same run.
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import sim.scripted  # noqa: F401
from sim.contacts import ContactLog
from sim import cartraits, options, traffic, tuning, wreck
from sim.driver import Controls, create_driver
from sim.track import Track
from sim.telemetry import LapRecorder
from sim.world import World

from . import jsonio, lessons, runlock
from .brain import (DECISION_TICKS, DEFAULT_ARCH, N_INPUTS, OWN_HANDS, Brain, NeuralDriver, Population,
                    fit_senses, n_inputs,
                    fit_genomes, genome_size, n_weights, notes_for, notes_mask, observe, random_weights,
                    to_controls, track_reference, with_notes)

PROJECT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT / "training"


def project_path(path) -> str:
    """Store a path relative to the project folder when it is inside it, so
    saved runs survive the project being moved."""
    p = Path(path).resolve()
    try:
        return p.relative_to(PROJECT).as_posix()
    except ValueError:
        return str(p)


def resolve_path(stored: str) -> Path:
    p = Path(stored)
    return p if p.is_absolute() else PROJECT / p


def load_pop_file(stored: str) -> np.ndarray:
    """Drivers (best first) from a generation or brain file."""
    with np.load(resolve_path(stored)) as data:
        return data["pop"].astype(np.float64)
FORMAT = 2

# Seconds per test: about two laps for a good driver.  Training races must be
# long enough for damage to cost real time, or barging pays.
SOLO_SECONDS = {"speedway": 30.0, "technical": 46.0, "esses": 36.0, "grandprix": 50.0, "oval": 25.0, "national": 30.0, "hatch": 30.0,
                "monza": 40.0, "national2x": 56.0}
RACE_SECONDS = {"speedway": 30.0, "technical": 46.0, "esses": 36.0, "grandprix": 50.0, "oval": 25.0, "national": 30.0, "hatch": 30.0,
                "monza": 40.0, "national2x": 56.0}
# Roughly how long a good lap takes, to turn --race-laps into seconds.
LAP_SECONDS = {"speedway": 14.0, "technical": 23.0, "esses": 17.5, "grandprix": 24.0, "oval": 11.5, "national": 14.0, "hatch": 15.0,
               "monza": 19.0, "national2x": 27.0}
DEFAULT_SECONDS = 40.0

# Driving-school score: laps covered minus this per unit of damage picked up.
# At 0.25 drivers learned to bounce off the barriers on Technical rather
# than brake (about 50% damage in a clean-air time trial).
SOLO_DAMAGE_WEIGHT = 1.0
# Smoothness (user request): solo laps pay a little for jerky inputs (how much
# steering and pedal jump between decisions, on average) and for time spent
# sliding (sideways speed above SLIDE_SPEED).  Small, so cars stay quick.
SMOOTH_WEIGHT = 0.1
SLIDE_SPEED = 3.0

# Starting damage used in driving tests, rotating by generation.
SOLO_DAMAGE = (0.0, 0.25, 0.5)

# A ghost that makes no forward progress for this long is retired early.
STALL_SECONDS = 2.5

# Driving school ends when the champion covers this many laps of every
# track in the solo test with at most this much damage.
PHASE1_LAPS = 1.9
PHASE1_DAMAGE = 0.05

# Racing school curriculum: scripted rivals only for the first generations,
# then a mix.  Chances for each rival seat once the mix starts:
SCRIPTED_ONLY_GENS = 10
RIVAL_MIX = (("scripted", 0.4), ("recent", 0.4), ("hall", 0.2))
TRAFFIC_CHANCE = 0.3     # share of racing-school races that are traffic drills (user request)
DRILL_FIELD = 8          # cars in a full drill: the learner at the back of seven slower ones
# Drills get harder as the driver copes (drill_level, 0..1, from its recent traffic
# tests): from 2 very slow cars keeping to the racing line to 7 cars, some defending
# or wandering, at DRILL_PACE.  (A driver new to traffic drove worse behind a queue
# than alone and never caught it, so the full drill taught it nothing.)
DRILL_EASY = (0.60, 0.68)   # backmarkers' share of top speed at level 0 (about 25-35% slower)
DRILL_LEVEL_PASSES = 3.0    # clean passes per traffic test that count as level 1
REACH_GAP = 6.0             # getting this close behind a car counts as reaching it
DRILL_LAPS = 2.5         # drill length in scripted laps
DRILL_PACE = (0.70, 0.82)  # backmarkers' share of top speed: about 9-18% slower a lap than a good AI
                           # (0.86-0.98 was only 3-6% slower: nobody could get by, so nobody tried)
CLEAN_TICKS = 2 * 120    # a pass is clean with no contact with that car this long before or after
DRILL_WEIGHTS = {"clean_pass": 0.6, "reach": 0.15, "place": 0.5, "suffered": 0.1}
FIELD = 4                # cars in a training race unless a run's config says otherwise ("field")
WRECK_CHANCE = 0.25      # share of racing-school races where one rival crashes out and sits on track
RECENT_GENS = 6          # "recent" = champions of the last few generations
HALL_EVERY = 10          # every 10th racing-school champion joins the hall of fame

# Optional shaping bonuses fade to nothing over this many racing generations.
BONUS_FADE = 60

# In racing school, how much of the score is the solo test (keeps it fast).
SOLO_SHARE = 0.2

_tracks: dict[str, Track] = {}


def get_track(name: str) -> Track:
    if name not in _tracks:
        _tracks[name] = Track.load(name)
    return _tracks[name]


# ---------------------------------------------------------------- progress

class _Progress:
    """Distance each car has really covered along the lap (forwards counts
    up, backwards counts down), plus early retirement of stuck cars."""

    def __init__(self, world: World, indices):
        self.world = world
        self.indices = list(indices)
        self.length = world.track.length
        self.last_s = [world.cars[i].s for i in self.indices]
        self.total = [0.0] * len(self.indices)
        self.best = [0.0] * len(self.indices)
        self.best_tick = [0] * len(self.indices)
        self.stall_ticks = int(STALL_SECONDS * tuning.TICK_RATE)

    def update(self, retire: bool = True) -> None:
        world, half = self.world, self.length / 2.0
        for k, i in enumerate(self.indices):
            car = world.cars[i]
            if car.retired:
                continue
            d = car.s - self.last_s[k]
            if d > half:
                d -= self.length
            elif d < -half:
                d += self.length
            self.last_s[k] = car.s
            self.total[k] += d
            if self.total[k] > self.best[k] + 1.0:
                self.best[k] = self.total[k]
                self.best_tick[k] = world.tick
            elif retire and world.tick - self.best_tick[k] > self.stall_ticks:
                car.retired = True


# --------------------------------------------------------- phase 1 (solo)

class PackRun:
    """A whole population on the track at once, as ghosts.

    Used for the solo test and, one tick per call, for the game's live view
    of a generation, so what you watch is exactly what was scored.
    """

    def __init__(self, weights: np.ndarray, arch: dict, track_name: str, seconds: float | None = None,
                 slot: int = 0, damage: float = 0.0, car: dict | None = None, record: bool = False):
        self.track = get_track(track_name)
        self.count = len(weights)
        params = cartraits.params_for(car) if car else None
        self.world = World(self.track, slots=[slot] * self.count, ghost=True, laps=10 ** 9, rolling=True,
                           params=[params] * self.count)
        for car in self.world.cars:
            car.damage = damage
        self.brains = Population(weights, arch)
        from .hands import Hands, effective
        h = effective(arch)                                 # human-like hands (ai/hands.py), if the brain has them
        self.hands = [Hands(OWN_HANDS, h) for _ in range(self.count)] if h else None
        self.targets = [(0.0, 0.0)] * self.count
        for i, car in enumerate(self.world.cars):          # each driver's own track notes
            car.notes = notes_for(weights[i], arch, self.track)
            car.reference = track_reference(self.track, car.params)
        self.progress = _Progress(self.world, range(self.count))
        self.ticks = int((seconds or SOLO_SECONDS.get(track_name, DEFAULT_SECONDS)) * tuning.TICK_RATE)
        self.world.end_tick = self.ticks
        self.controls = [Controls()] * self.count
        self.done = False
        self.recorder = LapRecorder(self.world) if record else None
        self.jitter = np.zeros(self.count)          # summed input changes, per driver
        self.slide = np.zeros(self.count)           # decisions spent sliding
        self.decisions = np.zeros(self.count)

    @property
    def alive(self) -> int:
        return sum(1 for car in self.world.cars if not car.retired)

    def laps(self) -> list[float]:
        return [p / self.track.length for p in self.progress.total]

    def step(self) -> None:
        if self.done:
            return
        world, cars = self.world, self.world.cars
        if world.tick % DECISION_TICKS == 0:
            self.progress.update()
            if all(car.retired for car in cars):
                self.done = True
                return
            senses = bool(self.brains.arch.get("senses"))
            idle = [0.0] * n_inputs(self.brains.arch)
            obs = [idle if cars[i].retired else observe(world, i, senses) for i in range(self.count)]
            if self.hands:
                obs = [h.see(o, DECISION_TICKS) for h, o in zip(self.hands, obs)]
            out = self.brains.act(np.array(obs))
            if world.tick:                            # smoothness: how much the inputs jumped, and sliding
                live = np.array([not c.retired for c in cars])
                prev = getattr(self, "_out", out)
                self.jitter += np.abs(out - prev).sum(axis=1) * live
                self.slide += np.array([c.slip > SLIDE_SPEED for c in cars]) * live
                self.decisions += live
            self._out = out
            self.targets = out.tolist()
            self.controls = [to_controls(s, p) for s, p in self.targets]
        if self.hands:
            self.controls = [to_controls(*h.move(s, p)) for h, (s, p) in zip(self.hands, self.targets)]
        events = world.step(self.controls)
        if self.recorder:
            self.recorder.record(self.controls, events)
        if world.tick >= self.ticks:
            self.progress.update(retire=False)
            self.done = True


def test_solo(weights: np.ndarray, arch: dict, track_name: str, seconds: float | None = None,
              slot: int = 0, damage: float = 0.0, car: dict | None = None, record: bool = False) -> dict:
    """Run every driver in `weights` on the track at once, as ghosts, from
    grid `slot` with `damage` already on the car, in a car with traits
    `car` (None = the standard car)."""
    run = PackRun(weights, arch, track_name, seconds, slot, damage, car, record=record)
    while not run.done:
        run.step()
    cars = run.world.cars
    return {"laps": run.laps(), "damage": [car.damage - damage for car in cars],
            "best_lap": [car.best_lap for car in cars],
            "recorded": run.recorder.laps if run.recorder else [],
            "lap_times": [list(car.lap_times) for car in cars],
            "jitter": (run.jitter / np.maximum(run.decisions, 1)).tolist(),
            "slide": (run.slide / np.maximum(run.decisions, 1)).tolist(),
            "wear": [float(car.wear) for car in cars]}


# --------------------------------------------------------- phase 2 (race)

class RaceStats:
    """Racecraft numbers for car 0 of a world: collisions it caused and
    suffered, wall hits, overtakes made, times overtaken, time in the draft."""

    MARGIN = 1.0    # a pass counts once the cars are this far apart

    def __init__(self, world: World, me: int = 0):
        self.world = world
        self.me = me
        self.others = [j for j in range(len(world.cars)) if j != me]
        self.fault = 0.0
        self.suffered = 0.0
        self.walls = 0
        self.overtakes = 0
        self.passed = 0
        self.draft_ticks = 0
        self.ticks = 0
        self.ahead = {j: self._diff(j) > 0.0 for j in self.others}
        self.contact_tick = {j: -10 ** 9 for j in self.others}
        self.reached: set = set()             # cars it has caught up with (within REACH_GAP behind)
        self.pass_log: list[list] = []        # [car passed, tick, still clean]
        self.attack_contact = 0               # touches of a car it is attacking (caught, alongside, just passed)

    def _diff(self, j: int) -> float:
        w = self.world
        return w.race_progress(w.cars[self.me]) - w.race_progress(w.cars[j])

    def on_tick(self, events) -> None:
        world, me = self.world, self.me
        car = world.cars[me]
        self.ticks += 1
        if car.draft > 0.1:
            self.draft_ticks += 1
        for event in events:
            if event[0] == "wall" and event[1] == me:
                self.walls += 1
            elif event[0] == "car" and me in event[1:3]:
                j = event[2] if event[1] == me else event[1]
                other = world.cars[j]
                self.contact_tick[j] = world.tick
                half = world.track.length / 2.0
                gap = (other.s - car.s + half) % world.track.length - half
                if gap > 1.5 and not self.ahead[j]:   # ran into its back: caught it (between reach checks too)
                    self.reached.add(j)
                # Contact while attacking that car, whoever's bumper it was: having caught
                # it and not yet past (behind or alongside), or just past it (cutting
                # across).  A car passing this one is not being attacked.
                if (not self.ahead[j] and j in self.reached) or any(
                        p[0] == j and world.tick - p[1] <= CLEAN_TICKS for p in self.pass_log):
                    self.attack_contact += 1
                for p in self.pass_log:           # touching a car just passed makes that pass unclean
                    if p[0] == j and world.tick - p[1] <= CLEAN_TICKS:
                        p[2] = False
                if gap > 1.5:          # I ran into the back of them
                    self.fault += 1.0
                elif gap < -1.5:       # they ran into me
                    self.suffered += 1.0
                else:                  # side by side: shared
                    self.fault += 0.5
                    self.suffered += 0.5
        if world.tick % DECISION_TICKS == 0:
            for j in self.others:
                d = self._diff(j)
                if not self.ahead[j] and -REACH_GAP < d and world.cars[j].speed > 5.0:
                    self.reached.add(j)
                if not self.ahead[j] and d > self.MARGIN:
                    self.ahead[j] = True
                    self.overtakes += 1
                    moving = world.cars[j].speed > 5.0                # a stopped wreck is no pass
                    self.pass_log.append([j, world.tick, moving and world.tick - self.contact_tick[j] > CLEAN_TICKS])
                elif self.ahead[j] and d < -self.MARGIN:
                    self.ahead[j] = False
                    self.passed += 1
                    for p in self.pass_log:       # passed straight back: that pass did not stick
                        if p[0] == j and world.tick - p[1] <= 5 * tuning.TICK_RATE:
                            p[2] = False

    @property
    def clean_passes(self) -> int:
        """Passes with no contact with that car for CLEAN_TICKS either side,
        of a moving car, and not passed straight back."""
        return sum(1 for p in self.pass_log if p[2])

    def place(self) -> int:
        """1 = leading.  Ties count against me."""
        return 1 + sum(1 for j in self.others if self._diff(j) <= 0.0)

    def draft_share(self) -> float:
        return self.draft_ticks / self.ticks if self.ticks else 0.0


def _blame(contacts: dict) -> float:
    """A car's share of fault: 1 a collision it caused, half of one both caused (sim/contacts.py)."""
    return contacts["caused"] + 0.5 * contacts["shared"]


def test_race(weights: np.ndarray, arch: dict, scenario: dict) -> dict:
    """One real race per driver in `weights`, all stepped together.  The
    field is the learner plus however many rivals the scenario has.

    scenario: {"track", "slot" (the learner's grid place), "rivals": one
    entry per rival, each "scripted", "wreck:..." or a weight vector, "seconds"}.
    """
    track = get_track(scenario["track"])
    slot = scenario["slot"]
    count = len(weights)
    rivals = len(scenario["rivals"])
    learners = Population(weights, arch)
    from .hands import Hands, effective
    h = effective(arch)                       # the learner's hands (rivals drive as they always have)
    hands_ = [Hands(OWN_HANDS, h) for _ in range(count)] if h else None
    targets = [(0.0, 0.0)] * count
    others = [s for s in range(rivals + 1) if s != slot]
    worlds, scripted, stats = [], [], []
    cars = [scenario.get("car")] + list(scenario.get("rival_cars") or [None] * rivals)
    cars += [None] * (rivals + 1 - len(cars))
    params = [cartraits.params_for(c) if c else None for c in cars]
    if scenario.get("grip"):                    # an adverse, greasy surface for everyone
        params = [lessons.grip_scaled(p, scenario["grip"]) for p in params]
    tyres = bool(scenario.get("tyres"))         # a tyre lesson: the learner's tyres wear, whatever the options say
    if tyres:
        from dataclasses import replace
        own = params[0] or tuning.car_params(slot)
        if not own.tyre_wear:
            params[0] = replace(own, tyre_wear=tuning.TYRE_WEAR)
    for _ in range(count):
        world = World(track, slots=[slot] + others, laps=10 ** 9, rolling=True, params=params)
        lessons.place(world, 0, scenario.get("start"))   # a lesson may start the learner in trouble
        if scenario.get("wear"):                          # ... or on part-worn tyres
            world.cars[0].wear = float(scenario["wear"])
        drivers = {}
        for k, rival in enumerate(scenario["rivals"]):
            if isinstance(rival, str) and rival.startswith("wreck:"):
                drivers[k + 1] = wreck.WreckDriver(slot=others[k], **wreck.parse(rival))
                drivers[k + 1].reset(world, k + 1)
            elif isinstance(rival, str) and rival.startswith("traffic:"):
                drivers[k + 1] = traffic.TrafficDriver(slot=others[k], **traffic.parse(rival))
                drivers[k + 1].reset(world, k + 1)
            elif isinstance(rival, str):
                drivers[k + 1] = create_driver(rival, slot=others[k])
                drivers[k + 1].reset(world, k + 1)
        worlds.append(world)
        scripted.append(drivers)
        stats.append(RaceStats(world))
    meters = [lessons.CraftMeter(w) for w in worlds]
    faults = [ContactLog(w, passes=False) for w in worlds]   # "blame": whose fault each collision was
    brains = {k + 1: Brain(r, arch, batch=count)
              for k, r in enumerate(scenario["rivals"]) if not isinstance(r, str)}
    # Derby races: rival brains (copies of the learner) drive with the learner's hands too.
    # Race Academy: a list gives each rival its own hands (None: instant inputs).
    wanted = scenario.get("rival_hands")
    if isinstance(wanted, list):
        from .hands import HUMAN
        rival_hands = {k: [Hands(OWN_HANDS, dict(HUMAN, **wanted[k - 1])) for _ in range(count)]
                       for k in brains if k - 1 < len(wanted) and wanted[k - 1]}
    else:
        rival_hands = ({k: [Hands(OWN_HANDS, h) for _ in range(count)] for k in brains}
                       if h and wanted else {})
    rival_targets = {k: [(0.0, 0.0)] * count for k in brains}
    for n, world in enumerate(worlds):                     # everyone races with their own track notes
        world.cars[0].notes = notes_for(weights[n], arch, track)
        world.cars[0].reference = track_reference(track, world.cars[0].params)
        for k, r in enumerate(scenario["rivals"]):
            if not isinstance(r, str):
                world.cars[k + 1].notes = notes_for(r, arch, track)
                world.cars[k + 1].reference = track_reference(track, world.cars[k + 1].params)
    progress = [_Progress(w, [0]) for w in worlds]
    seconds = scenario.get("seconds") or RACE_SECONDS.get(track.key, DEFAULT_SECONDS)
    ticks = int(seconds * tuning.TICK_RATE)
    for world in worlds:
        world.end_tick = ticks
    mine = [Controls()] * count
    theirs = {k: [Controls()] * count for k in brains}
    off_track, sliding = [0] * count, [0] * count
    tyre_meters = [lessons.TyreMeter(w, 0, DECISION_TICKS) for w in worlds] if tyres else None
    samples = max(1, (ticks + DECISION_TICKS - 1) // DECISION_TICKS)
    for tick in range(ticks):
        if tick % DECISION_TICKS == 0:
            for p in progress:
                p.update(retire=False)
            obs = [observe(w, 0, bool(arch.get("senses"))) for w in worlds]
            if hands_:
                obs = [hh.see(o, DECISION_TICKS) for hh, o in zip(hands_, obs)]
            targets = learners.act(np.array(obs)).tolist()
            mine = [to_controls(s, p) for s, p in targets]
            for k, brain in brains.items():
                seen = [observe(w, k, bool(brain.arch.get("senses"))) for w in worlds]
                if k in rival_hands:
                    seen = [hh.see(o, DECISION_TICKS) for hh, o in zip(rival_hands[k], seen)]
                rival_targets[k] = brain.act(np.array(seen)).tolist()
                theirs[k] = [to_controls(s, p) for s, p in rival_targets[k]]
        if hands_:
            mine = [to_controls(*hh.move(s, p)) for hh, (s, p) in zip(hands_, targets)]
        for k, hs in rival_hands.items():
            theirs[k] = [to_controls(*hh.move(s, p)) for hh, (s, p) in zip(hs, rival_targets[k])]
        for n, world in enumerate(worlds):
            controls = [mine[n]]
            for k in range(1, rivals + 1):
                controls.append(theirs[k][n] if k in brains else scripted[n][k].act(world, k))
            faults[n].before()
            events = world.step(controls)
            faults[n].after(events)
            if world.cars[0].retired:
                continue                                  # wrecked out of the passing school: no more passes
            stats[n].on_tick(events)
            stops = scenario.get("school") or (scenario.get("derby") and not scenario.get("limp"))
            if stops and world.cars[0].damage >= 0.999:
                world.cars[0].retired = True              # full damage: the car stops working
            if tick % DECISION_TICKS == 0:
                off_track[n] += world.cars[0].surface != 0
                sliding[n] += bool(world.cars[0].sliding)
                meters[n].sample()
                if tyre_meters:
                    tyre_meters[n].sample()
    for p in progress:
        p.update(retire=False)
    return {
        "place": [s.place() for s in stats],
        "field": [rivals + 1] * count,
        "laps": [p.total[0] / track.length for p in progress],
        "damage": [w.cars[0].damage for w in worlds],
        "fault": [s.fault for s in stats],
        "suffered": [s.suffered for s in stats],
        "walls": [s.walls for s in stats],
        "overtakes": [s.overtakes for s in stats],
        "clean_passes": [s.clean_passes for s in stats],
        "reached": [len(s.reached) for s in stats],
        "attack_contact": [s.attack_contact for s in stats],
        "offtrack": [g / samples for g in off_track],
        "slide": [g / samples for g in sliding],
        "passed": [s.passed for s in stats],
        "blame": [_blame(log.summary(0)) for log in faults],
        "draft": [s.draft_share() for s in stats],
        **{k: [m.result()[k] for m in meters] for k in ("close", "tailgate", "corner_tail", "weaves", "max_gap_s")},
        "wear": [w.cars[0].wear for w in worlds],          # 0 with tyre wear off (tyre care: TYRE_CARE_*)
        **({"wear_used": [w.cars[0].wear - float(scenario.get("wear") or 0.0) for w in worlds]} if tyres else {}),
        **({k: [m.result()[k] for m in tyre_meters] for k in ("skid_s", "lock_s", "overload_s", "corner_line")}
           if tyres else {}),
    }


# How a racing-school race is scored.  Saved in each run's config, so a run
# keeps the weights it was started with.  Lesson from the first trial: with a
# damage weight of 0.8 and a caused-collision weight of 0.08, drivers learned
# to win by barging (place went up, damage and collisions did not come down).
RACE_WEIGHTS = {
    "place": [3.0, 2.0, 1.0, 0.0],   # points for finishing 1st..4th: every place
                                     # gained is worth a full point, more than a
                                     # typical crash costs, so racing beats hiding
    "laps": 0.5,                     # per lap covered
    "damage": 2.0,                   # per unit of damage (1 = wrecked)
    "fault": 0.25,                   # per collision it caused
    "walls": 0.03,                   # per barrier hit
    "overtake": 0.0,                 # personality, permanent: per pass made
    "passed": 0.0,                   # personality, permanent: per time overtaken
    "draft": 0.0,                    # personality, permanent: per share of time in a tow
    "bonus_overtake": 0.06,          # optional, fading: per pass made
    "bonus_passed": 0.06,            # optional, fading: per time overtaken
    "bonus_draft": 0.0,              # (no longer used: drafting is not rewarded, see race_score)
    "clean_pass": 0.0,               # passing rewards (PASSING): per clean pass (no contact, kept, a moving car)
    "reach": 0.0,                    # passing rewards: per car caught (closed to within REACH_GAP behind)
    "attack_contact": 0.0,           # strict passing rewards: per touch of a car it is attacking
}

# Passing rewards (user: we want overtakes).  Cars bred on the original
# weights learned to hang back: one crash (damage 2.8) cost as much as fifteen
# passes (0.175 each, any pass, clean or not), so the safest score was to sit
# behind, and they drove 25% slower with cars ahead (Duchess Dynamo, Apex Ada)
# and never caught anyone, which left evolution no better passer to select.
# With PASSING a racer is paid for catching cars (a graded signal before any
# pass is made) and for CLEAN passes only, scaled by aggression like the pace
# scoring (0.75 .. 1.25); closing in to pass costs less as tailgating.
PASSING = {"clean_pass": 1.0, "reach": 0.4, "craft_tailgate": 0.5}
# The first trial (passing_report/): paid like that, Duchess's copies learned to
# close in and push -- 63-100% of their passes had contact, five times the
# contact in traffic -- because a bump while attacking cost only the fault
# weight (~0.5), barely more than catching the car paid.  "Strict" passing
# (racer.json "passing": "strict") charges every touch of a car being attacked,
# whoever's bumper it was, enough that a dirty attempt scores below not trying
# (catch 0.4 - touch 2.0 < 0) while a clean pass still pays (catch + pass 1.4).
ATTACK_CONTACT = 2.0


def with_passing(weights: dict, aggression: float = 0.5, strict: bool = False) -> dict:
    """These race weights with the passing rewards (racer.json "passing")."""
    bold = 0.75 + 0.5 * float(aggression)
    w = dict(weights)
    w.update(clean_pass=PASSING["clean_pass"] * bold, reach=PASSING["reach"] * bold,
             craft_tailgate=PASSING["craft_tailgate"], overtake=0.0, bonus_overtake=0.0, passing=True,
             attack_contact=ATTACK_CONTACT if strict else 0.0)
    return w


# Racing personalities, bred by scoring training-camp races differently.
# Each is a change to RACE_WEIGHTS.  Evolution keeps whatever scores well, so
# the camp's scoring is the driver's upbringing.
STYLES = {
    "balanced": {},
    # Dangerous Dave: places and passes are everything, damage is cheap.
    "aggressive": {"place": [4.0, 2.5, 1.0, 0.0], "damage": 0.6, "fault": 0.05, "walls": 0.02,
                   "overtake": 0.35, "passed": 0.25},
    # Careful Keith: bring the car home in one piece, avoid contact at all costs.
    "cautious": {"place": [2.0, 1.3, 0.6, 0.0], "damage": 5.0, "fault": 1.0, "walls": 0.15},
}


def style_weights(style: str | None) -> dict:
    return {**RACE_WEIGHTS, **STYLES.get(style or "balanced", {})}


def place_points(place, field, table) -> np.ndarray:
    """Points for finishing places.  `table` gives first .. last of a
    four-car race; for any other field size first still gets table[0] and
    last table[-1], with the places between spread evenly (a four-car race
    scores exactly as before)."""
    table = np.asarray(table, dtype=float)
    place = np.asarray(place, dtype=float)
    field = np.full_like(place, len(table)) if field is None else np.asarray(field, dtype=float)
    frac = np.where(field > 1, (place - 1) / np.maximum(field - 1, 1), 0.0)
    return np.interp(np.clip(frac, 0, 1) * (len(table) - 1), np.arange(len(table)), table)


def lesson_score(result: dict, weights: dict | None = None) -> np.ndarray:
    """Score of a solo Academy lesson (control, limits, recovery, surfaces):
    distance covered, less damage, wall hits, time off the tarmac and time
    sliding."""
    w = weights or RACE_WEIGHTS
    r = {k: np.asarray(v, dtype=float) for k, v in result.items()}
    return (r["laps"] - w["damage"] * r["damage"] - 0.05 * r["walls"]
            - 1.0 * r.get("offtrack", 0.0) - 0.3 * r.get("slide", 0.0))


# Tyre lessons, second design (user, Nov 2026: "we should have a negative reward for skidding in
# the tyre training ... then also better lines in and out of corners preserves tyres").  The first
# design charged mainly for the total wear at the end: one noisy number that never said WHEN the
# tyres went, and DANNY_BOY's round left his wear unchanged and his damage up.  Now each avoidable
# part of tyre wear (sim/car.py: rear sliding, locked wheels, front overload) costs as it happens
# (lessons.TyreMeter), in seconds of lap time per second of it, turned into laps on that track:
TYRE_COSTS = {"skid_s": 0.5,       # s per second of full rear slide (DANNY_BOY ~4.6 s a minute, Ozone_Layer ~2.3)
              "lock_s": 0.5,       # s per second on locked wheels
              "overload_s": 0.3,   # s per unit-second of front grip asked beyond the limit (understeer)
              "corner_line": 1.0}  # s per minute of lesson at a whole half-width off the ideal line in corners
TYRE_SAVE = 1.0      # laps per whole set of tyres used: what is left (rolling and cornering load)
SPEED_KEEP = 3.0     # extra laps lost per lap short of the racer's own pace (target_laps): never slow down


def tyre_score(result: dict, weights: dict | None = None, target_laps: float | None = None,
               track: str | None = None, seconds: float | None = None) -> np.ndarray:
    """Score of a tyre-management lesson: a solo lesson's score (distance covered, less damage,
    walls, grass) less what it did to its tyres -- skids, locked wheels, an overloaded front,
    a line off the ideal in corners, and a little for the wear used -- with full speed kept
    (user: "PROTECTING TYRES WHILST MAINTAINING THE MAX SPEED/DISTANCE"): below `target_laps`,
    its own pace in the lesson, every lap short costs SPEED_KEEP more."""
    r = {k: np.asarray(v, dtype=float) for k, v in result.items()}
    score = lesson_score(result, weights) - TYRE_SAVE * r.get("wear_used", 0.0)
    lap = ref_lap(track) if track else 12.0
    minutes = (seconds or 60.0) / 60.0
    cost_s = sum(c * r.get(k, 0.0) for k, c in TYRE_COSTS.items() if k != "corner_line")
    cost_s = cost_s + TYRE_COSTS["corner_line"] * r.get("corner_line", 0.0) * minutes
    score = score - cost_s / lap
    if target_laps:
        score = score - SPEED_KEEP * np.maximum(0.0, target_laps - r["laps"])
    return score


def drill_score(result: dict, weights: dict | None = None) -> np.ndarray:
    """Score of a traffic drill: clean passes are what count.  A pass with
    contact, of a wreck, or straight back earns nothing; contact costs as in
    a race (the driver's own damage and fault weights) and being hit while
    alongside costs a little; places count for half."""
    w = weights or RACE_WEIGHTS
    r = {k: np.asarray(v, dtype=float) for k, v in result.items()}
    return ((DRILL_WEIGHTS["clean_pass"] + w.get("clean_pass", 0.0)) * r["clean_passes"]
            + (DRILL_WEIGHTS["reach"] + w.get("reach", 0.0)) * r.get("reached", 0.0)
            + DRILL_WEIGHTS["place"] * place_points(r["place"], r.get("field"), w["place"])
            - w.get("attack_contact", 0.0) * r.get("attack_contact", 0.0)
            + w["laps"] * r["laps"] - w["damage"] * r["damage"] - max(w["fault"], 0.25) * r["fault"]
            - DRILL_WEIGHTS["suffered"] * r["suffered"] - w["walls"] * r["walls"])


CRAFT = {"tailgate": 1.5, "weaves": 0.3, "fault": 0.5, "suffered": 0.1}   # extra costs in curriculum racecraft


def craft_score(result: dict, weights: dict | None = None, extra: dict | None = None) -> np.ndarray:
    """Score of a curriculum racecraft lesson: a traffic drill's score
    (clean passes, catching cars, place, less contact) plus good judgement:
    tailgating, weaving and causing contact cost extra, and the lesson's own
    `extra` terms (e.g. time spent following, places lost) add on."""
    r = {k: np.asarray(v, dtype=float) for k, v in result.items()}
    extra = dict(extra or {})
    if extra.pop("follow", False):
        # A following lesson: the test is staying with the car ahead safely, so
        # place, distance and passing earn nothing here (they would reward getting
        # past and driving away, which fails the test).  Contact and damage cost
        # as in a race.
        w = weights or RACE_WEIGHTS
        score = (- w["damage"] * r["damage"] - max(w["fault"], 1.0) * r["fault"] - 0.3 * r["suffered"]
                 - w["walls"] * r["walls"] - sum(c * r.get(k, 0.0) for k, c in CRAFT.items() if k not in ("fault", "suffered")))
    else:
        costs = dict(CRAFT, tailgate=(weights or {}).get("craft_tailgate", CRAFT["tailgate"]))
        score = drill_score(result, weights) - sum(c * r.get(k, 0.0) for k, c in costs.items())
    for k, c in extra.items():
        value = r.get(k, 0.0)
        if k == "max_gap_s":                      # never caught the car: 99; count it as a 10-second gap
            value = np.minimum(value, 10.0)
        score = score + c * value
    return score


def race_score(result: dict, bonus: float, weights: dict | None = None) -> np.ndarray:
    """Score of each driver in one race (higher is better).

    Results: finishing place, distance covered, damage, collisions caused.
    `bonus` (0..1) scales the optional shaping terms.
    """
    w = weights or RACE_WEIGHTS
    r = {k: np.asarray(v, dtype=float) for k, v in result.items()}
    fault = np.minimum(r["fault"], w.get("fault_cap", np.inf))     # collisions counted up to a limit, if set
    score = (place_points(r["place"], r.get("field"), w["place"]) + w["laps"] * r["laps"]
             - w["damage"] * r["damage"] - w["fault"] * fault - w["walls"] * r["walls"]
             + w.get("overtake", 0.0) * r["overtakes"] - w.get("passed", 0.0) * r["passed"]
             + w.get("clean_pass", 0.0) * r.get("clean_passes", 0.0) + w.get("reach", 0.0) * r.get("reached", 0.0)
             - w.get("attack_contact", 0.0) * r.get("attack_contact", 0.0)
             - w.get("blame", 0.0) * np.minimum(r.get("blame", 0.0), w.get("blame_cap", np.inf))  # its fault
             - tyre_care(w) * TYRE_CARE_POINTS * r.get("wear", 0.0))
    # Time in a tow is not rewarded (user decision): drivers learned to steer at
    # any car ahead, wrecks included.  The tow still makes a car faster, so it
    # pays off through places and overtakes.  Older runs' "draft" weights are ignored.
    if bonus:
        score += bonus * (w["bonus_overtake"] * r["overtakes"] - w["bonus_passed"] * r["passed"])
    return score


# ------------------------------------------------- pace-first scoring ("**")
# User specification: speed is fundamental; clean racing matters; neither slow
# and safe nor fast and reckless may score well.  Everything is in SECONDS,
# from actual elapsed time and progress (no separate lap-speed term, which
# would double-count): a race lasts a fixed time, so distance covered in it is
# the race pace.  Pace = seconds ahead (+) or behind (-) of the scripted
# driver lapping the same track for the same time.  Momentum, corner exits,
# hesitation and slow driving all show up there and are not scored again.
# Traffic drills are scored the same way (a different scale would leave them
# almost no say in selection: the first squad barely learned to pass), so
# sitting behind slower cars costs real pace seconds and a clean pass wins them back.
# Incidents cost their equivalent time (`PACE_COSTS`); clean passes and finishing
# places earn racecraft seconds.  The score is per minute of racing, so long
# and short races weigh the same:  overall = pace + racecraft - incidents.
PACE_COSTS = {
    "wall": 1.0,          # s per barrier hit
    "fault": 2.0,         # s per collision it caused
    "damage": 10.0,       # s per unit of damage (1 = wrecked) on top of what it costs on the clock
    "dnf": 30.0,          # s for wrecking the car (damage 1.0): a DNF
    "offtrack": 0.5,      # s per second spent off the tarmac (cutting gains nothing)
    "smooth": 1.0,        # s per unit of jitter + slide (jerky inputs, sliding)
}
PACE_GAINS = {
    "clean_pass": 1.5,    # s per clean pass (no contact, stuck, a moving car)
    "place": 1.0,         # s for winning, 0 for last, spread evenly between
}


# Tyre care in every kind of training (user: "PROTECTING TYRES WHILST MAINTAINING THE MAX
# SPEED/DISTANCE"; "I think all of them").  When tyre wear is on, the tyre wear a run used costs
# a little score.  Sized as a tie-breaker: on the 7 classic racers measured (Nov 2026) cutting
# wear by 10% saves about a quarter of what driving 1% slower loses, so speed always comes
# first and, between equally quick ways round, the one kinder to its tyres wins.  With wear
# off every car's wear is 0 and nothing changes.  `weights["tyre_care"]` scales it
# (MY TRAINING PLAN's PROTECT TYRES; 1 = as calibrated, 0 = off).
TYRE_CARE_SECONDS = 3.0   # pace (seconds) scoring: s per whole set of tyres used
TYRE_CARE_LAPS = 0.25     # solo laps scoring (Track School, driving tests): laps per set
TYRE_CARE_POINTS = 0.3    # points races (upskills, Race Academy sliders): points per set


def tyre_care(weights: dict | None) -> float:
    return float((weights or {}).get("tyre_care", 1.0))


def is_pace(weights: dict | None) -> bool:
    return bool(weights) and weights.get("scoring") == "pace"


def ref_lap(track: str) -> float:
    from .stable import SCRIPTED_LAPS             # (stable imports this module: import late)
    return SCRIPTED_LAPS.get(track) or LAP_SECONDS.get(track, DEFAULT_SECONDS / 2)


def pace_parts(result: dict, track: str, seconds: float, race: bool = True, weights: dict | None = None) -> dict:
    """Pace, racecraft and incident seconds per minute of racing for each
    driver of one run, and their sum `overall`.  Solo runs (race=False) have
    no racecraft and no walls / collisions counted.  The personality sliders
    (`weights["caution"]`, `weights["aggression"]`, 0..1, 0.5 = as calibrated)
    scale incident costs and racecraft gains by 0.75..1.25, never so far that
    slow-and-safe or fast-and-reckless can win."""
    w = weights or {}
    careful = 0.75 + 0.5 * float(w.get("caution", 0.5))
    # A MY TRAINING PLAN round (ai/rewards.py) brings its own seconds values.
    PACE_COSTS = {**globals()["PACE_COSTS"], **(w.get("pace_costs") or {})}
    PACE_GAINS = {**globals()["PACE_GAINS"], **(w.get("pace_gains") or {})}
    bold = 0.75 + 0.5 * float(w.get("aggression", 0.5))
    r = {k: np.asarray(v, dtype=float) for k, v in result.items() if k not in ("recorded", "lap_times", "best_lap")}
    per_min = 60.0 / max(1e-9, seconds)
    pace = r["laps"] * ref_lap(track) - seconds
    damage = np.clip(r["damage"], 0.0, 1.0)
    incidents = (PACE_COSTS["damage"] * damage + PACE_COSTS["dnf"] * (damage >= 0.999)
                 + PACE_COSTS["smooth"] * (r.get("jitter", 0.0) + (r.get("slide", 0.0) if not race else 0.0))
                 + tyre_care(w) * TYRE_CARE_SECONDS * r.get("wear", 0.0))
    craft = np.zeros_like(pace)
    if race:
        incidents = incidents + PACE_COSTS["wall"] * r["walls"] + PACE_COSTS["fault"] * r["fault"]             + PACE_COSTS["offtrack"] * r.get("offtrack", 0.0) * seconds
        field = r.get("field", np.full_like(pace, 4.0))
        craft = PACE_GAINS["clean_pass"] * r["clean_passes"]             + PACE_GAINS["place"] * np.where(field > 1, (field - r["place"]) / np.maximum(field - 1, 1), 1.0)
    out = {"pace": float(w.get("pace_weight", 1.0)) * pace * per_min, "craft": bold * craft * per_min,
           "incidents": careful * incidents * per_min}
    out["overall"] = out["pace"] + out["craft"] - out["incidents"]
    return out


# --------------------------------------------------------------- scoring

def _job(args):
    kind, weights, arch, task = args
    if kind == "solo":
        name, setup = task
        return test_solo(weights, arch, name, slot=setup["slot"], damage=setup["damage"], car=setup.get("car"))
    return test_race(weights, arch, task)


def solo_setup(gen: int) -> dict:
    """Driving-test conditions for a generation (the same for all its
    drivers): the place in the rolling-start file and the damage the car starts with rotate, so
    drivers learn to cope with any start and with a damaged car.  Without
    this they only ever practised from box 1 with a perfect car, and drove
    badly the first time either changed."""
    return {"slot": (gen - 1) % 4, "damage": SOLO_DAMAGE[(gen - 1) // 4 % len(SOLO_DAMAGE)]}


_GPU: list = []


def use_gpu() -> bool:
    """Solo drives (ai/gpusim.py) and races between brains (ai/gpurace.py) on the GPU:
    only when NARMING_GPU=1 is set and a CUDA GPU is there.  Other races (scripted,
    wreck or traffic rivals, lessons), exams and the game stay on the CPU."""
    import os
    if os.environ.get("NARMING_GPU") != "1":
        return False
    if not _GPU:
        from . import gpusim
        _GPU.append(gpusim.available())
    return _GPU[0]


def score_population(pop: np.ndarray, arch: dict, tracks: list[str], scenarios=None,
                     bonus: float = 0.0, pool=None, chunks: int = 1,
                     weights: dict | None = None, setup: dict | None = None,
                     solo_share: float | None = None) -> tuple[np.ndarray, dict]:
    """Fitness for every driver (higher is better) and per-driver averages.

    No scenarios: driving school (solo only).  With scenarios: racing school,
    SOLO_SHARE of the solo score plus the rest from the races.
    """
    pieces = np.array_split(np.arange(len(pop)), max(1, min(chunks, len(pop))))
    setup = setup or {"slot": 0, "damage": 0.0}
    gpu = use_gpu()               # solo drives and brain-only races on the GPU, in this process
    gpu_races: set = set()
    if gpu:
        from . import gpurace
        gpu_races = {i for i, s in enumerate(scenarios or []) if gpurace.supported(s)}
    jobs = [] if gpu else [("solo", pop[p], arch, (name, setup)) for name in tracks for p in pieces]
    for i, scenario in enumerate(scenarios or []):
        if i not in gpu_races:            # scripted / wreck / traffic rivals, lessons: the CPU, as before
            jobs += [("race", pop[p], arch, scenario) for p in pieces]
    pending = pool.map(_job, jobs) if pool else None      # the CPU races run while the GPU works
    gpu_parts, gpu_race_parts = {}, {}
    if gpu:
        from . import gpusim
        gpu_parts = {name: gpusim.run_solo(pop, arch, name, slot=setup["slot"], damage=setup["damage"],
                                           car=setup.get("car")) for name in tracks}
        order = sorted(gpu_races)
        gpu_race_parts = dict(zip(order, gpurace.run_races(pop, arch, [scenarios[i] for i in order])))
    results = list(pending) if pool else [_job(j) for j in jobs]

    def merged(start: int) -> dict:
        out: dict = {}
        for k in range(len(pieces)):
            for key, values in results[start + k].items():
                out.setdefault(key, []).extend(values)
        return out

    solo = np.zeros(len(pop))
    # Race Academy SECONDS races are scored in seconds per minute: the solo drive must be too.
    # (It was scored in laps, about 20x smaller, so solo driving counted for almost nothing and
    # a brain that could no longer drive a lap alone won on lucky races - IMPERIAL_COMMANDER TS.)
    pace = is_pace(weights) or any(s.get("pace_scoring") for s in scenarios or [])
    parts_sum = {"pace": np.zeros(len(pop)), "craft": np.zeros(len(pop)), "incidents": np.zeros(len(pop))}
    races_scored = 0
    k = 0
    for name in tracks:
        part = gpu_parts[name] if gpu else merged(k)
        if pace:                                   # seconds per minute v the scripted pace
            solo += pace_parts(part, name, SOLO_SECONDS.get(name, DEFAULT_SECONDS), race=False, weights=weights)["overall"]
        else:
            solo += (np.array(part["laps"]) - SOLO_DAMAGE_WEIGHT * np.array(part["damage"])
                     - SMOOTH_WEIGHT * (np.array(part["jitter"]) + np.array(part["slide"]))
                     - tyre_care(weights) * TYRE_CARE_LAPS * np.array(part.get("wear", 0.0)))
        if not gpu:
            k += len(pieces)
    solo /= len(tracks)
    if not scenarios:
        return solo, {}
    race = np.zeros(len(pop))
    totals: dict = {}
    for i, scenario in enumerate(scenarios):
        if i in gpu_race_parts:
            part = gpu_race_parts[i]
        else:
            part = merged(k)
            k += len(pieces)
        lesson = scenario.get("lesson")
        if scenario.get("school"):
            race += school_score(part, scenario, weights)
        elif scenario.get("pace_scoring"):          # Race Academy: seconds (pace + racecraft - incidents)
            race += pace_parts(part, scenario["track"], scenario["seconds"])["overall"]
        elif scenario.get("slider_scoring"):        # Race Academy: the car's own sliders (points)
            race += race_score(part, bonus, weights) - pace_floor_cost(part, scenario)
        elif scenario.get("derby"):
            race += derby_score(part, scenario)
        elif pace and not lesson:                   # races AND traffic drills: stuck behind slow cars costs pace seconds
            got = pace_parts(part, scenario["track"], scenario.get("seconds")
                             or RACE_SECONDS.get(scenario["track"], DEFAULT_SECONDS), weights=weights)
            race += got["overall"]
            for key in parts_sum:
                parts_sum[key] += got[key]
            races_scored += 1
        elif lesson == "solo":
            race += lesson_score(part, weights)
        elif lesson == "tyres":
            race += tyre_score(part, weights, scenario.get("target_laps"), scenario["track"], scenario.get("seconds"))
        elif lesson == "craft":
            race += craft_score(part, weights, scenario.get("extra"))
        elif scenario.get("drill") or lesson == "traffic":
            race += drill_score(part, weights)
        else:                                       # stable / plan races on points: no parking
            race += race_score(part, bonus, weights) - pace_floor_cost(part, scenario)
        for key in ("place", "damage", "fault", "overtakes", "passed", "draft", "clean_passes", "reached",
                    "attack_contact", "blame"):
            if key in part:
                totals[key] = totals.get(key, 0.0) + np.asarray(part[key], dtype=float)
    race /= len(scenarios)
    averages = {key: value / len(scenarios) for key, value in totals.items()}
    if pace and races_scored:                  # reported separately: pace, racecraft, incidents (s per minute)
        averages.update({f"{key}_s": value / races_scored for key, value in parts_sum.items()})
    share = SOLO_SHARE if solo_share is None else solo_share
    return share * solo + (1.0 - share) * race, averages


# ---------------------------------------------------------------- breeding

def breed(sorted_pop: np.ndarray, rng: np.random.Generator, size: int, elites: int,
          frozen: np.ndarray | None = None) -> np.ndarray:
    """Next generation from a population sorted best first.

    The best `elites` go through unchanged.  Every other child is a copy of
    a good parent (sometimes mixed with a second parent) with random changes;
    some children get small changes, to refine, and some large, to explore.
    """
    n = sorted_pop.shape[1]
    parents = min(len(sorted_pop), max(2, len(sorted_pop) // 4))
    children = [sorted_pop[i].copy() for i in range(min(elites, len(sorted_pop)))]
    while len(children) < size:
        child = sorted_pop[min(rng.integers(0, parents, 2))].copy()     # 2-way tournament
        if rng.random() < 0.3:
            other = sorted_pop[min(rng.integers(0, parents, 2))]
            mask = rng.random(n) < 0.5
            child[mask] = other[mask]
        sigma = rng.choice([0.02, 0.05, 0.1, 0.2])
        touched = rng.random(n) < rng.choice([0.05, 0.2, 1.0])
        if frozen is not None:                    # e.g. notes of tracks not trained now, or the network itself
            touched &= ~frozen
        child += rng.normal(0.0, sigma, n) * touched
        children.append(child)
    return np.array(children)


# ------------------------------------------------------------------- exams

TRAFFIC_TEST = {"track": "speedway", "laps": 3,
                "backmarkers": [(0.80, "line"), (0.76, "defend"), (0.82, "line"), (0.72, "wander"),
                                (0.78, "line"), (0.74, "defend"), (0.80, "line")]}


def traffic_test(weights: np.ndarray, arch: dict, car: dict | None = None) -> dict:
    """The same traffic drill every generation: from the back of seven slower
    cars (TRAFFIC_TEST), three laps.  Clean passes, all passes, contacts,
    place, damage."""
    from sim.race import FINISHED, Race
    spec = TRAFFIC_TEST
    learner = NeuralDriver(weights, arch, "Evolved")
    learner.car_params = cartraits.params_for(car) if car else None
    back = len(spec["backmarkers"])
    entries = [(back, learner)] + [(k, traffic.TrafficDriver(slot=k, pace=pace, style=style))
                                   for k, (pace, style) in enumerate(spec["backmarkers"])]
    race = Race(spec["track"], entries, laps=spec["laps"], rolling=True)
    stats = RaceStats(race.world)
    limit = int(150.0 * tuning.TICK_RATE)
    while race.phase != FINISHED and race.world.tick < limit:
        events = race.step()
        if race.phase != "countdown" and not race.world.cars[0].finished:
            stats.on_tick(events)
    row = next(r for r in race.results() if r["car"] == 0)      # the real finishing order
    return {"clean_passes": stats.clean_passes, "passes": stats.overtakes, "passed": stats.passed,
            "contacts": round(stats.fault + stats.suffered, 1), "place": row["place"],
            "of": back + 1, "damage": round(race.world.cars[0].damage, 3)}


# A history entry's keys, in the order they have always been written.
ENTRY_ORDER = ("gen", "mode", "best", "mean", "median", "bonus", "solo_setup", "car", "exam", "traffic", "training",
               "scenarios")


def _exam_job(args) -> tuple[dict, dict]:
    """A generation's report card in a pool worker: (exam, traffic_test)."""
    weights, arch, tracks, car, label, submit = args
    return (exam(weights, arch, tracks, label=label, submit=submit, car=car),
            traffic_test(weights, arch, car=car))


# The Full Physics stable's test race: its scripted cars get this share of their top speed and
# acceleration (user: "make the scripted cars slower ... or suggest the best reduction so the full
# physics cars get to perform clean overtakes").  Measured Nov 2026 on the six full-stable racers
# (5 tracks each): at full speed the scripted cars won every race (0 clean passes); x0.8 (laps
# about 10% slower) gave DANNY_BOY 1 clean pass in 5 races; x0.7 (laps about 18% slower) gave
# him 4 wins in 5 with 5 clean passes.  The other cars lap about 50% slower than a scripted car
# under full physics, so no reduction helps them.  The original stable's test is unchanged.
EXAM_SCRIPTED_FULL = 0.7


def _exam_rival(slot: int, scale: float):
    if scale >= 1.0:
        return "scripted"
    from dataclasses import replace
    from sim.scripted import ScriptedDriver
    d = ScriptedDriver(slot)
    p = tuning.car_params(slot)
    d.car_params = replace(p, top_speed=p.top_speed * scale, accel=p.accel * scale)
    return d


def exam(weights: np.ndarray, arch: dict, tracks: list[str], car: dict | None = None,
         label: str | None = None, submit: bool = True) -> dict:
    """Standard report card for one driver, the same for every generation so
    generations can be compared: a solo time trial, and a three-lap race
    against three scripted cars starting from the back of the grid (slowed in
    the Full Physics stable: EXAM_SCRIPTED_FULL)."""
    from sim.race import FINISHED, Race
    from . import stable
    report = {}
    from . import telemetry
    scale = EXAM_SCRIPTED_FULL if stable.full_physics() else 1.0
    for name in tracks:
        solo = test_solo(weights[None, :], arch, name, car=car, record=True)
        learner = NeuralDriver(weights, arch, "Evolved")
        learner.car_params = cartraits.params_for(car) if car else None
        race = Race(name, [(3, learner)] + [(s, _exam_rival(s, scale)) for s in range(3)], laps=3, rolling=True)
        stats = RaceStats(race.world)
        limit = int(150.0 * tuning.TICK_RATE)
        while race.phase != FINISHED and race.world.tick < limit:
            events = race.step()
            if race.phase != "countdown" and not race.world.cars[0].finished:
                stats.on_tick(events)
        row = next(r for r in race.results() if r["car"] == 0)
        params = race.world.cars[0].params
        laps = [telemetry.entry(lap, label or "AI", "ai", params, car) for _, lap in solo["recorded"]]
        laps += [telemetry.entry(lap, label or "AI", "ai", params, car) for i, lap in race.telemetry.laps if i == 0]
        if submit:
            telemetry.submit(name, laps)                # the champion's laps may set a track record
        racecar = race.world.cars[0]
        report[name] = {
            "solo_laps": round(solo["laps"][0], 3),
            "solo_best_lap": solo["best_lap"][0],
            "solo_damage": round(solo["damage"][0], 3),
            "solo_jitter": round(solo["jitter"][0], 3),
            "solo_slide": round(solo["slide"][0], 3),
            "solo_wear": round(solo["wear"][0], 3),
            "solo_lap_times": [round(x, 3) for x in solo["lap_times"][0]],
            "race_place": row["place"],
            "race_finished": row["finished"],
            "race_laps": row["laps"],
            "race_time": row["time"],
            "race_best_lap": row["best_lap"],
            "race_hits": stats.fault + stats.suffered + stats.walls,
            "race_fault": stats.fault,
            "race_walls": stats.walls,
            "race_overtakes": stats.overtakes,
            "race_passed": stats.passed,
            "race_draft": round(stats.draft_share(), 3),
            "race_damage": round(racecar.damage, 3),
            **({"race_scripted_speed": scale} if scale < 1.0 else {}),
        }
    return report


# -------------------------------------------------------------------- runs

def gen_path(run_dir: Path, gen: int) -> Path:
    return Path(run_dir) / f"gen_{gen:04d}.npz"


def list_generations(run_dir: Path) -> list[int]:
    return sorted(int(p.stem.split("_")[1]) for p in Path(run_dir).glob("gen_*.npz"))


def load_generation(run_dir: Path, gen: int) -> dict:
    """{'pop': drivers sorted best first, 'fitness': their scores}."""
    with np.load(gen_path(run_dir, gen)) as data:
        return {"pop": data["pop"].astype(np.float64), "fitness": data["fitness"]}


def load_config(run_dir: Path) -> dict:
    return jsonio.read_json(Path(run_dir) / "config.json")


def load_history(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "history.json"
    if not path.exists():
        return []
    try:
        return jsonio.read_json(path)
    except ValueError:
        return []      # caught mid-write by the trainer; try again next time


def list_runs() -> list[str]:
    """Runs this version can read (older formats are skipped)."""
    if not RUNS_DIR.exists():
        return []
    runs = []
    for p in sorted(RUNS_DIR.iterdir()):
        try:
            if (p / "history.json").exists() and load_config(p).get("format") == FORMAT:
                runs.append(p.name)
        except (OSError, ValueError):
            continue
    return runs


def _write_json(path: Path, data) -> None:
    jsonio.write_json(path, data)


def _archive_old_run(run_dir: Path) -> Path:
    """Move a run made by an older version aside (nothing is deleted)."""
    k = 1
    target = run_dir.with_name(f"{run_dir.name}-v1")
    while target.exists():
        k += 1
        target = run_dir.with_name(f"{run_dir.name}-v1-{k}")
    run_dir.rename(target)
    return target


def phase2_start(config: dict, history: list[dict]) -> int | None:
    if config.get("phase2_start"):
        return config["phase2_start"]
    return next((h["gen"] for h in history if h["mode"] == "race"), None)


def car_for(config: dict, gen: int) -> dict | None:
    """The car a generation trains in: the racer's own (traits dict), the
    standard car (None), or for "random" a different random car each
    generation, the same for every driver in it, so a driver learns to
    handle any car."""
    car = config.get("car")
    if car == "random":
        return cartraits.random_traits(np.random.default_rng([config["seed"], gen, 11]))
    return car


def drill_level(history: list[dict]) -> float:
    """How hard the traffic drills are (0..1): the clean passes of the last ten
    traffic tests, against DRILL_LEVEL_PASSES."""
    tests = [h["traffic"] for h in history[-10:] if h.get("traffic")]
    if not tests:
        return 0.0
    return round(min(1.0, sum(t["clean_passes"] for t in tests) / len(tests) / DRILL_LEVEL_PASSES), 2)


# ------------------------------------------------------- the passing school
# A one-off experiment (user, 2026-11-18): a pace-first racer trained ONLY to
# pass.  Every race is long, in a field of twelve -- mostly other AI racers (its
# training partners, picked at random, in their own cars), the rest slower
# traffic -- with the learner starting near the back.  It scores NET clean
# passes (clean passes minus times it was passed: passing a car, letting it by
# and passing again earns nothing).  Winning, place and pace are not scored
# ("pace_weight" adds a little of its pace seconds back); a car on full damage
# stops (retired), so it earns no more.
SCHOOL = {"field": 12, "ai": 9,               # the rest of the field: slower traffic
          "pace": (0.70, 0.88), "laps": 8, "races_per_track": 2,
          "styles": (0.6, 0.25, 0.15),        # traffic: line, defend, wander
          "back": 3,                          # the learner starts in one of the last `back` places
          "pace_weight": 0.0, "solo_share": 0.1}


def school_scenarios(config: dict, gen: int) -> list[dict]:
    """The passing school's races for generation `gen`: on each track, a
    long race in a field of mostly AI racers (training partners "p:<i>") and
    slower traffic, the learner starting near the back."""
    school = dict(SCHOOL, **(config.get("school") or {}))
    rng = np.random.default_rng([config["seed"], gen, 41])
    partners = config.get("partners") or []
    ai = [i for i, p in enumerate(partners) if p.get("kind") == "file"]
    out = []
    for name in config["tracks"]:
        for _ in range(int(school["races_per_track"])):
            n = int(school["field"]) - 1
            k = min(int(school["ai"]), n) if ai else 0
            picks = [int(i) for i in rng.choice(ai, size=k, replace=len(ai) < k)] if k else []
            styles = rng.choice(len(traffic.STYLES), size=n - k, p=list(school["styles"]))
            rivals = [f"p:{i}" for i in picks] + [f"traffic:{rng.uniform(*school['pace']):.2f}:{traffic.STYLES[int(s)]}"
                                                  for s in styles]
            cars = [partners[i].get("traits") for i in picks] + [None] * (n - k)
            order = rng.permutation(n)                   # AI and traffic mixed through the field
            rivals, cars = [rivals[j] for j in order], [cars[j] for j in order]
            slot = n - int(rng.integers(0, max(1, int(school["back"]))))
            out.append({"track": name, "slot": slot, "rivals": rivals, "school": True,
                        "pace_weight": float(school["pace_weight"]),
                        "car": car_for(config, gen), "rival_cars": cars,
                        "seconds": round(LAP_SECONDS.get(name, DEFAULT_SECONDS / 2) * school["laps"], 1)})
    return out


# ------------------------------------------------------- derby training
# Racing among equals (user: "is it better racing, not faster"): the learner
# races copies of itself -- its own recent bests and the training partners
# ("p:<i>", e.g. the brain the round started from) -- all with the learner's
# car and hands (test_race "rival_hands"), under whatever physics the run has.
# Scored on racing, not speed: clean passes, catching cars, time battling
# (lessons.CraftMeter "close": within FOLLOW_S of the car ahead) and finishing
# place among equals earn; causing contact, contact while attacking, damage,
# barrier hits, tailgating and weaving cost.  A car on full damage stops.
# ai/derby.py measures the result.
# "seconds" (when set) is the race length instead of "laps": tyres wear by time, about
# 0.6-0.8 % a second (sim/car.py), so it takes ~2 minutes for worn tyres to matter.
DERBY = {"field": 6, "laps": 3, "seconds": None, "races_per_track": 2, "own_share": 0.6, "solo_share": 0.1}
DERBY_SCORE = {"clean_passes": 1.0, "reached": 0.3, "close": 1.0, "place": 1.0,
               "fault": -0.25, "attack_contact": -0.3, "damage": -2.0, "walls": -0.1,
               "tailgate": -0.5, "weaves": -0.2}
# Pace floor: racing, not parking.  Copies of a brain that all crawl never touch
# and are always "close", so without this the derby rewarded stopping (Phil,
# derby blocks 1-2: speed 1.5, no laps).  Distance below PACE_FLOOR of the
# LAP_SECONDS pace for the race's length costs PACE_SHORTFALL per lap-share;
# above the floor speed earns nothing (better racing, not faster).
PACE_FLOOR = 0.75
PACE_SHORTFALL = 10.0
# The same guard for points scoring (stable training, MY TRAINING PLAN, Race Academy A+C):
# IMPERIAL_COMMANDER's plan round (damage x2.3 = 6.8 a unit, 0.4 a lap, full physics tyres)
# learned to drive into the wall and stop -- a parked car scored ~0, a racing one less.  Below
# POINTS_PACE_FLOOR of the scripted pace for the race's length costs PACE_SHORTFALL per
# lap-share.  Half, not 3/4: on worn tyres past the cliff honest cars run well below 3/4.
POINTS_PACE_FLOOR = 0.5


def pace_floor_cost(result: dict, scenario: dict) -> np.ndarray:
    """Points lost for crawling or parking in a race scored on points (see POINTS_PACE_FLOOR)."""
    laps = np.asarray(result.get("laps", 0.0), dtype=float)
    seconds = scenario.get("seconds") or RACE_SECONDS.get(scenario["track"], DEFAULT_SECONDS)
    expected = float(seconds) / LAP_SECONDS.get(scenario["track"], DEFAULT_SECONDS / 2)
    return PACE_SHORTFALL * np.maximum(0.0, POINTS_PACE_FLOOR - laps / expected)


def _derby_seconds(d: dict, track: str) -> float:
    """A derby race's length: d["seconds"] (one value, or per track: Race Academy's
    rotation), else LAP_SECONDS x laps."""
    s = d.get("seconds")
    if isinstance(s, dict):
        s = s.get(track)
    return float(s) if s else round(LAP_SECONDS.get(track, DEFAULT_SECONDS / 2) * float(d["laps"]), 1)


def derby_scenarios(config: dict, gen: int, own: list[int]) -> list[dict]:
    """Derby-training races for generation `gen`: on each track, fields of
    DERBY["field"] copies of the learner (its own recent bests, or a training
    partner file), from any grid place."""
    d = dict(DERBY, **(config.get("derby") or {}))
    rng = np.random.default_rng([config["seed"], gen, 43])
    partners = config.get("partners") or []
    files = [i for i, p in enumerate(partners) if p.get("kind") == "file"]
    car = car_for(config, gen)
    field = int(d["field"])
    out = []
    for name in config["tracks"]:
        for _ in range(int(d["races_per_track"])):
            rivals, cars = [], []
            if d.get("fixed_field"):
                # Race Academy (ai/raceacademy.py): the real field, every partner once,
                # each with its own car; "scripted" partners stand in for brains that
                # cannot be rewired to the learner's network.
                hands = []
                for i, part in enumerate(partners):
                    rivals.append(f"p:{i}" if part.get("kind") == "file" else "scripted")
                    cars.append(part.get("traits") or (car if part.get("kind") == "file" else None))
                    hands.append(part.get("hands") if part.get("kind") == "file" else None)
                # Every partner with its own hands: all as the learner's -> True (GPU too),
                # otherwise one entry per rival (None = instant inputs; CPU only).
                own = (config.get("arch") or {}).get("hands")
                rival_hands = (True if own and all(hh == own for hh, r in zip(hands, rivals) if r != "scripted")
                               else hands if any(hands) else False)
                out.append({"track": name, "slot": int(rng.integers(0, len(rivals) + 1)), "rivals": rivals,
                            "rival_hands": rival_hands,
                            "derby": True, "pace_scoring": d.get("scoring") == "pace",
                            "slider_scoring": d.get("scoring") in ("sliders", "champ"), "car": car,
                            "rival_cars": cars, **({"limp": True} if d.get("limp") else {}),
                            "seconds": _derby_seconds(d, name)})
                continue
            for _ in range(field - 1):
                if own and (not files or rng.random() < float(d["own_share"])):
                    rivals.append(int(rng.choice(own)))
                    cars.append(car)
                elif files:
                    i = int(rng.choice(files))
                    rivals.append(f"p:{i}")
                    cars.append(partners[i].get("traits") or car)
                else:
                    rivals.append("scripted")
                    cars.append(None)
            out.append({"track": name, "slot": int(rng.integers(0, field)), "rivals": rivals,
                        "derby": True, "rival_hands": True, "car": car, "rival_cars": cars,
                        "seconds": (float(d["seconds"]) if d.get("seconds") else
                                    round(LAP_SECONDS.get(name, DEFAULT_SECONDS / 2) * float(d["laps"]), 1))})
    return out


def derby_score(result: dict, scenario: dict | None = None) -> np.ndarray:
    """A derby-training race (DERBY_SCORE); place counts 1 for a win .. 0 for last."""
    r = {k: np.asarray(v, dtype=float) for k, v in result.items() if k not in ("recorded", "lap_times", "best_lap")}
    field = r.get("field", np.full_like(r["place"], DERBY["field"]))
    place = (field - r["place"]) / np.maximum(field - 1, 1)
    score = DERBY_SCORE["place"] * place
    for k, w in DERBY_SCORE.items():
        if k != "place" and k in r:
            score = score + w * r[k]
    if scenario and scenario.get("seconds") and "laps" in r:
        expected = float(scenario["seconds"]) / LAP_SECONDS.get(scenario["track"], DEFAULT_SECONDS / 2)
        score = score - PACE_SHORTFALL * np.maximum(0.0, PACE_FLOOR - r["laps"] / expected)
    return score


def school_score(result: dict, scenario: dict, weights: dict | None = None) -> np.ndarray:
    """A passing-school race: net clean passes (clean passes minus times
    passed), plus `pace_weight` x its pace seconds per minute v the scripted car."""
    r = {k: np.asarray(v, dtype=float) for k, v in result.items() if k not in ("recorded", "lap_times", "best_lap")}
    score = r["clean_passes"] - r["passed"]
    w = float(scenario.get("pace_weight") or 0.0)
    if w:
        score = score + w * pace_parts(result, scenario["track"], scenario["seconds"], weights=weights)["pace"]
    return score


def make_scenarios(config: dict, gen: int, start: int, history_gens: list[int]) -> list[dict]:
    """The racing-school races for generation `gen` (the same for every
    driver in it).  Rivals are "scripted" or the generation number of a
    champion whose weights to use."""
    if config.get("school"):
        return school_scenarios(config, gen)
    rng = np.random.default_rng([config["seed"], gen, 7])
    tracks = config["tracks"]
    count = config["races_per_track"] * len(tracks)
    rel = gen - start
    base = start - 1
    field = int(config.get("field") or FIELD)
    recent = [g for g in history_gens if start <= g < gen][-RECENT_GENS:]
    hall = [g for g in history_gens if g == base or (g >= start and (g - start) % HALL_EVERY == 0 and g < gen)]
    slots = list(rng.permutation(field))
    scenarios = []
    partners = config.get("partners")
    own = recent + [g for g in hall if g not in recent]
    if config.get("derby") is not None:
        return derby_scenarios(config, gen, own)
    for k in range(count):
        if rng.random() < TRAFFIC_CHANCE:      # a traffic drill: from the back of a queue of slower cars
            name = tracks[k % len(tracks)]
            level = float(config.get("drill_level", 1.0))
            n = 2 + int(round((DRILL_FIELD - 3) * level))
            lo = DRILL_EASY[0] + (DRILL_PACE[0] - DRILL_EASY[0]) * level
            hi = DRILL_EASY[1] + (DRILL_PACE[1] - DRILL_EASY[1]) * level
            backmarkers = []
            for _ in range(n):
                odd = 0.4 * level                    # defending and wandering cars come with the level
                style = traffic.STYLES[int(rng.choice(3, p=[1.0 - odd, odd * 0.625, odd * 0.375]))]
                backmarkers.append(f"traffic:{rng.uniform(lo, hi):.2f}:{style}")
            scenarios.append({"track": name, "slot": n, "rivals": backmarkers, "drill": True,
                              "level": round(level, 2), "car": car_for(config, gen), "rival_cars": [None] * n,
                              "seconds": round(LAP_SECONDS.get(name, DEFAULT_SECONDS / 2) * DRILL_LAPS, 1)})
            continue
        rivals = []
        for _ in range(field - 1):
            if partners:
                # Rivals chosen by the player: each seat is one of the
                # training partners; "self" = the racer's own recent best.
                p = int(rng.integers(0, len(partners)))
                kind = partners[p]["kind"]
                if kind == "self":
                    rivals.append(int(rng.choice(own)) if own else "scripted")
                elif kind == "file":
                    rivals.append(f"p:{p}")
                else:
                    rivals.append("scripted")
                continue
            kind = "scripted"
            if rel >= SCRIPTED_ONLY_GENS:
                pick = rng.random()
                for name, chance in RIVAL_MIX:
                    if pick < chance:
                        kind = name
                        break
                    pick -= chance
            pool = {"recent": recent, "hall": hall}.get(kind)
            rivals.append(int(rng.choice(pool)) if pool else "scripted")
        if rng.random() < WRECK_CHANCE:      # one rival crashes out and sits by the track
            seconds = config.get("race_seconds", RACE_SECONDS).get(tracks[k % len(tracks)], DEFAULT_SECONDS)
            seat = int(rng.integers(0, field - 1))
            rivals[seat] = (f"wreck:{rng.uniform(2.0, max(3.0, seconds * 0.5)):.2f}:"
                            f"{rng.choice([-1, 1])}:{rng.uniform(0.2, 0.8):.2f}")
        car = car_for(config, gen)
        partners_ = config.get("partners") or []
        rival_cars = []
        for r in rivals:
            if isinstance(r, int):
                rival_cars.append(car)                         # its own earlier self, same car
            elif isinstance(r, str) and r.startswith("p:"):
                rival_cars.append(partners_[int(r[2:])].get("traits"))
            else:
                rival_cars.append(None)
        scenarios.append({"track": tracks[k % len(tracks)], "slot": int(slots[k % field]), "rivals": rivals,
                          "car": car, "rival_cars": rival_cars,
                          "seconds": config.get("race_seconds", RACE_SECONDS).get(
                              tracks[k % len(tracks)], DEFAULT_SECONDS)})
        if k % field == field - 1:
            slots = list(rng.permutation(field))
    if config.get("academy"):                   # Racing Academy: most races become lessons
        from . import academy
        lesson_rng = np.random.default_rng([config["seed"], gen, 31])
        scenarios = [academy.lesson_scenario(config, gen, start, lesson_rng)
                     if lesson_rng.random() < (config.get("academy_lesson_share") or academy.LESSON_SHARE)
                     else s for s in scenarios]
    return scenarios


@runlock.one_at_a_time(lambda a: Path(a["root"] or RUNS_DIR) / a["run"])
def train(run: str = "default", generations: int = 50, population: int = 80, elites: int = 6,
          seed: int = 0, tracks: list[str] | None = None, phase2_from: int | None = None,
          arch: dict | None = None, races_per_track: int | None = None, race_bonuses: bool | None = None,
          race_laps: float | None = None, start_from: str | None = None, style: str | None = None,
          name: str | None = None, workers: int = 0, on_generation=None, log=print,
          root=None, start_file: str | None = None, race_weights: dict | None = None,
          race_seconds: dict | None = None, partners: list | None = None, car=None,
          driving_school: bool = False, exam_tracks: list | None = None,
          solo_share: float | None = None, notes: bool = False, notes_only: bool = False,
          record_laps: bool = True, field: int | None = None, drill_prior: list | None = None,
          academy: dict | None = None, school: dict | None = None, physics: dict | None = None,
          derby: dict | None = None, solo_seconds: dict | None = None) -> Path:
    """Train (or continue) a run.  Writes one file per generation plus
    history.json into training/<run>/, which the game reads while this runs.

    Settings are fixed when a run is created; continuing a run uses the saved
    ones.  `phase2_from=None` starts racing school automatically once the
    champion laps every track cleanly.

    `start_from="RUN"` or `"RUN:GEN"` starts a new run from another run's
    drivers (its latest generation by default) and goes straight to racing
    school: a training camp.  Settings not given are taken from that run.
    `style` picks a racing personality (see STYLES); `name` is shown in the
    game.

    For the stable (ai/stable.py): `root` is the folder holding the run,
    `start_file` a saved population to breed on from, `race_weights` the
    scoring (from the personality sliders), `race_seconds` the race length
    per track, and `partners` the training partners: dicts with "kind" =
    "scripted", "self" (its own recent best) or "file" (a saved driver).
    """
    run_dir = Path(root or RUNS_DIR) / run
    config_path = run_dir / "config.json"
    if config_path.exists() and load_config(run_dir).get("format") != FORMAT:
        moved = _archive_old_run(run_dir)
        log(f"note: '{run}' was made by an older version; moved it to {moved.name}")
    run_dir.mkdir(parents=True, exist_ok=True)
    if config_path.exists():
        config = load_config(run_dir)
    else:
        parent = None
        if start_from:
            src_run, _, src_gen = start_from.partition(":")
            src_dir = RUNS_DIR / src_run
            src_gens = list_generations(src_dir)
            if not src_gens:
                raise ValueError(f"no trained run called '{src_run}' to start from")
            parent = {"run": src_run, "gen": int(src_gen) if src_gen else src_gens[-1]}
            src = load_config(src_dir)
            arch = src["arch"]
            tracks = tracks or src["tracks"]
            races_per_track = races_per_track or src["races_per_track"]
            if race_laps is None and race_seconds is None:
                race_seconds = {t: src["race_seconds"][t] for t in tracks if t in src["race_seconds"]}
            if not driving_school:
                phase2_from = phase2_from or 1
        if start_file:
            parent = {"file": project_path(start_file)}
            if not driving_school:
                phase2_from = phase2_from or 1
        tracks = tracks or Track.available()
        if race_laps:
            race_seconds = {t: round(race_laps * LAP_SECONDS.get(t, DEFAULT_SECONDS / 2), 1) for t in tracks}
        elif race_seconds is None and not (parent and "run" in parent):
            race_seconds = dict(RACE_SECONDS)
        if race_bonuses is None:
            race_bonuses = style in (None, "balanced")   # personalities have their own terms
        config = {"format": FORMAT, "population": population, "elites": elites, "seed": seed,
                  "tracks": tracks, "phase2_from": phase2_from,
                  "phase2_start": phase2_from,
                  "arch": with_notes(arch or dict(DEFAULT_ARCH)) if (notes or notes_only) else (arch or dict(DEFAULT_ARCH)),
                  "races_per_track": races_per_track or 2, "race_bonuses": race_bonuses,
                  "race_weights": race_weights or style_weights(style), "race_seconds": race_seconds,
                  "partners": partners, "car": car, "exam_tracks": exam_tracks, "solo_share": solo_share,
                  "notes_only": bool(notes_only), "field": int(field or FIELD),
                  "drill_prior": list(drill_prior or []),
                  **({"school": dict(school)} if school else {}),
                  **({"derby": dict(derby)} if derby is not None else {}),
                  **({"physics": dict(physics)} if physics else {}),
                  **({"solo_seconds": dict(solo_seconds)} if solo_seconds else {}),
                  **({"academy": True, "academy_driver": academy.get("driver"),
                      "academy_partners": list(academy.get("partners") or []),
                      "academy_generations": int(academy.get("generations") or 30),
                      "academy_challenges": academy.get("challenges"),
                      "academy_lesson_share": academy.get("lesson_share"),
                      "academy_emphasis": {str(k): v for k, v in (academy.get("emphasis") or {}).items()},
                      "academy_curriculum": academy.get("curriculum"),
                      "academy_weakness": academy.get("weakness"),
                      "academy_tyre_ctx": academy.get("tyre_ctx")}
                   if academy else {}),
                  "style": style or "balanced", "name": name, "parent": parent,
                  "inputs": N_INPUTS, "tuning_id": tuning.physics_fingerprint()}
        _write_json(config_path, config)
    config = _full_stable_rules(config, config_path)
    from . import stable as _stable
    full_stable = _stable.full_physics()
    arch, size, tracks, seed = config["arch"], config["population"], config["tracks"], config["seed"]
    history = load_history(run_dir)
    done = list_generations(run_dir)
    history = [h for h in history if h["gen"] in done]
    start_gen = (done[-1] + 1) if done else 1
    # Which parts of a driver's vector may change: notes only for the tracks
    # trained here, and nothing of the network itself in a notes-only camp.
    frozen = notes_mask(arch, tracks)
    if config.get("notes_only"):
        frozen[:n_weights(arch)] = True
    if not frozen.any():
        frozen = None
    if done:
        last = load_generation(run_dir, done[-1])
        pop = breed(fit_genomes(last["pop"], arch), np.random.default_rng([seed, done[-1]]), size,
                    config["elites"], frozen)
    elif config.get("parent"):
        # Training camp: the parent's whole generation, best first, bred on.
        if "file" in config["parent"]:
            src_pop = load_pop_file(config["parent"]["file"])
        else:
            src_pop = load_generation(RUNS_DIR / config["parent"]["run"], config["parent"]["gen"])["pop"]
        pop = breed(fit_genomes(src_pop, arch), np.random.default_rng([seed, 0]), size, config["elites"], frozen)
    else:
        pop = fit_genomes(random_weights(np.random.default_rng([seed, 0]), size, arch), arch)
    assert pop.shape[1] == genome_size(arch)
    champions: dict[int, np.ndarray] = {}

    def champion_of(rival) -> np.ndarray:
        if rival not in champions:
            if isinstance(rival, str):            # "p:<i>": a chosen training partner
                vector = load_pop_file(config["partners"][int(rival[2:])]["file"])[0]
                vector = fit_senses(vector, arch)         # the extra senses as the learner has them
                if len(vector) < n_weights(arch):     # stored at older inputs: rewire it as races do
                    from .brain import align
                    vector = align(vector, arch)[0]
                if len(vector) < n_weights(arch) or (len(vector) > n_weights(arch) and not arch.get("notes")
                                                     and len(vector) != n_weights(arch)):
                    raise ValueError("training partner has a different network shape")
                champions[rival] = fit_genomes(vector, arch)      # its notes come too, or none
            else:
                champions[rival] = load_generation(run_dir, rival)["pop"][0]
        return champions[rival]

    # The physics this run trains under (sim/options.py switches; none = the standard
    # physics), here and in every worker.
    physics = config.get("physics") or {}
    # Longer solo drives for this run (track school: as many laps as it races), {track: seconds}.
    solo_seconds = {k: float(v) for k, v in (config.get("solo_seconds") or {}).items()}
    pool = (ProcessPoolExecutor(workers, initializer=_worker_setup, initargs=(physics, solo_seconds))
            if workers > 1 else None)
    restore = (dict(options.SETTINGS), options.ACTIVE, dict(SOLO_SECONDS))
    use_physics(physics)
    SOLO_SECONDS.update(solo_seconds)
    # With the GPU scoring a generation, its CPU exam runs in the pool while the GPU scores
    # the next one; the history entry (and on_generation) follow when it is in, a
    # generation later.  Without the GPU (or a pool) the exam runs inline as always.
    overlap = bool(pool) and use_gpu()
    pending = None                    # (entry, future of (exam, traffic))

    def settle(item, call: bool = True) -> None:
        if item is None:
            return
        entry_, fut = item
        entry_["exam"], entry_["traffic"] = fut.result()
        entry_ = {key: entry_[key] for key in ENTRY_ORDER if key in entry_}
        history.append(entry_)
        _write_json(run_dir / "history.json", history)
        if call and on_generation:
            on_generation(entry_)

    exam_car = config.get("car") if isinstance(config.get("car"), dict) else None
    try:
        for gen in range(start_gen, start_gen + generations):
            start = phase2_start(config, history)
            if start is None and history and all(
                    t["solo_laps"] >= PHASE1_LAPS and t["solo_damage"] <= PHASE1_DAMAGE
                    for t in history[-1]["exam"].values()):
                start = gen
                config["phase2_start"] = gen
                _write_json(config_path, config)
            racing = start is not None and gen >= start
            scenarios, resolved, bonus = [], None, 0.0
            if racing:
                config["drill_level"] = drill_level(
                    [{"traffic": t} for t in config.get("drill_prior") or []] + history)   # earlier training counts
                scenarios = make_scenarios(config, gen, start, [h["gen"] for h in history])
                resolved = [dict(s, rivals=[champion_of(r) if isinstance(r, int) or str(r).startswith("p:") else r
                                            for r in s["rivals"]])
                            for s in scenarios]
                if full_stable:                       # opponents drive with hands there too
                    resolved = [full_stable_scenario(s) for s in resolved]
                if config["race_bonuses"]:
                    bonus = max(0.0, 1.0 - (gen - start) / BONUS_FADE)
            fitness, averages = score_population(pop, arch, tracks, resolved, bonus, pool,
                                                 chunks=max(1, workers),
                                                 weights=config.get("race_weights"),
                                                 solo_share=config.get("solo_share"),
                                                 setup=dict(solo_setup(gen), car=car_for(config, gen)))
            order = np.argsort(-fitness, kind="stable")
            fitness = fitness[order]
            np.savez_compressed(gen_path(run_dir, gen), pop=pop[order].astype(np.float32), fitness=fitness)
            # Carry on from exactly what was saved (float32), so stopping and
            # continuing a run gives the same result as never stopping.
            pop = load_generation(run_dir, gen)["pop"]
            entry = {
                "gen": gen, "mode": "race" if racing else "solo",
                "best": round(float(fitness[0]), 4),
                "mean": round(float(fitness.mean()), 4),
                "median": round(float(np.median(fitness)), 4),
                "bonus": round(bonus, 3),
                "solo_setup": solo_setup(gen),
                "car": car_for(config, gen),
            }
            if racing:
                best = order[0]
                entry["training"] = {key: round(float(values[best]), 3) for key, values in averages.items()}
                entry["scenarios"] = scenarios
            job = (pop[0], arch, config.get("exam_tracks") or tracks, exam_car, config.get("name") or run,
                   record_laps)
            if overlap:                               # this one's report card starts; last one's is filed
                previous, pending = pending, (entry, pool.submit(_exam_job, job))
                settle(previous)
            else:
                entry["exam"], entry["traffic"] = _exam_job(job)
                entry = {key: entry[key] for key in ENTRY_ORDER if key in entry}
                history.append(entry)
                _write_json(run_dir / "history.json", history)
                if on_generation:
                    on_generation(entry)
            pop = breed(pop, np.random.default_rng([seed, gen]), size, config["elites"], frozen)
        last, pending = pending, None
        settle(last)
    finally:
        try:
            last, pending = pending, None
            settle(last, call=False)                  # stopped early: keep the last report card
        except Exception:                             # noqa: BLE001 - the pool may be gone
            pass
        if pool:
            pool.shutdown()
        options.SETTINGS.clear()
        options.SETTINGS.update(restore[0])
        options.ACTIVE = restore[1]
        options.apply_hands()
        SOLO_SECONDS.clear()
        SOLO_SECONDS.update(restore[2])
    return run_dir


def full_stable_physics(physics: dict | None = None) -> dict:
    """`physics` with every Full Physics switch on and the stable's fixed tyre levels
    (options.FULL_LEVELS), whatever the run or the player's Options say."""
    want = dict(physics or {}, **{k: True for k in options.PHYSICS})
    want.update(options.FULL_LEVELS)
    return options.normalise(want)


def full_stable_scenario(scenario: dict) -> dict:
    """In the Full Physics stable the training opponents drive with hands and the delay too
    ("race like it"): brain rivals get the learner's hands; a rival with its own keeps them."""
    from . import stable
    wanted = scenario.get("rival_hands")
    if isinstance(wanted, list):
        hands = [h or dict(stable.FULL_HANDS) for h in wanted]
        # All the same once filled in (the graduate has no hands of its own): that is the
        # learner's hands for everyone, which the GPU can run; a mixed list is CPU only.
        same = all(h == stable.FULL_HANDS for h in hands)
        return dict(scenario, rival_hands=True if same else hands)
    return dict(scenario, rival_hands=True)


def _full_stable_rules(config: dict, config_path: Path) -> dict:
    """In the Full Physics stable every run trains with every physics switch on, the fixed tyres
    (options.FULL_LEVELS) and with
    human-like hands and the reaction delay, whatever started it -- an upskill, a birth camp,
    breeding, the Academy course, Track School, Race Academy, a derby (user: "if they are
    eligible to race in the Stable - Full Physics championship they must always train on hands
    and delay and all other physics"; "their initial training whatever it is should also be with
    hands and delay").  A run already set up that way is left as it is."""
    from . import stable
    if not stable.full_physics():
        return config
    physics = dict(config.get("physics") or {})
    want = full_stable_physics(physics)
    arch = dict(config["arch"])
    if not arch.get("hands"):
        arch["hands"] = dict(stable.FULL_HANDS)
    if want == physics and arch == config["arch"]:
        return config
    config = dict(config, physics=options.normalise(want), arch=arch)
    _write_json(config_path, config)
    return config


def _worker_setup(physics: dict, solo_seconds: dict) -> None:
    """A training worker: the run's physics and solo-drive lengths."""
    use_physics(physics)
    SOLO_SECONDS.update(solo_seconds)


def use_physics(physics: dict) -> None:
    """Train under these physics switches (sim/options.py): every World built
    from now on in this process uses them.  {} = the standard physics, or
    the run's NARMING_PHYSICS (sim/options.py) when that is set."""
    physics = physics or options.from_env()
    options.SETTINGS.clear()
    options.SETTINGS.update(options.DEFAULTS)
    options.SETTINGS.update(options.normalise(physics))
    options.ACTIVE = bool(physics)
    options.apply_hands()
