"""Watched upskills, before and after (user: "training should be 3 mins.  You watch that 3 min
race.  Your car trains whilst you watch.  After the 3 mins race (done on the 3 mins not laps)
you can watch the race after it trained against it the same rivals, so you see before and
after training.  Can also select track training, same idea.").

From a racer's Upskill screen (styles RACE ACADEMY / TRACK SCHOOL) the setup screen leads
here.  BEFORE: a 3-minute race (stable.WATCH_SECONDS; places by distance) with the racer as
it is, while a practice copy of it trains in the background.  AFTER runs the same race again --
same rivals, same grid, same start -- with the newest trained brain.  Then the two side by
side, and SAVE INTO the racer (its next version, using the generations trained from its
budget: stable.add_watched_version), ANOTHER 3 MINUTES (a new pair of races) or back to the
racer with nothing used.  Training is not tied to the races (user: "if the 3 mins isn't
enough ... do we lose that work ... training can continue in background to get it done, the
visual is just a nice watch"): it runs from the first race until the generations agreed on
the Upskill screen are done, through the races and the results, and stops only at that cap,
on SAVE, or on leaving (nothing used).

Race Academy: the session made by raceacademy.start(upskill=...) (car 0 = the racer, the
only car training; the rivals race as they are).  Track School: trackschool.start(upskill=...)
-- the racer alone on the track; "after" drives the copy's fastest clean generation.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pygame

from ai import evolve, raceacademy, stable, trackschool
from ai.brain import NeuralDriver
from sim import options
from sim.race import Race

from .render import C_CYAN, C_HUD_ACCENT, C_HUD_DIM, C_HUD_TEXT, C_PINK, WORLD_H, WORLD_W, format_time
from .screens import ACCEPT, BACK, DOWN, UP, RaceScreen, Screen

C_GOOD = (60, 220, 110)
C_BAD = (240, 90, 90)


def racer_figures(race: Race, i: int = 0) -> dict:
    """The racer's (car i) result in a finished timed race."""
    world = race.world
    car = world.cars[i]
    length = race.track.length
    distance = car.laps + ((car.s % length) / length if car.crossed_start else 0.0)
    laps = [t for t in car.lap_times if t]
    return {"place": world.standings().index(i) + 1, "field": len(world.cars), "distance": round(distance, 2),
            "best_lap": min(laps) if laps else None, "avg_lap": sum(laps) / len(laps) if laps else None,
            "laps": car.laps, "damage": round(car.damage * 100.0, 1),
            "tyres": round(min(1.0, car.wear) * 100.0, 1) if car.params.tyre_wear else None}


# ---------------------------------------------------------------- flavours

class AcademyFlavour:
    """A Race Academy upskill: the racer (car 0) trains in races against the rivals."""
    kind = "race_academy"
    title = "RACE ACADEMY"

    def __init__(self, session):
        self.session = Path(session)
        self.procs: list = []
        self.seed = raceacademy.meta(self.session)["race"]
        self.saved = False

    @property
    def info(self) -> dict:
        return raceacademy.meta(self.session)

    @property
    def name(self) -> str:
        return self.info["cars"][0]["name"]

    @property
    def racer_dir(self) -> Path:
        return Path(self.info["cars"][0]["upskill"]["racer"])

    def race(self, after: bool) -> Race:
        info = self.info
        drivers = []
        for k, car in enumerate(info["cars"]):
            d = raceacademy.driver(self.session, k)
            if k == 0:
                d.label = f"{car['name']} " + (f"g{car['gen']}" if after and car["gen"] else "now")
            drivers.append(d)
        # (only asked for when a place was chosen: a game opened before this was added stays safe)
        slots = (raceacademy.grid(info) if (info["cars"][0].get("upskill") or {}).get("grid")
                 else range(len(drivers)))
        return Race(info["track"], list(zip(slots, drivers)), seed=self.seed, rolling=True, jitter=True,
                    time_limit=stable.WATCH_SECONDS)

    def start_training(self, app) -> None:
        from .raceacademy_screen import _own_group, physics_now, workers_each
        raceacademy.prepare(self.session, physics_now())
        raceacademy.touch(self.session)
        log = open(raceacademy.car_dir(self.session, 0) / "train.log", "a", encoding="utf-8")
        proc = subprocess.Popen([sys.executable, "-m", "ai.raceacademy", "train", str(self.session), "--car", "0",
                                 "--workers", str(workers_each(1, 3 if app.training_dir() else 0))],
                                cwd=evolve.PROJECT, stdout=log, stderr=subprocess.STDOUT, **_own_group())
        self.procs.append({"proc": proc, "log": log})

    def heartbeat(self) -> None:
        raceacademy.touch(self.session)

    def training(self, app) -> bool:
        return any(t["proc"].poll() is None for t in self.procs)

    def stop_training(self, app) -> None:
        from .raceacademy_screen import _stop_group
        for t in self.procs:
            if t["proc"].poll() is None:
                _stop_group(t["proc"])
            t["log"].close()
        self.procs = []

    def trained(self) -> int:
        run = raceacademy.run_path(self.session, 0)
        return len(evolve.list_generations(run)) if run.exists() else 0

    def cap(self) -> int:
        return int(self.info["cars"][0]["upskill"]["generations"])

    def refresh(self) -> int:
        """The newest finished generation's best drives from now on (training carries on)."""
        return raceacademy.take_newest(self.session, 0)

    def driving(self) -> int:
        return self.info["cars"][0]["gen"]

    def next_round(self) -> None:
        raceacademy.next_race(self.session)
        self.seed = self.info["race"]

    def can_save(self) -> bool:
        return not self.saved and self.trained() > 0

    def save(self, app) -> dict:
        self.stop_training(app)
        self.refresh()
        done = raceacademy.save_upskill(self.session, 0)
        self.saved = True
        return done


class SchoolFlavour:
    """A Track School upskill: the racer alone on the track; a copy trains for speed."""
    kind = "track_school"
    title = "TRACK SCHOOL"

    def __init__(self, school_dir):
        self.dir = Path(school_dir)
        self.brain = trackschool.load_start(self.dir)          # this round's "before" driver
        self.after_brain, self.gen = self.brain, 0
        self.seed = 1
        self.saved = False

    @property
    def info(self) -> dict:
        return trackschool.meta(self.dir)

    @property
    def name(self) -> str:
        return self.info["name"]

    @property
    def racer_dir(self) -> Path:
        return Path(self.info["upskill"]["racer"])

    def race(self, after: bool) -> Race:
        info = self.info
        d = NeuralDriver(self.after_brain if after else self.brain, trackschool.arch_of(info), info["name"])
        d.label = f"{info['name']} " + (f"g{self.gen}" if after and self.gen else "now")
        d.car_params = trackschool.car_params(self.dir)
        d.livery = info.get("livery")
        return Race(info["track"], [(0, d)], seed=self.seed, rolling=True, jitter=True,
                    time_limit=stable.WATCH_SECONDS)

    def start_training(self, app) -> None:
        trackschool.touch(self.dir)
        app.start_trackschool(self.dir)

    def heartbeat(self) -> None:
        trackschool.touch(self.dir)

    def training(self, app) -> bool:
        busy = app.training_dir()
        return bool(busy) and Path(busy).resolve() == self.dir.resolve()

    def stop_training(self, app) -> None:
        if self.training(app):
            app.stop_training()

    def trained(self) -> int:
        run = trackschool.run_path(self.dir)
        return len(evolve.list_generations(run)) if run.exists() else 0

    def cap(self) -> int:
        return int(self.info["upskill"]["generations"])

    def pick(self) -> int | None:
        """The generation AFTER drives: the fastest clean test lap, else the newest."""
        best = trackschool.best_generation(self.dir)
        if best:
            return best["gen"]
        gens = evolve.list_generations(trackschool.run_path(self.dir)) if trackschool.run_path(self.dir).exists() else []
        return gens[-1] if gens else None

    def refresh(self) -> int:
        """AFTER drives the copy's best generation so far (training carries on)."""
        gen = self.pick()
        if gen and gen != self.gen:
            try:
                self.after_brain = evolve.load_generation(trackschool.run_path(self.dir), gen)["pop"][0].astype(float)
                self.gen = gen
            except (OSError, ValueError, EOFError, KeyError):
                pass                                   # still being written: the last one stays
        return self.gen

    def driving(self) -> int:
        return self.gen

    def next_round(self) -> None:
        self.brain = self.after_brain
        self.seed += 1

    def can_save(self) -> bool:
        return not self.saved and self.trained() > 0 and self.pick() is not None

    def save(self, app) -> dict:
        self.stop_training(app)
        self.refresh()
        done = trackschool.save_upskill(self.dir, gen=self.gen)
        self.saved = True
        return done


# ---------------------------------------------------------------- screens

def back_to_racer(flavour):
    def make(app):
        from .stable_screens import RacerScreen
        return RacerScreen(app, flavour.racer_dir)
    return make


class WatchScreen(RaceScreen):
    """BEFORE (training while it runs) or AFTER (the trained brain, same race)."""

    def __init__(self, app, flavour, phase: str = "before", before: dict | None = None):
        self.flavour, self.phase, self.before = flavour, phase, before
        if phase == "after":
            flavour.refresh()                          # the newest brain trained so far
        race = flavour.race(after=phase == "after")
        super().__init__(app, race, back=back_to_racer(flavour), on_continue=self.next)
        self.beat = 0.0
        self.figures = None
        self.from_gens = flavour.trained()
        keep_training(app, flavour)

    def update(self, seconds: float) -> None:
        super().update(seconds)
        if self.over:
            self.end()
            return
        self.beat += seconds
        if self.beat > 1.0:
            self.beat = 0.0
            self.flavour.heartbeat()
        left = self.race.time_left or 0.0
        status = training_status(self.app, self.flavour)
        if self.phase == "before":
            self.message = f"BEFORE: {self.flavour.name} as it is - {status}   {left:.0f} s left"
        else:
            self.message = f"AFTER: gen {self.flavour.driving()}, same start - {status}   {left:.0f} s left"

    def end(self) -> None:
        if self.figures is None:                   # training carries on: the race is just a watch
            self.figures = racer_figures(self.race)

    def leave(self) -> None:
        self.flavour.stop_training(self.app)       # quit to the racer: nothing used
        super().leave()

    def next(self) -> None:
        self.end()
        self.app.audio.silence()
        if self.phase == "before":
            self.app.show(WatchScreen(self.app, self.flavour, "after", before=self.figures))
        else:
            self.app.show(CompareScreen(self.app, self.flavour, self.before, self.figures))


def keep_training(app, flavour) -> None:
    """Start the copy's training if it is not running and the agreed generations are not done."""
    if not flavour.saved and flavour.trained() < flavour.cap() and not flavour.training(app):
        flavour.start_training(app)


def training_status(app, flavour) -> str:
    done, cap = flavour.trained(), flavour.cap()
    if flavour.saved:
        return "saved into the racer"
    if done >= cap:
        return f"all {cap} agreed generations trained"
    return f"training in the background: {done} of {cap} agreed generations"


ROWS = [("place", "Place", "low", "{:.0f}"), ("distance", "Laps covered in 3 minutes", "high", "{:.2f}"),
        ("best_lap", "Best lap", "low", None), ("avg_lap", "Average lap", "low", None),
        ("damage", "Damage %", "low", "{:.0f}"), ("tyres", "Tyres used %", "low", "{:.0f}")]


class CompareScreen(Screen):
    """Before and after side by side; save it into the racer, train on, or leave."""

    def __init__(self, app, flavour, before: dict, after: dict):
        super().__init__(app)
        self.flavour, self.before, self.after = flavour, before, after
        self.after_gen = flavour.driving()            # the generation the AFTER race drove
        self.index = 0
        self.message = ""
        self.confirm = False
        self.beat = 0.0

    def update(self, seconds: float) -> None:
        self.beat += seconds                           # training goes on while the results are read
        if self.beat > 1.0:
            self.beat = 0.0
            self.flavour.heartbeat()

    def items(self) -> list[str]:
        out = []
        if self.flavour.can_save():
            out.append("SAVE")
        if not self.flavour.saved:
            out.append("WATCH AFTER AGAIN")
            out.append("ANOTHER 3 MINUTES")
        out.append("BACK")
        return out

    def label(self, item: str) -> str:
        n, cap = self.flavour.trained(), self.flavour.cap()
        save = (f"SAVE INTO {self.flavour.name.upper()}  (uses all {n} agreed generations)" if n >= cap else
                f"SAVE NOW  ({n} of {cap} trained; the rest are not trained or used)")
        newer = n > self.after_gen
        return {"SAVE": save,
                "WATCH AFTER AGAIN": "WATCH THE AFTER RACE AGAIN" + ("  (with the newest brain)" if newer else ""),
                "ANOTHER 3 MINUTES": "ANOTHER 3 MINUTES: before and after again (training carries on)",
                "BACK": f"BACK TO {self.flavour.name.upper()}" + ("" if self.flavour.saved
                                                                  else "  (stops training; nothing saved, nothing used)")}[item]

    def handle_event(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        items = self.items()
        self.index = min(self.index, len(items) - 1)
        if event.key in UP + DOWN:
            self.index = (self.index + (1 if event.key in DOWN else -1)) % len(items)
            self.confirm = False
        elif event.key in BACK:
            self.leave()
        elif event.key in ACCEPT:
            self.choose(items[self.index])

    def leave(self) -> None:
        self.flavour.stop_training(self.app)
        self.app.show(back_to_racer(self.flavour)(self.app))

    def choose(self, item: str) -> None:
        if item == "SAVE":
            if not self.confirm:
                self.confirm = True
                self.message = "Press again: the trained brain becomes the racer's next version."
                return
            self.confirm = False
            try:
                done = self.flavour.save(self.app)
                stable.register(self.app.stable_root)
                left = "" if done["left"] is None else f"; {done['left']} generations left"
                self.message = f"Saved: {done['name']} now drives gen {done['gen']} ({done['used']} used{left})."
                self.saved = True
                self.index = 0
            except ValueError as e:
                self.message = str(e)
        elif item == "WATCH AFTER AGAIN":
            self.app.show(WatchScreen(self.app, self.flavour, "after", before=self.before))
        elif item == "ANOTHER 3 MINUTES":
            self.flavour.next_round()
            self.app.show(WatchScreen(self.app, self.flavour, "before"))
        else:
            self.leave()

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        ui.text(screen, "big", f"{self.flavour.title} UPSKILL: BEFORE AND AFTER", C_HUD_ACCENT, 6, 4, shadow=True)
        ui.text(screen, "small", f"{self.flavour.name}: 3 minutes as it was, then 3 minutes on gen {self.after_gen}, "
                "same start" + (" and same rivals." if self.before.get("field", 1) > 1 else "."), C_HUD_DIM, 6, 13)
        done = self.flavour.trained() >= self.flavour.cap() or self.flavour.saved
        ui.text(screen, "mid", "TRAINING: " + training_status(self.app, self.flavour),
                C_GOOD if done else C_CYAN, 6, 16.2)
        y = 23.0
        for h, x in (("", 8), ("BEFORE", 60), ("AFTER", 82), ("CHANGE", 104)):
            ui.text(screen, "small", h, C_HUD_DIM, x, y)
        for key, label, better, spec in ROWS:
            if key == "place" and self.before.get("field", 1) <= 1:
                continue
            b, a = self.before.get(key), self.after.get(key)
            if b is None and a is None:
                continue
            y += 4.4
            show = (lambda v: "-" if v is None else format_time(v)) if spec is None else \
                   (lambda v: "-" if v is None else spec.format(v))
            ui.text(screen, "mid", label, C_HUD_TEXT, 8, y)
            ui.text(screen, "mid", show(b), C_HUD_TEXT, 60, y)
            ui.text(screen, "mid", show(a), C_HUD_TEXT, 82, y)
            if a is not None and b is not None:
                change = a - b
                good = change < 0 if better == "low" else change > 0
                colour = C_HUD_DIM if abs(change) < 1e-9 else C_GOOD if good else C_BAD
                text = f"{change:+.2f}" if spec is None or "2f" in spec else f"{change:+.0f}"
                ui.text(screen, "mid", text, colour, 104, y)
        y += 9
        for i, item in enumerate(self.items()):
            sel = i == self.index
            ui.text(screen, "mid", ("> " if sel else "") + self.label(item), C_HUD_ACCENT if sel else C_HUD_TEXT, 8, y)
            self.tap_row(i, 6, y - 0.6, 140, 5.4, attr="index")
            y += 5.6
        if self.message:
            ui.text(screen, "small", self.message, C_PINK, 8, y + 2)
        ui.text(screen, "small", "Up/Down choose   Enter   Esc back to the racer (stops training; nothing used unless saved)",
                C_HUD_DIM, 8, 87)
