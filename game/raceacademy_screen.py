"""Race Academy: watch a 10-lap race while the cars in it train (ai/raceacademy.py).

Setup: a track and six cars; T (or Space) switches training on or off for the
car on the selected row.  START runs the race; meanwhile every training car
trains in the background against this race's field.  After the race: how
many generations each car managed, NEXT RACE (the training cars drive their
newest brains), and PROMOTE: a trained car joins the stable under a new name,
ready for championships (the original is kept).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pygame

from ai import championship, evolve, raceacademy, stable
from sim import options, tuning
from sim.race import Race

from .app import _own_group, _stop_group
from .render import C_HUD_ACCENT, C_HUD_DIM, C_HUD_TEXT, C_PINK, WORLD_H, WORLD_W
from .screens import ACCEPT, BACK, DOWN, LEFT, RIGHT, UP, RaceScreen, Screen

C_TRAIN = (60, 220, 110)
NAME_LIMIT = 24
RESULTS_SECONDS = 8.0     # the race's results stay up this long, then the academy's own results
NEXT_SECONDS = 20.0       # ... which start the next race after this long unless a key is pressed
PROGRESS_RACES = 10       # races shown in the places-by-race column


def physics_now() -> dict | None:
    """The physics switches the game races under now (Options), for training."""
    s = options.current()
    return {k: s[k] for k in options.PHYSICS + options.RULES + options.LEVEL_KEYS} if s else None


def workers_each(training: int, busy: int = 0) -> int:
    """Worker processes per training car: the cores the game does not need, shared
    (less `busy` cores already working, e.g. a stable racer training alongside)."""
    return max(1, ((os.cpu_count() or 2) - 2 - busy) // max(1, training))


from .app import TRAIN_WORKERS as STABLE_WORKERS   # what a stable racer's training uses (game/app.py)


# Trainers outlive a race (user: "a race ends before a generation has been trained so we get
# nothing ... we should not lose any training just cos a race ended"): they keep running
# through the results and progress pages into the next race, which drives each car's newest
# FINISHED generation.  A new race asks each running trainer to restart once its current
# generation is done (so it meets the other cars' newest brains); leaving the academy stops
# them.  TRAINERS: str(session) -> {car: {"proc", "log", "workers", "restart_from"}}.
TRAINERS: dict = {}
_BEAT = [0.0]


def _launch(session, k: int, workers: int) -> dict:
    log = open(raceacademy.car_dir(session, k) / "train.log", "a", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-m", "ai.raceacademy", "train", str(session),
                             "--car", str(k), "--workers", str(workers)],
                            cwd=evolve.PROJECT, stdout=log, stderr=subprocess.STDOUT, **_own_group())
    return {"proc": proc, "log": log, "workers": workers, "restart_from": None}


def _trained(session, k: int) -> int:
    run = raceacademy.run_path(session, k)
    return len(evolve.list_generations(run)) if run.exists() else 0


def _stop(t: dict) -> None:
    if t["proc"].poll() is None:
        _stop_group(t["proc"])
    t["log"].close()


def stop_academy_trainers(session=None) -> None:
    """Stop the trainers of `session` (None: every session's)."""
    for key in [str(session)] if session else list(TRAINERS):
        for t in TRAINERS.pop(key, {}).values():
            _stop(t)


def trainers_tick(seconds: float) -> None:
    """Every second (App.update): keep running trainers alive (raceacademy.touch) and restart
    any that finished the generation they were on when a new race began."""
    _BEAT[0] += seconds
    if _BEAT[0] < 1.0:
        return
    _BEAT[0] = 0.0
    for key, cars in list(TRAINERS.items()):
        alive = {k: t for k, t in cars.items() if t["proc"].poll() is None}
        if not alive:
            continue
        raceacademy.touch(Path(key))
        for k, t in alive.items():
            if t["restart_from"] is not None and _trained(Path(key), k) > t["restart_from"]:
                _stop(t)
                cars[k] = _launch(Path(key), k, t["workers"])


class RaceAcademyScreen(Screen):
    """Choose the track and the six cars, and which of them train."""

    def __init__(self, app, upskill: dict | None = None):
        """`upskill` {"racer": dir, "generations": cap}: a watched upskill from the racer's
        Upskill screen (stable.WATCHED) -- the racer is car 1 and trains up to the cap;
        after a race SAVE INTO puts its brain into the racer, using what it trained."""
        super().__init__(app)
        self.upskill = dict(upskill) if upskill else None
        self.options = raceacademy.options(app.stable_root)
        # an upskill races 3 minutes at a time (game/upskill_watch.py), on one track or ALL
        # TRACKS (the default: it trains on every track; the races start on a random one)
        # (an upskill is the stable's training: six cars on the championship's tracks)
        self.tracks = raceacademy.all_tracks() + [raceacademy.ALL] if self.upskill else raceacademy.track_choices()
        self.track = 0
        names = [o["name"] for o in self.options]
        self.cars = [min(k + 1, len(self.options) - 1) for k in range(raceacademy.FIELD)]
        if "Full Physics Phil" in names:
            self.cars[0] = names.index("Full Physics Phil")
        self.train = [True] + [False] * (raceacademy.FIELD - 1)
        self.row = 1 if self.stable_row() else 0
        self.message = ""
        self.start_place = 1      # an upskill: the racer's grid place in the races watched (1 = pole)
        self.prefill(raceacademy.setup_choice())
        if self.upskill:
            from .trackschool_screen import option_index
            i = option_index(self.options, self.upskill["racer"])
            if i is None:
                raise ValueError("that racer cannot go to Race Academy")
            self.cars[0], self.train[0] = i, True
            self.train[1:] = [False] * (raceacademy.FIELD - 1)       # the rivals race as they are
            self.track = self.tracks.index(raceacademy.ALL)       # user: train on them all

    def prefill(self, choice: dict | None) -> None:
        """Open with a prepared setup or the last session (cars no longer
        available keep the default pick)."""
        if not choice:
            return
        keys = [o["key"] for o in self.options]
        if choice.get("track") in self.tracks:
            self.track = self.tracks.index(choice["track"])
        if not self.upskill and choice.get("cars"):
            self.set_count(len(choice["cars"]))
        for k, car in enumerate((choice.get("cars") or [])[:len(self.cars)]):
            if car.get("key") in keys:
                self.cars[k] = keys.index(car["key"])
            self.train[k] = bool(car.get("train"))

    def set_count(self, n: int) -> None:
        """Choose how many cars race (2 to MAX_FIELD); new seats take cars not yet
        racing (then repeats: practice copies) and race as they are."""
        n = min(raceacademy.MAX_FIELD, max(2, n))
        spare = [i for i in range(len(self.options)) if i not in self.cars]
        while len(self.cars) < n:
            self.cars.append(spare.pop(0) if spare else len(self.cars) % len(self.options))
            self.train.append(False)
        del self.cars[n:], self.train[n:]

    def cycle(self, k: int) -> None:
        """Enter / T on a car: races as it is <-> trains (on the championship)."""
        if self.upskill:                        # the racer upskilled trains, and is the only one
            self.message = ("The racer being upskilled always trains." if k == 0 else
                            "In an upskill only the racer trains: the rivals race as they are.")
            return
        if not self.train[k] and sum(self.train) >= raceacademy.MAX_TRAINING:
            self.message = f"At most {raceacademy.MAX_TRAINING} cars can train at once (each is a job for the PC)."
            return
        self.train[k] = not self.train[k]

    def choose_cars(self) -> None:
        """The car picker (game/car_picker.py), at the highlighted car or the first."""
        from .car_picker import CarPicker
        what = self.rows()[self.row]
        at = int(what[3:]) if what.startswith("car") else 0
        if self.upskill and what == "car0":
            self.message = "Car 1 is the racer being upskilled."
            return
        self.app.audio.play("select")
        self.app.show(CarPicker.for_academy(self.app, self, at))

    def personality(self, i: int) -> dict:
        """Option `i`'s own sliders (cached: a stable racer's are read from disk)."""
        cache = self.__dict__.setdefault("_personalities", {})
        if i not in cache:
            cache[i] = raceacademy.personality(self.options[i])
        return cache[i]

    def stable_row(self) -> bool:
        """The STABLE row (whose racers and house rivals to pick from): not in an upskill
        (the racer's own stable) nor in the workshop."""
        return not self.upskill and not self.app.workshop

    def switch_stable(self) -> None:
        """Classic <-> Full Physics stable (as on the main menu), then this screen again."""
        stable.use_profile("classic" if stable.full_physics() else "full")
        stable.register(self.app.stable_root)
        self.app.audio.play("select")
        again = RaceAcademyScreen(self.app)
        again.row = 0
        self.app.show(again)

    def rows(self) -> list[str]:
        out = ((["stable"] if self.stable_row() else []) + ["track"] + (["grid"] if self.upskill else ["count"])
               + [f"car{k}" for k in range(len(self.cars))] + ["start"])
        return out + ["continue"] if raceacademy.resumable() and not self.upskill else out

    def resume(self) -> None:
        """Carry on the last session: its next race, the training cars on their newest brains
        (PROMOTE is on the results after it).  Races under today's Options physics."""
        self.app.show(AcademyRaceScreen.make(self.app, raceacademy.SESSION))

    def handle_event(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        rows = self.rows()
        what = rows[self.row]
        if event.key in BACK:
            if self.upskill:
                from .stable_screens import RacerScreen
                self.app.show(RacerScreen(self.app, Path(self.upskill["racer"])))
                return
            from .screens import MainMenu
            self.app.show(MainMenu(self.app))
        elif event.key in UP + DOWN:
            self.row = (self.row + (1 if event.key in DOWN else -1)) % len(rows)
        elif event.key == pygame.K_c:
            self.choose_cars()
        elif event.key in LEFT + RIGHT + ACCEPT and what == "stable":
            self.switch_stable()
        elif event.key in LEFT + RIGHT and what == "car0" and self.upskill:
            self.message = "Car 1 is the racer being upskilled."
        elif event.key in LEFT + RIGHT:
            step = 1 if event.key in RIGHT else -1
            if what == "track":
                self.track = (self.track + step) % len(self.tracks)
            elif what == "grid":
                self.start_place = 1 + (self.start_place - 1 + step) % len(self.cars)
            elif what == "count":
                span = raceacademy.MAX_FIELD - 1
                self.set_count(2 + (len(self.cars) - 2 + step) % span)
            elif what.startswith("car"):
                k = int(what[3:])
                self.cars[k] = (self.cars[k] + step) % len(self.options)
            self.message = ""
        elif event.key in (pygame.K_t, pygame.K_SPACE) and what.startswith("car"):
            self.cycle(int(what[3:]))
        elif event.key in ACCEPT:
            if what == "start":
                self.begin()
            elif what == "continue":
                self.resume()
            elif what.startswith("car"):
                self.cycle(int(what[3:]))

    def begin(self) -> None:
        stop_academy_trainers()                            # a new academy: the old one's training ends
        picks = [self.options[i] for i in self.cars]
        busy = self.app.training_dir()
        # A stable racer may train alongside (user: "allow both"), but not one racing here:
        # both would be writing that racer's files.
        if busy and any(Path(p["key"][6:]).resolve() == Path(busy).resolve()
                        for p in picks if str(p.get("key", "")).startswith("racer:")):
            self.message = "That racer is training in the stable: pick another, or stop its training first."
            return
        session = raceacademy.start(picks, list(self.train), self.tracks[self.track],
                                    upskill=dict(self.upskill, car=0, grid=self.start_place)
                                    if self.upskill else None)
        if self.upskill:                                   # 3 minutes before, then after (upskill_watch)
            from .upskill_watch import AcademyFlavour, WatchScreen
            self.app.show(WatchScreen(self.app, AcademyFlavour(session), "before"))
            return
        raceacademy.NEXT.unlink(missing_ok=True)          # used: next time it opens with this session
        self.app.show(AcademyRaceScreen.make(self.app, session))

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        if not self.upskill:
            ui.text(screen, "big", "RACE ACADEMY", C_HUD_ACCENT, 6, 4, shadow=True)
        if self.upskill:
            ui.text(screen, "big", "RACE ACADEMY UPSKILL", C_HUD_ACCENT, 6, 4, shadow=True)
            ui.text(screen, "small", "A 3-minute race: car 1 trains while you watch (up to "
                    f"{self.upskill['generations']} generations), then the same race again after training. "
                    "Saving makes it the racer's next version.", C_HUD_DIM, 6, 13)
        else:
            pick = self.tracks[self.track]
            laps = raceacademy.RACE_LAPS if pick == raceacademy.ALL else raceacademy.race_laps(pick)
            ui.text(screen, "small", f"Watch a {laps}-lap race while the cars you pick train against "
                    "this field. Practice copies: the real cars are never changed.", C_HUD_DIM, 6, 13)
        y = 19.0
        two = len(self.cars) > raceacademy.FIELD          # more than six cars: two columns
        per_column = (len(self.cars) + 1) // 2
        top = None
        for i, what in enumerate(self.rows()):
            sel = self.row == i
            colour = C_HUD_ACCENT if sel else C_HUD_TEXT
            if what.startswith("car"):
                top = y if top is None else top
            if two and what.startswith("car"):
                k = int(what[3:])
                x = 6.0 if k < per_column else 82.0
                cy = top + (k % per_column) * 2.9
                if sel:
                    ui.text(screen, "small", ">", C_PINK, x - 1.8, cy)
                ui.text(screen, "small", f"CAR {k + 1}", C_HUD_DIM, x, cy)
                ui.text(screen, "small", f"<  {self.options[self.cars[k]]['name'][:24]}  >", colour, x + 9, cy)
                ui.text(screen, "small", "TRAINS" if self.train[k] else "as it is",
                        C_TRAIN if self.train[k] else C_HUD_DIM, x + 60, cy)
                self.tap_row(i, x, cy - 0.4, 9, 2.9, attr="row", keys=())          # label: select
                shown = f"<  {self.options[self.cars[k]]['name'][:24]}  >"                    # car
                self.tap_car(i, x + 9, x + 9 + ui.fonts["small"].size(shown)[0] / ui.unit, cy - 0.4, 2.9)
                self.tap_row(i, x + 58, cy - 0.4, 16, 2.9, attr="row", keys=(pygame.K_t,))
                y = top + per_column * 2.9
                continue
            if what == "stable":
                ui.text(screen, "mid", "STABLE", C_HUD_DIM, 10, y)
                shown = "FULL PHYSICS" if stable.full_physics() else "CLASSIC"
                ui.text(screen, "mid", f"<  {shown}  >", colour, 40, y)
                ui.text(screen, "small", "whose racers and house rivals you can pick" +
                        ("; every physics switch on" if stable.full_physics() else ""), C_HUD_DIM, 104, y + 0.6)
                self.tap_row(i, 6, y - 0.6, 34, 6, attr="row", keys=())
                self.tap_value(i, 40, y - 0.6, 60, 6, attr="row")
                y += 5.0
            elif what == "track":
                ui.text(screen, "mid", "TRACK", C_HUD_DIM, 10, y)
                pick = self.tracks[self.track]
                shown = "ALL TRACKS" if pick == raceacademy.ALL else stable.TRACK_NAMES[pick]
                ui.text(screen, "mid", f"<  {shown}  >", colour, 40, y)
                if pick == raceacademy.ALL:
                    ui.text(screen, "small", "Races rotate: "
                            + ", ".join(stable.TRACK_NAMES[t] for t in raceacademy.all_tracks()), C_TRAIN, 104, y + 0.4)
                    ui.text(screen, "small", "Trains on all of them (slower per generation).",
                            C_HUD_DIM, 104, y + 3.2)
                self.tap_row(i, 6, y - 0.6, 34, 6, attr="row", keys=())
                self.tap_value(i, 40, y - 0.6, 60, 6, attr="row")
                y += 5.5
            elif what == "grid":
                place = self.start_place
                ui.text(screen, "mid", "START", C_HUD_DIM, 10, y)
                ui.text(screen, "mid", f"<  {place}{({1: 'ST', 2: 'ND', 3: 'RD'}).get(place, 'TH')}  >",
                        colour, 40, y)
                ui.text(screen, "small", "your racer's grid place when you watch",
                        C_HUD_DIM, 104, y + 1.0)
                self.tap_row(i, 6, y - 0.6, 34, 5, attr="row", keys=())
                self.tap_value(i, 40, y - 0.6, 20, 5, attr="row")
                self.choose_button(screen, 62, y - 1.0)
                y += 5.0
            elif what == "count":
                ui.text(screen, "mid", "CARS", C_HUD_DIM, 10, y)
                ui.text(screen, "mid", f"<  {len(self.cars)}  >", colour, 40, y)
                if two:
                    ui.text(screen, "small", f"up to {raceacademy.MAX_TRAINING} can train", C_HUD_DIM, 104, y + 0.6)
                self.tap_row(i, 6, y - 0.6, 34, 5, attr="row", keys=())
                self.tap_value(i, 40, y - 0.6, 20, 5, attr="row")
                self.choose_button(screen, 62, y - 1.0)
                y += 5.0
            elif what.startswith("car"):
                k = int(what[3:])
                ui.text(screen, "mid", f"CAR {k + 1}", C_HUD_DIM, 10, y)
                ui.text(screen, "mid", f"<  {self.options[self.cars[k]]['name']}  >", colour, 40, y)
                if not self.train[k]:
                    label = "races as it is"
                else:
                    own = self.personality(self.cars[k])
                    label = f"TRAINS  (A {own['aggression']:.2f}  C {own['caution']:.2f})"
                ui.text(screen, "mid", label, C_TRAIN if self.train[k] else C_HUD_DIM, 104, y)
                self.tap_row(i, 6, y - 0.6, 34, 6, attr="row", keys=())       # label: select
                shown = f"<  {self.options[self.cars[k]]['name']}  >"          # car
                self.tap_car(i, 40, 40 + ui.fonts["mid"].size(shown)[0] / ui.unit, y - 0.6, 4.6)
                self.tap_row(i, 102, y - 0.6, 56, 6, attr="row", keys=(pygame.K_t,))   # training: cycle
                y += 4.6
            elif what == "start":
                y += 1.5
                ui.text(screen, "mid", ("> " if sel else "") + "START THE RACE", colour, 10, y)
                self.tap_row(i, 6, y - 0.6, 60, 6, attr="row")
            else:                                          # continue the last session
                last = raceacademy.resumable()
                y += 5.5
                gens = last["gens"]
                trained = (f", {last['training']} training (gen {min(gens)}" + (f"-{max(gens)}" if max(gens) != min(gens) else "")
                           + ")") if gens else ""
                ui.text(screen, "mid", ("> " if sel else "") + f"CONTINUE THE LAST ACADEMY: race {last['race']} at "
                        f"{last['label']}{trained}", colour, 10, y)
                self.tap_row(i, 6, y - 0.6, 150, 6, attr="row")
                same = (last["physics"] or None) == (physics_now() or None)
                ui.text(screen, "small", "same physics as it raced under" if same else
                        "physics differ from it: races under today's Options",
                        C_HUD_DIM if same else C_PINK, 14, y + 3.6)
                y += 3.6
        n = sum(self.train)
        line = (f"{n} car{'s' if n != 1 else ''} training"
                + (f", {workers_each(n)} worker process{'es' if workers_each(n) != 1 else ''} each"
                   if n else ": nobody learns, it is just a race"))
        on = [k for k in options.PHYSICS if (physics_now() or {}).get(k)]
        if physics_now():
            levels = "".join(f", {options.LEVELS[k][0].lower()} {options.level_label(k, physics_now()[k])}"
                             for k in options.LEVEL_KEYS if physics_now().get("tyre_wear")
                             and physics_now()[k] != options.DEFAULTS[k])
            full = line + ": physics " + ", ".join(options.label(k) for k in on) + levels
            if ui.fonts["small"].size(full)[0] / ui.unit > 146.0:      # it ran off the screen
                full = line + f": {len(on)} physics switches on (see Options)" + levels
            line = full
        ui.text(screen, "small", line, C_HUD_DIM, 10, y + 4.5)
        ui.text(screen, "small", "Training follows the championship: points for the place, and pace.  "
                "Each car's aggression (A) and caution (C) nudge it.", C_HUD_DIM, 10, y + 8)
        if self.message:
            ui.text(screen, "small", self.message, C_PINK, 10, y + 11.5)
        ui.text(screen, "small", "Up/Down choose   Left/Right change   Enter or T on a car: races as it is / trains"
                "   C choose cars   Esc back", C_HUD_DIM, 10, 87)


class AcademyRaceScreen(RaceScreen):
    """The watched race; training runs in the background until it ends."""

    @classmethod
    def make(cls, app, session: Path) -> "AcademyRaceScreen":
        info = raceacademy.meta(session)
        raceacademy.prepare(session, physics_now())
        drivers = []
        for k, car in enumerate(info["cars"]):
            d = raceacademy.driver(session, k)
            if car["train"] and car["gen"]:                 # the generation it drives (none yet in race 1)
                d.label = f"{car['name']} g{car['gen']}"
            drivers.append(d)
        race = Race(info["track"], list(zip(raceacademy.grid(info), drivers)),
                    laps=raceacademy.race_laps(info["track"]),
                    seed=info["race"], rolling=True, jitter=True,
                    max_time=raceacademy.watched_limit(info), stall=tuning.STALL_SECONDS)
        screen = cls(app, race, session)
        return screen

    def __init__(self, app, race, session: Path):
        self.session = Path(session)
        self.info = raceacademy.meta(session)
        super().__init__(app, race, back=RaceAcademyScreen, on_continue=self.to_results)
        self.tracker = raceacademy.RaceTracker(race.world)      # racecraft of every car, for the progress pages
        step = race.step

        def tracked_step():
            events = step()
            self.tracker.on_tick(events, race.phase != "countdown")
            return events
        race.step = tracked_step
        self.trainers: list[dict] = []
        self.beat = 0.0
        self.summary = None
        self.shown = 0.0              # seconds the race's results have been up (unattended: carry on)
        self.start_trainers()

    def start_trainers(self) -> None:
        """Training for this race: trainers still running from the last one carry on (restarting
        after their current generation, for the new partners); the others start now."""
        raceacademy.touch(self.session)
        training = [k for k, c in enumerate(self.info["cars"]) if c["train"]]
        each = workers_each(len(training), STABLE_WORKERS if self.app.training_dir() else 0)
        for key in [k for k in TRAINERS if k != str(self.session)]:
            stop_academy_trainers(key)                     # another session's: not this academy
        mine = TRAINERS.setdefault(str(self.session), {})
        for k in training:
            t = mine.get(k)
            if t and t["proc"].poll() is None:
                t["restart_from"] = _trained(self.session, k)
            else:
                if t:
                    t["log"].close()
                mine[k] = _launch(self.session, k, each)

    def stop_trainers(self) -> None:
        stop_academy_trainers(self.session)

    def generations_now(self) -> dict[int, int]:
        """Generations each training car has finished so far in this race."""
        out = {}
        for k, car in enumerate(self.info["cars"]):
            if car["train"]:
                gens = evolve.list_generations(raceacademy.run_path(self.session, k))
                out[k] = (gens[-1] if gens else car["gen"]) - car["gen"]
        return out

    def end_of_race(self) -> None:
        if self.summary is None:                   # training carries on: the next race takes the newest
            self.summary = raceacademy.finish(self.session, self.race.results(), self.tracker.summary())

    def handle_event(self, event) -> None:
        if self.over and event.type == pygame.KEYDOWN:
            self.shown = -10 ** 9                      # someone is here: wait for them
        super().handle_event(event)

    def update(self, seconds: float) -> None:
        super().update(seconds)
        if self.over:
            self.end_of_race()
            self.shown += seconds
            if self.shown >= RESULTS_SECONDS and self.app.current is self:
                self.to_results()
            return
        self.beat += seconds
        if self.beat > 1.0:
            self.beat = 0.0
            raceacademy.touch(self.session)

    def leave(self) -> None:
        self.stop_trainers()
        super().leave()

    def to_results(self) -> None:
        self.end_of_race()
        self.app.show(AcademyResultsScreen(self.app, self.session, self.race, self.summary))

    def draw(self, screen) -> None:
        super().draw(screen)
        if self.over:
            return
        ui = self.app.ui
        made = self.generations_now()
        if made:
            parts = [f"{self.info['cars'][k]['name'].split()[0]} +{g}" for k, g in made.items()]
            text = f"RACE ACADEMY, race {self.info['race']}: training  " + "   ".join(parts) + "  generations"
        else:
            text = f"RACE ACADEMY, race {self.info['race']}: nobody is training"
        ui.text(screen, "small", text, C_TRAIN, WORLD_W / 2, WORLD_H - 0.8, "midbottom", shadow=True)


class AcademyResultsScreen(Screen):
    """After a race: the result, the generations each car trained, and what next."""

    def __init__(self, app, session: Path, race, summary: list[dict]):
        super().__init__(app)
        self.session = Path(session)
        self.info = raceacademy.meta(session)
        self.summary = summary
        self.results = race.results()
        self.index = 0
        self.message = {"stalled": f"Race stopped: nobody got any further for {tuning.STALL_SECONDS:.0f} s "
                                   "(unfinished cars DNF, placed by distance).",
                        "time": f"Race stopped at {race.max_time:.0f} s, twice its usual length "
                                "(unfinished cars DNF, placed by distance)."}.get(getattr(race, "cut_short", None), "")
        self.naming: int | None = None          # the car being promoted, while its new name is typed
        self.name = ""
        self.countdown = NEXT_SECONDS           # unattended: the next race starts by itself (None: held)

    def update(self, seconds: float) -> None:
        if self.countdown is None:
            return
        self.countdown -= seconds
        if self.countdown <= 0 and self.app.current is self:
            self.countdown = None
            self.show_progress(automatic=True)

    def show_progress(self, automatic: bool = False) -> None:
        from .raceacademy_progress import ProgressScreen
        self.app.show(ProgressScreen(self.app, self.session, back=lambda: self.app.show(self),
                                     next_race=lambda: self.app.show(AcademyRaceScreen.make(self.app, self.session)),
                                     automatic=automatic))

    def items(self) -> list[tuple[str, int | None]]:
        out = [("NEXT RACE", None), ("PROGRESS", None)]
        for k, car in enumerate(self.info["cars"]):
            if raceacademy.can_save_upskill(self.session, k):
                cap = car["upskill"]["generations"]
                used = cap - raceacademy.upskill_left(self.session, k)
                out.append((f"SAVE INTO {car['name'].upper()} (gen {car['gen']}; uses {used} of {cap} generations)",
                            ("upskill", k)))
            if raceacademy.can_make_house(self.session, k):
                out.append((f"MAKE {car['name'].upper()} (gen {car['gen']}) THE HOUSE RIVAL  (old brain kept)",
                            ("house", k)))
            if raceacademy.can_promote(self.session, k):
                out.append((f"PROMOTE {car['name'].upper()} (gen {car['gen']}) TO THE CHAMPIONSHIP", k))
        out += [("NEW RACE ACADEMY", None), ("MAIN MENU", None)]
        return out

    def handle_event(self, event) -> None:
        if event.type in (pygame.KEYDOWN, pygame.TEXTINPUT):
            self.countdown = None                  # a decision is being made: no automatic next race
        if self.naming is not None:
            self.handle_naming(event)
            return
        if event.type != pygame.KEYDOWN:
            return
        items = self.items()
        if event.key in UP + DOWN:
            self.index = (self.index + (1 if event.key in DOWN else -1)) % len(items)
        elif event.key in BACK:
            from .screens import MainMenu
            stop_academy_trainers(self.session)
            self.app.show(MainMenu(self.app))
        elif event.key in ACCEPT:
            label, k = items[self.index]
            if label == "NEXT RACE":
                self.app.show(AcademyRaceScreen.make(self.app, self.session))
            elif label == "PROGRESS":
                self.show_progress()
            elif isinstance(k, tuple) and k[0] == "house":   # a trained house rival replaces itself: twice
                if getattr(self, "confirm", None) != k:
                    self.confirm = k
                    self.message = "Press again: this brain becomes the house rival (the old one is kept)."
                    return
                self.confirm = None
                try:
                    done = raceacademy.make_house_rival(self.session, k[1])
                    stable.register(self.app.stable_root)
                    self.message = f"{done['name']} now races as gen {done['gen']} (old brain in {Path(done['backup']).parent.name}/)."
                except ValueError as e:
                    self.message = str(e)
            elif isinstance(k, tuple):                   # a watched upskill: press twice
                if getattr(self, "confirm", None) != k:
                    self.confirm = k
                    self.message = "Press again to save it into the racer (uses its training generations)."
                    return
                self.confirm = None
                try:
                    done = raceacademy.save_upskill(self.session, k[1])
                    stable.register(self.app.stable_root)
                    left = "" if done["left"] is None else f", {done['left']} left"
                    self.message = f"Saved: {done['name']} now drives gen {done['gen']} ({done['used']} used{left})."
                    self.info = raceacademy.meta(self.session)
                    self.index = 0
                except ValueError as e:
                    self.message = str(e)
            elif k is not None:
                self.naming, self.name = k, f"{self.info['cars'][k]['name']} RA"
                self.message = ""
            elif label == "NEW RACE ACADEMY":
                stop_academy_trainers(self.session)
                self.app.show(RaceAcademyScreen(self.app))
            else:
                from .screens import MainMenu
                stop_academy_trainers(self.session)
                self.app.show(MainMenu(self.app))

    def handle_naming(self, event) -> None:
        if event.type == pygame.TEXTINPUT:
            if len(self.name) < NAME_LIMIT:
                self.name += event.text
            return
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_ESCAPE:
            self.naming = None
        elif event.key == pygame.K_BACKSPACE:
            self.name = self.name[:-1]
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            try:
                new_dir = raceacademy.promote(self.session, self.naming, self.name, self.app.stable_root)
                stable.register(self.app.stable_root)
                self.message = (f"{stable.load(new_dir)['name']} joins the stable, ready for championships. "
                                f"{self.info['cars'][self.naming]['name']} is unchanged.")
                self.naming = None
            except ValueError as e:
                self.message = str(e)

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        ui.text(screen, "big", f"RACE ACADEMY: RACE {self.info['race'] - 1} RESULT", C_HUD_ACCENT, 6, 4, shadow=True)
        done = (self.info.get("history") or [{}])[-1].get("track", self.info["track"])
        rotation = f"   (rotation: {raceacademy.track_label(self.info)})" if self.info.get("tracks") else ""
        ui.text(screen, "small", stable.TRACK_NAMES.get(done, done) + f", {raceacademy.race_laps(done)} laps"
                + rotation, C_HUD_DIM, 6, 13)
        history = self.info.get("history", [])[-PROGRESS_RACES:]
        first = history[0]["race"] if history else 1
        tyres = any("wear" in r for r in self.results)
        heads = (("POS", 8), ("CAR", 16), ("TIME", 54), ("BEST LAP", 68), ("TRAINED", 82),
                 *((("TYRES /LAP", 97),) if tyres else ()),
                 (f"PLACE IN RACES {first}-{first + len(history) - 1}" if len(history) > 1 else "PLACE BY RACE", 112))
        y = 19.0
        big = len(self.results) > raceacademy.FIELD         # a big field: two compact columns
        if big:
            y = self.draw_big_table(screen, ui, tyres)
        else:
            for h, x in heads:
                ui.text(screen, "small", h, C_HUD_DIM, x, y)
        for row in ([] if big else self.results):
            y += 4.2
            k = row["car"]                       # drivers were added in car order
            s = self.summary[k] if self.summary else None
            name = self.info["cars"][k]["name"]
            time_ = row.get("time")
            ui.text(screen, "mid", str(row.get("place", "")), C_HUD_TEXT, 8, y)
            ui.text(screen, "mid", name[:18], C_HUD_TEXT, 16, y)
            if self.info["cars"][k]["train"]:
                ui.text(screen, "small", "TRAINS", C_TRAIN, 46, y + 0.6)
            ui.text(screen, "mid", f"{time_:.2f}" if isinstance(time_, (int, float)) else
                    ("DNF" if not row.get("finished") else ""), C_HUD_TEXT, 54, y)
            best = row.get("best_lap")
            ui.text(screen, "mid", f"{best:.2f}" if best else "", C_HUD_TEXT, 68, y)
            if s and s["train"]:
                ui.text(screen, "mid", f"+{s['gens']} > gen {s['total']}", C_TRAIN, 82, y)
            else:
                ui.text(screen, "mid", "no", C_HUD_DIM, 82, y)
            if tyres and row.get("wear") is not None:
                per = row.get("wear_per_lap")
                ui.text(screen, "mid", f"{row['wear']:.0%} {per * 100:.1f}" if per else f"{row['wear']:.0%}",
                        C_PINK if row["wear"] > 0.75 else C_HUD_TEXT, 97, y)
            for n, h in enumerate(history):     # oldest to newest: is it climbing the order?
                place = h["places"][k]
                text = "-" if place is None else (str(place) if h["finished"][k] else "x")
                colour = C_TRAIN if place == 1 else (C_HUD_TEXT if n == len(history) - 1 else C_HUD_DIM)
                ui.text(screen, "mid", text, colour, 112 + 4.4 * n, y)
        y += 3.5 if big else 7
        if self.naming is not None:
            car = self.info["cars"][self.naming]
            ui.text(screen, "mid", f"Name for the promoted copy of {car['name']}:", C_HUD_TEXT, 10, y)
            ui.text(screen, "mid", self.name + "_", C_HUD_ACCENT, 10, y + 5)
            ui.text(screen, "small", "Type a name   Enter promote   Esc cancel", C_HUD_DIM, 10, y + 10)
            from .screens import draw_button
            draw_button(ui, screen, "SAVE", 60, y + 9.6, pygame.K_RETURN)
            draw_button(ui, screen, "CANCEL", 72, y + 9.6, pygame.K_ESCAPE)
        else:
            items = self.items()
            step = min(5.0, (79.0 - y) / len(items)) if big else 5.0
            for i, (label, _) in enumerate(items):
                sel = i == self.index
                ui.text(screen, "mid" if step >= 4.0 else "small", ("> " if sel else "") + label,
                        C_HUD_ACCENT if sel else C_HUD_TEXT, 10, y)
                self.tap_row(i, 8, y - 0.5, 94 if big else 110, step, attr="index")
                y += step
        if self.message:
            ui.text(screen, "small", self.message, C_PINK, 10, 79.5 if big else 80)
        if tyres and self.naming is None:
            self.draw_wear_chart(screen)
        if self.countdown is not None:
            ui.text(screen, "small" if big else "mid",
                    f"Progress in {max(0, int(self.countdown + 0.99))} s, then the next race with "
                    "the newest brains: press any key to stay here", C_TRAIN, 10, 82 if big else 75)
        ui.text(screen, "small", "Up/Down choose   Enter select   Esc main menu"
                + ("" if big else "   (x = did not finish)"), C_HUD_DIM, 10, 85)

    def draw_big_table(self, screen, ui, tyres: bool) -> float:
        """The result of a field too big for one table: finishing order down two
        columns.  Returns the height below it."""
        per_column = (len(self.results) + 1) // 2
        for x in (6.0, 83.0):
            for head, dx in (("POS", 0), ("CAR", 6), ("BEST LAP", 41), ("TRAINED", 52),
                             *((("TYRES", 66),) if tyres else ())):
                ui.text(screen, "small", head, C_HUD_DIM, x + dx, 17.0)
        for n, row in enumerate(self.results):
            x = 6.0 if n < per_column else 83.0
            y = 20.0 + (n % per_column) * 2.7
            k = row["car"]
            car = self.info["cars"][k]
            s = self.summary[k] if self.summary else None
            ui.text(screen, "small", str(row.get("place", "")), C_HUD_TEXT, x, y)
            ui.text(screen, "small", car["name"][:24] + ("" if row.get("finished") else "  (DNF)"),
                    C_TRAIN if car["train"] else C_HUD_TEXT, x + 6, y)
            best = row.get("best_lap")
            ui.text(screen, "small", f"{best:.2f}" if best else "-", C_HUD_TEXT, x + 41, y)
            ui.text(screen, "small", f"+{s['gens']} > {s['total']}" if s and s["train"] else "no",
                    C_TRAIN if s and s["train"] else C_HUD_DIM, x + 52, y)
            if tyres and row.get("wear") is not None:
                ui.text(screen, "small", f"{row['wear']:.0%}", C_PINK if row["wear"] > 0.75 else C_HUD_TEXT,
                        x + 66, y)
        return 20.0 + per_column * 2.7

    def draw_wear_chart(self, screen) -> None:
        """Tyre wear through the race just run, every second, one line per car."""
        from ai import livery as liv
        ui = self.app.ui
        traces = raceacademy.meta(self.session).get("last_trace") or []
        x0, x1, y0, y1 = 106.0, 154.0, 52.0, 71.0
        ui.text(screen, "small", "TYRE WEAR THROUGH THE RACE", C_HUD_DIM, x0, y0 - 3.4)
        pygame.draw.rect(screen, (40, 30, 70), ui.rect(x0, y0, x1 - x0, y1 - y0), max(1, int(ui.unit * 0.2)))
        ui.text(screen, "small", "100%", C_HUD_DIM, x0 - 0.6, y0, "topright")
        ui.text(screen, "small", "0", C_HUD_DIM, x0 - 0.6, y1 - 2.4, "topright")
        longest = max((len(t) for t in traces if t), default=0)
        if longest < 2:
            return
        ui.text(screen, "small", f"{longest} s", C_HUD_DIM, x1, y1 + 0.6, "topright")
        for k, trace in enumerate(traces):
            if not trace or len(trace) < 2:
                continue
            look = self.info["cars"][k].get("livery") or {}
            colour = liv.rgb(look["colour"]) if look.get("colour") else C_HUD_TEXT
            pts = [ui.px(x0 + (x1 - x0) * n / (longest - 1), y1 - (y1 - y0) * min(1.0, w)) for n, w in enumerate(trace)]
            pygame.draw.lines(screen, colour, False, pts, max(1, int(ui.unit * 0.3)))
