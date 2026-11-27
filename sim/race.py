"""Race management: grid, 3-2-1 countdown, racing, finish, results.

A Race owns a World and one Driver per car.  `step()` advances exactly one
tick, whatever the phase, so the game loop and the headless runner use it the
same way.  It also logs the controls applied on every racing tick, which is
all a replay needs (see sim/replay.py).
"""
from __future__ import annotations

from typing import Sequence

from . import tuning
from .contacts import ContactLog
from .driver import Controls, Driver, create_driver
from .telemetry import LapRecorder
from .track import Track
from .world import World

COUNTDOWN = "countdown"
RACING = "racing"
FINISHED = "finished"

# After the flag a car brakes at this strength (its driver still steers)
# until it is slower than PARK_SPEED.  It is then parked: no longer simulated
# and no longer solid, so cars still racing cannot hit it.  The brake must be
# released at that point, because holding it on a stopped car means reverse.
AFTER_FLAG_BRAKE = 0.6
PARK_SPEED = 1.0


TIMED_LAPS = 999          # a timed race's lap count: nobody finishes before the clock stops


class Race:
    def __init__(self, track, entries: Sequence[tuple], laps: int | None = None, seed: int = 0,
                 rolling: bool = False, jitter: bool = False, time_limit: float | None = None,
                 max_time: float | None = None, stall: float | None = None):
        """`entries` is a list of (slot, driver) for the cars taking part,
        where driver is a registry key such as "scripted" or a Driver object.
        Slot (0-5) picks the grid position, colour and parameter set.  With
        `rolling` the cars start in single file at speed, slot 0 leading.  With
        `jitter` each car's start is nudged slightly from the seed (watched races:
        a restart with a new seed then runs differently)."""
        self.rolling = rolling
        # A timed race (watched upskills: "done on the 3 mins, not laps"): it ends when the
        # clock reaches `time_limit` seconds of racing; places go by distance covered.
        self.time_limit = time_limit
        # Limits for a race that would otherwise never end (Race Academy): `max_time` seconds
        # of racing at most, and `stall` seconds with no running car getting any further.
        # Either ends it; cars that have not finished are DNF, placed by distance.
        self.max_time = max_time
        self.stall = stall
        if time_limit and laps is None:
            laps = TIMED_LAPS
        self.track = track if isinstance(track, Track) else Track.load(track)
        self.slots = [int(slot) for slot, _ in entries]
        self.driver_keys = [d if isinstance(d, str) else type(d).__name__ for _, d in entries]
        self.drivers: list[Driver] = [
            create_driver(d, slot=slot) if isinstance(d, str) else d for slot, d in entries
        ]
        # A driver can bring its own car (an AI racer with car traits).
        params = [getattr(d, "car_params", None) for d in self.drivers]
        self.world = World(self.track, slots=self.slots, seed=seed, laps=laps, rolling=rolling,
                           params=params, jitter=jitter)
        self.restart()

    @property
    def jitter(self) -> bool:
        return self.world.jitter

    def restart(self, seed: int | None = None) -> None:
        """Back to the start; a new `seed` gives a jittered race different starts."""
        self.world.reset(seed)
        self.phase = COUNTDOWN
        self.countdown_tick = 0
        self.first_finish_tick = None
        self.end_tick = None
        self.cut_short = None                  # "stalled" / "time": why a limit ended it
        self._furthest: list[float] = []       # stall rule: each car's best progress so far
        self._moved_tick = 0
        self.controls_log: list[tuple] = []
        self.final_hash = None
        self.telemetry = LapRecorder(self.world)       # every car's flying laps, for records and ghosts
        self.contacts = ContactLog(self.world)         # who was at fault in each collision (a measure only)
        for i, driver in enumerate(self.drivers):
            driver.reset(self.world, i)

    # ------------------------------------------------------------ queries

    @property
    def seed(self) -> int:
        return self.world.seed

    @property
    def time_left(self) -> float | None:
        """Seconds of a timed race still to run (None for a race by laps)."""
        if not self.time_limit:
            return None
        return max(0.0, self.time_limit - (self.world.time if self.phase != COUNTDOWN else 0.0))

    @property
    def laps(self) -> int:
        return self.world.laps

    @property
    def countdown_number(self) -> int:
        """3, 2, 1 while the lights count down, 0 once racing."""
        if self.phase != COUNTDOWN:
            return 0
        step = int(tuning.COUNTDOWN_STEP * tuning.TICK_RATE)
        return 3 - min(self.countdown_tick // step, 2)

    @property
    def seconds_since_go(self) -> float:
        return self.world.time

    def results(self) -> list[dict]:
        """Finishing order with times; unfinished cars are ranked by distance."""
        rows = []
        for place, i in enumerate(self.world.standings(), start=1):
            car = self.world.cars[i]
            rows.append({
                "place": place,
                "car": i,
                "slot": self.slots[i],
                "driver": self.drivers[i].label,
                "finished": car.finished,
                "laps": car.laps,
                "time": car.finish_time,
                "best_lap": car.best_lap,
                "lap_times": list(car.lap_times),
                **tyre_history(car),
                "contacts": self.contacts.summary(i),
            })
        return rows

    # --------------------------------------------------------------- step

    def step(self) -> list[tuple]:
        """Advance one tick.  Returns World events plus:
          ("count", n)   a countdown light (n = 3, 2, 1)
          ("go",)        the race has started
          ("race_over",) results are final
        """
        if self.phase == COUNTDOWN:
            return self._step_countdown()
        if self.phase == FINISHED:
            return []
        world = self.world
        controls = []
        for i, driver in enumerate(self.drivers):
            car = world.cars[i]
            if car.retired:
                controls.append(Controls())
            elif car.finished:
                steering = Controls(*driver.act(world, i)).clamped().steering
                controls.append(Controls(steering, 0.0, AFTER_FLAG_BRAKE))
            else:
                controls.append(Controls(*driver.act(world, i)).clamped())
        self.controls_log.append(tuple(v for c in controls for v in c))
        self.contacts.before()
        events = world.step(controls)
        self.contacts.after(events)
        self.telemetry.record(controls, events)
        for car in world.cars:
            if car.finished and not car.retired and car.speed < PARK_SPEED:
                car.vx = car.vy = 0.0
                car.refresh_speed()
                car.prev_x, car.prev_y, car.prev_heading = car.x, car.y, car.heading
                car.retired = True

        if self.first_finish_tick is None and any(e[0] == "finish" for e in events):
            self.first_finish_tick = world.tick
        if self.end_tick is None and self.time_limit and world.time >= self.time_limit:
            self.end_tick = world.tick                     # time is up: stop where they are
            # Classified (user: "there should still be finishers and non finishers and placings"):
            # every car still running finishes at the clock, in distance order; a wrecked car
            # (full damage) or one already out does not.
            for car in world.cars:
                if not car.finished and not car.retired and car.damage < 0.999:
                    car.finished = True
                    car.finish_time = world.time
        if self.end_tick is None and (self.max_time or self.stall):
            self._check_limits()
        if self.end_tick is None:
            everyone = all(car.finished for car in world.cars)
            out_of_time = (self.first_finish_tick is not None and
                           world.tick - self.first_finish_tick >= tuning.FINISH_GRACE * tuning.TICK_RATE)
            if everyone or out_of_time:
                self.end_tick = world.tick + int(tuning.COOLDOWN * tuning.TICK_RATE)
        if self.end_tick is not None and world.tick >= self.end_tick:
            self.phase = FINISHED
            self.final_hash = world.state_hash()
            events.append(("race_over",))
        return events

    def _check_limits(self) -> None:
        world = self.world
        if self.max_time and world.time >= self.max_time:
            self.cut_short = "time"
        elif self.stall and world.tick % tuning.TICK_RATE == 0:      # once a second is plenty
            if not self._furthest:
                self._furthest = [world.race_progress(c) for c in world.cars]
                self._moved_tick = world.tick
            for i, car in enumerate(world.cars):
                if car.finished or car.retired:
                    continue
                p = world.race_progress(car)
                if p > self._furthest[i] + 1.0:
                    self._furthest[i] = p
                    self._moved_tick = world.tick
            if world.tick - self._moved_tick >= self.stall * tuning.TICK_RATE:
                self.cut_short = "stalled"
        if self.cut_short:
            self.end_tick = world.tick + int(tuning.COOLDOWN * tuning.TICK_RATE)

    def _step_countdown(self) -> list[tuple]:
        step = int(tuning.COUNTDOWN_STEP * tuning.TICK_RATE)
        events = []
        if self.countdown_tick % step == 0 and self.countdown_tick < 3 * step:
            events.append(("count", 3 - self.countdown_tick // step))
        self.countdown_tick += 1
        if self.countdown_tick >= 3 * step:
            self.phase = RACING
            events.append(("go",))
        return events

    def run(self, max_seconds: float = 600.0, on_event=None) -> "Race":
        """Run to the end with no rendering (headless use)."""
        limit = int(max_seconds * tuning.TICK_RATE)
        while self.phase != FINISHED and self.world.tick < limit:
            events = self.step()
            if on_event:
                for event in events:
                    on_event(self, event)
        return self


def tyre_history(car) -> dict:
    """A car's tyre use, when tyre wear is on: "wear" at the end (0..1), "lap_wear"
    used on each lap, "wear_per_lap" (the mean), "wear_trace" every second."""
    if not car.params.tyre_wear:
        return {}
    used = [round(b - a, 4) for a, b in zip(car.lap_wear, car.lap_wear[1:])]
    live = [u for a, u in zip(car.lap_wear, used) if a < 0.999]     # laps on tyres not yet worn out
    return {"wear": round(car.wear, 4), "lap_wear": used,
            "wear_per_lap": round(sum(live) / len(live), 4) if live else None,
            "wear_trace": list(car.wear_trace)}
