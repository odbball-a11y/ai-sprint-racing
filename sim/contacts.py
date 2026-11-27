"""Who was at fault in each car-to-car collision, and who overtook whom.  A MEASURE
only: it watches a race and changes nothing in it, and training scores still use
their own, simpler rules (ai/evolve.py RaceStats: the car behind; places gained).

User: "if the front of your car hits another ... it's your fault ... the aim
being to establish is our car improving and it's other cars causing the
collisions".  The rule, judged at the first touch:

- one car's nose hits the other: the car with the nose ("nose");
- nose to nose: both;
- ... unless the car that was hit moved across into the striker's path just
  before: both ("cut across");
- side to side: the car that moved sideways into the other, else both ("side").

Touches between the same two cars less than a second apart are one collision.
The simulator's cars are circles (CarParams.radius), so "nose" is the angle of
the other car off this car's heading, and cars side by side can touch with a
small gap showing between the drawn bodies.

Overtakes (user: "record both"; "a car that reaches the lead ... may lap other
cars"): one car going past another ON THE TRACK, whether for a place, to lap it
or to unlap itself.  (The training statistics count places only, so a leader
lapping the field scored no pass.)  The two must be running close, the passed
car moving (not a stopped wreck).  Clean: no touch between them 2 s either side,
and not passed straight back within 5 s.
"""
from __future__ import annotations

import math
from collections import deque

from . import tuning

NOSE_ANGLE = math.radians(40.0)      # either side of straight ahead
SAME_TICKS = tuning.TICK_RATE        # touches of one pair closer together than this: one collision
SIDE_MARGIN = 1.0                    # side to side: this much faster sideways to be the one at fault
CUT_TICKS = tuning.TICK_RATE // 2    # "moved across just before": over the last half second
CUT_MOVE = 1.2                       # ... by at least this much (about half a car's width)
SAMPLE_TICKS = tuning.TICK_RATE // 10
HARD_SPEED = 6.0                     # closing speed of a hard hit (a touch below MIN_IMPACT_SPEED is no event)
# Damage by fault (sim/options.py "fault_damage"): each car's share of a collision's damage, as
# a multiple of what both take without the rule (the two always add up to 2).
NOSE_SHARE = 1.8                     # the car with its nose into the other (the other 0.2)
MOVED_SHARE = 1.6                    # the car that moved across, or sideways, into the other (0.4)
PASS_SAMPLE = 4                      # ticks between looks for overtakes
PASS_MARGIN = 1.0                    # a car is ahead of another once this far past it along the track
PASS_WINDOW = 12.0                   # further apart than this, the two are not passing each other
PASS_MOVING = 5.0                    # going past a car slower than this (a stopped wreck) is no overtake
CLEAN_TICKS = 2 * tuning.TICK_RATE
STICK_TICKS = 5 * tuning.TICK_RATE   # passed straight back within this: the pass was not clean


def _off_nose(car, dx: float, dy: float) -> float:
    a = math.atan2(dy, dx) - car.heading
    return abs((a + math.pi) % (2.0 * math.pi) - math.pi)


def judge(a, b, vel_a, vel_b, road, moved_a: float = 0.0, moved_b: float = 0.0) -> tuple[str, str]:
    """(fault, how) for cars `a` and `b` at their first touch: fault "a", "b" or "both".
    `vel_*` are the velocities just before the touch, `road` the track's (x, y)
    direction there, `moved_*` how far each moved sideways toward the other in the
    half second before."""
    dx, dy = b.x - a.x, b.y - a.y
    nose_a = _off_nose(a, dx, dy) <= NOSE_ANGLE
    nose_b = _off_nose(b, -dx, -dy) <= NOSE_ANGLE
    if nose_a and nose_b:
        return "both", "nose to nose"
    if nose_a or nose_b:
        struck_moved, striker_moved = (moved_b, moved_a) if nose_a else (moved_a, moved_b)
        if struck_moved >= CUT_MOVE and struck_moved > striker_moved:
            return "both", "cut across"
        return ("a" if nose_a else "b"), "nose"
    nx, ny = -road[1], road[0]                       # across the road, pointed from a to b
    if nx * dx + ny * dy < 0.0:
        nx, ny = -nx, -ny
    into_b = vel_a[0] * nx + vel_a[1] * ny           # a's sideways speed toward b
    into_a = -(vel_b[0] * nx + vel_b[1] * ny)
    if into_b - into_a > SIDE_MARGIN:
        return "a", "side"
    if into_a - into_b > SIDE_MARGIN:
        return "b", "side"
    return "both", "side"


def damage_share(a, b, vel_a, vel_b, road, moved_a: float = 0.0, moved_b: float = 0.0) -> float:
    """Car `a`'s multiple of the damage under damage by fault (car `b` takes 2 minus it).  As
    `judge`, but a car that cut across takes most of it; both at fault: even."""
    fault, how = judge(a, b, vel_a, vel_b, road, moved_a, moved_b)
    if how == "cut across":
        return MOVED_SHARE if moved_a > moved_b else 2.0 - MOVED_SHARE
    if fault == "both":
        return 1.0
    share = NOSE_SHARE if how == "nose" else MOVED_SHARE
    return share if fault == "a" else 2.0 - share


class ContactLog:
    """Every collision of a world's cars and, with `passes`, every overtake.  Call
    `before()` ahead of each world step and `after(events)` with what it returned."""

    def __init__(self, world, passes: bool = True):
        self.world = world
        self.passes: list[dict] = []              # {"by", "of", "tick", "lap", "clean"}
        self._watch = passes
        self._ahead: dict = {}                    # pair (i, j) -> +1 j ahead of i on track, -1 behind
        self.collisions: list[dict] = []          # {"cars": (i, j), "tick", "fault": car index or None, "how", "speed"}
        self._open: dict = {}                     # pair -> [tick of its last touch, its collision]
        self._velocity: list = []
        self._sides: deque = deque(maxlen=CUT_TICKS // SAMPLE_TICKS + 2)    # (tick, each car's offset across)

    def before(self) -> None:
        cars = self.world.cars
        self._velocity = [(c.vx, c.vy) for c in cars]
        if self.world.tick % SAMPLE_TICKS == 0:
            self._sides.append((self.world.tick, [c.lateral for c in cars]))

    def _moved(self, i: int, j: int, now: int | None = None) -> float:
        """How far car i has moved across the road toward car j in the last half second."""
        now = self.world.tick if now is None else now
        then = None
        for tick, sides in self._sides:           # oldest first: the latest at least CUT_TICKS old
            if then is None or tick <= now - CUT_TICKS:
                then = sides
        if then is None or then[i] == then[j]:
            return 0.0
        toward = 1.0 if then[j] > then[i] else -1.0
        return (self.world.cars[i].lateral - then[i]) * toward

    def after(self, events) -> None:
        world = self.world
        for event in events:
            if event[0] != "car":
                continue
            i, j, speed = event[1], event[2], float(event[3])
            for done in self.passes:              # a touch just after a pass: not a clean one
                if {done["by"], done["of"]} == {i, j} and world.tick - done["tick"] <= CLEAN_TICKS:
                    done["clean"] = False
            seen = self._open.get((i, j))
            if seen and world.tick - seen[0] <= SAME_TICKS:
                seen[0] = world.tick
                seen[1]["speed"] = max(seen[1]["speed"], speed)
                continue
            a, b = world.cars[i], world.cars[j]
            road = (world.track._tx[a.idx], world.track._ty[a.idx])
            fault, how = judge(a, b, self._velocity[i], self._velocity[j], road,
                               self._moved(i, j), self._moved(j, i))
            hit = {"cars": (i, j), "tick": world.tick, "speed": speed, "how": how,
                   "fault": i if fault == "a" else j if fault == "b" else None}
            self.collisions.append(hit)
            self._open[(i, j)] = [world.tick, hit]
        if self._watch and world.tick % PASS_SAMPLE == 0:
            self._look()

    def _look(self) -> None:
        """Which cars have gone past which since the last look."""
        world = self.world
        cars = world.cars
        length = world.track.length
        half = length / 2.0
        for i in range(len(cars)):
            for j in range(i + 1, len(cars)):
                a, b = cars[i], cars[j]
                gap = (b.s - a.s + half) % length - half          # + : b ahead of a on the track
                if a.finished or b.finished or a.retired or b.retired or abs(gap) > PASS_WINDOW:
                    self._ahead.pop((i, j), None)
                    continue
                now = 1 if gap > PASS_MARGIN else -1 if gap < -PASS_MARGIN else 0
                if now == 0:
                    continue
                was = self._ahead.get((i, j))
                self._ahead[(i, j)] = now
                if was is None or was == now:
                    continue
                by, of = (i, j) if now == -1 else (j, i)
                if cars[of].speed <= PASS_MOVING or cars[by].forward_speed <= 0.0:
                    continue
                touched = self._open.get((i, j))
                clean = not (touched and world.tick - touched[0] <= CLEAN_TICKS)
                for done in self.passes:          # passed straight back: that pass did not stick
                    if done["by"] == of and done["of"] == by and world.tick - done["tick"] <= STICK_TICKS:
                        done["clean"] = False
                lap = world.race_progress(cars[by]) - world.race_progress(cars[of]) > half
                self.passes.append({"by": by, "of": of, "tick": world.tick, "lap": lap, "clean": clean})

    def summary(self, car: int) -> dict:
        """Car `car`'s collisions: "caused" (its fault), "received" (the other car's),
        "shared" (both), and how many of the ones it caused were hard.  Its overtakes:
        "passes" (all, on the track), of which "lap_passes" (lapping) and
        "clean_overtakes"; "overtaken" times another car went past it."""
        out = {"caused": 0, "received": 0, "shared": 0, "hard_caused": 0,
               "passes": 0, "lap_passes": 0, "clean_overtakes": 0, "overtaken": 0}
        for done in self.passes:
            if done["by"] == car:
                out["passes"] += 1
                out["lap_passes"] += int(done["lap"])
                out["clean_overtakes"] += int(done["clean"])
            elif done["of"] == car:
                out["overtaken"] += 1
        for hit in self.collisions:
            if car not in hit["cars"]:
                continue
            if hit["fault"] is None:
                out["shared"] += 1
            elif hit["fault"] == car:
                out["caused"] += 1
                out["hard_caused"] += int(hit["speed"] >= HARD_SPEED)
            else:
                out["received"] += 1
        return out
