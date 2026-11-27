"""What a learned driver sees, the neural network that drives, and the Driver
that plugs a trained network into any car slot.

The network shape is a per-run choice (an "arch" dict):

    {"hidden": [24, 16], "memory": 4}

`hidden` lists the hidden layer sizes.  `memory` is a number of extra outputs
that are fed back in as extra inputs at the next decision, so the driver can
carry information from one moment to the next (e.g. "I am setting up a pass").
Evolution does not need gradients, so this costs nothing extra to train.

All weights of one driver are one flat vector, layer by layer: W (out, in)
then b (out).
"""
from __future__ import annotations

import math

import numpy as np

from sim import tuning
from sim.driver import Controls, Driver
from sim.track import GRASS

# Distances ahead (track units) at which the driver is told the curvature.
LOOK_AHEAD = (4.0, 9.0, 16.0, 25.0, 36.0, 50.0)

# A bend tighter than this (1/radius) ends a "straight".
STRAIGHT_CURVATURE = 0.035
STRAIGHT_SCAN = 70.0

# Further look-ahead points, added in input version 2 so drivers see long
# straights and hairpins coming (about 20 and 30 car lengths).
FAR_AHEAD = (80.0, 120.0)

# The inputs, by version.  New inputs are only ever appended, so an older
# brain can be upgraded by wiring the new inputs in with zero strength: it
# then drives exactly as before until training puts the new inputs to use.
_INPUTS_V1 = (
    ["forward speed", "sideways speed", "offset from centre", "heading error"]
    + [f"curvature {int(d)} ahead" for d in LOOK_AHEAD]
    + ["track half-width", "straight ahead", "damage", "my tow", "tow I give"]
    + ["ahead1 gap", "ahead1 side", "ahead1 closing",
       "ahead2 gap", "ahead2 side", "ahead2 closing",
       "behind gap", "behind side", "behind closing",
       "left car near", "left car along", "right car near", "right car along"]
)
_INPUTS_V2 = _INPUTS_V1 + [f"curvature {int(d)} ahead" for d in FAR_AHEAD] + [
    "room to barrier left", "room to barrier right", "race place", "race left"]
_INPUTS_V3 = _INPUTS_V2 + ["car top speed", "car acceleration", "car handling", "car braking", "car weight"]
# Version 4: how to take corners.  Where the ideal (minimum-curvature) line
# is, how fast the next corners can be taken and how far off that speed the
# car is, and how hard the tyres are working now.
_INPUTS_V4 = _INPUTS_V3 + ["line offset now", "line offset 12 ahead", "line offset 30 ahead",
                           "speed margin", "safe speed ahead", "corner distance", "grip use"]
# Version 5: the car's rotation and its tyres' balance (two-grip physics):
# how fast it is turning, how far the front is past its limit (understeer),
# how far the rear is sliding (oversteer), and the car's setup balance.
_INPUTS_V5 = _INPUTS_V4 + ["yaw rate", "front grip use", "rear slip", "car balance"]
# Version 6: weight transfer, the load on each end of the car (1 = at rest).
_INPUTS_V6 = _INPUTS_V5 + ["front load", "rear load"]
# Version 7, surface sensing: how far onto the grass, the grip of the surface
# under the car, and the room to the tarmac edge on each side.
_INPUTS_V7 = _INPUTS_V6 + ["on grass", "surface grip", "room to tarmac edge left", "room to tarmac edge right"]
# Version 8, traffic: the nearest car ahead in each half of the track (which
# side is clear for a pass) and a third car ahead (a queue forming).
_INPUTS_V8 = _INPUTS_V7 + ["ahead in left lane gap", "ahead in right lane gap", "ahead3 gap", "ahead3 side"]
# Version 9, the driver's own hands: where its steering and pedal are now
# (-1 full brake .. +1 full throttle).  With input limits on (ai/hands.py)
# that is not where the brain last asked them to be.
_INPUTS_V9 = _INPUTS_V8 + ["steering now", "pedal now"]
# Version 10, tyres: how worn they are (0 new .. 1 worn out; always 0 with tyre
# wear off), so a driver can choose to save them or push on them -- with "race
# left", how much of the race they still have to last.
_INPUTS_V10 = _INPUTS_V9 + ["tyre wear"]
# Version 11: its own pace (user: "judge the car's current pace against its best
# pace previously").  Against its own best lap through the same part of the
# track (0 until it has a lap of its own):
# seconds lost (+) or gained per second over the last PACE_WINDOW seconds, and
# this lap's delta so far.  Losing time with a car close ahead = held up.
_INPUTS_V11 = _INPUTS_V10 + ["pace v my best", "lap delta v my best"]
INPUT_VERSIONS = {1: _INPUTS_V1, 2: _INPUTS_V2, 3: _INPUTS_V3, 4: _INPUTS_V4, 5: _INPUTS_V5, 6: _INPUTS_V6,
                  7: _INPUTS_V7, 8: _INPUTS_V8, 9: _INPUTS_V9, 10: _INPUTS_V10, 11: _INPUTS_V11}
INPUT_VERSION = 11

# Distances ahead (units) scanned for the corner that limits speed, and the
# braking the car is assumed to use to reach it (a fraction of full braking).
CORNER_SCAN = (6.0, 12.0, 20.0, 32.0, 48.0, 70.0, 100.0)
BRAKE_PLAN = 0.6
GRIP_PLAN = 0.9             # fraction of the tyres' grip used to work out safe corner speed

# Track notes: per corner of every track, three numbers in -1..1 that evolve
# with the brain (appended to its weight vector) and adjust what the driver
# sees there, never the network itself:
#   speed     the corner's safe speed is +-NOTE_SPEED of what it looks like
#   line      the ideal line moves +-NOTE_LINE of the half-width (+ = right)
#   throttle  after the apex the speed margin reads NOTE_THROTTLE lower
#             (get on the power earlier) or higher (wait)
NOTE_FIELDS = 3
NOTE_SPEED = 0.25
NOTE_LINE = 0.5
NOTE_THROTTLE = 0.5
_LAYOUT: list = []
INPUT_NAMES = INPUT_VERSIONS[INPUT_VERSION]
N_INPUTS = len(INPUT_NAMES)
OWN_HANDS = (INPUT_NAMES.index("steering now"), INPUT_NAMES.index("pedal now"))   # never delayed (ai/hands.py)
N_CONTROLS = 2          # steering; throttle (+) / brake (-)

# Extra senses (user, 26 Nov 2026: sideways closing speed, time to contact and brake lights).
# Only brains whose arch says "senses" have them: appended after the usual inputs, so every
# other brain, saved file and training run is exactly as before.  `add_senses` gives a brain
# them with connections of zero strength (it drives as before until trained).
SENSE_NAMES = ["side closing ahead", "side closing ahead2", "side closing behind", "side closing left",
               "side closing right", "time to contact ahead", "time to contact ahead2", "ahead braking",
               "ahead2 braking"]
N_SENSES = len(SENSE_NAMES)
SIDE_CLOSING_SCALE = 10.0    # units/s sideways toward each other reading 1
CONTACT_SECONDS = 3.0        # time to contact reading 1 (or not closing)

DEFAULT_ARCH = {"hidden": [24, 16], "memory": 4, "inputs": INPUT_VERSION}

# The network decides every DECISION_TICKS sim ticks (30 times a second) and
# holds its controls in between.  Training and racing must use the same value.
DECISION_TICKS = 4

AHEAD_RANGE = 30.0
BEHIND_RANGE = 15.0
SIDE_RANGE = 5.0        # along-track window that counts as "alongside"
SIDE_WIDTH = 6.0        # lateral distance at which an alongside car stops mattering


# ------------------------------------------------------------ observation

def n_inputs(arch: dict) -> int:
    """How many inputs a brain of this arch reads."""
    return len(INPUT_VERSIONS[input_version(arch)]) + (N_SENSES if arch.get("senses") else 0)


def _side_closing(track, car, other) -> float:
    """How fast two cars are moving toward each other across the road (+ = closing)."""
    side = other.lateral - car.lateral
    if abs(side) < 1e-9:
        return 0.0
    tx, ty = track._tx[car.idx], track._ty[car.idx]
    mine = -car.vx * ty + car.vy * tx
    theirs = -other.vx * ty + other.vy * tx
    value = (mine - theirs) * (1.0 if side > 0.0 else -1.0) / SIDE_CLOSING_SCALE
    return max(-1.5, min(1.5, value))


def _senses(track, car, ahead, behind, left, right) -> list[float]:
    """The SENSE_NAMES inputs from the cars `observe` picked out (each tuple ends in the car)."""
    two = [ahead[k] if k < len(ahead) else None for k in range(2)]
    out = [_side_closing(track, car, e[-1]) if e else 0.0 for e in two + [behind, left, right]]
    for e in two:
        closing = e[2] if e else 0.0
        out.append(min(1.0, e[0] / closing / CONTACT_SECONDS) if closing > 0.1 else 1.0)
    out += [e[-1].brake if e else 0.0 for e in two]
    return out


def observe(world, i: int, senses: bool = False) -> list[float]:
    """The N_INPUTS inputs for car i, each scaled to roughly -1..1; with `senses`, the
    SENSE_NAMES inputs after them.

    Signs follow the sim's convention: positive = to the right.  Closing
    speeds are positive when the gap is shrinking.
    """
    car = world.cars[i]
    track = world.track
    idx = car.idx
    hw = track._hw[idx]
    herr = (car.heading - track._heading[idx] + math.pi) % (2.0 * math.pi) - math.pi
    ch, sh = math.cos(car.heading), math.sin(car.heading)
    obs = [
        (car.vx * ch + car.vy * sh) / 32.0,
        (-car.vx * sh + car.vy * ch) / 10.0,
        car.lateral / hw,
        herr,
    ]
    curv, n, ds = track._curv, track.n, track.ds
    for d in LOOK_AHEAD:
        obs.append(curv[(idx + int(d / ds)) % n] * 8.0)
    obs.append(hw / 6.0)
    obs.append(_straight(track)[idx])
    obs.append(car.damage)
    obs.append(car.draft)

    giving = 0.0
    ahead: list[tuple] = []
    behind = None
    left = right = None
    if not world.ghost and len(world.cars) > 1:
        length = track.length
        half = length / 2.0
        for j, other in enumerate(world.cars):
            if j == i or other.retired:
                continue
            if other.draft_source == i and other.draft > giving:
                giving = other.draft
            gap = (other.s - car.s + half) % length - half      # + = other is ahead
            side = other.lateral - car.lateral
            if 0.0 < gap < AHEAD_RANGE:
                ahead.append((gap, side, car.speed - other.speed, other))
            elif -BEHIND_RANGE < gap <= 0.0 and (behind is None or -gap < behind[0]):
                behind = (-gap, side, other.speed - car.speed, other)
            if abs(gap) < SIDE_RANGE and abs(side) < SIDE_WIDTH:
                near = 1.0 - abs(side) / SIDE_WIDTH
                if side < 0.0 and (left is None or near > left[0]):
                    left = (near, gap / SIDE_RANGE, other)
                elif side >= 0.0 and (right is None or near > right[0]):
                    right = (near, gap / SIDE_RANGE, other)
    obs.append(giving)
    ahead.sort(key=lambda entry: entry[:3])
    for k in range(2):
        if k < len(ahead):
            gap, side, closing = ahead[k][:3]
            obs += [gap / AHEAD_RANGE, side / 5.0, closing / 15.0]
        else:
            obs += [1.0, 0.0, 0.0]
    if behind:
        obs += [behind[0] / BEHIND_RANGE, behind[1] / 5.0, behind[2] / 15.0]
    else:
        obs += [1.0, 0.0, 0.0]
    obs += list(left[:2]) if left else [0.0, 0.0]
    obs += list(right[:2]) if right else [0.0, 0.0]

    # ---- input version 2 ----
    for d in FAR_AHEAD:
        obs.append(curv[(idx + int(d / ds)) % n] * 8.0)
    # Room between the car's side and the barrier, on each side.
    limit = track._lim[idx] - car.params.radius
    obs.append(min(2.0, (limit + car.lateral) / 6.0))
    obs.append(min(2.0, (limit - car.lateral) / 6.0))
    # Race place (0 = leading, 1 = last) and how much of the race is left.
    place = 0.0
    if not world.ghost and len(world.cars) > 1:
        mine = world.race_progress(car)
        rivals = [o for j, o in enumerate(world.cars) if j != i and not o.retired]
        if rivals:
            place = sum(1 for o in rivals if world.race_progress(o) > mine) / len(rivals)
    obs.append(place)
    if world.laps < 1000:
        done = world.race_progress(car) / (world.laps * track.length)
        obs.append(min(1.0, max(0.0, 1.0 - done)))
    elif getattr(world, "end_tick", None):
        obs.append(max(0.0, 1.0 - world.tick / world.end_tick))
    else:
        obs.append(1.0)

    # ---- input version 3: the car it is driving (-1..1 each) ----
    obs.extend(car.params.traits)

    # ---- input version 4: lines and corner speed (adjusted by the driver's track notes) ----
    ideal_curv = track.ideal()[1]
    line, corner = _tables(car, track)
    lat = car.lateral
    obs.append(max(-2.0, min(2.0, (line[idx] - lat) / hw)))
    for d in (12.0, 30.0):
        k = (idx + int(d / ds)) % n
        obs.append(max(-2.0, min(2.0, (line[k] - lat) / track._hw[k])))
    p = car.params
    vf = max(0.0, (car.vx * ch + car.vy * sh))
    grip = p.grip * GRIP_PLAN
    row = corner[idx]
    if row is None:
        row = corner[idx] = _corner_row(car, track, idx)
    allowed, slowest_in, where_in, exit_note = row
    margin = vf / allowed - 1.0                                         # > 0: too fast for what is coming
    if exit_note is not None:
        margin -= exit_note                                              # on the way out: when to get on the power
    obs.append(max(-1.0, min(1.0, margin)))
    obs.append(slowest_in)
    obs.append(where_in)
    obs.append(min(2.0, vf * vf * ideal_curv[idx] / grip))              # share of the tyres' grip in use now

    # ---- input version 5: rotation and tyre balance ----
    obs.append(max(-2.0, min(2.0, car.yaw_rate / 3.0)))
    obs.append(min(2.0, car.front_use))
    obs.append(car.rear_slip)
    obs.append(p.balance)

    # ---- input version 6: weight transfer ----
    obs.append(car.front_load - 1.0)
    obs.append(car.rear_load - 1.0)

    # ---- input version 7: the surface ----
    edge = track._hw[idx]                                   # tarmac half-width here
    verge = max(1e-6, track._lim[idx] - edge)               # width of the grass to the barrier
    obs.append(min(1.0, max(0.0, (abs(car.lateral) - edge) / verge)))       # 0 on tarmac .. 1 at the barrier
    obs.append(tuning.GRASS_GRIP if car.surface == GRASS else 1.0)
    obs.append(max(-1.0, min(2.0, (edge + car.lateral) / 6.0)))             # negative = already off on that side
    obs.append(max(-1.0, min(2.0, (edge - car.lateral) / 6.0)))

    # ---- input version 8: traffic ----
    lanes = [1.0, 1.0]                                      # gap to the nearest car ahead, left / right half
    for gap, side, *_ in ahead:
        lane = 0 if car.lateral + side < 0.0 else 1
        lanes[lane] = min(lanes[lane], gap / AHEAD_RANGE)
    obs += lanes
    if len(ahead) > 2:
        obs += [ahead[2][0] / AHEAD_RANGE, ahead[2][1] / 5.0]
    else:
        obs += [1.0, 0.0]

    # ---- input version 9: its own hands ----
    obs += [car.steering, car.throttle - car.brake]
    obs += [min(1.0, car.wear)]

    # ---- input version 11: its own pace ----
    obs += pace_inputs(world, car)
    if senses:                                              # a brain with the extra senses
        obs += _senses(track, car, ahead, behind, left, right)
    return obs


# --------------------------------------------- pre-calculated sensor tables
# Parts of observe that depend only on where the car is (and on the driver's
# notes and car), worked out once and looked up: the same sums in the same
# order, so the inputs are exactly what they always were (tests/test_brain_tables.py).

_STRAIGHT: dict = {}


def _straight(track) -> list[float]:
    """"straight ahead" input for every sample of the track."""
    hit = _STRAIGHT.get(id(track))
    if hit is None or hit[0] is not track:
        curv, n, ds = track._curv, track.n, track.ds
        step = max(1, int(2.0 / ds))
        scan = range(0, int(STRAIGHT_SCAN / ds), step)
        out = []
        for idx in range(n):
            straight = STRAIGHT_SCAN
            for k in scan:
                if abs(curv[(idx + k) % n]) > STRAIGHT_CURVATURE:
                    straight = k * ds
                    break
            out.append(straight / STRAIGHT_SCAN)
        hit = _STRAIGHT[id(track)] = (track, out)
    return hit[1]


def _effective_notes(car):
    """The notes a driver steers by: its own plus the reference of the track's fastest lap."""
    notes = car.notes
    if car.reference is not None:
        notes = car.reference if notes is None else np.clip(notes + car.reference, -1.5, 1.5)
    return notes


def _tables(car, track):
    """(line offset per sample, corner rows filled as the car reaches them) for this car on
    this track; worked out again if its notes, reference, car or track change."""
    t = car.sensors
    if (t is None or t[0] is not track or t[1] is not car.notes or t[2] is not car.reference
            or t[3] is not car.params):
        notes = _effective_notes(car)
        ideal_off = track.ideal()[0]
        if notes is None:
            line = ideal_off
        else:
            corner_of = track.corners()["of"]
            line = []
            for k in range(track.n):
                room = track._hw[k] - 1.0
                line.append(max(-room, min(room, ideal_off[k] + NOTE_LINE * notes[corner_of[k], 1] * track._hw[k])))
        t = car.sensors = (track, car.notes, car.reference, car.params, notes, line, [None] * track.n)
    return t[5], t[6]


def _corner_row(car, track, idx: int) -> tuple:
    """(allowed speed, slowest corner input, where input, exit note or None) at sample idx."""
    notes = car.sensors[4]
    ideal_curv = track.ideal()[1]
    corner_of = track.corners()["of"] if notes is not None else None
    n, ds = track.n, track.ds
    p = car.params
    grip = p.grip * GRIP_PLAN
    decel = p.brake_decel * BRAKE_PLAN
    allowed = 1e9
    slowest, where = 1e9, CORNER_SCAN[-1]
    for d in CORNER_SCAN:
        k = (idx + int(d / ds)) % n
        kappa = ideal_curv[k]
        safe = math.sqrt(grip / kappa) if kappa > 1e-4 else 60.0
        if notes is not None:
            safe *= 1.0 + NOTE_SPEED * notes[corner_of[k], 0]
        if safe < slowest:
            slowest, where = safe, d
        allowed = min(allowed, math.sqrt(safe * safe + 2.0 * decel * d))
    exit_note = None
    if notes is not None and track.corners()["exit"][idx]:
        exit_note = NOTE_THROTTLE * notes[corner_of[idx], 2]
    return allowed, min(1.5, slowest / 32.0), where / CORNER_SCAN[-1], exit_note


# ------------------------------------------------------------ own pace

PACE_SPACING = 2.0          # lap timing every 2 track units (as sim/telemetry.py)
PACE_WINDOW = 5.0           # seconds the pace input looks back (shorter: lap-to-lap wobble swamps it)
PACE_RATE_SCALE = 0.15      # seconds lost per second that reads 1 (15% off its best pace)
PACE_DELTA_SCALE = 2.0      # lap delta (s) that reads 1


class _Pace:
    """A car's lap timing: when it reached each PACE_SPACING point of this lap
    and of its best lap, and recent (time, delta) samples."""
    __slots__ = ("laps", "bins", "best", "hist", "last")

    def __init__(self, n: int):
        self.laps = -1
        self.bins: list = [None] * n
        self.best: list | None = None
        self.hist: list = []
        self.last = -1


def pace_inputs(world, car) -> list[float]:
    """[pace v my best, lap delta v my best]: + = slower than its best (0 when
    it has nothing to compare with).  Keeps the car's lap timing up to date,
    so it must see every decision (observe does)."""
    track = world.track
    n = max(1, int(track.length / PACE_SPACING))
    p = car.pace
    if p is None:
        p = car.pace = _Pace(n)
    if not car.crossed_start or car.finished or car.retired:
        return [0.0, 0.0]
    done = len(car.lap_times)
    if done != p.laps:                         # a new lap: was the last one its best?
        if (p.laps >= 0 and done > p.laps and car.best_lap is not None
                and abs(car.lap_times[-1] - car.best_lap) < 1e-9
                and sum(t is not None for t in p.bins) >= 0.9 * n):
            p.best = p.bins
        p.laps, p.bins, p.hist, p.last = done, [None] * n, [], -1
    now = world.time
    t = now - car.lap_start_time
    b = min(n - 1, int(car.s / PACE_SPACING))
    if p.last >= 0 and b > p.last + 1 and p.bins[p.last] is not None:   # fast: fill the points it skipped
        t0 = p.bins[p.last]
        for k in range(p.last + 1, b):
            p.bins[k] = t0 + (t - t0) * (k - p.last) / (b - p.last)
    if b >= p.last and p.bins[b] is None:
        p.bins[b] = t
    if b >= p.last:
        p.last = b
    ref = p.best
    if not ref or ref[b] is None:
        return [0.0, 0.0]
    delta = t - ref[b]
    p.hist.append((now, delta))
    while len(p.hist) > 2 and p.hist[1][0] <= now - PACE_WINDOW:
        p.hist.pop(0)
    t_old, d_old = p.hist[0]
    rate = (delta - d_old) / (now - t_old) if now - t_old > 0.5 else 0.0
    return [max(-1.0, min(1.0, rate / PACE_RATE_SCALE)), max(-1.0, min(1.0, delta / PACE_DELTA_SCALE))]


# ---------------------------------------------------------------- network

def input_version(arch: dict) -> int:
    return int(arch.get("inputs", 1))     # brains from before versioning are version 1


def layer_sizes(arch: dict) -> list[int]:
    m = int(arch.get("memory", 0))
    n_in = n_inputs(arch)
    return [n_in + m] + [int(h) for h in arch["hidden"]] + [N_CONTROLS + m]


def stored_version(length: int, arch: dict) -> int | None:
    """The input version a stored vector of `length` numbers was made for,
    given the rest of its arch (hidden layers, memory, notes), or None."""
    for v in sorted(INPUT_VERSIONS, reverse=True):
        a = dict(arch, inputs=v)
        if length in (n_weights(a), genome_size(a)):
            return v
    return None


def align(weights: np.ndarray, arch: dict) -> tuple[np.ndarray, dict]:
    """Weights and arch that agree, at the current input version, whatever
    version the weights were really stored at (a file whose arch was updated
    without its weights is repaired here)."""
    weights = np.asarray(weights, dtype=np.float64)
    v = stored_version(weights.shape[-1], arch)
    if v is None:
        return weights, arch
    return upgrade(weights, dict(arch, inputs=v))


def upgrade(weights: np.ndarray, arch: dict) -> tuple[np.ndarray, dict]:
    """Rewire brain(s) made for an older input version to the current one.

    New inputs get zero-strength connections, so the brain drives exactly as
    before; training can then make use of them.  `weights` may be one brain
    or a stack of them.  Returns (weights, current arch)."""
    if input_version(arch) == INPUT_VERSION:
        return weights, arch
    new_arch = dict(arch, inputs=INPUT_VERSION)
    weights = np.asarray(weights, dtype=np.float64)
    old_names = INPUT_VERSIONS[input_version(arch)]
    m = int(arch.get("memory", 0))
    old_layers = unpack(weights, arch)
    lead = weights.shape[:-1]
    out = np.zeros(lead + (n_weights(new_arch),))
    new_layers = unpack(out, new_arch)
    (w_old, b_old), (w_new, b_new) = old_layers[0], new_layers[0]
    position = {name: k for k, name in enumerate(INPUT_NAMES)}
    for k, name in enumerate(old_names):
        w_new[..., position[name]] = w_old[..., k]
    extra = N_SENSES if arch.get("senses") else 0
    if extra:
        w_new[..., N_INPUTS:N_INPUTS + extra] = w_old[..., len(old_names):len(old_names) + extra]
    if m:
        w_new[..., N_INPUTS + extra:] = w_old[..., len(old_names) + extra:]
    b_new[...] = b_old
    for (wo, bo), (wn, bn) in zip(old_layers[1:], new_layers[1:]):
        wn[...] = wo
        bn[...] = bo
    notes = weights[..., n_weights(arch):]          # track notes ride along unchanged
    if notes.shape[-1]:
        out = np.concatenate([out, notes], axis=-1)
    return out, new_arch


def set_senses(weights: np.ndarray, arch: dict, on: bool) -> tuple[np.ndarray, dict]:
    """Brain(s) with the extra senses added (zero strength: drives as before) or taken away
    (what they had learned through them is lost).  Current inputs first (`upgrade`)."""
    weights, arch = upgrade(np.asarray(weights, dtype=np.float64), arch)
    if bool(arch.get("senses")) == bool(on):
        return weights, arch
    new_arch = {k: v for k, v in arch.items() if k != "senses"}
    if on:
        new_arch["senses"] = True
    lead = weights.shape[:-1]
    out = np.zeros(lead + (n_weights(new_arch),))
    old_layers, new_layers = unpack(weights, arch), unpack(out, new_arch)
    (w_old, b_old), (w_new, b_new) = old_layers[0], new_layers[0]
    m = int(arch.get("memory", 0))
    w_new[..., :N_INPUTS] = w_old[..., :N_INPUTS]
    if m:
        w_new[..., w_new.shape[-1] - m:] = w_old[..., w_old.shape[-1] - m:]
    b_new[...] = b_old
    for (wo, bo), (wn, bn) in zip(old_layers[1:], new_layers[1:]):
        wn[...] = wo
        bn[...] = bo
    notes = weights[..., n_weights(arch):]
    if notes.shape[-1]:
        out = np.concatenate([out, notes], axis=-1)
    return out, new_arch


def _notes_lengths(arch: dict) -> set[int]:
    """Every length of track notes a saved vector can carry: none, or the notes of the first
    tracks in order (a brain saved before a track was added holds fewer than there are now)."""
    out = {0}
    for layout in (notes_layout(), arch.get("notes") or []):
        total = 0
        for _, corners, _ in layout:
            total += int(corners) * NOTE_FIELDS
            out.add(total)
    return out


def fit_senses(vector: np.ndarray, arch: dict) -> np.ndarray:
    """A saved brain rewired to `arch`'s inputs, whichever it was saved with: senses added or
    taken away as `arch` says (a training partner joining a learner's races)."""
    vector = np.asarray(vector, dtype=np.float64)
    want = bool(arch.get("senses"))
    for has in (want, not want):                 # as the learner's first: the lengths never clash there
        given = dict(arch, inputs=INPUT_VERSION)
        given.pop("senses", None)
        if has:
            given["senses"] = True
        if vector.shape[-1] - n_weights(given) in _notes_lengths(arch):
            return set_senses(vector, given, want)[0]
    older = {k: v for k, v in arch.items() if k != "senses"}        # an older input version: without
    if stored_version(vector.shape[-1], older) is not None:
        return set_senses(*align(vector, older), want)[0]
    return vector


def notes_layout() -> list:
    """[[track key, corners, track fingerprint], ...] for every track, in a fixed order."""
    if not _LAYOUT:
        from sim.track import Track
        # The first five tracks keep their places; newer tracks go after them, so an
        # older brain's notes (padded with zeros at the end) still line up.
        # Later tracks keep the order they were added in ("hatch" sorts before
        # "national", but National came first and brains carry its notes; Monza came third,
        # National 2x fourth).
        first = ["esses", "grandprix", "oval", "speedway", "technical", "national", "hatch", "monza", "national2x"]
        keys = [k for k in first if k in Track.available()] + sorted(set(Track.available()) - set(first))
        for key in keys:
            track = Track.load(key)
            _LAYOUT.append([key, track.corners()["count"], track.fingerprint()])
    return [list(x) for x in _LAYOUT]


def with_notes(arch: dict) -> dict:
    """The arch with track notes for every track (kept if it has them already)."""
    return arch if arch.get("notes") else dict(arch, notes=notes_layout())


USE_REFERENCE = True       # drivers see the reference notes of the track's fastest lap


def track_reference(track, params):
    """Reference notes for a car on `track` (from ai.telemetry), or None."""
    if not USE_REFERENCE:
        return None
    from . import telemetry
    return telemetry.reference(track, params)


def arch_for_vector(weights, arch: dict) -> dict:
    """The arch that fits a saved vector: with notes if it is longer than the network, with the
    extra senses if its length says it has them."""
    length = np.shape(weights)[-1]
    if not arch.get("senses") and length - n_weights(arch) not in _notes_lengths(arch):
        for v in INPUT_VERSIONS:
            sensing = dict(arch, inputs=v, senses=True)
            if v == INPUT_VERSION and length - n_weights(sensing) in _notes_lengths(sensing):
                arch = sensing
                break
    return with_notes(arch) if length > n_weights(arch) and not arch.get("notes") else arch


def notes_size(arch: dict) -> int:
    return sum(int(c) * NOTE_FIELDS for _, c, _ in arch.get("notes") or [])


def genome_size(arch: dict) -> int:
    """Network weights plus track notes: the length of one driver's vector."""
    return n_weights(arch) + notes_size(arch)


def fit_genomes(pop: np.ndarray, arch: dict) -> np.ndarray:
    """Vectors made for a brain without notes get zero notes (they drive as before)."""
    pop = np.asarray(pop, dtype=np.float64)
    size = genome_size(arch)
    if pop.shape[-1] < size:
        pad = np.zeros(pop.shape[:-1] + (size - pop.shape[-1],))
        return np.concatenate([pop, pad], axis=-1)
    return pop[..., :size]


def notes_for(weights: np.ndarray, arch: dict, track) -> np.ndarray | None:
    """One driver's notes for `track` as (corners, 3), or None (no notes, or
    the track has changed since they were made)."""
    k = n_weights(arch)
    for key, count, print_ in arch.get("notes") or []:
        size = int(count) * NOTE_FIELDS
        if key == track.key:
            if print_ != track.fingerprint() or len(weights) < k + size or count != track.corners()["count"]:
                return None
            return np.clip(np.asarray(weights[k:k + size], dtype=np.float64).reshape(int(count), NOTE_FIELDS),
                           -1.0, 1.0)
        k += size
    return None


def notes_mask(arch: dict, tracks) -> np.ndarray:
    """True for the parts of a vector that are notes of tracks NOT in `tracks`
    (kept as they are while those tracks are not being trained)."""
    mask = np.zeros(genome_size(arch), dtype=bool)
    k = n_weights(arch)
    for key, count, _ in arch.get("notes") or []:
        size = int(count) * NOTE_FIELDS
        if key not in tracks:
            mask[k:k + size] = True
        k += size
    return mask


def n_weights(arch: dict) -> int:
    sizes = layer_sizes(arch)
    return sum(o * i + o for i, o in zip(sizes[:-1], sizes[1:]))


def describe(arch: dict) -> str:
    hidden = " x ".join(str(h) for h in arch["hidden"])
    mem = f", memory {arch['memory']}" if arch.get("memory") else ""
    return f"{hidden} hidden{mem} ({n_weights(arch)} weights)"


def unpack(weights: np.ndarray, arch: dict) -> list[tuple]:
    """Flat weight vectors (..., n) -> [(W (..., out, in), b (..., out)), ...]."""
    sizes = layer_sizes(arch)
    lead = weights.shape[:-1]
    layers, k = [], 0
    for i, o in zip(sizes[:-1], sizes[1:]):
        w = weights[..., k:k + o * i].reshape(lead + (o, i))
        k += o * i
        b = weights[..., k:k + o]
        k += o
        layers.append((w, b))
    return layers


def random_weights(rng: np.random.Generator, count: int, arch: dict) -> np.ndarray:
    """Random drivers, scaled so every layer starts in tanh's useful range,
    with a bias toward pressing the throttle so generation 1 moves."""
    sizes = layer_sizes(arch)
    parts = []
    for i, o in zip(sizes[:-1], sizes[1:]):
        parts.append(rng.normal(0.0, 2.0 / math.sqrt(i), (count, o * i)))
        parts.append(rng.normal(0.0, 0.2, (count, o)))
    weights = np.concatenate(parts, axis=1)
    weights[:, n_weights(arch) - (sizes[-1] - 1)] += 0.8   # throttle output bias
    return weights


class Population:
    """Many different networks run at once: one row of weights per driver.
    Keeps each driver's memory between decisions."""

    def __init__(self, weights: np.ndarray, arch: dict):
        weights, arch = upgrade(np.asarray(weights, dtype=np.float64), arch)
        self.arch = arch
        self.memory_size = int(arch.get("memory", 0))
        self.layers = unpack(weights, arch)
        self.memory = np.zeros((len(weights), self.memory_size))

    def act(self, obs: np.ndarray) -> np.ndarray:
        """obs (P, N_INPUTS) -> (P, 2) controls in -1..1."""
        x = np.concatenate([obs, self.memory], axis=1) if self.memory_size else obs
        for w, b in self.layers:
            x = np.tanh(np.einsum("poi,pi->po", w, x) + b)
        if self.memory_size:
            self.memory = x[:, N_CONTROLS:]
        return x[:, :N_CONTROLS]


class Brain:
    """One network applied to a batch of cars (e.g. the same rival in many
    simultaneous test races).  Each car keeps its own memory."""

    def __init__(self, weights: np.ndarray, arch: dict, batch: int = 1):
        weights, arch = upgrade(np.asarray(weights, dtype=np.float64), arch)
        self.arch = arch
        self.memory_size = int(arch.get("memory", 0))
        self.layers = unpack(weights, arch)
        self.memory = np.zeros((batch, self.memory_size))

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = np.concatenate([obs, self.memory], axis=1) if self.memory_size else obs
        for w, b in self.layers:
            x = np.tanh(x @ w.T + b)
        if self.memory_size:
            self.memory = x[:, N_CONTROLS:]
        return x[:, :N_CONTROLS]


def to_controls(steer: float, pedal: float) -> Controls:
    if pedal >= 0.0:
        return Controls(steer, pedal, 0.0)
    return Controls(steer, 0.0, -pedal)


class NeuralDriver(Driver):
    """A trained network driving one car through the normal Driver interface."""

    def __init__(self, weights: np.ndarray, arch: dict, label: str = "Evolved"):
        self.weights, self.arch = upgrade(np.asarray(weights, dtype=np.float64), arch)
        self.label = label
        self.reset(None, 0)

    def reset(self, world, car_index: int) -> None:
        from .hands import Hands, effective
        self.brain = Brain(self.weights, self.arch)
        self.held = Controls()
        self.target = (0.0, 0.0)
        self.hands = Hands(OWN_HANDS, effective(self.arch))       # its own, or forced on by the global switch
        if world is not None:
            car = world.cars[car_index]
            car.notes = notes_for(self.weights, self.arch, world.track)
            car.reference = track_reference(world.track, car.params)

    def act(self, world, car_index: int) -> Controls:
        if world.tick % DECISION_TICKS == 0:
            seen = self.hands.see(observe(world, car_index, bool(self.arch.get("senses"))),
                                  DECISION_TICKS)                              # late, with reaction delay on
            out = self.brain.act(np.array([seen]))[0]
            self.target = (float(out[0]), float(out[1]))
            self.held = to_controls(*self.target)
        if self.hands.s:                       # input limits: the hands move toward the target every tick
            return to_controls(*self.hands.move(*self.target))
        return self.held
