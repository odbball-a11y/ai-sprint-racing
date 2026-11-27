"""Game options: physics elements and AI "hands" the player can switch on and
off (game Options screen).

Every brain was trained with the physics as it is by default: tyre scrub,
the friction circle, front/rear grip and weight transfer ON; brake lock-up,
dirty air, tyre wear and human-like hands OFF (a driver brought up with its own hands or a no-ABS
car, e.g. Handy Hal, keeps them whatever is set here).  DEFAULTS is
therefore what the original cars need to drive well; ai/options_data.json
(written by options_ablation.py) says what each driver loses when one is
changed.

Options only apply where something switches them on (the game does, at
start-up); tests and tools run the default physics, and training runs the
physics its round was set up with (`training_physics`, stored on the racer's
version as "physics"; ai/evolve.py applies it with `using`).  A
World takes a snapshot when it is built (sim/world.py), and replays are
built with options suspended and record the physics each car really had.
"""
from __future__ import annotations

import contextlib
import json
import os
from dataclasses import replace
from pathlib import Path

from . import tuning

FILE = Path(__file__).resolve().parent.parent / "config" / "options.json"

# key: (label, default, what it does, physics overrides when it differs from the default)
OPTIONS = {
    "scrub": ("TYRE SCRUB", True,
              "A car sliding sideways loses speed.", {"scrub": 0.0}),
    "friction_circle": ("FRICTION CIRCLE", True,
                        "Braking or full throttle in a corner uses up grip.",
                        {"brake_circle": 0.0, "throttle_circle": 0.0}),
    "two_grip": ("FRONT / REAR GRIP", True,
                 "Separate front and rear grip: understeer, oversteer, yaw inertia.",
                 {"front_limit": 0.0, "yaw_lag": 0.0}),
    "weight_transfer": ("WEIGHT TRANSFER", True,
                        "Braking loads the nose, accelerating the tail.",
                        {"weight_transfer": 0.0, "lateral_transfer": 0.0}),
    "brake_lock": ("BRAKE LOCK-UP (ALL CARS)", False,
                   "No ABS anywhere: brake too hard and the wheels lock.", {}),
    "dirty_air": ("DIRTY AIR", False,
                  "Close behind a car: a tow, but less grip in fast corners.",
                  {"dirty_air": tuning.DIRTY_AIR}),
    "tyre_wear": ("TYRE WEAR", False,
                  "Tyres wear: sliding and hard cornering cost grip later.",
                  {"tyre_wear": tuning.TYRE_WEAR}),
    "fault_damage": ("DAMAGE BY FAULT", False,
                     "Car contact: the car at fault (its nose in, or moving across) takes most of the damage.",
                     {}),
    "input_limits": ("AI INPUT LIMITS", False,
                     "AI steering and pedals move no faster than the player's keys.", {}),
    "reaction_delay": ("AI REACTION DELAY", False,
                       "AI drivers see the world 0.1 s late.", {}),
}
ORDER = list(OPTIONS)
DEFAULTS = {k: v[1] for k, v in OPTIONS.items()}
PHYSICS = ("scrub", "friction_circle", "two_grip", "weight_transfer", "brake_lock", "dirty_air", "tyre_wear")
HANDS = ("input_limits", "reaction_delay")
# Rules of the race rather than car physics: off in every stable unless chosen, stored and
# trained with like the physics switches (the Full Physics stable does not force them).
RULES = ("fault_damage",)

# Tyre levels (user: "a slider for amount tyres wear, and also for the max loss of grip
# when tyres are worn").  They only matter with TYRE WEAR on.  The wear rate scales
# CarParams.tyre_wear (recorded per car, so replays keep it); the grip loss is
# tuning.TYRE_GRIP_LOSS for the whole process (_sync_levels), as car.step reads it.
# key: (label, default, low, high, step, what it does)
LEVELS = {
    "tyre_wear_rate": ("TYRE WEAR RATE", 1.0, 0.25, 4.0, 0.25,
                       "How fast the tyres wear: 1x = about half worn after 100 s of racing, "
                       "2x = worn out by about lap 4 at Speedway."),
    "tyre_grip_loss": ("WORN-TYRE GRIP LOSS", tuning.TYRE_GRIP_LOSS, 0.0, 0.8, 0.02,
                       "Grip lost on fully worn tyres. 12% costs about 0.2 s a lap; 50% about 7 s, "
                       "when saving tyres starts to pay."),
    # (user: "degradation exponential, not linear ... we want them to reduce the sliding")
    "tyre_grip_curve": ("GRIP CURVE", tuning.TYRE_GRIP_CURVE, 1.0, 4.0, 0.5,
                        "How the grip goes as the tyres wear: 1 = steadily (as trained); 3 = a cliff, "
                        "little loss until about 60% worn, then steep."),
    "tyre_slide_wear": ("WEAR FROM SLIDING", 1.0, 1.0, 3.0, 0.25,
                        "How much of the wear comes from sliding: 1x as trained (rolling and cornering "
                        "wear the tyres too); 2x = sliding wears 6 times as much as just driving."),
}
# The tyre-saving setup measured with the scripted car (Speedway, 10 laps): smooth driving
# that keeps the tyres above the cliff is fastest (142 s, 27% tyre left), sliding is slow.
TYRE_SAVING = {"tyre_wear": True, "tyre_wear_rate": 1.5, "tyre_grip_loss": 0.7, "tyre_grip_curve": 3.0,
               "tyre_slide_wear": 2.0}


def slide_work(s: float) -> tuple[float, float, float]:
    """(rolling, cornering, sliding) wear weights for the WEAR FROM SLIDING setting: 1 = as
    trained (0.3, 1.0, 3.0); 2 = (0.1, 0.7, 6.0), the measured tyre-saving model."""
    s = float(s)
    if s == 1.0:
        return 0.3, 1.0, 3.0
    return 0.3 / (1.0 + 2.0 * (s - 1.0)), max(0.4, 1.0 - 0.3 * (s - 1.0)), 3.0 * s
LEVEL_KEYS = tuple(LEVELS)
DEFAULTS.update({k: v[1] for k, v in LEVELS.items()})
_BASE_GRIP_LOSS = tuning.TYRE_GRIP_LOSS

SETTINGS = dict(DEFAULTS)
ACTIVE = False            # False: everything runs the default physics whatever SETTINGS says
# A whole run under these physics switches, e.g. full_physics_pipeline.py: a JSON
# object of PHYSICS keys, read when this module is imported, so every worker
# process a run starts (training, Academy, Scouting, placement) inherits it.
ENV = "NARMING_PHYSICS"


def label(key: str) -> str:
    return OPTIONS[key][0]


def help_text(key: str) -> str:
    return OPTIONS[key][2]


def changed(settings: dict | None = None) -> list[str]:
    """Options that differ from what the original cars were trained with."""
    s = SETTINGS if settings is None else settings
    return [k for k in ORDER + list(LEVEL_KEYS) if s.get(k, DEFAULTS[k]) != DEFAULTS[k]]


def level_label(key: str, value) -> str:
    """'2x', '50%' or '3 cliff'."""
    v = float(value)
    if key == "tyre_grip_curve":
        return f"{v:g} " + ("steady" if v == 1.0 else "cliff" if v >= 2.5 else "bend")
    return f"{v:g}x" if key in ("tyre_wear_rate", "tyre_slide_wear") else f"{v * 100:.0f}%"


def clamp_level(key: str, value) -> float:
    _, _, low, high, step, _ = LEVELS[key]
    v = min(high, max(low, float(value)))
    return round(round(v / step) * step, 4)


def normalise(physics: dict | None) -> dict:
    """Physics settings as stored (switches true/false, tyre levels numbers); unknown keys dropped."""
    out = {}
    for k, v in (physics or {}).items():
        if k in PHYSICS or k in RULES:
            out[k] = bool(v)
        elif k in LEVELS:
            try:
                out[k] = clamp_level(k, v)
            except (TypeError, ValueError):
                pass
    return out


def current() -> dict | None:
    """What a World built now should use: the settings, or None (defaults)."""
    if not ACTIVE or not changed():
        return None
    return dict(SETTINGS)


def apply(params, settings: dict | None):
    """These car parameters under `settings` (None: unchanged)."""
    if not settings:
        return params
    over = {}
    for key in PHYSICS:
        on = settings.get(key, DEFAULTS[key])
        if on == DEFAULTS[key]:
            continue
        if key == "brake_lock":
            if on and params.lock_ratio <= 0.0:
                over["lock_ratio"] = tuning.LOCK_RATIO
        else:
            over.update(OPTIONS[key][3])
    if "tyre_wear" in over:                        # tyre wear on: at the chosen rate
        over["tyre_wear"] = over["tyre_wear"] * float(settings.get("tyre_wear_rate", 1.0))
    return replace(params, **over) if over else params


def training_physics(settings: dict | None = None) -> dict:
    """The physics switches in `settings` (default: the game's options) that
    differ from the defaults: what a round of training set up "as my options"
    trains under ({} = the standard physics every brain was trained with)."""
    s = SETTINGS if settings is None else settings
    out = {k: bool(s[k]) for k in PHYSICS + RULES if s.get(k, DEFAULTS[k]) != DEFAULTS[k]}
    if out.get("tyre_wear"):                       # its levels, when not the standard ones
        out.update({k: float(s[k]) for k in LEVEL_KEYS if s.get(k, DEFAULTS[k]) != DEFAULTS[k]})
    return out


def training_hands(settings: dict | None = None) -> dict | None:
    """The AI-hands switches in `settings` as a racer's own hands
    (racer.json "hands", ai/hands.py), or None when both are off."""
    s = SETTINGS if settings is None else settings
    limits, delay = bool(s.get("input_limits")), bool(s.get("reaction_delay"))
    if not (limits or delay):
        return None
    from ai import hands
    return {"limits": limits, "delay": hands.DEFAULTS["delay"] if delay else 0.0}


def describe(physics: dict | None, hands: dict | None = None) -> str:
    """'standard' or what differs, e.g. 'dirty air on, tyre wear on, AI input limits'."""
    parts = [f"{label(k).split(' (')[0].lower()} {'on' if v else 'off'}" for k, v in (physics or {}).items()
             if k in OPTIONS]
    parts += [f"{LEVELS[k][0].lower()} {level_label(k, v)}" for k, v in (physics or {}).items() if k in LEVELS]
    if hands:
        parts += (["AI input limits"] if hands.get("limits") else []) + (["AI reaction delay"] if hands.get("delay") else [])
    return ", ".join(parts) if parts else "standard"


def _sync_levels() -> None:
    """The tyre model the physics uses (tuning.TYRE_GRIP_LOSS, TYRE_GRIP_CURVE, TYRE_WORK_*): the
    settings while options are active, else the standard ones every brain was trained with."""
    get = (lambda k: float(SETTINGS.get(k, DEFAULTS[k]))) if ACTIVE else (lambda k: float(DEFAULTS[k]))
    tuning.TYRE_GRIP_LOSS = get("tyre_grip_loss") if ACTIVE else _BASE_GRIP_LOSS
    tuning.TYRE_GRIP_CURVE = get("tyre_grip_curve")
    tuning.TYRE_WORK_BASE, tuning.TYRE_WORK_FRONT, tuning.TYRE_WORK_SLIDE = slide_work(get("tyre_slide_wear"))


def apply_hands() -> None:
    """Point the AI hands switch (ai/hands.py) and the tyre grip loss at the settings."""
    _sync_levels()
    from ai import hands
    limits = bool(ACTIVE and SETTINGS["input_limits"])
    delay = bool(ACTIVE and SETTINGS["reaction_delay"])
    hands.configure(on=limits or delay, limits=limits, delay=hands.DEFAULTS["delay"] if delay else 0.0)


# Forced settings (the Full Physics stable, ai/stable.py PROFILES): every physics switch on
# while that stable is in use.  They cannot be changed meanwhile, and `save` keeps the
# player's own values for them, so the classic stable gets its options back.
# The Full Physics stable's tyres, fixed (user: "in the Stable full physics, its all options on and tyre
# wear 1, worn grip 40%, 3 cliff, skids 3x.  Always.  Born like it, train like it, race like it").
FULL_LEVELS = {"tyre_wear_rate": 1.0, "tyre_grip_loss": 0.4, "tyre_grip_curve": 3.0, "tyre_slide_wear": 3.0}
# Every switch on, including AI input limits and the reaction delay (user: "all cars should train with all
# FULL physics, hands and delay"), and those tyre levels.
FULL_PHYSICS = dict({k: True for k in PHYSICS + HANDS}, **FULL_LEVELS)
FORCED: dict = {}
_OWN: dict = {}
_WAS_ACTIVE = None


def force(values: dict | None) -> None:
    """Force `values`, and the options on (None / {}: stop forcing; the player's own values,
    and whether options were on, come back)."""
    global ACTIVE, _WAS_ACTIVE
    for k, v in _OWN.items():
        SETTINGS[k] = v
    _OWN.clear()
    FORCED.clear()
    if _WAS_ACTIVE is not None:
        ACTIVE, _WAS_ACTIVE = _WAS_ACTIVE, None
    if values:
        for k, v in values.items():
            _OWN[k] = SETTINGS.get(k, DEFAULTS[k])
            SETTINGS[k] = v
        FORCED.update(values)
        _WAS_ACTIVE, ACTIVE = ACTIVE, True
    apply_hands()


def set(key: str, value) -> None:  # noqa: A001 - the module's own name for it
    if key in FORCED:                          # locked by the Full Physics stable
        return
    SETTINGS[key] = clamp_level(key, value) if key in LEVELS else bool(value)
    apply_hands()


def reset() -> None:
    SETTINGS.clear()
    SETTINGS.update(DEFAULTS)
    apply_hands()


def activate(path: Path | None = None) -> None:
    """The game: load the saved options and use them."""
    global ACTIVE
    ACTIVE = True
    path = path or FILE
    forced = dict(FORCED)
    force(None)
    ACTIVE = True
    try:
        saved = json.loads(Path(path).read_text())
        for k in ORDER:
            if isinstance(saved.get(k), bool):
                SETTINGS[k] = saved[k]
        for k in LEVEL_KEYS:
            if isinstance(saved.get(k), (int, float)) and not isinstance(saved.get(k), bool):
                SETTINGS[k] = clamp_level(k, saved[k])
    except (OSError, ValueError):
        pass
    force(forced)


def save(path: Path | None = None) -> None:
    path = Path(path or FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(SETTINGS, **_OWN), indent=1))      # the player's own, not forced ones


@contextlib.contextmanager
def suspended():
    """Default physics and no forced hands inside (replays)."""
    global ACTIVE
    was = ACTIVE
    ACTIVE = False
    apply_hands()
    try:
        yield
    finally:
        ACTIVE = was
        apply_hands()


@contextlib.contextmanager
def using(settings: dict):
    """These settings, active, inside (experiments such as options_ablation.py)."""
    global ACTIVE
    was, old = ACTIVE, dict(SETTINGS)
    ACTIVE = True
    SETTINGS.update(settings)
    apply_hands()
    try:
        yield
    finally:
        ACTIVE = was
        SETTINGS.clear()
        SETTINGS.update(old)
        apply_hands()


def from_env() -> dict:
    """The physics switches in the NARMING_PHYSICS environment variable ({} if none)."""
    try:
        raw = json.loads(os.environ.get(ENV) or "{}")
    except ValueError:
        return {}
    return normalise(raw) if isinstance(raw, dict) else {}


def _start_from_env() -> None:
    global ACTIVE
    physics = from_env()
    if physics:
        SETTINGS.update(physics)
        ACTIVE = True
        _sync_levels()


_start_from_env()
