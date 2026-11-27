"""MY TRAINING PLAN: the Training Menu's settings (main menu TRAINING MENU,
game/rewards_screen.py), used ONLY by an upskill in the MY TRAINING PLAN style
(stable.upskill(..., plan=snapshot())).  Championship training, Track School,
Race Academy, YOUR CHOICE and FIX WEAKNESSES keep their own settings: nothing
here changes them (user: "this menu screen is to train a car generally").

A plan says what the car trains on (track, race length, field size, opponents,
solo driving share) and how it is scored, on one of two reward pages:

  "pace"    SECONDS FOR EVERYTHING (evolve.pace_parts): every reward is a number
            of seconds, plus a multiplier on the pace term itself.
  "sliders" AGGRESSION + CAUTION (evolve.race_score, the stable's points scoring)
            at a base personality (or the car's own), with the passing rewards,
            each term times a multiplier.

Saved in config/training_plan.json; a round keeps a copy of the plan it used
(racer version "plan").
"""
from __future__ import annotations

import json
from pathlib import Path

FILE = Path(__file__).resolve().parent.parent / "config" / "training_plan.json"

# (key, label, default, low, high, step, unit, guidance)
ITEMS = {
    "pace": [
        ("pace", "PACE", 1.0, 0.0, 2.0, 0.1, "x",
         "How much raw speed counts: the seconds a car is ahead of (or behind) the scripted car's lap pace "
         "over the race. Higher: speed matters most, cars push harder and take more risks. Lower: racecraft "
         "and staying clean matter more, but too low and slow-and-safe can win."),
        ("clean_pass", "CLEAN PASS", 1.5, 0.0, 5.0, 0.25, "s",
         "Seconds earned for each clean pass (no contact, the place kept, past a moving car). Higher: cars "
         "learn to attack and get past slower cars instead of sitting behind them. Too high: they may force "
         "moves to collect the reward."),
        ("place", "FINISHING PLACE", 1.0, 0.0, 5.0, 0.25, "s",
         "Seconds for finishing position: the winner gets all of it, last gets none, places between share "
         "it evenly. Higher: beating the other cars matters more than just lapping fast."),
        ("wall", "WALL HIT", 1.0, 0.0, 5.0, 0.25, "s",
         "Seconds lost per barrier hit. Higher: cars keep away from the walls and brake earlier into "
         "corners. Lower: they use every inch of the track and risk brushing the barriers."),
        ("fault", "COLLISION CAUSED", 2.0, 0.0, 10.0, 0.5, "s",
         "Seconds lost for each collision the car causes (it ran into another car). Higher: cleaner, more "
         "patient overtaking and more space left. Too high: cars become timid in traffic."),
        ("damage", "DAMAGE", 10.0, 0.0, 30.0, 1.0, "s",
         "Seconds lost per unit of damage (1 = wrecked), on top of what damage costs on the clock. Higher: "
         "cars protect the car, avoiding contact and walls. Lower: they shrug off knocks."),
        ("dnf", "WRECKED (DNF)", 30.0, 0.0, 60.0, 5.0, "s",
         "Extra seconds lost for wrecking the car completely. Higher: any risk of a race-ending crash is "
         "avoided. Lower: big risks become worth taking."),
        ("offtrack", "OFF TRACK", 0.5, 0.0, 3.0, 0.25, "s/s",
         "Seconds lost per second spent off the tarmac. Higher: cars stay on the road and never cut corners. "
         "Lower: running wide costs little."),
        ("smooth", "SMOOTH DRIVING", 1.0, 0.0, 5.0, 0.25, "s",
         "Seconds lost for jerky driving: big jumps in steering and throttle from one moment to the next "
         "(sliding too, alone on track). Higher: smoother, tidier inputs and a better smoothness rating. "
         "Too high: cars become reluctant to correct a slide."),
        ("tyre_care", "PROTECT TYRES", 1.0, 0.0, 4.0, 0.25, "x",
         "How much the tyre wear a car uses counts against it (only with tyre wear on in the options). At 1 it "
         "is a tie-breaker: speed always comes first, and between equally quick ways round the one that skids "
         "less and keeps its tyres wins. Higher: tyres matter more. Too high: cars may slow down to save them. "
         "0: tyres not considered."),
    ],
    "sliders": [
        ("place", "FINISHING PLACE", 1.0, 0.0, 3.0, 0.1, "x",
         "Points for finishing position (3, 2, 1 ... 0 at the defaults, shifted by each car's sliders). "
         "Higher: results matter most, cars race for places. Lower: distance and clean driving matter more."),
        ("laps", "DISTANCE", 1.0, 0.0, 3.0, 0.1, "x",
         "Points per lap covered: the reward for simply going fast and keeping going. Higher: pace over "
         "everything. Lower: places and passes matter more than speed."),
        ("clean_pass", "CLEAN PASS", 1.0, 0.0, 3.0, 0.1, "x",
         "Points for each clean pass (more for aggressive cars). Higher: cars learn to attack and get by. "
         "Too high: forced moves."),
        ("reach", "CATCHING CARS", 1.0, 0.0, 3.0, 0.1, "x",
         "Points for closing right up behind a car: the first step towards a pass. Higher: cars chase the "
         "car ahead. Too high: they sit on its bumper without passing."),
        ("overtake", "ANY PASS", 1.0, 0.0, 3.0, 0.1, "x",
         "Points for every pass, clean or not (aggressive cars only). Not used by cars on the passing rewards "
         "(Race Academy cars and racers with passing rewards), which earn CLEAN PASS instead, so it shows 0 here. "
         "Higher: bolder overtaking, contact included."),
        ("passed", "BEING PASSED", 1.0, 0.0, 3.0, 0.1, "x",
         "Points lost each time the car is overtaken (aggressive cars only). Higher: cars defend their "
         "position harder."),
        ("damage", "DAMAGE", 1.0, 0.0, 3.0, 0.1, "x",
         "Points lost for damage (more for cautious cars). Higher: cars protect the car and avoid contact. "
         "Lower: they race through knocks."),
        ("fault", "COLLISION CAUSED", 1.0, 0.0, 3.0, 0.1, "x",
         "Points lost for each collision the car causes. Higher: cleaner, more patient racing. Too high: "
         "timid in traffic."),
        ("walls", "WALL HIT", 1.0, 0.0, 3.0, 0.1, "x",
         "Points lost per barrier hit. Higher: more margin from the walls, earlier braking."),
        ("attack_contact", "TOUCH WHILE ATTACKING", 1.0, 0.0, 3.0, 0.1, "x",
         "Points lost for touching a car while trying to pass it (racers on strict passing rewards only). "
         "Higher: passes must be completely clean."),
        ("tyre_care", "PROTECT TYRES", 1.0, 0.0, 4.0, 0.25, "x",
         "How much the tyre wear a car uses counts against it (only with tyre wear on in the options). At 1 it "
         "is a tie-breaker: speed always comes first, and between equally quick ways round the one that skids "
         "less and keeps its tyres wins. Higher: tyres matter more. Too high: cars may slow down to save them. "
         "0: tyres not considered."),
    ],
}
MODES = {"pace": "SECONDS FOR EVERYTHING", "sliders": "AGGRESSION + CAUTION"}
USED_BY = {
    "pace": "Every reward and cost in seconds. Used only by upskills in the MY TRAINING PLAN style.",
    "sliders": "The stable's points scoring at a base personality (or the car's own). MY TRAINING PLAN only.",
}

SETTINGS: dict = {mode: {key: default for key, _, default, *_ in items} for mode, items in ITEMS.items()}

# The A+C page's base personality (user: "a slider for A that sets all rewards to where
# being a 1 would be, and .9 etc, same for caution, then we have the base and can tinker"):
# None = the car's own slider; 0..1 = the car is scored as if its slider were this; the
# multipliers sit on top.
BASE: dict = {"aggression": None, "caution": None}
BASE_HELP = {
    "aggression": "Sets the whole points scoring as if the car had this AGGRESSION (1 = Dangerous Dave's "
                  "upbringing: places and passes are everything, damage is cheap; 0 = none of that). THE CAR'S "
                  "OWN uses its own slider. The multipliers below then adjust this base.",
    "caution": "Sets the whole points scoring as if the car had this CAUTION (1 = Careful Keith's upbringing: "
               "bring the car home in one piece, contact costs a lot; 0 = none of that). THE CAR'S OWN uses "
               "its own slider. The multipliers below then adjust this base.",
}

# What the car trains on.
TRACK_KEYS = ["oval", "speedway", "esses", "technical", "grandprix"]
DEFAULT_PLAN = {"scoring": "pace", "focus": None, "laps": 3, "field": 4, "solo_share": 0.5,
                "partners": ["scripted", "self"]}
PLAN: dict = dict(DEFAULT_PLAN, partners=list(DEFAULT_PLAN["partners"]))
LAPS = (1, 20)
FIELD = (2, 6)
SOLO = (0.0, 0.8)
STANDARD_LAPS = 3          # stable training races last about 3 laps (graduate race_seconds)
PLAN_HELP = {
    "focus": "ALL TRACKS makes an all-rounder. One track, for the same generations, makes a specialist on it "
             "(it gets all five tracks' races on that one).",
    "laps": "How long each training race is. Longer races teach tyre wear, pace over a stint and racing in "
            "traffic for longer, but each generation takes longer (shown here against the usual 3 laps).",
    "field": "Cars in each training race, including this one. More cars: more traffic, more passing and "
             "defending to learn, more contact to avoid. Fewer: cleaner air, more about pace.",
    "solo_share": "How much of the training score comes from lapping alone (pure pace, smooth driving, no "
                  "traffic); the rest comes from the races. Higher: faster and smoother alone. Lower: more "
                  "racecraft. The usual is 50%.",
    "scoring": "Which reward page scores the training: SECONDS FOR EVERYTHING (every reward and cost in seconds) "
               "or AGGRESSION + CAUTION (the stable's points scoring, with its base and multipliers). Both pages "
               "keep their settings; only the chosen one is used.",
    "scripted": "Race the scripted cars: steady, predictable opponents at a known pace.",
    "self": "Race copies of itself (its own best so far): opponents exactly as good as it is, that get better "
            "as it does. Stable racers can be ticked as opponents too, on the upskill screen.",
}


def personality(aggression: float, caution: float) -> tuple[float, float]:
    """A car's sliders as plan A+C scoring uses them: the base if one is set, else its own."""
    a, c = BASE["aggression"], BASE["caution"]
    return (aggression if a is None else a, caution if c is None else c)


def defaults() -> dict:
    return {mode: {key: default for key, _, default, *_ in items} for mode, items in ITEMS.items()}


def item(mode: str, key: str) -> tuple:
    return next(i for i in ITEMS[mode] if i[0] == key)


def load(path: Path | None = None) -> dict:
    """The saved training plan (missing or bad values: the defaults)."""
    out = defaults()
    try:
        saved = json.loads(Path(path or FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    base = saved.get("base") or {}
    for key in BASE:
        v = base.get(key)
        BASE[key] = min(1.0, max(0.0, float(v))) if isinstance(v, (int, float)) else None
    for mode, values in out.items():
        for key in values:
            v = (saved.get(mode) or {}).get(key)
            if isinstance(v, (int, float)):
                _, _, _, low, high, *_ = item(mode, key)
                values[key] = min(high, max(low, float(v)))
    for mode in SETTINGS:
        SETTINGS[mode].update(out[mode])
    PLAN.clear()
    PLAN.update(DEFAULT_PLAN, partners=list(DEFAULT_PLAN["partners"]))
    p = saved.get("plan") or {}
    if p.get("scoring") in MODES:
        PLAN["scoring"] = p["scoring"]
    if p.get("focus") in TRACK_KEYS:
        PLAN["focus"] = p["focus"]
    for key, (low, high) in (("laps", LAPS), ("field", FIELD)):
        if isinstance(p.get(key), int):
            PLAN[key] = min(high, max(low, p[key]))
    if isinstance(p.get("solo_share"), (int, float)):
        PLAN["solo_share"] = round(min(SOLO[1], max(SOLO[0], float(p["solo_share"]))), 2)
    if isinstance(p.get("partners"), list):
        PLAN["partners"] = [k for k in p["partners"] if isinstance(k, str)]
    return snapshot()


def save(path: Path | None = None) -> None:
    path = Path(path or FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot(), indent=1), encoding="utf-8")


def snapshot() -> dict:
    """Everything in the plan, as plain data (kept with a training round)."""
    return {"plan": dict(PLAN, partners=list(PLAN["partners"])), "base": dict(BASE),
            "pace": dict(SETTINGS["pace"]), "sliders": dict(SETTINGS["sliders"])}


def changed(plan: dict | None = None) -> dict:
    """{page: [keys away from the default]}."""
    plan = plan or snapshot()
    base = defaults()
    out = {m: [k for k, v in plan[m].items() if abs(v - base[m][k]) > 1e-9] for m in ("pace", "sliders")}
    out["sliders"] = [k for k in BASE if plan["base"].get(k) is not None] + out["sliders"]
    return out


def reset_page(page: str) -> None:
    if page == "plan":
        PLAN.clear()
        PLAN.update(DEFAULT_PLAN, partners=list(DEFAULT_PLAN["partners"]))
        return
    SETTINGS[page].update(defaults()[page])
    if page == "sliders":
        BASE.update(aggression=None, caution=None)


# ------------------------------------------------------- training under a plan

def race_seconds(laps: int) -> dict:
    """Training race length on every track for `laps` laps at the usual pace."""
    from . import evolve
    return {t: round(evolve.LAP_SECONDS[t] * laps, 1) for t in TRACK_KEYS}


def slowdown(laps: int) -> float:
    """How much longer a generation takes than at the usual race length (roughly)."""
    return laps / STANDARD_LAPS


def race_weights(plan: dict, aggression: float, caution: float, strict: bool = False) -> dict:
    """The scoring for a round trained on `plan` (a `snapshot`), for a car of
    these sliders.  A+C: the points scoring at the base personality (or the
    car's own), with the passing rewards, times the multipliers.  SECONDS: the
    seconds scoring (evolve.pace_parts) with the plan's seconds values."""
    from . import evolve, stable
    if plan["plan"]["scoring"] == "sliders":
        base = plan["base"]
        a = aggression if base.get("aggression") is None else base["aggression"]
        c = caution if base.get("caution") is None else base["caution"]
        w = evolve.with_passing(stable.sliders_to_weights(a, c), a, strict=strict)
        for key, m in plan["sliders"].items():
            if key in w and m != 1.0:
                w[key] = [x * m for x in w[key]] if isinstance(w[key], (list, tuple)) else w[key] * m
        w["tyre_care"] = float(plan["sliders"].get("tyre_care", 1.0))   # PROTECT TYRES (evolve.tyre_care)
        return w
    w = stable.sliders_to_weights(aggression, caution)
    s = plan["pace"]
    w.update(scoring="pace", aggression=aggression, caution=caution, pace_weight=s["pace"],
             pace_costs={k: s[k] for k in evolve.PACE_COSTS}, pace_gains={k: s[k] for k in evolve.PACE_GAINS},
             tyre_care=float(s.get("tyre_care", 1.0)))                     # PROTECT TYRES (evolve.tyre_care)
    return w


def describe(plan: dict) -> list[str]:
    """A few lines saying what a plan trains on and how it is scored."""
    from . import stable
    p = plan["plan"]
    track = "all five tracks" if p["focus"] is None else stable.TRACK_NAMES.get(p["focus"], p["focus"])
    who = {"scripted": "scripted cars", "self": "itself"}
    opponents = ", ".join(who.get(k, "stable racers" if k.startswith("racer:") else k) for k in
                          dict.fromkeys(p["partners"]))
    lines = [f"{track}, {p['laps']}-lap races, {p['field']} cars, solo {p['solo_share']:.0%}",
             f"opponents: {opponents or 'none'}"]
    moved = changed(plan)
    if p["scoring"] == "sliders":
        base = plan["base"]
        parts = [f"{k[0].upper()} {base[k]:.1f}" for k in ("aggression", "caution") if base.get(k) is not None]
        parts += [f"{item('sliders', k)[1].lower()} x{plan['sliders'][k]:g}" for k in moved["sliders"] if k in plan["sliders"]]
        lines.append("scored A+C: " + (", ".join(parts) if parts else "the car's own personality, as usual"))
    else:
        parts = [f"{item('pace', k)[1].lower()} {plan['pace'][k]:g}" for k in moved["pace"]]
        lines.append("scored in SECONDS: " + (", ".join(parts) if parts else "the usual seconds values"))
    return lines
