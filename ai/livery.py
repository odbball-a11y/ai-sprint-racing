"""Racer liveries: a colour, a trim and a number that make each AI racer
easy to recognise on track.

A livery is plain data, stored with the racer (no pygame here):

    {"colour": "red", "trim": "stripe", "trim_colour": "white", "number": 13}

The game assigns it when a racer is created, and a bred foal gets a family
look: its own body colour, its sire's colour as trim colour and its dam's
trim style.  Dangerous Dave is always red and Careful Keith always green.

Every car also has a helmet colour (user: tell apart cars of the same colour):
a livery's own "helmet", else one picked from its number.  In a race `resolve`
gives every car a different helmet when it can, so six copies of the same
racer (Race Academy) wear six different helmets.
"""
from __future__ import annotations

PALETTE = {
    "red": (236, 52, 60), "green": (60, 200, 100), "blue": (48, 140, 255), "yellow": (255, 214, 10),
    "orange": (255, 140, 30), "purple": (170, 90, 255), "pink": (255, 105, 190), "cyan": (40, 215, 225),
    "white": (240, 240, 245), "lime": (200, 235, 50),
}
DARK = (28, 28, 40)
# Red and green belong to the house rivals Dangerous Dave and Careful Keith.
RESERVED = ("red", "green")
ORDER = [c for c in PALETTE if c not in RESERVED]
TRIMS = ("stripe", "twin", "nose", "wing", "band")
LIGHT_BODIES = ("white", "yellow", "cyan", "lime", "orange", "pink")
# Colours of the four standard slots, for cars with no livery (human, scripted).
SLOT_COLOURS = ("red", "blue", "yellow", "green", "purple", "cyan")
FIRST_NUMBER = 10
# Helmet colours: bright and far apart, so they read on any body at a glance.
HELMETS = {
    "white": (246, 246, 246), "yellow": (255, 221, 0), "orange": (255, 128, 0), "magenta": (255, 40, 200),
    "sky": (90, 200, 255), "lime": (150, 255, 60), "black": (24, 24, 28), "red": (240, 30, 40),
    "violet": (150, 80, 255), "teal": (0, 190, 160),
}
HELMET_ORDER = list(HELMETS)


def helmet_of(livery: dict | None) -> str:
    """A livery's helmet colour name: its own, else one picked from its number."""
    if not livery:
        return "white"
    if livery.get("helmet") in HELMETS:
        return livery["helmet"]
    n = livery.get("number")
    return HELMET_ORDER[(n * 7 + 3) % len(HELMET_ORDER)] if isinstance(n, int) else "white"


def helmet_rgb(livery: dict | None) -> tuple:
    return HELMETS[helmet_of(livery)]


def rgb(name: str) -> tuple:
    return PALETTE.get(name, DARK)


def trim_rgb(livery: dict) -> tuple:
    return PALETTE.get(livery.get("trim_colour", "white"), DARK if livery.get("trim_colour") == "dark" else
                       (250, 250, 250))


def _default_trim_colour(body: str) -> str:
    return "dark" if body in LIGHT_BODIES else "white"


def _free_number(taken: list[dict]) -> int:
    used = {t.get("number") for t in taken}
    n = FIRST_NUMBER
    while n in used or n in (5, 13):          # Keith's and Dave's numbers
        n += 1
    return n


def _free_colour(taken: list[dict]) -> str:
    """The first colour nobody has; if all are taken, the least used."""
    count = {c: 0 for c in ORDER}
    for t in taken:
        if t.get("colour") in count:
            count[t["colour"]] += 1
    return min(ORDER, key=lambda c: (count[c], ORDER.index(c)))


def assign(taken: list[dict]) -> dict:
    """A livery for a new racer, different from `taken` (the liveries of the
    racers and house rivals already about)."""
    colour = _free_colour(taken)
    return {"colour": colour, "trim": TRIMS[len(taken) % len(TRIMS)],
            "trim_colour": _default_trim_colour(colour), "number": _free_number(taken)}


def inherit(sire: dict, dam: dict, taken: list[dict]) -> dict:
    """A foal's family look: its own free body colour, its sire's colour as
    trim colour and its dam's trim style."""
    colour = _free_colour(taken)
    trim_colour = sire["colour"] if sire["colour"] != colour else _default_trim_colour(colour)
    return {"colour": colour, "trim": dam.get("trim", TRIMS[0]), "trim_colour": trim_colour,
            "number": _free_number(taken)}


def resolve(drivers: list, slots: list[int]) -> list[dict]:
    """The livery shown for each car of a race: a driver's own (`driver.livery`),
    or its slot's standard colour.  Cars with no livery never take a colour
    a liveried car has: they get the next free one instead."""
    out = []
    used = {getattr(d, "livery", None)["colour"] for d in drivers if getattr(d, "livery", None)}
    for i, driver in enumerate(drivers):
        own = getattr(driver, "livery", None)
        if own:
            out.append(dict(own))
            continue
        colour = SLOT_COLOURS[slots[i] % len(SLOT_COLOURS)]
        if colour in used:                     # (a field of 11+ runs out: colours repeat, trims differ)
            colour = next((c for c in PALETTE if c not in used), colour)
        used.add(colour)
        trim = TRIMS[slots[i] // len(SLOT_COLOURS) % len(TRIMS)]       # the first six: stripe
        trim_colour = "white" if slots[i] < len(SLOT_COLOURS) else _default_trim_colour(colour)
        out.append({"colour": colour, "trim": trim, "trim_colour": trim_colour, "number": slots[i] + 1})
    return spread_helmets(out)


def spread_helmets(liveries: list[dict]) -> list[dict]:
    """Every car of a race a different helmet colour where it can be: each keeps
    its own unless a car before it already wears it, then takes the next free one
    (with more cars than helmet colours, only cars that look alike are kept apart)."""
    worn: list[tuple] = []
    for look in liveries:
        own = helmet_of(look)
        clash = [h for h, body in worn if len(worn) < len(HELMETS) or body == look.get("colour")]
        if own in clash:
            start = HELMET_ORDER.index(own)
            own = next((HELMET_ORDER[(start + j) % len(HELMET_ORDER)] for j in range(1, len(HELMET_ORDER))
                        if HELMET_ORDER[(start + j) % len(HELMET_ORDER)] not in clash), own)
        look["helmet"] = own
        worn.append((own, look.get("colour")))
    return liveries
