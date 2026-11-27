"""Choosing the cars of a Race or a Race Academy (user, 27 Nov 2026: "it's a looonnngg
scroll"; built from the mock-ups in mockups/car_picker_*.png).

The filtered list of game/name_picker.py with the cars along the top: a click on a name puts
it in the highlighted car and highlights the next one (on the last car it stays).  It sets the
owner screen's cars directly: closing it keeps them.
"""
from __future__ import annotations

from functools import partial

import pygame

from ai import rating, stable
from sim.driver import driver_types

from .name_picker import EDGE, TAGS, NamePicker, racer_folder
from .render import C_CYAN, C_HUD_ACCENT, C_HUD_DIM, C_HUD_TEXT, C_PINK
from .stable_screens import text_width

TRAINS = (60, 220, 110)
BIG_SEATS = 6                 # up to this many cars get a large box each
PER_ROW = 7                   # more: small boxes, this many a row (20 cars: three rows)


def _person(app, rivals: dict, key: str, name: str) -> dict:
    """One entry of the list: its status and car picture, read once."""
    kind = key.split(":")[0]
    status, livery = {"evo": "lab", "guest": "guest", "house": "house"}.get(kind, "other"), None
    if kind == "house":
        livery = rivals.get(key, {}).get("livery")
    elif kind == "racer":
        d = racer_folder(app.stable_root, key)
        if (d / "racer.json").exists():
            status, livery = stable.status(d), stable.livery_of(d)
            name = stable.shown_name(stable.load(d))
    return {"key": key, "name": name, "status": status, "livery": livery}


class CarPicker(NamePicker):
    ROWS = 8
    HIDDEN = ("dead", "lab", "guest")
    FILTERS_Y = 26.0
    NAMES_Y, ROW_HEIGHT = 51.0, 4.0
    NAME_X = 5.8
    WHO = ("current cars", "cars, legends included")
    HINT = "click a name: it takes the highlighted car, and the next car is highlighted"

    def __init__(self, app, owner, at: int, title: str, people: list[dict], specials: list[tuple],
                 seats, put, locked=(), trains=None, best=None):
        """`seats()` -> the keys in the cars now (None: empty); `put(k, key)` sets car k;
        `specials` [(key, label)] are offered above the names; `best()` -> a message, for a
        BEST ON THIS TRACK button."""
        self.owner, self.title, self.specials = owner, title, specials
        self.seats, self.put, self.locked = seats, put, set(locked)
        self.trains, self.best = trains, best
        self.names = {c["key"]: c["name"] for c in people} | {k: label for k, label in specials if k}
        self.at = self.free_from(min(max(0, at), len(seats()) - 1))
        self.message = ""
        super().__init__(app, people)

    # ---- the two screens that open it

    @classmethod
    def for_race(cls, app, setup_screen, at: int = 0):
        rivals = {f"house:{r['id']}": r for r in stable.house_rivals()}
        choices = driver_types()
        keys = {k for k, _ in choices}
        people, specials = [], [(None, "EMPTY")]
        for key, label in choices:
            if key == "scripted" or key.startswith(("human", "pad")):
                specials.append((key, label.replace("Human: ", "").upper()))
                continue
            if key.startswith("racer:"):
                d = racer_folder(app.stable_root, key)
                if ((d / "racer.json").exists() and stable.is_house_stud(d)
                        and f"house:{stable.load(d)['house_stud']}" in keys):
                    continue                            # the same car as its house rival: listed once
            people.append(_person(app, rivals, key, label))

        def seats():
            return app.setup["drivers"]

        def put(k, key):
            app.setup["drivers"][k] = key

        def best():
            track = app.setup["track"]
            name = stable.TRACK_NAMES.get(track, track.title())
            if not rating.best_on(app.stable_root, track, keys, 1):
                return f"Nobody is rated at {name} yet."
            setup_screen.pick_best()
            return f"Filled with the best at {name}; player cars kept."

        picker = cls(app, setup_screen, at, "CHOOSE CARS  -  RACE", people, specials, seats, put, best=best)
        picker.names |= {k: label for k, label in choices if k not in picker.names}     # a house stud in a car
        return picker

    @classmethod
    def for_academy(cls, app, academy, at: int = 0):
        rivals = {f"house:{r['id']}": r for r in stable.house_rivals()}
        keys = [o["key"] for o in academy.options]
        people = [_person(app, rivals, o["key"], o["name"]) for o in academy.options if o["key"] != "graduate"]
        specials = [("graduate", "THE GRADUATE")] if "graduate" in keys else []

        def seats():
            return [keys[i] for i in academy.cars]

        def put(k, key):
            academy.cars[k] = keys.index(key)

        return cls(app, academy, at, "CHOOSE CARS  -  RACE ACADEMY", people, specials, seats, put,
                   locked={0} if academy.upskill else (), trains=lambda k: academy.train[k])

    # ---- the cars

    def free_from(self, k: int) -> int:
        """Car k, or the next one that can be changed."""
        n = len(self.seats())
        return next((i for i in list(range(k, n)) + list(range(k)) if i not in self.locked), k)

    def choose(self, key) -> None:
        if self.at in self.locked:
            return
        self.put(self.at, key)
        self.at = next((i for i in range(self.at + 1, len(self.seats())) if i not in self.locked), self.at)

    def head_items(self) -> list:
        return ([f"seat:{k}" for k in range(len(self.seats()))] + (["best"] if self.best else [])
                + [f"special:{n}" for n in range(len(self.specials))])

    def act(self, item) -> None:
        self.message = ""
        if item.startswith("seat:"):
            k = int(item[5:])
            self.cursor = item
            if k in self.locked:
                self.message = "Car 1 is the racer being upskilled."
            else:
                self.at = k
        elif item.startswith("special:"):
            self.cursor = item
            self.choose(self.specials[int(item[8:])][0])
        elif item == "best":
            self.cursor = item
            self.message = self.best()
        else:
            self.choose(item)
            if self.typed:                      # ready to type the next name
                self.search("")
            self.move_to(item if item in {c["key"] for c in self.shown()} else self.cursor)
        self.app.audio.play("blip")

    def back_to(self):
        self.owner.message = ""
        return self.owner

    # ---- drawing

    def mark(self, person: dict) -> tuple[str | None, bool]:
        seats = self.seats()
        tag = TAGS.get(person["status"])
        if person["key"] in seats:
            car = f"car {seats.index(person['key']) + 1}"     # a house rival keeps saying so: a racer
            return (f"house, {car}" if tag == "house" else car), True      # may share its name
        return tag, False

    def draw_seats(self, screen) -> None:
        ui = self.app.ui
        seats = self.seats()
        ui.panel(screen, 5, 9.5, 150, 15.4)
        ui.text(screen, "small", f"THE CARS  -  now choosing CAR {self.at + 1}   (click a car to change it)",
                C_HUD_DIM, 7, 10.6)
        if self.message:
            ui.text(screen, "small", self.message, C_PINK, 62, 10.6)
        big = len(seats) <= BIG_SEATS
        per_row = len(seats) if big else PER_ROW
        width = 146.0 / per_row
        for k, key in enumerate(seats):
            x, y = 7 + (k % per_row) * width, 13.2 + (k // per_row) * 3.7
            w, h = width - (1.0 if big else 0.8), 9.0 if big else 3.3
            name = self.names.get(key, "?") if key else "empty"
            colour = C_HUD_DIM if not key or k in self.locked else C_HUD_TEXT
            trains = bool(self.trains and self.trains(k))
            r = ui.rect(x, y, w, h)
            edge = (C_PINK if k == self.at else C_HUD_ACCENT if self.cursor == f"seat:{k}"
                    else TRAINS if trains else EDGE)
            pygame.draw.rect(screen, (34, 26, 70), r, border_radius=int(ui.unit))
            pygame.draw.rect(screen, edge, r, max(2, int(ui.unit * (0.45 if edge == C_PINK else 0.25))),
                             border_radius=int(ui.unit))
            if big:
                top = f"CAR {k + 1}" + ("   YOUR RACER" if k in self.locked else "   TRAINS" if trains else "")
                ui.text(screen, "small", top, TRAINS if trains else C_HUD_DIM, x + w / 2, y + 2.4, "center")
                ui.text(screen, "mid", self.fitted("mid", name, w - 2.0), colour, x + w / 2, y + 6.0, "center")
            else:
                ui.text(screen, "small", self.fitted("small", f"{k + 1}  {name}", w - 1.0), colour, x + w / 2,
                        y + h / 2, "center")
            ui.tap_units(x, y, w, h, (), partial(self.activate, f"seat:{k}"))

    def draw_specials(self, screen) -> None:
        ui = self.app.ui
        font = "mid"
        if sum(text_width(ui, font, label) + 6.6 for _, label in self.specials) > 150.0:
            font = "small"                                  # many gamepads
        x = 5.0
        for n, (key, label) in enumerate(self.specials):
            w = text_width(ui, font, label) + 5.0
            self.button(screen, f"special:{n}", x, 39.0, w, 4.8, label, C_CYAN, font=font)
            x += w + 1.6

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        ui.text(screen, "big", self.title, C_HUD_ACCENT, 6, 3, shadow=True)
        self.draw_seats(screen)
        if self.best:
            self.button(screen, "best", 124, 5.0, 31, 3.8, "BEST ON THIS TRACK", C_CYAN)
        self.draw_filters(screen)
        self.draw_specials(screen)
        pygame.draw.line(screen, EDGE, ui.px(5, 45.8), ui.px(155, 45.8), 2)
        self.draw_names(screen)
        self.draw_footer(screen)
