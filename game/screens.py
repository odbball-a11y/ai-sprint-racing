"""Menus and the race screen.

Every screen has handle_event(event), update(seconds) and draw(surface), and
asks the App to switch screens.  Menus are driven with the arrow keys, Enter
and Esc.
"""
from __future__ import annotations

import datetime
import time
import importlib
from pathlib import Path

import pygame

from ai import evolve, roster
from ai import livery as liv
from sim import race as race_module
from sim import tuning
from sim.driver import driver_types
from sim.race import Race
from sim.replay import Recording
from sim.track import Track

from . import input as game_input
from .render import (CAR_COLOURS, CAR_NAMES, C_CYAN, C_HUD_ACCENT, C_HUD_DIM, C_HUD_TEXT, C_PINK,
                     HUD_H, PLACES, WORLD_H, WORLD_W, format_time)

REPLAY_DIR = Path(__file__).resolve().parent.parent / "replays"
MAX_FRAME_TIME = 0.25    # after a long stall, do not try to catch up for ever
UP = (pygame.K_UP,)
DOWN = (pygame.K_DOWN,)
LEFT = (pygame.K_LEFT,)
RIGHT = (pygame.K_RIGHT,)
ACCEPT = (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE)
BACK = (pygame.K_ESCAPE, pygame.K_BACKSPACE)


class Screen:
    def __init__(self, app):
        self.app = app

    def handle_event(self, event) -> None:
        pass

    def update(self, seconds: float) -> None:
        pass

    def draw(self, screen) -> None:
        pass

    def on_resize(self) -> None:
        pass

    # ---- clicks (UI.tap): a row is a strip of the screen in world units ----

    def tap_row(self, i: int, x: float, y: float, w: float, h: float, attr: str = "selected",
                keys=(pygame.K_RETURN,)) -> None:
        """Clicking the strip makes row i the selected one (self.<attr> = i), then presses
        `keys` (Enter: choose it)."""
        self.app.ui.tap_units(x, y, w, h, keys, lambda: setattr(self, attr, i))

    def tap_value(self, i: int, x: float, y: float, w: float, h: float, attr: str = "selected") -> None:
        """A '<  value  >' row: its left half presses Left, its right half Right (after
        selecting row i)."""
        sel = (lambda: setattr(self, attr, i)) if attr else None
        self.app.ui.tap_units(x, y, w / 2, h, (pygame.K_LEFT,), sel)
        self.app.ui.tap_units(x + w / 2, y, w / 2, h, (pygame.K_RIGHT,), sel)

    def tap_car(self, i: int, x: float, end: float, y: float, h: float) -> None:
        """A car shown as '<  name  >' from x to end: the arrows step through the cars one
        at a time, the name opens the picker (self.choose_cars)."""
        def pick():
            self.row = i
            self.choose_cars()
        self.app.ui.tap_units(x - 1.0, y, 5.0, h, (pygame.K_LEFT,), lambda: setattr(self, "row", i))
        self.app.ui.tap_units(end - 4.0, y, 5.0, h, (pygame.K_RIGHT,), lambda: setattr(self, "row", i))
        self.app.ui.tap_units(x + 4.0, y, max(1.0, end - x - 8.0), h, (), pick)

    def choose_button(self, screen, x: float, y: float) -> None:
        """CHOOSE CARS: the picker, at the highlighted car."""
        ui = self.app.ui
        r = ui.rect(x, y, 28, 4.8)
        pygame.draw.rect(screen, (74, 56, 140), r, border_radius=int(ui.unit))
        pygame.draw.rect(screen, C_HUD_ACCENT, r, max(2, int(ui.unit * 0.25)), border_radius=int(ui.unit))
        ui.text(screen, "small", "CHOOSE CARS >", C_HUD_ACCENT, x + 14, y + 2.4, "center")
        ui.tap_units(x, y, 28, 4.8, (), self.choose_cars)

    def tap_key(self, x: float, y: float, w: float, h: float, *keys) -> None:
        """A strip that just presses keys (e.g. a 'BACK' line)."""
        self.app.ui.tap_units(x, y, w, h, keys)

    def buttons(self) -> list[tuple]:
        """(label, key) buttons drawn at the top right, after the screen (App.draw): for screens
        whose lines are not themselves clickable, Back and their letter commands."""
        return []

    def draw_buttons(self, screen) -> None:
        ui = self.app.ui
        x = WORLD_W - 2.0
        for label, key in reversed(self.buttons()):
            width = ui.fonts["small"].size(label)[0] / ui.unit + 3.2
            x -= width
            draw_button(ui, screen, label, x + 1.6, getattr(self, "BUTTONS_Y", 1.4), key)
            x -= 1.6


def new_seed() -> int:
    """A fresh race seed: with start jitter, each race (and restart) starts a little differently."""
    import random
    return random.randrange(1, 1 << 30)


def draw_title(ui, screen, y: float = 10.0) -> None:
    for k, colour in enumerate((C_PINK, C_HUD_ACCENT, C_CYAN)):
        pygame.draw.rect(screen, colour, ui.rect(20, y + 12.5 + k * 1.3, 120, 0.8))
    ui.text(screen, "title", "AI SPRINT RACING", C_HUD_TEXT, WORLD_W / 2, y + 6, "center", shadow=True)


def draw_button(ui, screen, label: str, x: float, y: float, *keys, font: str = "small") -> pygame.Rect:
    """A small framed button (for mouse and phone taps) that presses `keys`."""
    img = ui.fonts[font].render(label, True, C_HUD_TEXT)
    pad = max(2, int(ui.unit * 0.8))
    rect = img.get_rect(topleft=ui.px(x, y)).inflate(pad * 2, pad)
    pygame.draw.rect(screen, (30, 22, 60), rect, border_radius=pad)
    pygame.draw.rect(screen, C_HUD_DIM, rect, 1, border_radius=pad)
    screen.blit(img, img.get_rect(center=rect.center))
    ui.tap(rect, keys)
    return rect


def draw_list(ui, screen, items, selected: int, x: float, y: float, step: float = 6.0,
              font: str = "big", owner=None, attr: str = "selected", width: float = 60.0) -> None:
    """A menu; with `owner` (a screen) each item is clickable: it becomes owner.<attr>, then Enter."""
    for i, label in enumerate(items):
        colour = C_HUD_ACCENT if i == selected else C_HUD_TEXT
        if i == selected:
            ui.text(screen, font, ">", C_PINK, x - 4, y + i * step)
        ui.text(screen, font, label, colour, x, y + i * step, shadow=True)
        if owner is not None:
            owner.tap_row(i, x - 5, y + i * step - step * 0.15, width, step, attr)


# ------------------------------------------------------------------ menus

class MainMenu(Screen):
    ITEMS = ["RACE", "STABLE", "STABLE - FULL PHYSICS", "AI LAB", "TRACK SCHOOL", "ACADEMY", "RACE ACADEMY",
             "TRAINING MENU", "TELEMETRY", "OPTIONS", "CONTROLS", "REPLAYS", "QUIT"]
    STEP = 4.2                    # menu line spacing (world units)

    def __init__(self, app):
        super().__init__(app)
        self.selected = 0

    def handle_event(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key in UP:
            self.selected = (self.selected - 1) % len(self.ITEMS)
            self.app.audio.play("blip")
        elif event.key in DOWN:
            self.selected = (self.selected + 1) % len(self.ITEMS)
            self.app.audio.play("blip")
        elif event.key in ACCEPT:
            self.app.audio.play("select")
            choice = self.ITEMS[self.selected]
            if choice == "RACE":
                self.app.show(SetupScreen(self.app))
            elif choice in ("STABLE", "STABLE - FULL PHYSICS"):
                # Two stables (ai/stable.py PROFILES): the classic one, and one where only full
                # physics is used, with its own racers and house rivals.  The one chosen stays in
                # use (Race, Track School, Race Academy) until the other is chosen.
                from ai import stable as _stable
                from .stable_screens import StableScreen
                if not self.app.workshop:
                    _stable.use_profile("full" if choice != "STABLE" else "classic")
                    _stable.register(self.app.stable_root)
                self.app.show(StableScreen(self.app))
            elif choice == "AI LAB":
                self.app.show(LabScreen(self.app))
            elif choice == "TRACK SCHOOL":
                from .trackschool_screen import TrackSchoolScreen
                self.app.show(TrackSchoolScreen(self.app))
            elif choice == "ACADEMY":
                from .academy_screen import AcademyScreen
                self.app.show(AcademyScreen(self.app))
            elif choice == "RACE ACADEMY":
                from .raceacademy_screen import RaceAcademyScreen
                self.app.show(RaceAcademyScreen(self.app))
            elif choice == "TRAINING MENU":
                from .rewards_screen import RewardsScreen
                self.app.show(RewardsScreen(self.app))
            elif choice == "TELEMETRY":
                from .telemetry_screen import TelemetryScreen
                self.app.show(TelemetryScreen(self.app, self.app.setup.get("track", "speedway")))
            elif choice == "OPTIONS":
                from .options_screen import OptionsScreen
                self.app.show(OptionsScreen(self.app))
            elif choice == "CONTROLS":
                self.app.show(ControlsScreen(self.app))
            elif choice == "REPLAYS":
                self.app.show(ReplayScreen(self.app))
            else:
                self.app.quit()
        elif event.key == pygame.K_u and self.updates():      # a downloaded copy: check for updates
            from .update_screen import UpdateScreen
            self.app.audio.play("select")
            self.app.show(UpdateScreen(self.app))
        elif event.key == pygame.K_c:                 # car body style: classic / GT3 / formula (looks only)
            from . import carart
            carart.cycle()
            self.app.audio.play("select")
        elif event.key in BACK:
            self.app.quit()

    @staticmethod
    def updates() -> bool:
        """Only a copy downloaded from GitHub updates itself (game/updater.py)."""
        from . import updater
        return updater.installed()

    def buttons(self) -> list[tuple]:
        return [("UPDATES (U)", pygame.K_u)] if self.updates() else []

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        draw_title(ui, screen)
        from . import updater
        if self.updates() and updater.newer(updater.LATEST):
            ui.text(screen, "small", "A NEW VERSION IS READY: press U to update (your racers are kept)",
                    C_HUD_ACCENT, WORLD_W - 2, 6.5, "topright")
        from . import carart
        from .stable_screens import draw_chip
        ui.text(screen, "small", f"C  car style: {carart.NAMES[carart.STYLE]}", C_HUD_DIM, 8, 80)
        draw_chip(ui, screen, {"colour": "red", "trim": "stripe", "trim_colour": "white", "number": 13}, 8, 68, 16.0)
        items = ["WORKSHOP" if i == "STABLE" and self.app.workshop else i for i in self.ITEMS]
        draw_list(ui, screen, items, self.selected, 66, 27, self.STEP, owner=self, width=50)
        from ai import stable as _stable
        if _stable.full_physics():
            ui.text(screen, "small", "In use: STABLE - FULL PHYSICS (every physics switch on)", C_HUD_ACCENT, 8, 76)
        ui.text(screen, "small", "ARROWS move    ENTER select    ESC back    F11 fullscreen",
                C_HUD_DIM, WORLD_W / 2, 84, "center")


RESULTS_ROWS = 8             # a bigger field's results take the whole screen


class SetupScreen(Screen):
    """Track, laps, how many cars and who drives each."""

    LAP_CHOICES = [1, 2, 3, 5, 8, 10]
    CARS = 6                 # cars a race has unless more are chosen (a championship's field)
    DEFAULT_DRIVERS = ["human1", "scripted", "scripted", "scripted", None, None]     # game/app.py's first setup

    def __init__(self, app):
        super().__init__(app)
        self.tracks = Track.available()
        roster.register_champions(app.ai_run)      # trained drivers join the list
        from ai import stable
        stable.register(app.stable_root)          # house rivals and your racers too
        known = {k for k, _ in driver_types()}
        drivers = list(app.setup["drivers"]) + [None] * (self.CARS - len(app.setup["drivers"]))
        app.setup["drivers"] = [k if k in known else None for k in drivers[:tuning.MAX_RACE_CARS]]
        if app.setup["drivers"] == self.DEFAULT_DRIVERS:     # untouched: start from the track's best six
            self.pick_best(keep_humans=False)
        self.row = 0
        self.thumb_key = None
        self.thumb = None

    @property
    def setup(self) -> dict:
        return self.app.setup

    @property
    def count(self) -> int:
        """Cars in the race (seats, some of which may be empty)."""
        return len(self.setup["drivers"])

    def pick_best(self, keep_humans: bool = True) -> None:
        """Fill the cars with the highest rated on this track (from the
        championship's per-track ratings); a car you drive keeps its seat."""
        from ai import rating
        drivers = self.setup["drivers"]
        humans = [i for i, k in enumerate(drivers) if keep_humans and k and k.startswith(("human", "pad"))]
        best = rating.best_on(self.app.stable_root, self.setup["track"], {k for k, _ in driver_types()},
                              self.count - len(humans))
        if not best:
            return
        if self.count > self.CARS:                   # more seats than rated cars: fill them too
            best += self.spares(best, self.count - len(humans) - len(best))
        free = iter(best)
        self.setup["drivers"] = [k if i in humans else next(free, None) for i, k in enumerate(drivers)]

    def spares(self, taken, n: int) -> list[str]:
        """`n` more AI drivers: ones not racing yet, then scripted cars."""
        others = [k for k, _ in driver_types()
                  if k not in taken and k != "scripted" and not k.startswith(("human", "pad"))]
        return (others + ["scripted"] * n)[:max(0, n)]

    def set_count(self, n: int) -> None:
        """Choose how many cars race (6 to MAX_RACE_CARS); new seats are filled."""
        n = min(tuning.MAX_RACE_CARS, max(self.CARS, n))
        drivers = self.setup["drivers"]
        if n > len(drivers):
            from ai import rating
            known = {k for k, _ in driver_types()}
            best = [k for k in rating.best_on(self.app.stable_root, self.setup["track"], known, n)
                    if k not in drivers]
            extra = n - len(drivers)
            best = best[:extra] + self.spares(set(drivers) | set(best), extra - len(best[:extra]))
            drivers = drivers + best
        self.setup["drivers"] = drivers[:n]

    def driver_choices(self) -> list[tuple]:
        return [(None, "None")] + driver_types()

    def rows(self) -> list[str]:
        return ["track", "laps", "grid", "count"] + list(range(self.count)) + ["start"]

    def change(self, row, delta: int) -> None:
        setup = self.setup
        if row == "track":
            i = (self.tracks.index(setup["track"]) + delta) % len(self.tracks)
            setup["track"] = self.tracks[i]
            setup["laps"] = Track.load(setup["track"]).default_laps
            self.pick_best()
        elif row == "laps":
            laps = setup["laps"]
            choices = self.LAP_CHOICES
            i = choices.index(laps) if laps in choices else 2
            setup["laps"] = choices[(i + delta) % len(choices)]
        elif row == "grid":
            setup["rolling"] = not setup["rolling"]
        elif row == "count":
            span = tuning.MAX_RACE_CARS - self.CARS + 1
            self.set_count(self.CARS + (self.count - self.CARS + delta) % span)
        elif isinstance(row, int):
            keys = [k for k, _ in self.driver_choices()]
            current = setup["drivers"][row]
            i = keys.index(current) if current in keys else 0
            setup["drivers"][row] = keys[(i + delta) % len(keys)]

    def handle_event(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        rows = self.rows()
        if event.key in UP:
            self.row = (self.row - 1) % len(rows)
            self.app.audio.play("blip")
        elif event.key in DOWN:
            self.row = (self.row + 1) % len(rows)
            self.app.audio.play("blip")
        elif event.key in LEFT:
            self.change(rows[self.row], -1)
            self.app.audio.play("blip")
        elif event.key in RIGHT:
            self.change(rows[self.row], 1)
            self.app.audio.play("blip")
        elif event.key in ACCEPT:
            if rows[self.row] == "start":
                self.start()
            elif isinstance(rows[self.row], int):
                self.choose_cars()
            else:
                self.change(rows[self.row], 1)
                self.app.audio.play("blip")
        elif event.key in BACK:
            self.app.show(MainMenu(self.app))

    def choose_cars(self) -> None:
        """The car picker (game/car_picker.py), at the highlighted car or the first."""
        from .car_picker import CarPicker
        row = self.rows()[self.row]
        self.app.audio.play("select")
        self.app.show(CarPicker.for_race(self.app, self, row if isinstance(row, int) else 0))

    def entries(self) -> list[tuple]:
        return [(slot, key) for slot, key in enumerate(self.setup["drivers"]) if key]

    def start(self) -> None:
        entries = self.entries()
        if not entries:
            return
        self.app.audio.play("select")
        race = Race(self.setup["track"], entries, laps=self.setup["laps"], seed=new_seed(),
                    rolling=self.setup["rolling"], jitter=True)
        self.app.show(RaceScreen(self.app, race))

    def draw(self, screen) -> None:
        ui = self.app.ui
        setup = self.setup
        ui.backdrop(screen)
        ui.text(screen, "big", "RACE SETUP", C_HUD_ACCENT, 8, 5, shadow=True)
        labels = dict(self.driver_choices())
        bindings = {f"human{i + 1}": b for i, b in enumerate(game_input.bindings())}
        track = Track.load(setup["track"])
        y = 15.0
        two = self.count > self.CARS               # more than six cars: two narrow columns
        per_column = (self.count + 1) // 2
        top = 41.0
        for i, row in enumerate(self.rows()):
            selected = i == self.row
            colour = C_HUD_ACCENT if selected else C_HUD_TEXT
            if two and isinstance(row, int):
                x = 6.0 if row < per_column else 47.0
                cy = top + (row % per_column) * 3.6
                key = setup["drivers"][row]
                self.tap_row(i, x, cy - 0.4, 6, 3.6, attr="row", keys=())
                shown = f"<  {labels.get(key, '?').upper()[:22]}  >"
                self.tap_car(i, x + 7.0, x + 7.0 + ui.fonts["small"].size(shown)[0] / ui.unit, cy - 0.4, 3.6)
                if selected:
                    ui.text(screen, "small", ">", C_PINK, x - 1.8, cy)
                pygame.draw.rect(screen, CAR_COLOURS[row % len(CAR_COLOURS)], ui.rect(x, cy + 0.2, 1.8, 1.8))
                ui.text(screen, "small", f"{row + 1}", CAR_COLOURS[row % len(CAR_COLOURS)], x + 3.0, cy)
                ui.text(screen, "small", f"<  {labels.get(key, '?').upper()[:22]}  >",
                        colour if key else C_HUD_DIM, x + 7.0, cy)
                if selected and key in bindings:
                    ui.text(screen, "small", game_input.key_label(bindings[key]), C_HUD_DIM, 123, 64, "midtop")
                continue
            if two and row == "start":
                y = top + per_column * 3.6 - 1.0
            if row == "start":                     # click: start; other rows: the label selects,
                self.tap_row(i, 4, y, 60, 6, attr="row")          # the value's halves change it
            else:
                tall = 5.8 if isinstance(row, int) else 6.4
                self.tap_row(i, 4, y - 0.6, 28, tall, attr="row", keys=())
                if isinstance(row, int):
                    shown = f"<  {labels.get(setup['drivers'][row], '?').upper()}  >"
                    self.tap_car(i, 34, 34 + ui.fonts["mid"].size(shown)[0] / ui.unit, y - 0.6, tall)
                else:                  # (CARS leaves room for its CHOOSE CARS button)
                    self.tap_value(i, 34, y - 0.6, 20 if row == "count" else 50, tall, attr="row")
            if selected:
                ui.text(screen, "mid", ">", C_PINK, 5, y)
            if row == "track":
                ui.text(screen, "mid", "TRACK", C_HUD_DIM, 8, y)
                ui.text(screen, "mid", f"<  {track.name.upper()}  >", colour, 34, y)
                y += 7
            elif row == "laps":
                ui.text(screen, "mid", "LAPS", C_HUD_DIM, 8, y)
                ui.text(screen, "mid", f"<  {setup['laps']}  >", colour, 34, y)
                y += 6.5
            elif row == "grid":
                ui.text(screen, "mid", "START", C_HUD_DIM, 8, y)
                ui.text(screen, "mid", "<  ROLLING, SINGLE FILE  >" if setup["rolling"] else "<  STANDING GRID  >",
                        colour, 34, y)
                y += 6.5
            elif row == "count":
                ui.text(screen, "mid", "CARS", C_HUD_DIM, 8, y)
                ui.text(screen, "mid", f"<  {self.count}  >", colour, 34, y)
                self.choose_button(screen, 55, y - 1.2)
                y = top
            elif row == "start":
                y += 0.8
                ok = bool(self.entries())
                ui.text(screen, "big", "START RACE" if ok else "PICK AT LEAST ONE DRIVER",
                        colour if ok else C_HUD_DIM, 8, y, shadow=True)
            else:
                key = setup["drivers"][row]
                pygame.draw.rect(screen, CAR_COLOURS[row % len(CAR_COLOURS)], ui.rect(8, y + 0.3, 3.2, 3.2))
                ui.text(screen, "mid", f"CAR {row + 1}", CAR_COLOURS[row % len(CAR_COLOURS)], 13, y)
                ui.text(screen, "mid", f"<  {labels.get(key, '?').upper()}  >",
                        colour if key else C_HUD_DIM, 34, y)
                if key in bindings:
                    ui.text(screen, "small", game_input.key_label(bindings[key]), C_HUD_DIM, 13, y + 3.5)
                elif key and key.startswith("pad"):
                    ui.text(screen, "small", "stick steers, right trigger / A go, left trigger / B brake",
                            C_HUD_DIM, 13, y + 3.5)
                y += 5.8
        # Track preview
        size = (int(ui.unit * 64), int(ui.unit * 36))
        key = (setup["track"], size)
        if key != self.thumb_key:
            self.thumb = self.app.track_thumbnail(track, size)
            self.thumb_key = key
        frame = ui.panel(screen, 90, 14, 66, 38)
        screen.blit(self.thumb, self.thumb.get_rect(center=frame.center))
        report = track.report()
        ui.text(screen, "small", f"length {report['length']:.0f}    tightest corner radius "
                f"{report['min_radius']:.0f}", C_HUD_DIM, 123, 54, "midtop")
        duplicates = [k for k in setup["drivers"] if k and k.startswith(("human", "pad"))]
        if len(duplicates) != len(set(duplicates)):
            ui.text(screen, "small", "Note: two cars share the same controls", C_PINK, 123, 58, "midtop")
        ui.text(screen, "small", "UP/DOWN choose row    LEFT/RIGHT change    ENTER on a car: choose cars    ESC back",
                C_HUD_DIM, WORLD_W / 2, 86, "center")


class ControlsScreen(Screen):
    def handle_event(self, event) -> None:
        if event.type == pygame.KEYDOWN and event.key in ACCEPT + BACK:
            self.app.show(MainMenu(self.app))

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        ui.text(screen, "big", "CONTROLS", C_HUD_ACCENT, 8, 5, shadow=True)
        y = 16.0
        for x, head in ((8, "PLAYER"), (40, "LEFT"), (62, "RIGHT"), (84, "THROTTLE"), (110, "BRAKE / REVERSE")):
            ui.text(screen, "small", head, C_HUD_DIM, x, y)
        y += 4
        for i, b in enumerate(game_input.bindings()):
            ui.text(screen, "mid", f"{i + 1}  {b['name'].upper()}", C_HUD_TEXT, 8, y)
            for x, action in ((40, "left"), (62, "right"), (84, "throttle"), (110, "brake")):
                ui.text(screen, "mid", str(b[action]).upper(), C_CYAN, x, y)
            y += 6
        y += 2
        pads = [label for key, label in driver_types() if key.startswith("pad")]
        lines = [
            "Gamepads: " + (", ".join(pads) if pads else "none detected (plug in before starting the game)"),
            "Gamepad: left stick steers, right trigger or A accelerates, left trigger or B brakes.",
            "During a race:  P or ESC pause    F1 debug overlay    F5 reload tuning    F11 fullscreen",
            "Hold brake when stopped to reverse.",
            "Change keys by editing config/controls.json (pygame key names).",
        ]
        for line in lines:
            ui.text(screen, "small", line, C_HUD_TEXT, 8, y)
            y += 4
        ui.text(screen, "small", "ENTER or ESC to go back (or click)", C_HUD_DIM, WORLD_W / 2, 86, "center")
        self.tap_key(0, 0, WORLD_W, WORLD_H, pygame.K_ESCAPE)


class ReplayScreen(Screen):
    """Lists saved replays, newest first."""

    def __init__(self, app):
        super().__init__(app)
        self.files = sorted(REPLAY_DIR.glob("*.replay.gz"), key=lambda p: p.stat().st_mtime,
                            reverse=True)[:10] if REPLAY_DIR.exists() else []
        self.selected = 0
        self.message = ""

    def handle_event(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key in BACK:
            self.app.show(MainMenu(self.app))
        elif not self.files:
            if event.key in ACCEPT:
                self.app.show(MainMenu(self.app))
        elif event.key in UP:
            self.selected = (self.selected - 1) % len(self.files)
            self.app.audio.play("blip")
        elif event.key in DOWN:
            self.selected = (self.selected + 1) % len(self.files)
            self.app.audio.play("blip")
        elif event.key in ACCEPT:
            try:
                recording = Recording.load(self.files[self.selected])
                self.app.audio.play("select")
                self.app.show(RaceScreen(self.app, recording.make_race(), recording=recording))
            except Exception as exc:  # corrupt or foreign file: report, stay in the menu
                self.message = f"Could not open replay: {exc}"

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        ui.text(screen, "big", "REPLAYS", C_HUD_ACCENT, 8, 5, shadow=True)
        if not self.files:
            ui.text(screen, "mid", "No saved replays yet.", C_HUD_TEXT, 8, 20)
            ui.text(screen, "small", "Finish a race and choose SAVE REPLAY on the results screen.",
                    C_HUD_DIM, 8, 27)
        else:
            draw_list(ui, screen, [p.name.replace(".replay.gz", "") for p in self.files],
                      self.selected, 12, 17, 5.5, "mid", owner=self, width=100)
        if self.message:
            ui.text(screen, "small", self.message, C_PINK, 8, 78)
        ui.text(screen, "small", "ENTER watch    ESC back", C_HUD_DIM, WORLD_W / 2, 86, "center")


# ------------------------------------------------------------------- race

class RaceScreen(Screen):
    """Runs a Race with the fixed-timestep loop and draws it.

    Real time is accumulated and the sim is stepped in exact 1/120 s ticks;
    drawing blends between the last two sim states.  With `recording` set
    this is a replay: the drivers feed back recorded controls.
    """

    PAUSE_ITEMS = ["RESUME", "SIM TO FINISH", "RESTART", "QUIT TO MENU"]
    SIM_BUDGET = 0.05            # seconds of real time a frame spends simulating when simming to the finish

    def __init__(self, app, race: Race, recording: Recording | None = None, back=None,
                 on_over=None, on_continue=None):
        """`on_over(race)` is called when a championship race
        ends, and returns news to show (plain races count for nothing); with `on_continue` the results screen
        has one button, CONTINUE (a championship race: no restart, no replay)."""
        super().__init__(app)
        self.race = race
        self.recording = recording
        self.on_over = on_over
        self.on_continue = on_continue
        self.pause_items = (["RESUME", "SIM TO FINISH", "QUIT RACE"] if on_continue else
                            [i for i in self.PAUSE_ITEMS if i != "SIM TO FINISH"] if recording else self.PAUSE_ITEMS)
        self.simming = False          # SIM TO FINISH: the rest of the race runs flat out, no watching
        self.liveries = liv.resolve(race.drivers, race.slots)
        self.back = back or MainMenu          # screen class to return to
        self.renderer = app.renderer_for(race.track)
        self.renderer.clear_skids()
        self.accumulator = 0.0
        self.alpha = 1.0
        self.paused = False
        self.menu_index = 0
        self.debug = False
        self.message = ""
        self.saved_path = None
        self.problems = recording.compatibility_problems(race.track) if recording else []
        # The ghost: the record lap for the first human's car weight, in practice races (G toggles it).
        self.ghost_car, self.ghost_lap, self.show_ghost = None, None, False
        if not recording and not on_over:
            humans = [i for i, d in enumerate(race.drivers)
                      if type(d).__name__ in ("KeyboardDriver", "GamepadDriver")]
            if humans:
                from ai import telemetry
                self.ghost_car = humans[0]
                self.ghost_lap = telemetry.best(race.track.key, race.world.cars[humans[0]].params)
                self.show_ghost = self.ghost_lap is not None

    # ------------------------------------------------------------- helpers

    @property
    def is_replay(self) -> bool:
        return self.recording is not None

    @property
    def over(self) -> bool:
        return self.race.phase == race_module.FINISHED

    def result_items(self) -> list[str]:
        if self.on_continue:
            return ["CONTINUE"]
        if self.is_replay:
            return ["WATCH AGAIN", "BACK TO MENU"]
        return ["RACE AGAIN", "WATCH REPLAY", "SAVE REPLAY", "BACK TO MENU"]

    def restart(self) -> None:
        if getattr(self, "own_drivers", None):
            self.race.drivers[:] = self.own_drivers
            self.own_drivers = None
        # A replay runs again exactly; a race starts again with new start nudges.
        self.race.restart(None if self.is_replay or not self.race.jitter else new_seed())
        self.renderer.clear_skids()
        self.accumulator = 0.0
        self.paused = False
        self.simming = False
        self.menu_index = 0
        self.message = ""
        self.saved_path = None
        self.app.audio.silence()

    def leave(self) -> None:
        self.app.audio.silence()
        self.app.show(self.back(self.app))

    def focus_car(self) -> int:
        for i, key in enumerate(self.race.driver_keys):
            if key.startswith(("human", "pad")):
                return i
        return 0

    def save_replay(self) -> None:
        if self.saved_path is None:
            stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            name = f"{stamp}-{self.race.track.key}.replay.gz"
            try:
                self.saved_path = Recording.from_race(self.race).save(REPLAY_DIR / name)
            except OSError as exc:
                self.message = f"Could not save: {exc}"
                return
        self.message = f"Saved replays/{self.saved_path.name}"

    # --------------------------------------------------------------- input

    def handle_event(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_F1:
            self.debug = not self.debug
        elif event.key == pygame.K_g and self.ghost_lap is not None:
            self.show_ghost = not self.show_ghost
            self.message = "Ghost on: the record lap" if self.show_ghost else "Ghost off"
        elif event.key == pygame.K_F5 and not self.is_replay:
            importlib.reload(tuning)
            self.restart()
            self.message = "Tuning reloaded"
        elif self.over:
            key = event.key
            if len(self.race.drivers) > RESULTS_ROWS:        # side by side: left / right move too
                key = pygame.K_UP if key in LEFT else pygame.K_DOWN if key in RIGHT else key
            self.menu_key(key, self.result_items(), self.choose_result)
        elif self.simming:
            return                                   # nothing to do but wait for the results
        elif self.paused:
            if event.key in BACK or event.key == pygame.K_p:
                self.paused = False
            else:
                self.menu_key(event.key, self.pause_items, self.choose_pause)
        elif event.key in (pygame.K_ESCAPE, pygame.K_p):
            self.paused = True
            self.menu_index = 0
            self.app.audio.silence()

    def menu_key(self, key, items, choose) -> None:
        if key in UP:
            self.menu_index = (self.menu_index - 1) % len(items)
            self.app.audio.play("blip")
        elif key in DOWN:
            self.menu_index = (self.menu_index + 1) % len(items)
            self.app.audio.play("blip")
        elif key in ACCEPT:
            self.app.audio.play("select")
            choose(items[self.menu_index])

    def choose_pause(self, item: str) -> None:
        if item == "RESUME":
            self.paused = False
        elif item == "SIM TO FINISH":
            self.sim_to_finish()
        elif item == "RESTART":
            self.restart()
        else:
            self.leave()

    def sim_to_finish(self) -> None:
        """Run the rest of the race without watching it; human cars are driven
        home by the scripted driver (under the player's name)."""
        from sim.scripted import ScriptedDriver
        self.own_drivers = list(self.race.drivers)          # given back on RACE AGAIN
        for i, (key, d) in enumerate(zip(self.race.driver_keys, self.race.drivers)):
            if key.startswith(("human", "pad")) or type(d).__name__ in ("KeyboardDriver", "GamepadDriver"):
                stand_in = ScriptedDriver(self.race.slots[i])
                stand_in.label = self.race.drivers[i].label
                stand_in.reset(self.race.world, i)
                self.race.drivers[i] = stand_in
        self.paused = False
        self.simming = True
        self.menu_index = 0                                  # the results menu starts at the top
        self.app.audio.silence()

    def choose_result(self, item: str) -> None:
        if item == "CONTINUE":
            self.app.audio.silence()
            self.on_continue()
        elif item in ("RACE AGAIN", "WATCH AGAIN"):
            self.restart()
        elif item == "WATCH REPLAY":
            recording = Recording.from_race(self.race)
            self.app.audio.silence()
            self.app.show(RaceScreen(self.app, recording.make_race(), recording=recording,
                                     back=self.back))
        elif item == "SAVE REPLAY":
            self.save_replay()
        else:
            self.leave()

    # -------------------------------------------------------------- update

    def tick(self) -> None:
        events = self.race.step()
        if not self.is_replay and any(e[0] == "race_over" for e in events):
            if self.on_over:
                news = self.on_over(self.race)
            else:                                                   # practice: counts for nothing but lap records
                from ai import telemetry
                news = [f"New {self.race.track.name} lap record!"] if telemetry.submit_race(self.race) else []
            if news:
                self.message = " ".join(news)
        if self.race.phase != race_module.COUNTDOWN:
            self.renderer.on_tick(self.race.world, events)
        self.app.audio.handle_events(events)

    def update(self, seconds: float) -> None:
        if self.simming and not self.over:
            end = time.perf_counter() + self.SIM_BUDGET
            while not self.over and time.perf_counter() < end:
                for _ in range(60):
                    if self.over:
                        break
                    self.tick()
            self.alpha = 1.0
            self.app.audio.silence()
            return
        if self.paused or self.over:
            self.alpha = 1.0
            self.app.audio.update_race(self.race.world, running=False)
            return
        if self.is_replay and pygame.key.get_pressed()[pygame.K_f]:
            seconds *= 4.0                       # fast-forward
        self.accumulator += min(seconds, MAX_FRAME_TIME)
        while self.accumulator >= tuning.DT and not self.over:
            self.tick()
            self.accumulator -= tuning.DT
        self.alpha = 1.0 if self.over else self.accumulator / tuning.DT
        self.app.audio.update_race(self.race.world, running=not self.over)

    # ---------------------------------------------------------------- draw

    def draw(self, screen) -> None:
        ui = self.app.ui
        race = self.race
        screen.fill((0, 0, 0))
        racing = race.phase == race_module.RACING
        self.renderer.draw_world(screen, race.world, self.alpha if racing else 1.0, self.liveries)
        if self.show_ghost and racing:
            car = race.world.cars[self.ghost_car]
            if car.crossed_start and not car.finished:
                from sim.telemetry import pose_at
                pose = pose_at(self.ghost_lap, race.world.time - car.lap_start_time)
                if pose:
                    self.renderer.draw_ghost(screen, *pose)
        banner = "REPLAY    hold F to fast-forward    ESC pause" if self.is_replay else ""
        if self.simming and not self.over:
            left = max(0, race.world.laps - max(c.laps for c in race.world.cars))
            banner = f"SIMULATING THE REST OF THE RACE ...  {left} lap{'s' if left != 1 else ''} to go"
        if self.message and not self.over:
            banner = self.message
        self.renderer.draw_hud(screen, race, banner, self.liveries)
        self.renderer.draw_countdown(screen, race)
        if self.debug:
            self.renderer.draw_debug(screen, race.world, self.focus_car())
        if self.over:
            self.draw_results(screen)
        elif self.paused:
            ui.dim(screen)
            ui.panel(screen, 50, 26, 60, 42)
            ui.text(screen, "big", "PAUSED", C_HUD_ACCENT, 80, 32, "center")
            draw_list(ui, screen, self.pause_items, self.menu_index, 62, 40, 7, "mid", owner=self,
                      attr="menu_index", width=44)
        elif not self.simming:
            self.tap_key(0, 0, WORLD_W, WORLD_H, pygame.K_p)      # a click on the race: pause menu

    def draw_results(self, screen) -> None:
        ui = self.app.ui
        ui.dim(screen)
        results = self.race.results()
        big = len(results) > RESULTS_ROWS          # a big field: the whole screen, small rows
        ui.panel(screen, 4, 2 if big else 13, 152, 85 if big else 72)
        title = "REPLAY FINISHED" if self.is_replay else "RACE RESULTS"
        ui.text(screen, "big", title, C_HUD_ACCENT, 80, 6.5 if big else 18.5, "center")
        y = 11.0 if big else 24.5
        font = "small" if big else "mid"
        tyres = any("wear" in r for r in results)          # tyre wear on: what each car used
        # sim/contacts.py.  HITS: collisions it caused / others caused / both.
        # PASSES: its overtakes (how many of them lapping) / how many were clean.
        cols = ((9, 18, 34, 66, 85, 103, 117, 138) if not tyres else (7, 14, 23, 50, 66, 81, 93, 113))
        heads = ["POS", "CAR", "DRIVER", "RACE TIME", "BEST LAP", "DAMAGE", "HITS BY/TO/BOTH", "PASS(LAP)/CLEAN"]
        for x, head in zip(list(cols) + [136], heads + (["TYRES (/LAP)"] if tyres else [])):
            ui.text(screen, "small", head, C_HUD_DIM, x, y)
        y += 3.6
        step = 5.2 if len(results) <= 4 else 2.95 if big else 3.9
        for row in results:
            look = self.liveries[row["car"]]
            colour = liv.rgb(look["colour"])
            ui.text(screen, font, PLACES[row["place"] - 1], colour, cols[0], y)
            ui.text(screen, font, f"#{look['number']}", colour, cols[1], y)
            ui.text(screen, font, row["driver"].upper()[:16 if not tyres else 14], C_HUD_TEXT, cols[2], y)
            total = format_time(row["time"]) if row["finished"] else f"DNF ({row['laps']} laps)"
            ui.text(screen, font, total, C_HUD_TEXT, cols[3], y)
            ui.text(screen, font, format_time(row["best_lap"]), C_HUD_ACCENT, cols[4], y)
            damage = self.race.world.cars[row["car"]].damage
            ui.text(screen, font, f"{damage * 100:.0f}%", C_PINK if damage > 0.5 else C_HUD_TEXT, cols[5], y)
            hits = row["contacts"]
            ui.text(screen, font, f"{hits['caused']} / {hits['received']} / {hits['shared']}", C_HUD_TEXT,
                    cols[6], y)
            ui.text(screen, font, f"{hits['passes']} ({hits['lap_passes']}) / {hits['clean_overtakes']}",
                    C_HUD_TEXT, cols[7], y)
            if tyres:
                per = row.get("wear_per_lap")
                ui.text(screen, font, f"{row['wear'] * 100:.0f}%" + (f"  ({per * 100:.1f})" if per else ""),
                        C_PINK if row["wear"] > 0.75 else C_HUD_TEXT, 136, y)
            y += step
        note_y = y + 0.8 if big else max(51.5, y + 0.6)
        if self.is_replay:
            same = self.race.final_hash == self.recording.final_hash
            if same:
                note, colour = "Replay matched the recorded race exactly.", C_CYAN
            else:
                why = "; ".join(self.problems) or "unknown reason"
                note, colour = f"Replay differs from the recording ({why}).", C_PINK
            ui.text(screen, "small", note, colour, 80, note_y, "center")
        elif self.message:
            ui.text(screen, "small", self.message, C_CYAN, 80, note_y, "center")
        if big:                                    # the choices side by side under the table
            items = self.result_items()
            wide = 140.0 / len(items)
            for i, label in enumerate(items):
                x = 14.0 + i * wide
                if i == self.menu_index:
                    ui.text(screen, "mid", ">", C_PINK, x - 4, 80.0)
                ui.text(screen, "mid", label, C_HUD_ACCENT if i == self.menu_index else C_HUD_TEXT, x, 80.0,
                        shadow=True)
                self.tap_row(i, x - 5, 79.0, wide - 2, 5.5, "menu_index")
            return
        draw_list(ui, screen, self.result_items(), self.menu_index, 62, max(56.0, y + 4.6), 6.2, "mid",
                  owner=self, attr="menu_index", width=44)


# ----------------------------------------------------------------- AI lab

_reference_laps: dict = {}


def scripted_reference(track_name: str):
    """The scripted driver's best lap on a track, for comparison."""
    if track_name not in _reference_laps:
        race = Race(track_name, [(0, "scripted")], laps=2).run(max_seconds=200)
        _reference_laps[track_name] = race.world.cars[0].best_lap
    return _reference_laps[track_name]


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


class LabScreen(Screen):
    """Charts of a training run (refreshed while the trainer runs), a
    generation picker, and ways to watch that generation."""

    ROWS = ["gen", "pack", "top4", "test", "champions", "versus", "back"]
    REFRESH = 1.5

    def __init__(self, app):
        super().__init__(app)
        self.row = 1
        self.timer = 0.0
        self.message = ""
        self.picked = None          # chosen generation; None = follow the latest
        self.test_index = 0
        self.reload()

    # ------------------------------------------------------------ data

    def reload(self) -> None:
        self.runs = evolve.list_runs()
        if self.app.ai_run not in self.runs:
            self.app.ai_run = roster.latest_run()
        run = self.app.ai_run
        self.history = evolve.load_history(evolve.RUNS_DIR / run) if run else []
        self.config = evolve.load_config(evolve.RUNS_DIR / run) if run else {}

    def update(self, seconds: float) -> None:
        self.timer += seconds
        if self.timer >= self.REFRESH:
            self.timer = 0.0
            self.reload()

    def generations(self) -> list[int]:
        return [h["gen"] for h in self.history]

    @property
    def gen(self):
        gens = self.generations()
        if not gens:
            return None
        if self.picked is None:
            return gens[-1]
        return min(gens, key=lambda g: abs(g - self.picked))

    def entry(self):
        gen = self.gen
        return next((h for h in self.history if h["gen"] == gen), None)

    def racing_start(self):
        return next((h["gen"] for h in self.history if h["mode"] == "race"), None)

    def pick(self, delta: int) -> None:
        gens = self.generations()
        if not gens:
            return
        i = max(0, min(len(gens) - 1, gens.index(self.gen) + delta))
        self.picked = None if i == len(gens) - 1 else gens[i]
        self.test_index = 0

    # ------------------------------------------------------------ races

    def start_race(self, track: str, entries: list, laps: int) -> None:
        setup = self.app.setup
        race = Race(track, entries, laps=laps, seed=new_seed(), rolling=True, jitter=True)
        self.app.show(RaceScreen(self.app, race, back=LabScreen))

    def top4_race(self) -> None:
        """The four best drivers of the chosen generation.  Reverse grid:
        the best starts last, so it has to overtake."""
        run, gen = self.app.ai_run, self.gen
        entries = [(3 - rank, roster.champion(run, gen, f"G{gen} #{rank + 1}", rank=rank)) for rank in range(4)]
        self.start_race(self.app.setup["track"], entries, self.app.setup["laps"])

    def test_race(self) -> None:
        """One of the races the chosen generation was scored on, with its
        champion in the seat it was tested in."""
        entry = self.entry()
        scenarios = entry.get("scenarios") if entry else None
        if not scenarios:
            self.message = f"Gen {self.gen} was in driving school: no races yet."
            return
        sc = scenarios[self.test_index % len(scenarios)]
        run = self.app.ai_run
        others = [s for s in range(len(sc["rivals"]) + 1) if s != sc["slot"]]
        entries = [(sc["slot"], roster.champion(run, self.gen, f"Gen {self.gen}"))]
        for slot, rival in zip(others, sc["rivals"]):
            if str(rival).startswith("wreck:"):              # a rival that crashes out (training races)
                from sim import wreck
                entries.append((slot, wreck.WreckDriver(slot=slot, **wreck.parse(rival))))
            elif str(rival).startswith("traffic:"):          # a backmarker in a traffic drill
                from sim import traffic
                entries.append((slot, traffic.TrafficDriver(slot=slot, **traffic.parse(rival))))
            else:
                entries.append((slot, "scripted" if rival == "scripted" else roster.champion(run, rival, f"Gen {rival}")))
        self.start_race(sc["track"], entries, 2)

    def champions_race(self, with_human: bool) -> None:
        gens = self.generations()
        if not gens:
            self.message = "Nothing trained yet."
            return
        run = self.app.ai_run
        picks = roster.spread(gens, 2 if with_human else 3)
        entries = [(0, "human1")] if with_human else []
        for gen in picks:
            entries.append((len(entries), roster.champion(run, gen, f"Gen {gen}")))
        entries.append((len(entries), "scripted"))
        self.start_race(self.app.setup["track"], entries[:4], self.app.setup["laps"])

    # ------------------------------------------------------------ input

    def handle_event(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        key = event.key
        row = self.ROWS[self.row] if self.history else "back"
        if key in BACK:
            self.app.show(MainMenu(self.app))
        elif key in UP and self.history:
            self.row = (self.row - 1) % len(self.ROWS)
            self.app.audio.play("blip")
        elif key in DOWN and self.history:
            self.row = (self.row + 1) % len(self.ROWS)
            self.app.audio.play("blip")
        elif key == pygame.K_PAGEUP:
            self.pick(10)
        elif key == pygame.K_PAGEDOWN:
            self.pick(-10)
        elif key == pygame.K_END:
            self.picked = None
        elif key == pygame.K_HOME:
            self.pick(-10 ** 6)
        elif key in LEFT + RIGHT:
            step = 1 if key in RIGHT else -1
            if row == "test":
                self.test_index += step
            else:
                self.pick(step)
            self.app.audio.play("blip")
        elif key == pygame.K_r and len(self.runs) > 1:
            self.app.ai_run = self.runs[(self.runs.index(self.app.ai_run) + 1) % len(self.runs)]
            self.picked = None
            self.reload()
        elif key == pygame.K_t:
            tracks = Track.available()
            self.app.setup["track"] = tracks[(tracks.index(self.app.setup["track"]) + 1) % len(tracks)]
        elif key in ACCEPT:
            self.app.audio.play("select")
            self.message = ""
            if row == "back":
                self.app.show(MainMenu(self.app))
            elif row == "pack":
                self.app.show(PackScreen(self.app, self.app.ai_run, self.gen))
            elif row == "top4":
                self.top4_race()
            elif row == "test":
                self.test_race()
            elif row == "champions":
                self.champions_race(with_human=False)
            elif row == "versus":
                self.champions_race(with_human=True)

    # ------------------------------------------------------------ draw

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        ui.text(screen, "big", "AI LAB", C_HUD_ACCENT, 4, 3, shadow=True)
        if not self.history:
            lines = [
                "No trained drivers yet.",
                "",
                "Open a second terminal in the sprint folder, switch on the",
                "virtual environment, and run:",
                "",
                "        py train.py",
                "",
                "Leave it running. This screen updates as each generation finishes.",
            ]
            for k, line in enumerate(lines):
                ui.text(screen, "mid", line, C_HUD_ACCENT if "train.py" in line else C_HUD_TEXT, 12, 18 + k * 5)
            draw_list(ui, screen, ["BACK"], 0, 14, 70, 6, "mid", owner=self, attr="_unused", width=30)
            return

        gens = self.generations()
        tracks = list(self.history[-1]["exam"].keys())
        colours = [C_CYAN, C_PINK, C_HUD_ACCENT, (60, 220, 110)]
        start = self.racing_start()
        marker = (start, "racing school") if start else None
        exams = [h["exam"] for h in self.history]

        def avg(key, scale=1.0):
            return [None if _mean([e[t][key] for t in e]) is None else _mean([e[t][key] for t in e]) * scale
                    for e in exams]

        ui.chart(screen, 3, 10.5, 53, 37.5, "BEST LAP ALONE (s)", gens,
                 [(t, colours[k % 4], [e[t]["solo_best_lap"] for e in exams]) for k, t in enumerate(tracks)],
                 "{:.1f}", marker)
        ui.chart(screen, 58, 10.5, 53, 37.5, "RACE FROM LAST ON GRID", gens,
                 [("place (1 = won)", C_HUD_TEXT, avg("race_place")), ("passes", C_CYAN, avg("race_overtakes")),
                  ("hits caused", C_PINK, avg("race_fault"))], "{:.0f}", marker, floor=0.0)
        ui.chart(screen, 3, 50, 53, 36, "DAMAGE AND DRAFTING (%)", gens,
                 [("damage", C_PINK, avg("race_damage", 100.0)), ("in draft", C_CYAN, avg("race_draft", 100.0))],
                 "{:.0f}", marker, floor=0.0)
        ui.chart(screen, 58, 50, 53, 36, "SCORE OF THE GENERATION", gens,
                 [("best", C_CYAN, [h["best"] for h in self.history]),
                  ("average", (150, 140, 200), [h["mean"] for h in self.history])], "{:.2f}", marker)

        # Right-hand column: run facts and the menu.
        x = 114
        entry = self.entry()
        arch = self.config.get("arch")
        name = self.config.get("name")
        title = f"{name.upper()}  ({self.config.get('style', 'balanced')})" if name else f"RUN '{self.app.ai_run}'"
        ui.text(screen, "small", title, C_HUD_ACCENT if name else C_HUD_DIM, x, 4.0)
        if arch:
            from ai.brain import describe
            ui.text(screen, "small", describe(arch), C_HUD_DIM, x, 6.6)
        school = "racing school" if entry["mode"] == "race" else "driving school"
        rows = {
            "gen": f"GEN < {self.gen} >" + ("" if self.picked else "  latest"),
            "pack": "GHOST PACK",
            "top4": "TOP 4 RACE",
            "test": f"TEST RACE < {self.test_index % max(1, len(entry.get('scenarios') or [1])) + 1}"
                    f"/{len(entry.get('scenarios') or [])} >" if entry.get("scenarios") else "TEST RACE  (none)",
            "champions": "CHAMPIONS RACE",
            "versus": "YOU v CHAMPIONS",
            "back": "BACK",
        }
        y = 12.0
        for i, row in enumerate(self.ROWS):
            selected = i == self.row
            if selected:
                ui.text(screen, "mid", ">", C_PINK, x - 3, y)
            ui.text(screen, "mid", rows[row], C_HUD_ACCENT if selected else C_HUD_TEXT, x, y, shadow=True)
            if row in ("gen", "test"):
                self.tap_value(i, x - 3, y - 0.6, 45, 5.2, attr="row")
            else:
                self.tap_row(i, x - 3, y - 0.6, 45, 5.2, attr="row")
            if row == "gen":
                y += 4.4
                ui.text(screen, "small", f"{school}, of {gens[-1]}", C_HUD_DIM, x, y)
                y += 4.0
            else:
                y += 5.4
        e = entry["exam"]
        y += 1.0
        ui.text(screen, "small", f"GEN {self.gen} CHAMPION", C_HUD_ACCENT, x, y)
        for t in tracks:
            y += 3.0
            lap = e[t]["solo_best_lap"]
            ref = scripted_reference(t)
            place = f"P{e[t]['race_place']}" if e[t]["race_finished"] else "DNF"
            ui.text(screen, "small", f"{t[:5]} {lap:.2f}s (ai) v {ref:.2f}s" if lap else f"{t[:5]} no lap",
                    C_HUD_TEXT, x, y)
            y += 2.6
            ui.text(screen, "small", f"  {place}, {e[t]['race_overtakes']} passes, "
                    f"{e[t]['race_fault']:g} hits", C_HUD_DIM, x, y)
        ui.text(screen, "small", f"race track {self.app.setup['track'].upper()}", C_HUD_DIM, x, 80.5)
        if self.message:
            ui.text(screen, "small", self.message, C_PINK, x, 83.2)
        ui.text(screen, "small", "UP/DOWN choose   LEFT/RIGHT change   PGUP/PGDN gen +/-10   END latest   "
                "T track   R run   ESC back", C_HUD_DIM, WORLD_W / 2, 88.6, "midbottom")


class PackScreen(Screen):
    """Watch a whole generation drive at once, as ghosts, exactly as it was
    tested in driving school, and step through the generations."""

    BUTTONS_Y = HUD_H + 1.0          # under the HUD strip

    def __init__(self, app, run: str, gen: int | None = None):
        super().__init__(app)
        self.run = run
        self.run_dir = evolve.RUNS_DIR / run
        self.arch = evolve.load_config(self.run_dir)["arch"]
        self.track_name = app.setup["track"]
        self.auto = True
        self.accumulator = 0.0
        self.alpha = 1.0
        self.wait = 0.0
        self.gens = evolve.list_generations(self.run_dir)
        self.load(gen if gen is not None else self.gens[0])

    def load(self, gen: int) -> None:
        self.gens = evolve.list_generations(self.run_dir)
        gen = min(self.gens, key=lambda g: abs(g - gen))
        self.gen = gen
        data = evolve.load_generation(self.run_dir, gen)
        setup = evolve.solo_setup(gen)          # the conditions it was tested in
        self.pack = evolve.PackRun(data["pop"], self.arch, self.track_name, slot=setup["slot"],
                                   damage=setup["damage"])
        self.renderer = self.app.renderer_for(self.pack.track)
        self.accumulator = 0.0
        self.wait = 0.0

    def step_generation(self, delta: int) -> None:
        i = self.gens.index(self.gen) + delta
        self.load(self.gens[max(0, min(len(self.gens) - 1, i))])

    def buttons(self) -> list[tuple]:
        return [("< GEN", pygame.K_LEFT), ("GEN >", pygame.K_RIGHT), ("TRACK", pygame.K_t), ("AUTO", pygame.K_a),
                ("BACK", pygame.K_ESCAPE)]

    def handle_event(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key in BACK:
            self.app.show(LabScreen(self.app))
        elif event.key in RIGHT:
            self.step_generation(1)
        elif event.key in LEFT:
            self.step_generation(-1)
        elif event.key == pygame.K_PAGEUP:
            self.step_generation(10)
        elif event.key == pygame.K_PAGEDOWN:
            self.step_generation(-10)
        elif event.key == pygame.K_HOME:
            self.load(self.gens[0])
        elif event.key == pygame.K_END:
            self.load(evolve.list_generations(self.run_dir)[-1])
        elif event.key == pygame.K_a:
            self.auto = not self.auto
        elif event.key == pygame.K_t:
            tracks = Track.available()
            self.track_name = tracks[(tracks.index(self.track_name) + 1) % len(tracks)]
            self.app.setup["track"] = self.track_name
            self.load(self.gen)
        elif event.key in ACCEPT:
            self.load(self.gen)

    def update(self, seconds: float) -> None:
        if self.pack.done:
            # Pause on the final positions, then move on.
            self.alpha = 1.0
            self.wait += seconds
            if self.wait > 1.5:
                self.gens = evolve.list_generations(self.run_dir)
                later = [g for g in self.gens if g > self.gen]
                if self.auto and later:
                    self.load(later[0])
                elif self.auto:
                    self.load(self.gen)       # newest one: run it again while we wait
            return
        if pygame.key.get_pressed()[pygame.K_f]:
            seconds *= 4.0
        self.accumulator += min(seconds, MAX_FRAME_TIME)
        while self.accumulator >= tuning.DT and not self.pack.done:
            self.pack.step()
            self.accumulator -= tuning.DT
        self.alpha = self.accumulator / tuning.DT

    def on_resize(self) -> None:
        self.renderer = self.app.renderer_for(self.pack.track)

    def draw(self, screen) -> None:
        ui = self.app.ui
        pack = self.pack
        world = pack.world
        totals = pack.progress.total
        leader = max(range(pack.count), key=lambda i: totals[i])
        screen.fill((0, 0, 0))
        self.renderer.draw_pack(screen, world, self.alpha, leader)
        strip = ui.rect(0, 0, WORLD_W, HUD_H)
        pygame.draw.rect(screen, (12, 8, 28), strip)
        pygame.draw.line(screen, C_HUD_ACCENT, strip.bottomleft, strip.bottomright, max(1, int(ui.unit * 0.3)))
        ui.text(screen, "small", "GENERATION", C_HUD_DIM, 3, 1.0)
        ui.text(screen, "big", f"{self.gen}", C_HUD_ACCENT, 3, 3.6)
        ui.text(screen, "small", f"of {self.gens[-1]}", C_HUD_DIM, 15, 5.4)
        ui.text(screen, "small", "STILL DRIVING", C_HUD_DIM, 34, 1.0)
        ui.text(screen, "big", f"{pack.alive}/{pack.count}", C_CYAN, 34, 3.6)
        ui.text(screen, "small", "LEADER HAS DONE", C_HUD_DIM, 64, 1.0)
        ui.text(screen, "big", f"{max(totals[leader], 0.0) / pack.track.length:.2f} laps", C_HUD_ACCENT, 64, 3.6)
        laps = [car.best_lap for car in world.cars if car.best_lap is not None]
        ui.text(screen, "small", "BEST LAP SO FAR", C_HUD_DIM, 100, 1.0)
        ui.text(screen, "big", format_time(min(laps) if laps else None), C_HUD_TEXT, 100, 3.6)
        setup = evolve.solo_setup(self.gen)
        ui.text(screen, "small", f"start place {setup['slot'] + 1}, starting damage {setup['damage'] * 100:.0f}%",
                C_HUD_DIM, 64, 8.2)
        ui.text(screen, "small", "TIME", C_HUD_DIM, 136, 1.0)
        ui.text(screen, "big", f"{world.time:4.1f}s", C_HUD_TEXT, 136, 3.6)
        mode = "AUTO: next generation follows" if self.auto else "AUTO OFF"
        ui.text(screen, "small", f"LEFT/RIGHT generation   PGUP/PGDN jump 10   T track   A {mode}   "
                "hold F fast   ESC back", C_HUD_TEXT, WORLD_W / 2, WORLD_H - 0.8, "midbottom", shadow=True)
