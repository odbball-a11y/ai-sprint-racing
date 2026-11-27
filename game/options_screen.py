"""Options: switch physics elements and AI "hands" on and off (sim/options.py).

For each switch the screen shows what the original cars need, measured
(config/options_needs.json, from options_ablation.py and the hands report):
MUST (some driver struggles with it changed), BEST (some driver is slower),
or EITHER (no driver is hurt; some are even quicker).  The NEEDS OF row picks
one driver to see what that car needs, or all of them together.  The right
panel says who copes with the highlighted switch changed and who struggles.
Drivers brought up with their own hands or a no-ABS car (Handy Hal) keep
them whatever is set here.

TRACK BACKGROUNDS is looks only (render.toggle_scenery): the themed pictures
round the tracks, or the plain grass-and-wall painting.
"""
from __future__ import annotations

import json
from pathlib import Path

import pygame

from sim import options

from . import render
from .render import C_CYAN, C_HUD_ACCENT, C_HUD_DIM, C_HUD_TEXT, C_PINK, WORLD_W

NEEDS_FILE = Path(__file__).resolve().parent.parent / "config" / "options_needs.json"
C_GOOD = (90, 230, 120)
C_WARN = (255, 150, 60)
C_BAD = (255, 80, 90)
GRADE_COLOUR = {"copes": C_GOOD, "slower": C_WARN, "suffers": C_BAD}
GRADE_TITLE = {"copes": "FINE", "slower": "SLOWER", "suffers": "STRUGGLES"}
RANK = {"copes": 0, "slower": 1, "suffers": 2}
STRENGTH = {"suffers": "MUST", "slower": "BEST", "copes": "EITHER"}

DRIVER_ROW = "NEEDS OF"
SCENERY_ROW = "TRACK BACKGROUNDS"
EXTRA = ["RESET: AS OUR CARS NEED", "BACK"]


def load_needs(path: Path | None = None) -> dict:
    try:
        return json.loads(Path(path or NEEDS_FILE).read_text())
    except (OSError, ValueError):
        return {}


def who(needs: dict, key: str) -> dict:
    """Driver names by grade for one switch moved away from its default."""
    out = {"copes": [], "slower": [], "suffers": []}
    for name, row in needs.get("drivers", {}).items():
        r = row.get(key)
        if r:
            out[r["grade"]].append(name)
    return out


def need(needs: dict, key: str, driver: str | None = None) -> tuple[bool, str]:
    """(setting the cars want, how much: "MUST" / "BEST" / "EITHER", or "?"
    when not measured) for one driver, or the worst over all of them."""
    rows = needs.get("drivers", {})
    names = [driver] if driver else list(rows)
    grades = [rows[n][key]["grade"] for n in names if key in rows.get(n, {})]
    if not grades:
        return options.DEFAULTS[key], "?"
    return options.DEFAULTS[key], STRENGTH[max(grades, key=RANK.get)]


def recommended(needs: dict, driver: str | None = None) -> dict:
    """The settings that suit the cars: what they were trained with, except
    where no driver is hurt either way (left as the player has it)."""
    out = dict(options.SETTINGS)
    for key in options.ORDER:
        want, how = need(needs, key, driver)
        if how != "EITHER":
            out[key] = want
    return out


class OptionsScreen:
    def __init__(self, app):
        self.app = app
        self.needs = load_needs()
        self.drivers = list(self.needs.get("drivers", {}))
        self.driver_i = -1                      # -1: all our cars
        physics = [k for k in options.ORDER if k in options.PHYSICS]
        self.items = ([SCENERY_ROW, DRIVER_ROW] + physics + list(options.LEVEL_KEYS)
                      + [k for k in options.ORDER if k not in options.PHYSICS] + EXTRA)
        self.selected = 2                       # the first physics switch
        self.note = ""

    @property
    def driver(self) -> str | None:
        return self.drivers[self.driver_i] if 0 <= self.driver_i < len(self.drivers) else None

    # ------------------------------------------------------------- input

    def toggle(self, key: str) -> None:
        if key in options.FORCED:                  # the Full Physics stable is in use
            self.note = "Locked on: STABLE - FULL PHYSICS is in use (choose STABLE on the main menu to change it)."
            return
        options.set(key, not options.SETTINGS[key])
        options.save()
        self.note = ""

    def handle_event(self, event) -> None:
        from .screens import ACCEPT, BACK, DOWN, LEFT, RIGHT, UP, MainMenu
        if event.type != pygame.KEYDOWN:
            return
        if event.key in UP + DOWN:
            self.selected = (self.selected + (1 if event.key in DOWN else -1)) % len(self.items)
            self.app.audio.play("blip")
            return
        choice = self.items[self.selected]
        if event.key in BACK or (event.key in ACCEPT and choice == "BACK"):
            self.app.audio.play("select")
            self.app.show(MainMenu(self.app))
        elif choice == SCENERY_ROW and event.key in ACCEPT + LEFT + RIGHT:
            render.toggle_scenery()
            self.note = ""
            self.app.audio.play("select")
        elif choice == DRIVER_ROW and event.key in ACCEPT + LEFT + RIGHT:
            n = len(self.drivers) + 1
            self.driver_i = (self.driver_i + 1 + (-1 if event.key in LEFT else 1)) % n - 1
            self.app.audio.play("blip")
        elif choice in options.OPTIONS and event.key in ACCEPT + LEFT + RIGHT:
            self.toggle(choice)
            self.app.audio.play("select")
        elif choice in options.LEVELS and event.key in ACCEPT + LEFT + RIGHT:
            step = options.LEVELS[choice][4]
            value = options.SETTINGS[choice]
            if event.key in ACCEPT:
                value = options.DEFAULTS[choice]          # Enter: back to what the cars were trained with
            else:
                value += step if event.key in RIGHT else -step
            options.set(choice, value)
            options.save()
            self.note = ""
            self.app.audio.play("blip")
        elif choice in options.LEVELS and event.key == pygame.K_s:
            for k, v in options.TYRE_SAVING.items():
                options.SETTINGS[k] = v
            options.apply_hands()
            options.save()
            self.note = "Tyre-saving setup on (the cars were not trained like this)."
            self.app.audio.play("select")
        elif choice == EXTRA[0] and event.key in ACCEPT:
            for k, v in recommended(self.needs, self.driver).items():
                options.SETTINGS[k] = v
            for k in options.LEVEL_KEYS:
                options.SETTINGS[k] = options.DEFAULTS[k]
            options.apply_hands()
            options.save()
            who_ = self.driver or "every original car"
            self.note = f"Set for {who_}: each MUST and BEST switch as it was trained."
            self.app.audio.play("select")

    def update(self, seconds: float) -> None:
        pass

    def on_resize(self) -> None:
        pass

    # -------------------------------------------------------------- draw

    def problems(self) -> tuple[int, int]:
        """(MUST switches set against the cars, BEST ones)."""
        must = best = 0
        for key in options.ORDER:
            want, how = need(self.needs, key, self.driver)
            if options.SETTINGS[key] != want:
                must += how in ("MUST", "?")
                best += how == "BEST"
        return must, best

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        ui.text(screen, "big", "OPTIONS", C_HUD_ACCENT, 8, 4, shadow=True)
        must, best = self.problems()
        whose = self.driver or "the original AI cars"
        if must:
            ui.text(screen, "small", f"{must} SWITCH{'ES' if must > 1 else ''} AGAINST WHAT {whose.upper()} "
                    f"{'NEEDS' if self.driver else 'NEED'}: they will struggle", C_BAD, 8, 12)
        elif best:
            ui.text(screen, "small", f"{best} switch{'es' if best > 1 else ''} not as {whose} "
                    f"{'likes' if self.driver else 'like'} best: a little slower", C_WARN, 8, 12)
        else:
            ui.text(screen, "small", f"Everything as {whose} {'needs' if self.driver else 'need'}: "
                    "drives at its best", C_GOOD, 8, 12)

        x_label, x_now, x_need = 10, 60, 72
        y = 17.0
        step = 3.45
        for i, key in enumerate(self.items):
            sel = i == self.selected
            if key == SCENERY_ROW:                    # looks, not physics: top right, by itself
                self.draw_scenery_row(screen, i, sel)
                continue
            if key == "scrub":
                y += 2.6
                ui.text(screen, "small", "PHYSICS", C_HUD_DIM, x_label, y - 3.8)
                ui.text(screen, "small", "NOW", C_HUD_DIM, x_now, y - 3.8)
                ui.text(screen, "small", "NEEDED", C_HUD_DIM, x_need, y - 3.8)
            if key == options.LEVEL_KEYS[0]:
                y += 2.6
                ui.text(screen, "small", "TYRES (with TYRE WEAR on)   Left/Right change   Enter: as trained   "
                        "S: tyre-saving setup", C_HUD_DIM, x_label, y - 3.6)
                first = i                              # click "S: tyre-saving setup"
                ui.tap_units(x_label + 62, y - 3.9, 24, 3.0, (pygame.K_s,),
                             lambda first=first: setattr(self, "selected", first))
            if key == options.RULES[0]:
                y += 0.5                                     # clear of the small tyre rows
            if key == "input_limits":
                y += 3.8
                ui.text(screen, "small", "AI HANDS", C_HUD_DIM, x_label, y - 3.6)
            if key == EXTRA[0]:
                y += 1.5
            if sel:
                ui.text(screen, "mid", ">", C_PINK, x_label - 4, y)
            colour = C_HUD_ACCENT if sel else C_HUD_TEXT
            pick = (lambda i=i: setattr(self, "selected", i))
            tall = 3.0 if key in options.LEVELS else step
            if key in options.LEVELS or key == DRIVER_ROW:  # label selects; value halves: Left / Right
                vx = x_now - 3 if key in options.LEVELS else x_label + 22
                ui.tap_units(x_label - 4, y - 0.4, vx - x_label + 4, tall, (), pick)
                ui.tap_units(vx, y - 0.4, 8, tall, (pygame.K_LEFT,), pick)
                ui.tap_units(vx + 8, y - 0.4, 8 if key in options.LEVELS else 50, tall, (pygame.K_RIGHT,), pick)
            else:                                          # switches, RESET, BACK: click = Enter
                ui.tap_units(x_label - 4, y - 0.4, 84, tall, (pygame.K_RETURN,), pick)
            if key == DRIVER_ROW:
                name = self.driver or "ALL OUR CARS"
                ui.text(screen, "mid", f"NEEDS OF:  < {name.upper()} >", colour, x_label, y, shadow=True)
            elif key in options.OPTIONS:
                on = options.SETTINGS[key]
                want, how = need(self.needs, key, self.driver)
                fits = how == "EITHER" or on == want
                ui.text(screen, "mid", options.label(key), colour, x_label, y, shadow=True)
                ui.text(screen, "mid", "ON" if on else "OFF",
                        C_GOOD if fits else (C_WARN if how == "BEST" else C_BAD), x_now, y, shadow=True)
                if how == "EITHER":
                    ui.text(screen, "mid", "EITHER", C_HUD_DIM, x_need, y)
                else:
                    ui.text(screen, "mid", f"{'TRAINED' if how == '?' else how} {'ON' if want else 'OFF'}",
                            C_CYAN if how != "BEST" else (120, 180, 220), x_need, y)
            elif key in options.LEVELS:
                value = options.SETTINGS[key]
                trained = options.DEFAULTS[key]
                wear_on = options.SETTINGS["tyre_wear"]
                ui.text(screen, "small", options.LEVELS[key][0], colour if wear_on else C_HUD_DIM, x_label + 2,
                        y + 0.5, shadow=True)
                ui.text(screen, "small", options.level_label(key, value),
                        (C_GOOD if value == trained else C_WARN) if wear_on else C_HUD_DIM, x_now, y + 0.5,
                        shadow=True)
                ui.text(screen, "small", f"TRAINED {options.level_label(key, trained)}", C_CYAN, x_need, y + 0.5)
                y -= step - 3.0                       # tyre rows are small: closer together
            elif key == EXTRA[0]:
                ui.text(screen, "mid", f"RESET: AS {(self.driver or 'OUR CARS').upper()} "
                        f"{'NEEDS' if self.driver else 'NEED'}", colour, x_label, y, shadow=True)
            else:
                ui.text(screen, "mid", key, colour, x_label, y, shadow=True)
            y += step

        self.draw_detail(screen, self.items[self.selected])
        if self.note:
            ui.text(screen, "small", self.note, C_GOOD, 98, 80.5)
        ui.text(screen, "small", "ARROWS move    ENTER / LEFT / RIGHT switch    ESC back    "
                "(Handy Hal keeps his own hands and no-ABS car)", C_HUD_DIM, WORLD_W / 2, 87.6, "center")

    def draw_scenery_row(self, screen, i: int, sel: bool) -> None:
        ui = self.app.ui
        x, y = 102.0, 7.0
        if sel:
            ui.text(screen, "mid", ">", C_PINK, x - 4, y)
        ui.text(screen, "mid", SCENERY_ROW, C_HUD_ACCENT if sel else C_HUD_TEXT, x, y, shadow=True)
        ui.text(screen, "mid", "ON" if render.SCENERY_ON else "OFF",
                C_GOOD if render.SCENERY_ON else C_WARN, x + 40, y, shadow=True)
        ui.tap_units(x - 4, y - 0.8, 52, 4.2, (pygame.K_RETURN,), lambda: setattr(self, "selected", i))

    def draw_detail(self, screen, key: str) -> None:
        """Right panel: what the highlighted switch does and who it hurts."""
        ui = self.app.ui
        x, y, w = 98, 16, 58
        ui.panel(screen, x, y, w, 62)
        x += 2.5
        y += 2.5
        if key == SCENERY_ROW:
            ui.text(screen, "mid", key, C_HUD_ACCENT, x, y)
            y += 5
            for line in ("ON: themed scenery round every track",
                         "(desert, jungle, lakes, autumn, docks,",
                         "American oval stands and more).",
                         "",
                         "OFF: the plain grass-and-wall tracks.",
                         "",
                         "Looks only: the road, walls and driving",
                         "are the same either way."):
                ui.text(screen, "small", line, C_HUD_TEXT, x, y)
                y += 3.4
            return
        if key in options.LEVELS:
            self.draw_level(screen, key, x, y)
            return
        if key not in options.OPTIONS:
            lines = ["MUST: a driver struggles if it is changed.",
                     "BEST: a driver is a little slower.",
                     "EITHER: nobody is hurt (some are quicker).",
                     "",
                     "NEEDS OF (left / right): one car, or all.",
                     "",
                     "Every car was trained with tyre scrub,",
                     "friction circle, front/rear grip and",
                     "weight transfer ON; brake lock-up, dirty",
                     "air, tyre wear and AI hands OFF.",
                     "",
                     "Options apply to races in the game, and",
                     "to training set to MY OPTIONS (Create or",
                     "Upskill).  Replays play back with the",
                     "physics they were raced on."]
            for line in lines:
                ui.text(screen, "small", line, C_HUD_TEXT, x, y)
                y += 3.4
            return
        ui.text(screen, "mid", options.label(key), C_HUD_ACCENT, x, y)
        y += 5
        ui.text(screen, "small", options.help_text(key), C_HUD_TEXT, x, y)
        y += 4.5
        trained = options.DEFAULTS[key]
        ui.text(screen, "small", f"Our cars were trained with it {'ON' if trained else 'OFF'}.", C_CYAN, x, y)
        y += 4.5
        flip = "OFF" if trained else "ON"
        if self.driver:
            r = self.needs.get("drivers", {}).get(self.driver, {}).get(key)
            if not r:
                ui.text(screen, "small", "Not measured for this driver.", C_HUD_DIM, x, y)
                return
            ui.text(screen, "small", f"{self.driver} with it {flip}:", C_HUD_DIM, x, y)
            y += 4.2
            ui.text(screen, "mid", GRADE_TITLE[r["grade"]], GRADE_COLOUR[r["grade"]], x, y)
            y += 5
            ui.text(screen, "small", f"solo lap {r['lap']:+.1%} ({'slower' if r['lap'] > 0 else 'quicker'})",
                    C_HUD_TEXT, x, y)
            y += 3.6
            ui.text(screen, "small", f"race score {r['overall']:+.1f} s per minute", C_HUD_TEXT, x, y)
        else:
            groups = who(self.needs, key)
            if not any(groups.values()):
                ui.text(screen, "small", "Not measured yet (run options_ablation.py).", C_HUD_DIM, x, y)
                return
            ui.text(screen, "small", f"Turned {flip}, today's drivers:", C_HUD_DIM, x, y)
            y += 4.2
            for grade in ("suffers", "slower", "copes"):
                names = groups[grade]
                if not names:
                    continue
                ui.text(screen, "small", f"{GRADE_TITLE[grade]} ({len(names)})", GRADE_COLOUR[grade], x, y)
                y += 3.4
                line = ""
                for n in names:
                    piece = (", " if line else "") + n
                    if len(line + piece) > 44:
                        ui.text(screen, "small", line + ",", C_HUD_TEXT, x + 1.5, y)
                        y += 3.2
                        line = n
                    else:
                        line += piece
                if line:
                    ui.text(screen, "small", line, C_HUD_TEXT, x + 1.5, y)
                    y += 3.8
        t = self.needs.get("thresholds", {})
        if t:
            ui.text(screen, "small", f"fine: lap <{t['lap_ok']:.0%} slower and race score drop <{t['overall_ok']:.0f} s/min",
                    C_HUD_DIM, x, 70.5)
            ui.text(screen, "small", f"struggles: lap >{t['lap_bad']:.0%} slower or drop >{t['overall_bad']:.0f} s/min",
                    C_HUD_DIM, x, 74)

    def draw_level(self, screen, key: str, x: float, y: float) -> None:
        """Right panel for a tyre slider: what it does, what the cars were trained with, what it costs."""
        ui = self.app.ui
        label, trained, low, high, _, text = options.LEVELS[key]
        ui.text(screen, "mid", label, C_HUD_ACCENT, x, y)
        y += 5
        words, line = text.split(), ""
        for w in words:
            if len(line) + len(w) + 1 > 46:
                ui.text(screen, "small", line, C_HUD_TEXT, x, y)
                y += 3.4
                line = w
            else:
                line = (line + " " + w).strip()
        if line:
            ui.text(screen, "small", line, C_HUD_TEXT, x, y)
            y += 3.4
        y += 1.5
        ui.text(screen, "small", f"Range {options.level_label(key, low)} to {options.level_label(key, high)}. "
                f"Our cars were trained at {options.level_label(key, trained)}.", C_CYAN, x, y)
        y += 4.2
        if not options.SETTINGS["tyre_wear"]:
            ui.text(screen, "small", "TYRE WEAR is OFF: this does nothing until it is on.", C_WARN, x, y)
            y += 4.2
        if key == "tyre_grip_loss":
            rows = [("Measured (scripted car, Speedway):", C_HUD_DIM),
                    ("12%: a worn-out tyre costs 0.2 s a lap (1.5%)", C_HUD_TEXT),
                    ("   racing flat out is quicker than saving", C_HUD_TEXT),
                    ("50%: a worn-out tyre costs 7.3 s a lap (53%)", C_HUD_TEXT),
                    ("   with 2x wear, easing off saved 12 s in 10 laps", C_HUD_TEXT),
                    ("Kinnamna learned to save tyres at 50% + 2x:", C_GOOD),
                    ("   about a third less wear in 100 generations", C_GOOD)]
        elif key == "tyre_wear_rate":
            rows = [("Measured (scripted car, Speedway, 10 laps):", C_HUD_DIM),
                    ("1x: tyres about 89% used by the finish", C_HUD_TEXT),
                    ("2x: worn out by about lap 4", C_HUD_TEXT),
                    ("Faster wear with little grip loss costs little;", C_HUD_TEXT),
                    ("raise the grip loss too for saving to pay.", C_HUD_TEXT)]
        else:                                          # grip curve, wear from sliding
            rows = [("Tyre-saving setup (press S), measured:", C_HUD_DIM),
                    ("1.5x wear, 70% loss, cliff 3, sliding 2x", C_HUD_TEXT),
                    ("smooth 90% pace: 142 s, 22-27% tyre left", C_GOOD),
                    ("full pace: 150 s, falls off the cliff", C_WARN),
                    ("overdriving (sliding): 163-203 s", C_BAD),
                    ("Steady curve or wear mostly from rolling:", C_HUD_DIM),
                    ("the tyres run out whatever the driver does.", C_HUD_TEXT)]
        for line, colour in rows:
            ui.text(screen, "small", line, colour, x, y)
            y += 3.4
        ui.text(screen, "small", "Applies to races and to training set up from your options", C_HUD_DIM, x, 70.5)
        ui.text(screen, "small", "(Race Academy, MY OPTIONS), on the CPU and the GPU.", C_HUD_DIM, x, 74)
