"""TRAINING MENU (main menu, and from the Upskill screen in the MY TRAINING PLAN
style): the training plan an upskill in that style uses (ai/rewards.py).

Three pages, switched on the top row (Enter / Left / Right) or with Tab:
  TRAINING PLAN   what the car trains on: track, race length, field size, solo
                  driving share, opponents, and which reward page scores it
  SECONDS         SECONDS FOR EVERYTHING rewards (sliders, in seconds)
  A+C             AGGRESSION + CAUTION: base personality and multipliers
The panel under the list says what the highlighted setting does.  Changes are
saved at once.  Nothing here changes championships, Track School, Race Academy
or the other upskill styles.
"""
from __future__ import annotations

import pygame

from ai import rewards, stable

from .render import C_CYAN, C_HUD_ACCENT, C_HUD_DIM, C_HUD_TEXT, C_PINK, WORLD_W
from .screens import ACCEPT, BACK, DOWN, LEFT, RIGHT, UP, Screen

C_CHANGED = (255, 150, 60)
RESET = "RESET THIS PAGE TO DEFAULTS"
PAGES = ["plan", "pace", "sliders"]
PAGE_NAMES = {"plan": "TRAINING PLAN", "pace": "REWARDS: SECONDS FOR EVERYTHING",
              "sliders": "REWARDS: AGGRESSION + CAUTION"}
PLAN_ROWS = ["focus", "laps", "field", "solo_share", "scoring", "scripted", "self"]
PLAN_LABELS = {"focus": "TRACK", "laps": "RACE LENGTH", "field": "FIELD SIZE", "solo_share": "SOLO DRIVING",
               "scoring": "SCORED ON", "scripted": "OPPONENTS: SCRIPTED", "self": "OPPONENTS: ITSELF"}


def wrap(ui, font: str, text: str, width: float) -> list[str]:
    """Lines of `text` no wider than `width` world units."""
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and ui.fonts[font].size(trial)[0] / ui.unit > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + ([line] if line else [])


def shown(value: float, unit: str) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return f"x{text}" if unit == "x" else f"{text} {unit}"


class RewardsScreen(Screen):
    def __init__(self, app, back=None, car: dict | None = None):
        """`back`: called on Esc (default: the main menu); `car`: {"aggression",
        "caution"} of the car being upskilled, for the A+C page's points."""
        super().__init__(app)
        rewards.load()
        self.back_to = back
        self.car = car
        self.page = "plan"
        self.row = 0

    # ------------------------------------------------------------- rows
    def rows(self) -> list[str]:
        if self.page == "plan":
            return ["mode"] + PLAN_ROWS + [RESET]
        base = ["base:aggression", "base:caution"] if self.page == "sliders" else []
        return ["mode"] + base + [i[0] for i in rewards.ITEMS[self.page]] + [RESET]

    def save(self) -> None:
        rewards.save()

    def nudge(self, key: str, steps: int) -> None:
        _, _, _, low, high, step, _, _ = rewards.item(self.page, key)
        value = rewards.SETTINGS[self.page][key] + steps * step
        rewards.SETTINGS[self.page][key] = round(min(high, max(low, value)), 4)
        self.save()

    def nudge_base(self, key: str, steps: int) -> None:
        """THE CAR'S OWN, 0.0, 0.1 ... 1.0."""
        now = rewards.BASE[key]
        n = (-1 if now is None else round(now * 10)) + steps
        rewards.BASE[key] = None if n < 0 else min(10, n) / 10
        self.save()

    def nudge_plan(self, key: str, steps: int) -> None:
        p = rewards.PLAN
        if key == "focus":
            options = [None] + rewards.TRACK_KEYS
            p["focus"] = options[(options.index(p["focus"]) + steps) % len(options)]
        elif key == "laps":
            p["laps"] = min(rewards.LAPS[1], max(rewards.LAPS[0], p["laps"] + steps))
        elif key == "field":
            p["field"] = min(rewards.FIELD[1], max(rewards.FIELD[0], p["field"] + steps))
        elif key == "solo_share":
            p["solo_share"] = round(min(rewards.SOLO[1], max(rewards.SOLO[0], p["solo_share"] + 0.1 * steps)), 2)
        elif key == "scoring":
            p["scoring"] = "sliders" if p["scoring"] == "pace" else "pace"
        elif key in ("scripted", "self"):
            if key in p["partners"]:
                p["partners"] = [k for k in p["partners"] if k != key]
            else:
                p["partners"] = [key] + p["partners"]
        self.save()

    def effective(self, key: str) -> float | None:
        """What this A+C reward comes to for the car (or a 0.5 / 0.5 car), multiplier included."""
        car = self.car or {"aggression": 0.5, "caution": 0.5}
        w = rewards.race_weights(dict(rewards.snapshot(), plan=dict(rewards.PLAN, scoring="sliders")),
                                 car["aggression"], car["caution"])
        value = w.get(key)
        if key == "tyre_care":                     # points per whole set of tyres used
            from ai import evolve
            return value * evolve.TYRE_CARE_POINTS
        return value[0] if isinstance(value, (list, tuple)) else value

    # ------------------------------------------------------------- input
    def leave_menu(self) -> None:
        if self.back_to:
            self.back_to()
        else:
            from .screens import MainMenu
            self.app.show(MainMenu(self.app))

    def turn_page(self, step: int = 1) -> None:
        self.page = PAGES[(PAGES.index(self.page) + step) % len(PAGES)]
        self.row = min(self.row, len(self.rows()) - 1)

    def buttons(self) -> list[tuple]:
        return [("TURN PAGE", pygame.K_TAB), ("BACK", pygame.K_ESCAPE)]

    def handle_event(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        rows = self.rows()
        what = rows[self.row]
        if event.key in BACK:
            self.leave_menu()
        elif event.key == pygame.K_TAB:
            self.turn_page()
        elif event.key in UP + DOWN:
            self.row = (self.row + (1 if event.key in DOWN else -1)) % len(rows)
        elif event.key in LEFT + RIGHT:
            step = 1 if event.key in RIGHT else -1
            if what == "mode":
                self.turn_page(step)
            elif what.startswith("base:"):
                self.nudge_base(what[5:], step)
            elif what in PLAN_ROWS and self.page == "plan":
                self.nudge_plan(what, step)
            elif what != RESET:
                self.nudge(what, step)
        elif event.key in ACCEPT:
            if what == "mode":
                self.turn_page()
            elif what == RESET:
                rewards.reset_page(self.page)
                self.save()
            elif self.page == "plan" and what in ("scoring", "scripted", "self", "focus"):
                self.nudge_plan(what, 1)

    # ------------------------------------------------------------- drawing
    def plan_value(self, key: str) -> tuple[str, str]:
        """(value text, note) for a TRAINING PLAN row."""
        p = rewards.PLAN
        if key == "focus":
            return ("ALL TRACKS" if p["focus"] is None else stable.TRACK_NAMES[p["focus"]].upper(),
                    "all-rounder" if p["focus"] is None else "builds a specialist")
        if key == "laps":
            slow = rewards.slowdown(p["laps"])
            return f"{p['laps']} LAP{'S' if p['laps'] != 1 else ''}", (
                "the usual length" if p["laps"] == rewards.STANDARD_LAPS else
                f"about {slow:.1f}x the time per generation")
        if key == "field":
            return f"{p['field']} CARS", "the usual" if p["field"] == 4 else ""
        if key == "solo_share":
            return f"{p['solo_share']:.0%}", "the usual" if abs(p["solo_share"] - 0.5) < 1e-9 else ""
        if key == "scoring":
            return rewards.MODES[p["scoring"]], "Tab: its page"
        return ("[x]" if key in p["partners"] else "[ ]"), ""

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        ui.text(screen, "big", "TRAINING MENU", C_HUD_ACCENT, 6, 4, shadow=True)
        ui.text(screen, "small", "MY TRAINING PLAN: used only when you upskill a car in the MY TRAINING PLAN style. "
                "Nothing else changes.", C_HUD_DIM, 6, 13)
        rows = self.rows()
        y = 19.0
        step = 3.1 if self.page == "sliders" else 4.2
        for i, what in enumerate(rows):
            sel = self.row == i
            colour = C_HUD_ACCENT if sel else C_HUD_TEXT
            h = 4.0 if what not in ("mode",) else 5.0
            if what == RESET or (self.page == "plan" and what in ("scripted", "self")):
                self.tap_row(i, 4, y - 0.4, 100, h, attr="row")          # click = Enter
            else:                                          # label selects; value / bar halves: Left / Right
                vx = 34 if what == "mode" else 50
                self.tap_row(i, 4, y - 0.4, vx - 4, h, attr="row", keys=())
                self.tap_value(i, vx, y - 0.4, 60 if what == "mode" else 50, h, attr="row")
            if what == "mode":
                ui.text(screen, "mid", "PAGE", C_HUD_DIM, 6, y)
                ui.text(screen, "mid", f"<  {PAGE_NAMES[self.page]}  >", colour, 34, y)
                if self.page == "plan":
                    note = "Tab turns the page"
                else:
                    in_use = rewards.PLAN["scoring"] == self.page
                    note = rewards.USED_BY[self.page] + ("  (in use)" if in_use else
                                                         "  (not in use: change SCORED ON on the plan page)")
                ui.text(screen, "small", note, C_HUD_DIM, 34, y + 4.2)
                y += 8.0
            elif what == RESET:
                y += 0.8
                ui.text(screen, "mid", ("> " if sel else "") + what, colour, 6, y)
                y += 4.2
            elif self.page == "plan":
                if what == "scripted":
                    y += 0.8
                value, note = self.plan_value(what)
                ui.text(screen, "mid", PLAN_LABELS[what], colour, 6, y)
                arrows = what not in ("scripted", "self")
                ui.text(screen, "mid", f"<  {value}  >" if arrows else value, colour, 52, y)
                if note:
                    ui.text(screen, "small", note, C_HUD_DIM, 112, y + 0.6)
                y += step
            elif what.startswith("base:"):
                key = what[5:]
                value = rewards.BASE[key]
                ui.text(screen, "mid", f"BASE {key.upper()}", colour, 6, y)
                pygame.draw.rect(screen, (50, 44, 80), ui.rect(52, y + 0.9, 46, 2.0))
                if value is not None:
                    pygame.draw.rect(screen, C_PINK if key == "aggression" else C_CYAN,
                                     ui.rect(52, y + 0.9, 46 * value, 2.0))
                ui.text(screen, "mid", "THE CAR'S OWN" if value is None else f"{value:.1f}",
                        C_HUD_TEXT if value is None else C_CHANGED, 101, y)
                y += step + (1.0 if key == "caution" else 0.0)
            else:
                _, label, default, low, high, _, unit, _ = rewards.item(self.page, what)
                value = rewards.SETTINGS[self.page][what]
                moved = abs(value - default) > 1e-9
                ui.text(screen, "mid", label, colour, 6, y)
                pygame.draw.rect(screen, (50, 44, 80), ui.rect(52, y + 0.9, 46, 2.0))
                pygame.draw.rect(screen, C_CHANGED if moved else C_CYAN,
                                 ui.rect(52, y + 0.9, 46 * (value - low) / (high - low), 2.0))
                pygame.draw.rect(screen, C_HUD_TEXT, ui.rect(52 + 46 * (default - low) / (high - low) - 0.2,
                                                             y + 0.4, 0.4, 3.0))       # where the default sits
                ui.text(screen, "mid", shown(value, unit), C_CHANGED if moved else C_HUD_TEXT, 101, y)
                if self.page == "sliders":
                    got = self.effective(what)
                    if got is not None:
                        ui.text(screen, "small", f"= {got:.2f} pts" + (" a set" if what == "tyre_care" else ""),
                                C_HUD_DIM, 114, y + 0.6)
                    if moved:
                        ui.text(screen, "small", f"default {shown(default, unit)}", C_HUD_DIM, 133, y + 0.6)
                elif moved:
                    ui.text(screen, "small", f"default {shown(default, unit)}", C_HUD_DIM, 118, y + 0.6)
                y += step
        # Guidance for the highlighted row.
        what = rows[self.row]
        title, guide = "", ""
        if what == "mode":
            title, guide = "PAGES", ("TRAINING PLAN: what the car trains on. SECONDS and A+C: the two ways of scoring "
                                     "it; SCORED ON (on the training plan page) picks which one is used.")
        elif what.startswith("base:"):
            title, guide = f"BASE {what[5:].upper()}", rewards.BASE_HELP[what[5:]]
        elif self.page == "plan" and what in PLAN_ROWS:
            title, guide = PLAN_LABELS[what], rewards.PLAN_HELP[what]
        elif what != RESET:
            title, guide = rewards.item(self.page, what)[1], rewards.item(self.page, what)[7]
            if self.page == "sliders":
                who = "this car" if self.car else "a car of aggression 0.5, caution 0.5"
                guide += f"  (= pts: for {who} at the base, multiplier included.)"
        if guide:
            gy = y + 0.5
            ui.text(screen, "small", title, C_PINK, 6, gy)
            for n, line in enumerate(wrap(ui, "small", guide, WORLD_W - 12)[:3]):
                ui.text(screen, "small", line, C_HUD_TEXT, 6, gy + 3.0 * (n + 1))
        ui.text(screen, "small", "Up/Down choose   Left/Right change   Tab: next page   Enter: tick / switch   "
                + ("Esc: back to the upskill" if self.back_to else "Esc back"), C_HUD_DIM, 6, 87)
