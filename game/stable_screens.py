"""The stable: create, train, upskill and race named AI racers.

In workshop mode (python -m game --workshop) the same screens make house
rivals: racers there can train against the existing house rivals and can be
published into house/rivals/, which ships with the game.
"""
from __future__ import annotations

import json

import math
from pathlib import Path

import pygame

from ai import championship, rating, records, stable
from ai import runlock
from ai import livery as liv
from sim import cartraits, tuning as sim_tuning
from sim.race import Race
from sim.track import Track

from .render import (C_CYAN, C_HUD_ACCENT, C_HUD_DIM, C_HUD_TEXT, C_PINK, WORLD_W, camera_for, format_time,
                     make_car_sprite)
from .screens import ACCEPT, DOWN, LEFT, RIGHT, UP, RaceScreen, Screen

NAME_LIMIT = 18
_chips: dict = {}


STAR_GOLD = (255, 214, 10)
STAR_EDGE = (160, 112, 0)


def draw_stars(ui, screen, count: int, x: float, y: float, size: float = 2.4, max_shown: int = 5) -> float:
    """One gold star per championship won, with its top-left at world (x, y);
    more than `max_shown` shows that many and "+N".  Returns the width used."""
    if count <= 0:
        return 0.0
    shown = min(count, max_shown)
    step = size * 1.2
    for k in range(shown):
        cx, cy = ui.px(x + size / 2 + k * step, y + size / 2)
        outer, inner = size / 2 * ui.unit, size / 2 * ui.unit * 0.42
        points = []
        for i in range(10):
            angle = -math.pi / 2 + i * math.pi / 5
            radius = outer if i % 2 == 0 else inner
            points.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
        pygame.draw.polygon(screen, STAR_GOLD, points)
        pygame.draw.polygon(screen, STAR_EDGE, points, max(1, int(ui.unit * 0.15)))
    width = shown * step
    if count > shown:
        rect = ui.text(screen, "small", f"+{count - shown}", C_HUD_ACCENT, x + width + 0.2, y - 0.1)
        width += rect.width / ui.unit + 0.5
    return width


def text_width(ui, font: str, string: str) -> float:
    """Width of text in world units."""
    return ui.fonts[font].size(string)[0] / ui.unit


def draw_chip(ui, screen, livery, x, y, width=6.0) -> None:
    """A small picture of a racer's car in its livery (grey if it has none)."""
    look = livery or {"colour": "white", "trim": "stripe", "trim_colour": "dark"}
    from . import carart
    key = (look["colour"], look.get("trim"), look.get("trim_colour"), round(ui.unit, 2), width, look.get("number"),
           carart.STYLE, look.get("badge"), liv.helmet_of(look))
    if key not in _chips:
        sprite = make_car_sprite(liv.rgb(look["colour"]), ui.unit, look.get("trim", "stripe"), liv.trim_rgb(look),
                                 look.get("number"), badge=look.get("badge"), helmet=liv.helmet_rgb(look))
        w = max(4, int(width * ui.unit))
        _chips[key] = pygame.transform.smoothscale(sprite, (w, max(2, int(w * sprite.get_height() / sprite.get_width()))))
    screen.blit(_chips[key], ui.px(x, y))


def bar(ui, screen, x, y, w, value, colour) -> None:
    """A 0..1 value as a filled bar."""
    frame = ui.rect(x, y, w, 1.8)
    pygame.draw.rect(screen, (50, 44, 80), frame)
    if value > 0:
        pygame.draw.rect(screen, colour, pygame.Rect(frame.left, frame.top, max(1, int(frame.width * value)),
                                                     frame.height))
    pygame.draw.rect(screen, C_HUD_DIM, frame, 1)


STAGES = {"waiting": "waiting to start", "litter": "breeding the litter",
          "trial": "round 1: trialling all the foals", "camp": "round 2: mini-camps",
          "academy": "round 3: Academy tests",
          "tyres": "round 3: tyre stints",
          "done": "done"}


def status_text(app, racer_dir) -> tuple[str, tuple]:
    if app.training_dir() != str(racer_dir) and runlock.held_recently(racer_dir):
        return "TRAINING (started earlier and still running): wait for it", C_CYAN
    if stable.is_breeding(racer_dir):
        b = stable.breeding_progress(racer_dir) or {"stage": "waiting"}
        if app.training_dir() != str(racer_dir):
            return "BREEDING PAUSED: resume it from its card", C_PINK
        extra = f" {b['done'] + 1}/{b['of']}" if b["stage"] == "camp" else ""
        return f"BREEDING: {STAGES.get(b['stage'], b['stage'])}{extra}", C_CYAN
    racer = stable.load(racer_dir)
    state = racer.get("status", "racing")
    if state == "dead":
        return f"IN THE HALL OF FAME: died {racer.get('death_cause', '')}", C_HUD_DIM
    if state == "stud" and racer.get("house_stud"):
        return f"HOUSE STUD: breeds for ever ({racer.get('breedings', 0)} litters so far)", C_HUD_ACCENT
    if state == "stud":
        return (f"AT STUD: {racer.get('breedings', 0)}/{stable.STUD_BREEDINGS} litters, "
                f"{stable.stud_life_left(racer_dir)} races left to live"), C_HUD_ACCENT
    p = stable.progress(racer_dir)
    if app.training_dir() == str(racer_dir):
        return f"TRAINING  gen {p['done']}/{p['target']}", C_CYAN
    if p["done"] < p["target"]:
        if p["done"] == 0 and p["version"] == 1:
            return "NOT TRAINED YET", C_PINK
        return f"PAUSED  gen {p['done']}/{p['target']}", C_PINK
    if not stable.careers_enabled(Path(racer_dir).parent):
        return "READY TO RACE", C_HUD_ACCENT
    return f"RACING: race {racer['career']['races']} of {stable.CAREER_RACES}", C_HUD_ACCENT


def background_job(path: str) -> str:
    """What is training in the background when it is not a stable racer."""
    folder = Path(path)
    for name, label in (("driver.json", "Racing Academy"), ("school.json", "Track school")):
        f = folder / name
        if f.exists():
            try:
                return f"{label}: {json.loads(f.read_text(encoding='utf-8'))['name']}"
            except (OSError, ValueError, KeyError):
                return label
    return "Training in the background"


class StableScreen(Screen):
    """Your racers (or, in the workshop, house rivals in the making) and the
    house rivals they are built to beat."""

    def __init__(self, app):
        super().__init__(app)
        self.row = 0
        self.scroll = 0.0
        self.timer = 0.0
        self.reload()

    def reload(self) -> None:
        stable.ensure_house_studs(self.app.stable_root)
        self.racers = sorted(stable.list_racers(self.app.stable_root), key=stable.is_house_stud)   # house studs last
        self.rivals = stable.house_rivals()

    def rows(self) -> list:
        hall = ["hall"]
        champ = [] if self.app.workshop else ["championship", "ratings"]
        return ["new", "breed"] + champ + self.racers + hall + ["back"]

    def breedable(self) -> list:
        return [d for d in self.racers if stable.can_breed(d)]

    def update(self, seconds: float) -> None:
        self.timer += seconds
        if self.timer > 1.0:
            self.timer = 0.0
            self.reload()

    def handle_event(self, event) -> None:
        from .screens import BACK, MainMenu
        if event.type != pygame.KEYDOWN:
            return
        rows = self.rows()
        if event.key in BACK:
            self.app.show(MainMenu(self.app))
        elif event.key in UP:
            self.row = (self.row - 1) % len(rows)
            self.app.audio.play("blip")
        elif event.key in DOWN:
            self.row = (self.row + 1) % len(rows)
            self.app.audio.play("blip")
        elif event.key in (pygame.K_PAGEUP, pygame.K_PAGEDOWN, pygame.K_HOME, pygame.K_END):
            step = {pygame.K_PAGEUP: -6, pygame.K_PAGEDOWN: 6, pygame.K_HOME: -len(rows), pygame.K_END: len(rows)}
            self.row = max(0, min(len(rows) - 1, self.row + step[event.key]))
            self.app.audio.play("blip")
        elif event.key in ACCEPT:
            self.app.audio.play("select")
            choice = rows[self.row]
            if choice == "new":
                self.app.show(CreateScreen(self.app))
            elif choice == "breed":
                if len(self.breedable()) >= 2:
                    self.app.show(BreedScreen(self.app))
            elif choice == "championship":
                if championship.active(self.app.stable_root):
                    self.app.show(ChampionshipHub(self.app))
                elif championship.eligible(self.app.stable_root):
                    self.app.show(ChampionshipSetupScreen(self.app))
            elif choice == "ratings":
                self.app.show(RatingsScreen(self.app))
            elif choice == "back":
                self.app.show(MainMenu(self.app))
            elif choice == "hall":
                self.app.show(HallScreen(self.app))
            else:
                self.app.show(RacerScreen(self.app, choice))

    LIST_TOP = 15.0
    LIST_BOTTOM = 81.0

    def row_height(self, row) -> float:
        return {"new": 5.5, "breed": 7.0, "championship": 7.0, "ratings": 6.0, "hall": 5.0,
                "back": 5.0}.get(row, 8.0)

    def draw_row(self, screen, row, selected: bool, y: float) -> None:
        ui = self.app.ui
        colour = C_HUD_ACCENT if selected else C_HUD_TEXT
        if selected:
            ui.text(screen, "mid", ">", C_PINK, 4, y)
        if row == "new":
            ui.text(screen, "mid", "+ CREATE A RACER", colour, 7, y, shadow=True)
        elif row == "breed":
            ok = len(self.breedable()) >= 2
            ui.text(screen, "mid", "+ BREED TWO RACERS", colour if ok else C_HUD_DIM, 7, y, shadow=ok)
            if not ok:
                need = ("needs two trained racers" if self.app.workshop
                        else "needs two racers at stud")
                ui.text(screen, "small", need, C_HUD_DIM, 60, y + 0.8)
        elif row == "championship":
            ch = championship.active(self.app.stable_root)
            if ch:
                label, ok = f"> CONTINUE CHAMPIONSHIP  (race {len(ch['races']) + 1} of {len(ch['tracks'])})", True
            else:
                ok = bool(championship.eligible(self.app.stable_root))
                label = "+ ENTER A CHAMPIONSHIP"
            ui.text(screen, "mid", label, colour if ok else C_HUD_DIM, 7, y, shadow=ok)
            if not ok:
                ui.text(screen, "small", "needs a trained racer that is still racing", C_HUD_DIM, 60, y + 4.2)
        elif row == "ratings":
            ui.text(screen, "mid", "RATINGS", colour, 7, y, shadow=True)
        elif row == "back":
            ui.text(screen, "mid", "BACK", colour, 7, y + 1, shadow=True)
        elif row == "hall":
            ui.text(screen, "mid", "HALL OF FAME", colour, 7, y + 1, shadow=True)
        else:
            racer = stable.load(row)
            draw_chip(ui, screen, stable.livery_of(row), 7, y + 0.3, 5.5)
            ui.text(screen, "mid", stable.shown_name(racer).upper(), colour, 14, y, shadow=True)
            draw_stars(ui, screen, racer["career"].get("titles", 0), 15.5 + text_width(ui, "mid", stable.shown_name(racer).upper()),
                       y + 0.6, 2.4, 4)
            text, tint = status_text(self.app, row)
            ui.text(screen, "small", text, tint, 60, y + 0.8)
            career = racer["career"]
            skill = rating.summary(self.app.stable_root, f"racer:{row.name}")
            ui.text(screen, "small", f"{career['races']} races, {career['wins']} wins"
                    + (f"   RATING {skill['rating']:.0f}" if skill else "   RATING 1000"), C_HUD_DIM, 60,
                    y + 3.3)
            bar(ui, screen, 7, y + 4.4, 20, racer["aggression"], C_PINK)
            bar(ui, screen, 29, y + 4.4, 20, racer["caution"], C_CYAN)

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        title = ("WORKSHOP: MAKE HOUSE RIVALS" if self.app.workshop else
                 "YOUR STABLE - FULL PHYSICS" if stable.full_physics() else "YOUR STABLE")
        ui.text(screen, "big", title, C_HUD_ACCENT, 6, 4, shadow=True)
        rows = self.rows()
        # The list scrolls: rows are laid out top to bottom, and the window
        # (LIST_TOP..LIST_BOTTOM) follows the selected row.
        tops, pos = [], 0.0
        for row in rows:
            tops.append(pos)
            pos += self.row_height(row)
        sel = min(self.row, len(rows) - 1)
        window = self.LIST_BOTTOM - self.LIST_TOP
        sel_top, sel_bottom = tops[sel], tops[sel] + max(5.0, self.row_height(rows[sel]))
        if sel_top < self.scroll:
            self.scroll = sel_top
        elif sel_bottom > self.scroll + window:
            self.scroll = sel_bottom - window
        self.scroll = max(0.0, min(self.scroll, max(0.0, pos - window)))
        for i, row in enumerate(rows):
            y = self.LIST_TOP + tops[i] - self.scroll
            if y < self.LIST_TOP - 0.01 or y + max(5.0, self.row_height(row)) > self.LIST_BOTTOM + 0.01:
                continue
            self.draw_row(screen, row, i == sel, y)
            self.tap_row(i, 3, y - 0.5, 98, max(5.0, self.row_height(row)), attr="row")
        if self.scroll > 0.01:
            ui.text(screen, "small", "^ more above", C_HUD_DIM, 70, self.LIST_TOP - 3.4)
        if pos - self.scroll > window + 0.01:
            ui.text(screen, "small", "v more below  (PgUp / PgDn)", C_HUD_DIM, 50, self.LIST_BOTTOM + 0.2)
        y = self.LIST_TOP + pos - self.scroll
        if not self.racers and y < self.LIST_BOTTOM:
            ui.text(screen, "small", "No racers yet. Create one: give it a name and a personality, then train it.",
                    C_HUD_DIM, 7, y)
        ui.text(screen, "small", "bars: aggression (pink), caution (blue)", C_HUD_DIM, 7, 84)

        ui.panel(screen, 104, 13, 52, 66)
        ui.text(screen, "mid", "HOUSE RIVALS", C_HUD_ACCENT, 107, 15)
        note = "train against them here" if self.app.workshop else "you meet them in the championship"
        ui.text(screen, "small", note, C_HUD_DIM, 107, 19.5)
        y = 24.0
        for rival in self.rivals:
            draw_chip(ui, screen, rival.get("livery"), 107, y + 0.4, 5.5)
            ui.text(screen, "mid", stable.shown_name(rival).upper(), C_HUD_TEXT, 114, y)
            draw_stars(ui, screen, rating.titles_of(self.app.stable_root, f"house:{rival['id']}"),
                       115.5 + text_width(ui, "mid", stable.shown_name(rival).upper()), y + 0.6, 2.2, 3)
            bar(ui, screen, 107, y + 4.2, 20, rival.get("aggression", 0), C_PINK)
            bar(ui, screen, 130, y + 4.2, 20, rival.get("caution", 0), C_CYAN)
            y += 8.5
        if not self.rivals:
            ui.text(screen, "small", "none yet", C_HUD_DIM, 107, y)
        training = self.app.training_dir()
        if training and (Path(training) / "racer.json").exists():
            p = stable.progress(training)
            ui.text(screen, "small", f"Training {stable.load(training)['name']}: gen {p['done']}/{p['target']}. "
                    "It stops if you quit the game and carries on when you resume it.", C_CYAN, 6, 88.6,
                    "bottomleft")
        elif training:                                 # an Academy course or a track-school session
            ui.text(screen, "small", background_job(training) + ". It stops if you quit the game and carries "
                    "on when you resume it.", C_CYAN, 6, 88.6, "bottomleft")


class CreateScreen(Screen):
    """Name, personality, training partners and length; then train.  With
    `racer_dir` it is an upskill of that racer instead."""

    PAGE_ROWS = 8               # rows jumped by PgUp / PgDn
    VIEW_TOP, VIEW_BOTTOM = 12.5, 86.0
    PARTNERS_HEIGHT = 11.0      # the TRAINING PARTNERS box

    def __init__(self, app, racer_dir=None):
        super().__init__(app)
        self.racer_dir = racer_dir
        racer = stable.load(racer_dir) if racer_dir else None
        self.name = racer["name"] if racer else ""
        self.aggression = racer["aggression"] if racer else 0.3
        self.caution = racer["caution"] if racer else 0.3
        self.left = stable.training_left(racer_dir) if racer else (None if app.workshop else stable.TRAINING_BUDGET)
        self.generations = 20
        self.focus = None                      # None = train on all five tracks
        self.style = "choice"                  # upskill style: "choice", "weakness" (Scouting-led) or
                                               # "plan" (MY TRAINING PLAN: the Training Menu, ai/rewards.py)
        self.plan, self.plan_error = None, ""
        self.breed = None                      # a new racer's upbringing: None (standard) or stable.PACE_BREED
        self.physics = "standard"              # what it trains under: "standard" or "mine" (the Options screen)
        if stable.full_physics():              # the Full Physics stable: always its (forced) options
            self.physics = "mine"
        self.traits = dict(racer.get("traits") or cartraits.default()) if racer else cartraits.default()
        exclude = racer["id"] if racer else None
        options = stable.generation_choices(self.left)
        self.generations = 20 if 20 in options else options[-1] if options else 0
        self.partners = stable.partner_options(app.stable_root, exclude, include_house=app.workshop)
        if not racer:
            self.partners = [p for p in self.partners if p["kind"] != "self"]   # nothing of its own yet
        self.view = 0.0                               # the left column scrolls with the selection
        self.chosen = {p["key"] for p in self.partners if p["kind"] in ("scripted", "self")}
        self.row = 1 if racer else 0
        self.message = ""
        if not racer:
            pygame.key.start_text_input()

    def rows(self) -> list:
        car = [] if self.racer_dir else list(cartraits.STARS) + ["weight"]    # a car is for life
        style = ["style"] if self.racer_dir else []
        breed = [] if self.racer_dir else ["breed"]                    # a new racer's upbringing, for life
        if self.style in stable.WATCHED:      # Track School / Race Academy: set up on their own screens
            return ["name"] + style + ["generations", "start", "back"]
        if self.style == "plan":              # MY TRAINING PLAN: the plan sets track and scoring; personality kept
            return ["name"] + style + ["plan", "partners", "physics", "generations", "start", "back"]
        focus = [] if self.style == "weakness" else ["focus"]          # weakness lessons use every track
        return (["name"] + style + ["aggression", "caution"] + car + ["partners"]
                + breed + focus + ["physics", "generations", "start", "back"])

    def my_physics(self) -> tuple[dict, dict | None]:
        """The Options screen's switches as training physics and hands."""
        from sim import options as sim_options
        return sim_options.training_physics(), sim_options.training_hands()

    def toggle_style(self) -> None:
        """Switch between your own upskill and weakness-led Upskilling; the
        weakness plan comes from the racer's Scouting Report."""
        from ai import upskill
        self.style = {"choice": "weakness", "weakness": "plan", "plan": "track_school",
                      "track_school": "race_academy", "race_academy": "choice"}[self.style]
        self.focus = None
        self.message = ""
        if self.style == "plan":
            self.from_plan()
        if self.style == "weakness":
            try:
                self.plan, self.plan_error = upskill.plan(self.racer_dir), ""
            except upskill.NoPlan as e:
                self.plan, self.plan_error = None, str(e)
        self.row = self.rows().index("style")
        self.app.audio.play("blip")

    def from_plan(self) -> None:
        """MY TRAINING PLAN style: the plan's opponents ticked (scripted / itself
        from the Training Menu, stable racers as last ticked here)."""
        from ai import rewards
        rewards.load()
        keys = {p["key"] for p in self.partners}
        self.chosen = {k for k in rewards.PLAN["partners"] if k in keys}

    def open_plan(self) -> None:
        """The Training Menu, to adjust the plan; Esc comes back here."""
        from .rewards_screen import RewardsScreen
        racer = stable.load(self.racer_dir)

        def back():
            self.from_plan()
            self.app.show(self)
        self.app.show(RewardsScreen(self.app, back=back,
                                    car={"aggression": racer["aggression"], "caution": racer["caution"]}))

    def stars_left(self) -> int:
        return sim_tuning.TRAIT_BUDGET - cartraits.stars_used(self.traits)

    def back(self) -> None:
        pygame.key.stop_text_input()
        if self.racer_dir:
            self.app.show(RacerScreen(self.app, self.racer_dir))
        else:
            self.app.show(StableScreen(self.app))

    def handle_event(self, event) -> None:
        rows = self.rows()
        row = rows[self.row]
        if event.type == pygame.TEXTINPUT:
            if row == "name" and not self.racer_dir and len(self.name) < NAME_LIMIT:
                self.name += event.text
            return
        if event.type != pygame.KEYDOWN:
            return
        key = event.key
        if key == pygame.K_ESCAPE:
            self.back()
        elif key == pygame.K_BACKSPACE:
            if row == "name" and not self.racer_dir:
                self.name = self.name[:-1]
        elif key in UP:
            self.row = (self.row - 1) % len(rows)
        elif key in DOWN or (key == pygame.K_TAB):
            self.row = (self.row + 1) % len(rows)
        elif key in (pygame.K_PAGEUP, pygame.K_PAGEDOWN):
            jump = self.PAGE_ROWS if key == pygame.K_PAGEDOWN else -self.PAGE_ROWS
            self.row = max(0, min(len(rows) - 1, self.row + jump))
        elif key in LEFT + RIGHT:
            step = 0.1 if key in RIGHT else -0.1
            if row == "aggression":
                self.aggression = round(min(1.0, max(0.0, self.aggression + step)), 1)
            elif row == "caution":
                self.caution = round(min(1.0, max(0.0, self.caution + step)), 1)
            elif row in cartraits.STARS:
                value = self.traits[row] + (1 if key in RIGHT else -1)
                if cartraits.MIN_STARS <= value <= cartraits.MAX_STARS and (key in LEFT or self.stars_left() > 0):
                    self.traits[row] = value
            elif row == "weight":
                i = cartraits.WEIGHTS.index(self.traits["weight"]) + (1 if key in RIGHT else -1)
                self.traits["weight"] = cartraits.WEIGHTS[i % 3]
            elif row == "style":
                self.toggle_style()
            elif row == "breed":
                self.breed = None if self.breed else stable.PACE_BREED
                self.app.audio.play("blip")
            elif row == "physics":
                if stable.full_physics():
                    self.message = "In the Full Physics stable every racer trains under full physics."
                else:
                    self.physics = "mine" if self.physics == "standard" else "standard"
                    self.app.audio.play("blip")
            elif row == "focus":
                options = [None] + list(championship.TRACK_ORDER)
                i = options.index(self.focus) + (1 if key in RIGHT else -1)
                self.focus = options[i % len(options)]
            elif row == "generations":
                choices = stable.generation_choices(self.left)
                if choices:
                    i = choices.index(self.generations) + (1 if key in RIGHT else -1)
                    self.generations = choices[max(0, min(len(choices) - 1, i))]
        elif key in ACCEPT:
            if row == "start":
                self.start()
            elif row == "back":
                self.back()
            elif row == "partners":
                self.choose_partners()
            elif row == "style":
                self.toggle_style()
            elif row == "plan":
                self.open_plan()
            elif row == "name":
                self.row += 1

    def toggle(self, key: str) -> None:
        if key in self.chosen:
            self.chosen.discard(key)
        else:
            self.chosen.add(key)
        self.app.audio.play("blip")

    def choose_partners(self) -> None:
        """The picker (game/partner_picker.py); it ticks self.chosen and comes back here."""
        from .partner_picker import PartnerPicker
        self.app.audio.play("select")
        self.app.show(PartnerPicker(self.app, self))

    def draw_partners(self, screen, selected: bool, y: float) -> None:
        """One box for the training partners: who is picked, and CHOOSE."""
        ui = self.app.ui
        ui.panel(screen, 3.5, y, 93, self.PARTNERS_HEIGHT, border=C_PINK if selected else (96, 80, 160))
        if selected:
            ui.text(screen, "mid", ">", C_PINK, 4.8, y + 1.8)
        ui.text(screen, "mid", "TRAINING PARTNERS", C_HUD_DIM, 7, y + 1.8)
        picked = [p for p in self.partners if p["key"] in self.chosen]
        others = sorted((p["name"] for p in picked if p["kind"] not in ("scripted", "self")), key=str.lower)
        summary = [short for kind, short in (("scripted", "Scripted"), ("self", "Itself"))
                   if any(p["kind"] == kind for p in picked)]
        if others:
            summary.append(f"{len(others)} racer{'s' if len(others) != 1 else ''}")
        text = (", ".join(summary[:-1]) + f" + {summary[-1]}" if others and len(summary) > 1
                else ", ".join(summary))
        ui.text(screen, "mid", text or "NONE PICKED", C_HUD_ACCENT if text else C_PINK, 40, y + 1.8)
        line = ""
        for n, name in enumerate(others):
            longer = f"{line},  {name}" if line else name
            more = f"  + {len(others) - n} more"
            if text_width(ui, "small", longer + (more if n + 1 < len(others) else "")) > 39.0:
                line += more
                break
            line = longer
        ui.text(screen, "small", line, C_HUD_TEXT, 40, y + 6.9)
        button = ui.rect(81, y + 4.8, 13.5, 5.0)
        pygame.draw.rect(screen, (74, 56, 140), button, border_radius=int(ui.unit))
        pygame.draw.rect(screen, C_HUD_ACCENT, button, max(2, int(ui.unit * 0.25)), border_radius=int(ui.unit))
        ui.text(screen, "small", "CHOOSE >", C_HUD_ACCENT, 87.75, y + 7.3, "center")

    def start_watched(self) -> None:
        """TRACK SCHOOL / RACE ACADEMY style: open that screen for this racer, capped at the
        generations chosen here (watched there; used from the budget only when saved)."""
        try:
            stable.check_upskill(self.racer_dir, self.generations)
        except ValueError as e:
            self.message = str(e)
            return
        if self.app.training_dir():
            self.message = "Something is training in the stable. Wait for it, or stop it from its card."
            return
        upskill = {"racer": str(self.racer_dir), "generations": self.generations}
        try:
            if self.style == "track_school":
                from .trackschool_screen import TrackSchoolScreen
                screen = TrackSchoolScreen(self.app, upskill=upskill)
            else:
                from .raceacademy_screen import RaceAcademyScreen
                screen = RaceAcademyScreen(self.app, upskill=upskill)
        except ValueError as e:
            self.message = str(e)
            return
        self.app.audio.play("select")
        self.app.show(screen)

    def start(self) -> None:
        if self.racer_dir and self.style in stable.WATCHED:
            self.start_watched()
            return
        if not self.racer_dir and not self.name.strip():
            self.message = "Give your racer a name first."
            return
        if not self.chosen:
            self.message = "Pick at least one training partner."
            return
        if self.generations <= 0:
            self.message = "No training generations left for this racer."
            return
        if not self.racer_dir and self.stars_left() != 0:
            self.message = f"Spend all {sim_tuning.TRAIT_BUDGET} car stars ({self.stars_left()} left)."
            return
        if self.app.training_dir():
            self.message = "Another racer is training. Wait for it, or stop it from its card."
            return
        partners = [p for p in self.partners if p["key"] in self.chosen]
        if self.racer_dir and self.style == "plan":
            from ai import rewards
            rewards.load()
            rewards.PLAN["partners"] = [p["key"] for p in partners]       # remembered for next time
            rewards.save()
            racer = stable.load(self.racer_dir)
            stable.upskill(self.racer_dir, racer["aggression"], racer["caution"], partners, self.generations,
                           plan=rewards.snapshot())
            racer_dir = self.racer_dir
        elif self.racer_dir and self.style == "weakness":
            from ai import upskill
            if self.plan is None:
                self.message = self.plan_error
                return
            try:
                upskill.start(self.racer_dir, self.generations, self.aggression, self.caution, partners)
            except upskill.NoPlan as e:
                self.message = str(e)
                return
            racer_dir = self.racer_dir
        elif self.racer_dir:
            stable.upskill(self.racer_dir, self.aggression, self.caution, partners, self.generations,
                           self.focus)
            racer_dir = self.racer_dir
        else:
            racer_dir = stable.create(self.app.stable_root, self.name, self.aggression, self.caution,
                                      partners, self.generations, traits=self.traits, focus=self.focus,
                                      breed=self.breed)
        if self.physics == "mine":
            stable.set_training_physics(racer_dir, *self.my_physics())
        pygame.key.stop_text_input()
        self.app.audio.play("select")
        self.app.start_training(racer_dir)
        self.app.show(RacerScreen(self.app, racer_dir))

    VALUE_ROWS = ("breed", "style", "aggression", "caution", "weight", "focus", "physics", "generations")

    def tap_rows(self, top: float, bottom: float) -> None:
        """Clicks on the scrolled rows: a value's halves press Left / Right, its label selects;
        PLAN, START, BACK and partners (tick) take Enter; NAME just selects (type it)."""
        for i, y0, y1, row in self._spans:
            y0 -= self.view + 0.5
            h = (self.PARTNERS_HEIGHT if row == "partners"                 # the whole box
                 else min(max(3.0, y1 - y0 - self.view - 0.5), 6.0))
            if y0 < top - 0.5 or y0 + h > bottom + 0.5:
                continue
            if row in self.VALUE_ROWS or row in cartraits.STARS:
                self.tap_row(i, 3, y0, 37, h, attr="row", keys=())
                self.tap_value(i, 40, y0, 50, h, attr="row")
            elif row == "name":
                self.tap_row(i, 3, y0, 90, h, attr="row", keys=())
            else:
                self.tap_row(i, 3, y0, 90, h, attr="row")

    def draw_left(self, screen):
        """Draw the rows; returns ((top, bottom) of the selected row, end of the list)."""
        ui = self.app.ui
        racer = stable.load(self.racer_dir) if self.racer_dir else None
        rows = self.rows()
        y = 12.5
        marks = (y, y + 5.0)
        self._spans = []                        # (row index, top, bottom, row) for clicks (see draw)
        for i, row in enumerate(rows):
            start_y = y
            selected = i == self.row
            colour = C_HUD_ACCENT if selected else C_HUD_TEXT
            if selected:
                ui.text(screen, "mid", ">", C_PINK, 4, y)
            if row == "name":
                ui.text(screen, "mid", "NAME", C_HUD_DIM, 7, y)
                cursor = "_" if selected and not racer and (pygame.time.get_ticks() // 400) % 2 else ""
                ui.text(screen, "mid", (self.name or ("type a name" if not selected else "")) + cursor,
                        colour if self.name else C_HUD_DIM, 40, y)
                y += 5.5
            elif row == "plan":
                from ai import rewards
                rewards.load()
                ui.text(screen, "mid", "TRAINING PLAN", C_HUD_DIM, 7, y)
                ui.text(screen, "mid", "ENTER: SEE / CHANGE", colour, 40, y)
                y += 4.5
                for line in rewards.describe(rewards.snapshot()):
                    ui.text(screen, "small", line[:64], C_HUD_TEXT, 9, y)
                    y += 3.0
                ui.text(screen, "small", "personality unchanged; opponents: TRAINING PARTNERS below", C_HUD_DIM, 9, y)
                y += 3.5
            elif row == "breed":
                ui.text(screen, "mid", "UPBRINGING", C_HUD_DIM, 7, y)
                label = "PACE-FIRST" if self.breed else "STANDARD"
                ui.text(screen, "mid", f"<  {label}  >", colour, 40, y)
                if self.breed:
                    ui.text(screen, "small", "scored on race time", C_HUD_DIM, 72, y + 0.8)
                y += 6.5
            elif row == "style":
                ui.text(screen, "mid", "UPSKILL STYLE", C_HUD_DIM, 7, y)
                label = {"weakness": "FIX WEAKNESSES", "plan": "MY TRAINING PLAN",
                         **stable.WATCHED}.get(self.style, "YOUR CHOICE")
                ui.text(screen, "mid", f"<  {label}  >", colour, 40, y)
                y += 5.5
            elif row in ("aggression", "caution"):
                value = self.aggression if row == "aggression" else self.caution
                ui.text(screen, "mid", row.upper(), C_HUD_DIM, 7, y)
                bar(ui, screen, 40, y + 0.6, 40, value, C_PINK if row == "aggression" else C_CYAN)
                ui.text(screen, "mid", f"{value:.1f}", colour, 84, y)
                y += 5.0
                if row == "caution" and not racer:
                    y += 1.0
                    left = self.stars_left()
                    ui.text(screen, "small", f"THE CAR  (stars left to spend: {left})",
                            C_HUD_DIM if left == 0 else C_PINK, 7, y)
                    y += 3.5
                if row == "caution" and racer:
                    y += 0.5
                    ui.text(screen, "small", f"CAR (for life): {cartraits.describe(self.traits)}", C_HUD_DIM, 7, y)
                    y += 4.0
            elif row in cartraits.STARS:
                ui.text(screen, "small", cartraits.LABELS[row], C_HUD_DIM, 9, y + 0.3)
                stars = self.traits[row]
                ui.text(screen, "mid", "*" * stars + "." * (cartraits.MAX_STARS - stars), colour, 40, y - 0.4)
                y += 3.6
            elif row == "weight":
                ui.text(screen, "small", "WEIGHT", C_HUD_DIM, 9, y + 0.3)
                ui.text(screen, "mid", f"<  {self.traits['weight'].upper()}  >", colour, 40, y - 0.4)
                y += 5.0
            elif row == "partners":
                self.draw_partners(screen, selected, y)
                y += self.PARTNERS_HEIGHT + 1.5
            elif row == "focus":
                y += 1.0
                ui.text(screen, "mid", "TRAINING ON", C_HUD_DIM, 7, y)
                name = "ALL TRACKS" if self.focus is None else stable.TRACK_NAMES[self.focus].upper()
                ui.text(screen, "mid", f"<  {name}  >", colour, 40, y)
                ui.text(screen, "small", "all-rounder" if self.focus is None else "builds a specialist",
                        C_HUD_DIM, 75, y + 0.8)
                y += 5.0
            elif row == "physics":
                from sim import options as sim_options
                ui.text(screen, "mid", "PHYSICS", C_HUD_DIM, 7, y)
                mine = self.physics == "mine"
                shown = "FULL PHYSICS" if stable.full_physics() else "MY OPTIONS" if mine else "STANDARD"
                ui.text(screen, "mid", f"<  {shown}  >", (255, 200, 40) if mine else colour, 40, y)
                text = sim_options.describe(*self.my_physics()) if mine else "as every car so far"
                ui.text(screen, "small", text[:58], C_HUD_DIM, 40, y + 4.2)
                if mine and self.my_physics()[1]:
                    ui.text(screen, "small", "AI hands are for life", C_PINK, 75, y + 0.8)
                y += 8.0
            elif row == "generations":
                ui.text(screen, "mid", "GENERATIONS", C_HUD_DIM, 7, y)
                minutes = self.generations * 0.7
                if self.style == "plan":                 # longer training races take longer
                    from ai import rewards
                    minutes *= max(1.0, rewards.slowdown(rewards.PLAN["laps"]))
                ui.text(screen, "mid", f"<  {self.generations}  >", colour, 40, y)
                ui.text(screen, "small", "the most it may train" if self.style in stable.WATCHED
                        else f"about {minutes:.0f} min", C_HUD_DIM, 62, y + 0.8)
                if self.left is not None:
                    ui.text(screen, "small", f"{self.left} of {stable.TRAINING_BUDGET} left for this racer's whole "
                            "life", C_HUD_DIM if self.left else C_PINK, 40, y + 4.2)
                    y += 3.5
                y += 5.5
            elif row == "start":
                ui.text(screen, "big", "START TRAINING", colour, 7, y, shadow=True)
                y += 6.5
            elif row == "back":
                ui.text(screen, "mid", "BACK", colour, 7, y)
                y += 3.0
            if selected:
                marks = (start_y, max(y, start_y + 4.0))
            self._spans.append((i, start_y, y, row))
        return marks, y

    def draw(self, screen) -> None:
        """The left column is drawn onto a tall canvas and shown through a
        window that follows the selected row, so a long column (a new racer's car) scrolls."""
        ui = self.app.ui
        ui.backdrop(screen)
        racer = stable.load(self.racer_dir) if self.racer_dir else None
        title = f"UPSKILL {racer['name'].upper()}" if racer else "CREATE A RACER"
        ui.text(screen, "big", title, C_HUD_ACCENT, 6, 4, shadow=True)
        w, h = screen.get_size()
        canvas = pygame.Surface((w, h * 4), pygame.SRCALPHA)
        (sel_top, sel_bottom), end = self.draw_left(canvas)
        top, bottom = self.VIEW_TOP, self.VIEW_BOTTOM
        if sel_top - self.view < top:
            self.view = sel_top - top
        elif sel_bottom - self.view > bottom:
            self.view = sel_bottom - bottom
        self.view = max(0.0, min(self.view, max(0.0, end - bottom)))
        y0 = ui.px(0, top + self.view)[1]
        x1 = ui.px(98, 0)[0]
        src = pygame.Rect(0, int(y0), int(x1), int((bottom - top) * ui.unit))
        screen.blit(canvas, (0, int(ui.px(0, top)[1])), src)
        self.tap_rows(top, bottom)
        if self.view > 0.01:
            ui.text(screen, "small", "^ more above", C_HUD_DIM, 70, top - 3.0)
        if end - self.view > bottom + 0.01:
            ui.text(screen, "small", "v more below  (PgUp / PgDn)", C_HUD_DIM, 50, bottom + 0.3)
        if self.message:
            ui.text(screen, "small", self.message, C_PINK, 7, 89.5, "bottomleft")

        ui.panel(screen, 100, 13, 56, 74)
        if self.style in stable.WATCHED:
            self.draw_watched(screen)
            return
        if self.style == "weakness":
            self.draw_plan(screen)
            return
        if self.style == "plan":
            self.draw_training_plan(screen)
            return
        lines = [
            ("AGGRESSION", C_PINK, "Training rewards places, passes and slipstreaming;"),
            ("", C_PINK, "damage is cheap.  Dangerous Dave is 1.0."),
            ("CAUTION", C_CYAN, "Training makes damage and collisions you cause"),
            ("", C_CYAN, "very costly.  Careful Keith is 1.0."),
            ("PARTNERS", C_HUD_ACCENT, "Who it races in training.  You get more as"),
            ("", C_HUD_ACCENT, "your stable grows."),
        ]
        y = 16.0
        for head, colour, text in lines:
            if head:
                ui.text(screen, "small", head, colour, 103, y)
                y += 2.8
            ui.text(screen, "small", text, C_HUD_TEXT, 103, y)
            y += 3.4
        for head, colour, text in (("TRAINING ON", C_HUD_ACCENT, "All tracks makes an all-rounder. One track,"),
                                   ("", C_HUD_ACCENT, "for the same generations, makes a specialist."),
                                   ("PHYSICS", C_HUD_ACCENT, "Standard, or as set on the Options screen"),
                                   ("", C_HUD_ACCENT, "(dirty air, tyre wear, AI hands...)."),
                                   ("THE CAR", C_HUD_ACCENT, f"{sim_tuning.TRAIT_BUDGET} stars over four traits, 1-5 each."),
                                   ("", C_HUD_ACCENT, "Weight is free: heavy shoves harder but is"),
                                   ("", C_HUD_ACCENT, "slower to speed up and stop; light the reverse."),
                                   ("", C_HUD_ACCENT, "A racer keeps its car for life.")):
            if head:
                ui.text(screen, "small", head, colour, 103, y)
                y += 2.8
            ui.text(screen, "small", text, C_HUD_TEXT, 103, y)
            y += 3.4


def _draw_watched(self, screen) -> None:
    """Right panel of the Upskill screen in TRACK SCHOOL / RACE ACADEMY style."""
    ui = self.app.ui
    school = self.style == "track_school"
    text = ([("TRACK SCHOOL", C_HUD_ACCENT, "The racer trains alone for pure speed on one"),
             ("", C_HUD_ACCENT, "track, and you watch it learn, stint by stint."),
             ("", C_HUD_ACCENT, "Pick the track and laps on the next screen.")] if school else
            [("RACE ACADEMY", C_HUD_ACCENT, "The racer trains in races against a field you"),
             ("", C_HUD_ACCENT, "pick (one track or all of them) while you"),
             ("", C_HUD_ACCENT, "watch the races. It is car 1 on the next screen;"),
             ("", C_HUD_ACCENT, "it trains on the championship's scoring.")])
    text += [("GENERATIONS", (60, 220, 110), f"It trains up to {self.generations} generations."),
             ("", (60, 220, 110), "Save it into the racer when you like: it becomes"),
             ("", (60, 220, 110), "the next version and uses the generations it"),
             ("", (60, 220, 110), "trained from the budget. Stop without saving and"),
             ("", (60, 220, 110), "nothing is used."),
             ("PHYSICS", C_CYAN, "As on the Options screen; the racer keeps its hands."),
             ("NOTE", C_PINK, "A generation there is not the same size as here:"),
             ("", C_PINK, "Track School breeds 60-300 cars a generation,"),
             ("", C_PINK, "Race Academy 40 and about 20 generations a race.")]
    left = stable.training_left(self.racer_dir)
    if left is not None:
        text.append(("BUDGET", C_HUD_ACCENT, f"{left} of {stable.TRAINING_BUDGET} generations left."))
    y = 16.0
    for head, colour, line in text:
        if head:
            ui.text(screen, "small", head, colour, 103, y)
            y += 2.8
        ui.text(screen, "small", line, C_HUD_TEXT, 103, y)
        y += 3.2


def _wrap(text: str, width: int) -> list[str]:
    out, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            out.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return out + ([line] if line else [])


def _draw_training_plan(self, screen) -> None:
    """Right panel of the Upskill screen in MY TRAINING PLAN style."""
    from ai import rewards
    ui = self.app.ui
    y = 16.0
    ui.text(screen, "small", "MY TRAINING PLAN", C_HUD_ACCENT, 103, y)
    y += 3.4
    for text in ("Trains on the Training Menu's plan (main menu",
                 "TRAINING MENU, or Enter on TRAINING PLAN here):",
                 "track, race length, field size, solo driving,",
                 "opponents and its rewards, SECONDS or A+C.", "",
                 "The car's own aggression and caution stay as",
                 "they are; the plan only scores this round.", "",
                 "The plan is kept with this round in the",
                 "car's training history."):
        ui.text(screen, "small", text, C_HUD_TEXT, 103, y)
        y += 3.2
    y += 1.0
    for line in rewards.describe(rewards.snapshot()):
        for part in _wrap(line, 44):
            ui.text(screen, "small", part, C_CYAN, 103, y)
            y += 3.2


def _draw_plan(self, screen) -> None:
    """Right panel of the Upskill screen in weakness style: the Scouting
    weaknesses it will train and the lessons that train them."""
    from ai import upskill
    ui = self.app.ui
    y = 16.0
    ui.text(screen, "small", "FIX WEAKNESSES", C_HUD_ACCENT, 103, y)
    y += 3.2
    for line in _wrap("Most training races become lessons on the weaknesses its Scouting Report found; the rest "
                      "stay normal racing so it keeps what it does well. It is scouted again at the end.", 50):
        ui.text(screen, "small", line, C_HUD_TEXT, 103, y)
        y += 3.0
    y += 1.5
    if self.plan is None:
        for line in _wrap(self.plan_error, 50):
            ui.text(screen, "small", line, C_PINK, 103, y)
            y += 3.0
        ui.text(screen, "small", "SCOUTING REPORT is on the racer's card.", C_HUD_DIM, 103, y + 1.5)
        return
    ui.text(screen, "small", f"WEAKNESSES  (scouted {self.plan['scouted']})", C_PINK, 103, y)
    y += 3.2
    for line in upskill.describe(self.plan):
        for part in _wrap(line, 50):
            ui.text(screen, "small", part, C_HUD_TEXT, 103, y)
            y += 3.0
    y += 1.5
    ui.text(screen, "small", "LESSONS", C_CYAN, 103, y)
    y += 3.2
    for line in upskill.stage_titles(self.plan, top=6):
        ui.text(screen, "small", line, C_HUD_TEXT, 103, y)
        y += 3.0


CreateScreen.draw_plan = _draw_plan
CreateScreen.draw_training_plan = _draw_training_plan
CreateScreen.draw_watched = _draw_watched


class RacerScreen(Screen):
    """A racer's card: personality, training, measured racecraft, career."""

    def __init__(self, app, racer_dir):
        super().__init__(app)
        self.racer_dir = racer_dir
        self.row = 0
        self.timer = 0.0
        self.message = ""
        self.reload()

    def reload(self) -> None:
        self.racer = stable.load(self.racer_dir)
        self.history = stable.history(self.racer_dir)

    def rows(self) -> list[str]:
        out = []
        trained = stable.brain_file(self.racer_dir) is not None
        training_me = self.app.training_dir() == str(self.racer_dir)
        if stable.is_breeding(self.racer_dir):
            return (["stop"] if training_me else ["resume_breeding"]) + ["back"]
        if "certificate" in self.racer:
            out.append("certificate")
        if stable.can_race(self.racer_dir):
            if self.app.workshop:
                out.append("race")
            else:
                if stable.in_championship(self.racer_dir):
                    out.append("championship")
        if training_me:
            out.append("stop")
        elif stable.needs_training(self.racer_dir) and stable.can_train(self.racer_dir):
            out.append("resume")
        left = stable.training_left(self.racer_dir)
        if trained and not training_me and stable.can_train(self.racer_dir) and (left is None or left > 0):
            out.append("upskill")
        if (trained and not training_me and stable.status(self.racer_dir) == "racing"
                and stable.careers_enabled(Path(self.racer_dir).parent)):
            out.append("retire")
        if self.app.workshop and trained:
            out.append("publish")
        if trained:
            out.append("scouting")
        out.append("training")
        if self.has_offspring():
            out.append("offspring")
        if stable.can_race(self.racer_dir) and not self.app.workshop:
            out.append("champ_toggle")         # last: the usual buttons keep their places
        out.append("back")
        return out

    def has_offspring(self) -> bool:
        """Whether it has bred (checked once per visit: it reads every racer)."""
        if not hasattr(self, "_has_offspring"):
            from ai import offspring
            self._has_offspring = offspring.has_offspring(Path(self.racer_dir).parent, Path(self.racer_dir).name)
        return self._has_offspring

    def update(self, seconds: float) -> None:
        self.timer += seconds
        if self.timer > 1.0:
            self.timer = 0.0
            self.reload()

    def leave(self) -> None:
        if stable.status(self.racer_dir) == "dead":
            self.app.show(HallScreen(self.app))
        else:
            self.app.show(StableScreen(self.app))

    def race(self) -> None:
        rivals = [r for r in stable.house_rivals() if r["id"] != self.racer["id"]][:3]
        drivers = [stable.champion(self.racer_dir)] + [stable.house_driver(r["id"]) for r in rivals]
        while len(drivers) < 4:
            drivers.append("scripted")
        self.app.race_counter += 1
        order = [(i + self.app.race_counter) % 4 for i in range(4)]     # starting order rotates
        entries = list(zip(order, drivers))
        track = self.app.setup["track"]
        laps = Track.load(track).default_laps
        race = Race(track, entries, laps=laps, seed=self.app.race_counter, rolling=True, jitter=True)
        racer_dir = self.racer_dir
        self.app.show(RaceScreen(self.app, race, back=lambda app: RacerScreen(app, racer_dir)))

    def handle_event(self, event) -> None:
        from .screens import BACK
        if event.type != pygame.KEYDOWN:
            return
        rows = self.rows()
        self.row = min(self.row, len(rows) - 1)
        if event.key in BACK:
            self.leave()
        elif event.key in UP:
            self.row = (self.row - 1) % len(rows)
        elif event.key in DOWN:
            self.row = (self.row + 1) % len(rows)
        elif event.key in LEFT + RIGHT and rows[self.row] == "race":
            tracks = Track.available()
            step = 1 if event.key in RIGHT else -1
            self.app.setup["track"] = tracks[(tracks.index(self.app.setup["track"]) + step) % len(tracks)]
            self.app.audio.play("blip")
        elif event.key in ACCEPT:
            self.app.audio.play("select")
            choice = rows[self.row]
            if choice == "back":
                self.leave()
            elif choice == "race":
                self.race()
            elif choice == "championship":
                if championship.active(self.app.stable_root):
                    self.app.show(ChampionshipHub(self.app))
                else:
                    self.app.show(ChampionshipSetupScreen(self.app, preselect=self.racer_dir))
            elif choice == "training":
                self.app.show(TrainingScreen(self.app, self.racer_dir))
            elif choice == "stop":
                self.app.stop_training()
            elif choice == "resume":
                if runlock.held(self.racer_dir):
                    self.message = "It is still training from before. Wait for it to finish."
                elif self.app.training_dir():
                    self.message = "Another racer is training. Stop it first."
                else:
                    self.app.start_training(self.racer_dir)
            elif choice == "resume_breeding":
                if runlock.held(self.racer_dir):
                    self.message = "It is still breeding from before. Wait for it to finish."
                elif self.app.training_dir():
                    self.message = "Another racer is training. Stop it first."
                else:
                    self.app.start_breeding(self.racer_dir)
            elif choice == "certificate":
                self.app.show(CertificateScreen(self.app, self.racer_dir))
            elif choice == "offspring":
                from .offspring_screen import OffspringScreen
                self.app.show(OffspringScreen(self.app, self.racer_dir))
            elif choice == "champ_toggle":
                shown = not stable.in_championship(self.racer_dir)
                stable.set_in_championship(self.racer_dir, shown)
                self.message = (f"{self.racer['name']} is back on the championship list." if shown else
                                f"{self.racer['name']} is hidden from the championship (still races everywhere else).")
                self.row = 0
                self.reload()
            elif choice == "retire":
                stable.retire(self.racer_dir)
                self.message = f"{self.racer['name']} retires to stud."
                self.row = 0
                self.reload()
            elif choice == "upskill":
                self.app.show(CreateScreen(self.app, self.racer_dir))
            elif choice == "scouting":
                from .scouting_screen import ScoutingScreen
                d = self.racer_dir
                self.app.show(ScoutingScreen(self.app, Path(d).name, self.racer["name"],
                                             back=lambda: RacerScreen(self.app, d)))
            elif choice == "publish":
                path = stable.publish(self.racer_dir)
                self.message = f"Published as a house rival: house/rivals/{path.stem}"
            else:
                self.app.show(StableScreen(self.app))

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        racer = self.racer
        ui.text(screen, "big", stable.shown_name(racer).upper(), C_HUD_ACCENT, 6, 3, shadow=True)
        text, tint = status_text(self.app, self.racer_dir)
        school = stable.track_school_text(racer)
        if school:
            text += "    " + school
        ui.text(screen, "small", text, tint, 6, 9.5)
        look = stable.livery_of(self.racer_dir)
        draw_chip(ui, screen, look, 143, 3, 12)
        ui.text(screen, "small", f"#{look['number']}  {look['colour']}, {look['trim']}", C_HUD_DIM, 149, 11.5,
                "midtop")
        entry = rating.summary(self.app.stable_root, f"racer:{Path(self.racer_dir).name}")
        ui.text(screen, "mid", f"RATING {entry['rating']:.0f}" if entry else "RATING 1000", C_HUD_ACCENT,
                149, 15, "midtop", shadow=True)
        ui.text(screen, "small", f"+/-{entry['sigma']:.0f}, {entry['races']} rated races" if entry
                else "no rated races yet", C_HUD_DIM, 149, 19.5, "midtop")
        v = racer["versions"]
        born = ""
        parents = racer.get("parents") or []
        names = [stable.load(Path(self.racer_dir).parent / p)["name"] if (Path(self.racer_dir).parent / p
                 / "racer.json").exists() else p for p in parents]
        if len(names) == 2:                      # bred: sire and dam
            born = f"   by {names[0]} out of {names[1]}"
        elif racer.get("race_academy"):          # promoted from Race Academy: a trained copy, not bred
            born = f"   Race Academy copy of {racer['race_academy'].get('from', '?')}"
        elif names:                              # retrained from one racer (e.g. Full Physics Phil)
            born = f"   from {', '.join(names)}"
        ui.text(screen, "small", f"created {racer['created']}   version {len(v)}{born}", C_HUD_DIM, 40, 9.5)

        # Personality
        ui.text(screen, "small", "AGGRESSION", C_HUD_DIM, 6, 14)
        bar(ui, screen, 26, 14.2, 22, racer["aggression"], C_PINK)
        ui.text(screen, "small", "CAUTION", C_HUD_DIM, 6, 17.5)
        bar(ui, screen, 26, 17.7, 22, racer["caution"], C_CYAN)
        partners = ", ".join(p["name"] for p in v[-1]["partners"])
        ui.text(screen, "small", f"trained against: {partners}"[:80], C_HUD_DIM, 52, 14)
        ui.text(screen, "small", "CAR: " + cartraits.describe(stable.traits_of(self.racer_dir)).upper(),
                C_HUD_TEXT, 52, 17.5)
        ui.text(screen, "small", "TRAINING: " + stable.specialty_text(self.racer_dir).upper(), C_CYAN, 52, 21)

        # Measured racecraft (latest exam: time trial + race from last v three scripted cars)
        exam = self.history[-1]["exam"] if self.history else None
        y = 24.5
        ui.text(screen, "small", "MEASURED  (latest test on every track: alone, then 3 laps from last v three scripted cars)",
                C_HUD_ACCENT, 6, y)
        if exam:
            e = stable.exam_average(exam)
            items = [("pace", stable.pace_text(stable.pace(exam))), ("avg place", f"{e['race_place']:.1f}"),
                     ("passes", f"{e['race_overtakes']:.1f}"), ("hits caused", f"{e['race_fault']:.1f}"),
                     ("damage", f"{e['race_damage'] * 100:.0f}%"),
                     ("traffic passes", stable.traffic_text(stable.latest_traffic(self.racer_dir)))]
            x = 6
            for k, (label, value) in enumerate(items):
                ui.text(screen, "small", label, C_HUD_DIM, x, y + 3)
                ui.text(screen, "small" if k == 0 else "mid", value, C_HUD_TEXT, x, y + 5.6)
                x += 34 if k == 0 else 20
            laps = "   ".join(f"{stable.TRACK_NAMES.get(t, t)} {format_time(r['solo_best_lap'])}"
                             for t, r in exam.items())
            smooth = stable.smoothness(exam)
            ui.text(screen, "small", "best laps alone: " + laps
                    + (f"     smoothness {smooth * 100:.0f}%" if smooth is not None else ""), C_HUD_DIM, 6, y + 9.4)
        else:
            ui.text(screen, "small", "not trained yet", C_HUD_DIM, 6, y + 3)

        # Career
        c = racer["career"]
        y = 39
        ui.text(screen, "small", "CAREER", C_HUD_ACCENT, 6, y)
        best = ", ".join(f"{t} {format_time(b)}" for t, b in c["best_laps"].items()) or "-"
        titles = c.get("titles", 0)
        ui.text(screen, "mid", f"{c['races']} races   {c['wins']} wins   {c['podiums']} podiums", C_HUD_TEXT, 6, y + 3)
        left = stable.training_left(self.racer_dir)
        if left is not None:
            ui.text(screen, "small", "training", C_HUD_DIM, 70, y + 3.6)
            bar(ui, screen, 82, y + 3.8, 30, min(1.0, stable.training_planned(self.racer_dir)
                                                 / stable.TRAINING_BUDGET), C_CYAN)
            ui.text(screen, "small", f"{stable.training_planned(self.racer_dir)} of {stable.TRAINING_BUDGET}"
                    + ("  fully trained" if left == 0 else ""), C_HUD_DIM, 114, y + 3.6)
        if titles:
            used = draw_stars(ui, screen, titles, 20, y - 0.2, 3.0, 6)
            ui.text(screen, "small", f"{titles} championship{'s' if titles != 1 else ''}", C_HUD_ACCENT,
                    21 + used, y + 0.4)
        kids = stable.offspring(Path(self.racer_dir).parent, racer["id"])
        family = f"   offspring: {', '.join(kids)}" if kids else ""
        ui.text(screen, "small", f"best race laps: {best}{family}"[:110], C_HUD_DIM, 6, y + 7.5)
        if entry and entry["tracks"]:
            ui.text(screen, "small", "track ratings: " + "   ".join(
                f"{stable.TRACK_NAMES[t]} {v:.0f}" for t, v in entry["tracks"].items()
                if t in stable.TRACK_NAMES), C_HUD_DIM, 6, y + 11)
        if stable.careers_enabled(Path(self.racer_dir).parent) and racer.get("status", "racing") == "racing":
            ui.text(screen, "small", "career", C_HUD_DIM, 70, y + 0.2)
            bar(ui, screen, 82, y + 0.4, 30, min(1.0, c["races"] / stable.CAREER_RACES), C_HUD_ACCENT)

        # Charts over every generation trained
        if self.history:
            xs = list(range(1, len(self.history) + 1))
            paces = [None if stable.pace(h["exam"]) is None else (1 - stable.pace(h["exam"])) * 100
                     for h in self.history]
            avgs = [stable.exam_average(h["exam"]) for h in self.history]
            passes = [a["race_overtakes"] for a in avgs]
            hits = [a["race_fault"] for a in avgs]
            starts = [k + 1 for k, h in enumerate(self.history) if k and h["version"] != self.history[k - 1]["version"]]
            marker = (starts[-1], "upskill") if starts else None
            ui.chart(screen, 4, 54, 52, 33, "PACE (% quicker than scripted)", xs, [("pace", C_CYAN, paces)],
                     "{:.0f}", marker)
            ui.chart(screen, 58, 54, 52, 33, "TEST RACES (avg)", xs,
                     [("passes", C_CYAN, passes), ("hits caused", C_PINK, hits)], "{:.1f}", marker, floor=0.0)

        labels = {"certificate": "BREEDING CERTIFICATE", "resume_breeding": "RESUME BREEDING",
                  "race": "TEST RACE", "championship": "ENTER CHAMPIONSHIP", "stop": "STOP",
                  "resume": "RESUME TRAINING", "training": "TRAINING HISTORY",
                  "upskill": "UPSKILL", "retire": "RETIRE TO STUD", "publish": "PUBLISH AS HOUSE RIVAL",
                  "scouting": "SCOUTING REPORT", "offspring": "OFFSPRING RECORD",
                  "back": "BACK",
                  "champ_toggle": ("HIDE FROM CHAMPIONSHIP" if stable.in_championship(self.racer_dir)
                                   else "SHOW IN CHAMPIONSHIP")}
        rows = self.rows()
        y = 48.0
        gap = 5.5 if len(rows) <= 7 else 4.6          # a long list closes up to stay clear of the message
        for i, row in enumerate(rows):
            selected = i == min(self.row, len(rows) - 1)
            if selected:
                ui.text(screen, "mid", ">", C_PINK, 112, y)
            ui.text(screen, "mid", labels[row], C_HUD_ACCENT if selected else C_HUD_TEXT, 115, y, shadow=True)
            risky = row in ("retire", "publish", "stop") and not selected     # a stray tap must not retire:
            self.tap_row(i, 111, y - 0.5, 47, 4.6, attr="row", keys=() if risky else (pygame.K_RETURN,))  # 2 taps
            if row == "race":
                y += 4.2
                name = stable.TRACK_NAMES.get(self.app.setup["track"], self.app.setup["track"])
                ui.text(screen, "small", f"at  <  {name.upper()}  >", C_HUD_DIM, 117, y)
                self.tap_value(i, 117, y - 0.4, 34, 3.0, attr="row")
                y += 2.0
            y += gap
        if self.message:
            ui.text(screen, "small", self.message, C_PINK, 112, 86)


class TrainingScreen(Screen):
    """Everything a racer has been taught: each round of training (the first
    course, then every upskill) with its settings and what the test showed
    at the end of it."""

    def __init__(self, app, racer_dir):
        super().__init__(app)
        self.racer_dir = racer_dir
        self.knowledge = stable.track_knowledge(racer_dir)
        self.notes = stable.notes_of(racer_dir)
        self.tracks = list(championship.TRACK_ORDER)
        # show the track it knows best first
        self.track_i = max(range(len(self.tracks)), key=lambda i: self.knowledge.get(self.tracks[i], 0))
        self.maps = {}
        self.tests = stable.academy_tests(racer_dir)
        self.side = "knowledge"                 # or "academy": the right column (A switches)

    def buttons(self) -> list[tuple]:
        return [("< TRACK", pygame.K_LEFT), ("TRACK >", pygame.K_RIGHT)] + (
            [("TESTS / TRACKS", pygame.K_a)] if self.tests else []) + [("BACK", pygame.K_ESCAPE)]

    def handle_event(self, event) -> None:
        from .screens import BACK
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_a and self.tests:
            self.side = "academy" if self.side == "knowledge" else "knowledge"
        elif event.key in LEFT + RIGHT:
            self.track_i = (self.track_i + (1 if event.key in RIGHT else -1)) % len(self.tracks)
        elif event.key in BACK + ACCEPT:
            self.app.show(RacerScreen(self.app, self.racer_dir))

    ACADEMY_SHORT = {1: "Car control", 2: "Grip limit", 3: "Recovery", 4: "Sliding", 5: "Traffic", 6: "Overtaking",
                     7: "Judgement", 8: "Racecraft"}

    def draw_academy(self, screen) -> None:
        """Right column: the Academy test after each round of training, by
        module, so progress shows (the last four tests)."""
        ui = self.app.ui
        ui.panel(screen, 104, 11, 53, 76)
        ui.text(screen, "small", "ACADEMY TESTS  (unseen scenarios passed)", C_HUD_ACCENT, 107, 12.5)
        shown = self.tests[-4:]
        xs = [128 + 7.2 * k for k in range(len(shown))]
        y = 18.0
        for x, t in zip(xs, shown):
            head = ("BORN" if "certificate" in stable.load(self.racer_dir) else "1ST") if t["round"] == 1 \
                else f"UP {t['round'] - 1}"
            ui.text(screen, "small", head, C_HUD_DIM, x, y)
        rows = [(self.ACADEMY_SHORT[m], str(m)) for m in self.ACADEMY_SHORT] + [("OVERALL", None)]
        for name, m in rows:
            y += 5.6 if m else 7.0
            ui.text(screen, "small", name, C_HUD_TEXT if m else C_HUD_ACCENT, 107, y)
            last = None
            for x, t in zip(xs, shown):
                value = t["modules"].get(m, 0.0) if m else t["score"]
                colour = C_HUD_TEXT if last is None or abs(value - last) < 0.005 else \
                    ((60, 220, 110) if value > last else (240, 90, 90))
                ui.text(screen, "small", f"{value:.0%}", colour, x, y)
                last = value
        ui.text(screen, "small", "green: up on the test before", (60, 220, 110), 107, y + 6)
        ui.text(screen, "small", "red: down.  Small changes are noise.", (240, 90, 90), 107, y + 9)
        ui.text(screen, "small", "A: track knowledge", C_HUD_DIM, 107, y + 13)

    def draw_knowledge(self, screen) -> None:
        """Right column: how much each track has been trained, and the chosen
        track's map with every corner coloured by the racer's notes."""
        ui = self.app.ui
        ui.panel(screen, 104, 11, 53, 76)
        ui.text(screen, "small", "TRACK KNOWLEDGE", C_HUD_ACCENT, 107, 12.5)
        y = 16.5
        for i, t in enumerate(self.tracks):
            gens = self.knowledge.get(t, 0)
            colour = C_HUD_ACCENT if i == self.track_i else C_HUD_TEXT
            ui.text(screen, "small", stable.TRACK_NAMES[t], colour, 107, y)
            bar(ui, screen, 124, y + 0.3, 22, min(1.0, gens / 40.0), C_CYAN)
            ui.text(screen, "small", str(gens), C_HUD_DIM, 148, y)
            y += 3.4
        key = self.tracks[self.track_i]
        track = Track.load(key)
        size = (int(48 * ui.unit), int(27 * ui.unit))
        if key not in self.maps:
            self.maps[key] = self.app.track_thumbnail(track, size)
        x0, y0 = ui.px(106.5, 37.5)
        screen.blit(self.maps[key], (int(x0), int(y0)))
        ui.text(screen, "small", f"<  {stable.TRACK_NAMES[key].upper()}  >", C_HUD_ACCENT, 130.5, 37.2, "midbottom")
        notes = self.notes.get(key)
        corners = track.corners()
        cam = camera_for(track, size)
        for c, apex in enumerate(corners["apex"]):
            px, py = cam.to_screen(*track.center[apex])
            speed = notes[c, 0] if notes is not None else 0.0
            if speed > 0.05:
                colour = (60, 220, 110)                       # takes it faster than it looks
            elif speed < -0.05:
                colour = (240, 70, 80)                        # treats it with respect
            else:
                colour = (200, 200, 210)
            radius = max(2, int(ui.unit * (0.9 + 1.2 * min(1.0, abs(speed)))))
            pygame.draw.circle(screen, colour, (int(x0 + px), int(y0 + py)), radius)
            pygame.draw.circle(screen, (0, 0, 0), (int(x0 + px), int(y0 + py)), radius, 1)
        y = 66.0
        if notes is None:
            ui.text(screen, "small", "No notes for this track yet.", C_HUD_DIM, 107, y)
        else:
            faster = sum(1 for c in range(len(notes)) if notes[c, 0] > 0.05)
            slower = sum(1 for c in range(len(notes)) if notes[c, 0] < -0.05)
            ui.text(screen, "small", f"{len(notes)} corners: {faster} faster, {slower} slower than they look",
                    C_HUD_TEXT, 107, y)
            early = sum(1 for c in range(len(notes)) if notes[c, 2] > 0.05)
            ui.text(screen, "small", f"power on early out of {early}", C_HUD_DIM, 107, y + 3.2)
        ui.text(screen, "small", "green: carries more speed", (60, 220, 110), 107, y + 8)
        ui.text(screen, "small", "red: slower than it looks", (240, 70, 80), 107, y + 11)
        ui.text(screen, "small", "Left/Right: track" + ("    A: Academy tests" if self.tests else ""), C_HUD_DIM,
                107, y + 15)

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        racer = stable.load(self.racer_dir)
        ui.text(screen, "big", f"TRAINING: {racer['name'].upper()}", C_HUD_ACCENT, 6, 3, shadow=True)
        used = stable.training_planned(self.racer_dir)
        left = stable.training_left(self.racer_dir)
        if left is not None:
            ui.text(screen, "small", "lifetime training", C_HUD_DIM, 6, 13)
            bar(ui, screen, 32, 13.2, 40, min(1.0, used / stable.TRAINING_BUDGET), C_CYAN)
            ui.text(screen, "small", f"{used} of {stable.TRAINING_BUDGET}"
                    + ("  (fully trained)" if left == 0 else f"  ({left} left)"), C_HUD_DIM, 75, 13)
        history = stable.history(self.racer_dir)
        y = 19.0
        for k, v in enumerate(racer["versions"], start=1):
            done = [h for h in history if h["version"] == k]
            ui.panel(screen, 3, y, 98, 14)
            title = "FIRST COURSE" if k == 1 else f"UPSKILL {k - 1}"
            if "certificate" in racer and k == 1:
                title = "BORN IN THE BREEDING CAMP"
            ui.text(screen, "mid", title, C_HUD_ACCENT, 6, y + 1)
            ui.text(screen, "small", f"{len(done)} of {v['generations']} gens", C_HUD_TEXT, 50, y + 1.8)
            focus = v.get("focus")
            ui.text(screen, "small", "fixing weaknesses" if v.get("weakness") else
                    stable.TRACK_NAMES[focus] if focus else "all tracks", C_CYAN, 75, y + 1.8)
            ui.text(screen, "small", f"aggression {v['aggression']:.1f}   caution {v['caution']:.1f}", C_HUD_DIM,
                    6, y + 5.6)
            if v.get("physics"):
                from sim import options as sim_options
                ui.text(screen, "small", "physics: " + sim_options.describe(v["physics"]), (255, 200, 40), 45, y + 5.6)
            if v.get("plan"):                         # MY TRAINING PLAN: what it trained on and how
                from ai import rewards
                ui.text(screen, "small", ("MY TRAINING PLAN: " + "; ".join(rewards.describe(v["plan"])))[:110],
                        (255, 200, 40), 6, y + 9)
            elif v.get("weakness"):
                from ai import upskill
                ui.text(screen, "small", "; ".join(upskill.summary(v))[:95], C_PINK, 6, y + 9)
            else:
                ui.text(screen, "small", ("against " + ", ".join(p["name"] for p in v["partners"]))[:60], C_HUD_DIM,
                        6, y + 9)
            t = (done[-1].get("training") or {}) if done else {}
            if done and "pace_s" in t:            # pace-first: pace and cleanliness reported apart
                overall = t["pace_s"] + t["craft_s"] - t["incidents_s"]
                ui.text(screen, "small", f"s/min: pace {t['pace_s']:+.1f}  racecraft {t['craft_s']:+.1f}  "
                        f"incidents -{t['incidents_s']:.1f}  overall {overall:+.1f}", (255, 200, 40), 45, y + 9)
            if done:
                e = stable.exam_average(done[-1]["exam"])
                pace = stable.pace_text(stable.pace(done[-1]["exam"]))
                ui.text(screen, "small", f"end: pace {pace}  place {e['race_place']:.1f}  "
                        f"damage {e['race_damage'] * 100:.0f}%", C_HUD_TEXT, 45, y + 5.6)
            test = next((t for t in self.tests if t["round"] == k), None)
            if test:
                before = next((t for t in reversed(self.tests) if t["round"] < k), None)
                change = f"  ({(test['score'] - before['score']) * 100:+.0f}%)" if before else ""
                ui.text(screen, "small", f"Academy test {test['score']:.0%}{change}", C_CYAN, 60, y + 9)
            y += 15.5
            if y > 78:
                break
        if self.side == "academy" and self.tests:
            self.draw_academy(screen)
        else:
            self.draw_knowledge(screen)
        ui.text(screen, "mid", "BACK", C_HUD_ACCENT, 8, 84, shadow=True)


class BreedScreen(Screen):
    """Pick a sire and a dam, name the foal and choose how the best foal of
    the litter is picked."""

    def __init__(self, app):
        super().__init__(app)
        stable.ensure_house_studs(app.stable_root)
        self.parents = [d for d in stable.list_racers(app.stable_root) if stable.can_breed(d)]
        self.sire, self.dam = 0, 1
        self.name = ""
        self.criterion = "academy"
        self.row = 0
        self.message = ""
        pygame.key.start_text_input()

    ROWS = ["sire", "dam", "name", "criterion", "start", "back"]

    def back(self) -> None:
        pygame.key.stop_text_input()
        self.app.show(StableScreen(self.app))

    def cycle(self, which: str, step: int) -> None:
        n = len(self.parents)
        value = getattr(self, which)
        other = self.dam if which == "sire" else self.sire
        value = (value + step) % n
        if value == other:
            value = (value + step) % n
        setattr(self, which, value)

    def handle_event(self, event) -> None:
        row = self.ROWS[self.row]
        if event.type == pygame.TEXTINPUT:
            if row == "name" and len(self.name) < NAME_LIMIT:
                self.name += event.text
            return
        if event.type != pygame.KEYDOWN:
            return
        key = event.key
        if key == pygame.K_ESCAPE:
            self.back()
        elif key == pygame.K_BACKSPACE:
            if row == "name":
                self.name = self.name[:-1]
        elif key in UP:
            self.row = (self.row - 1) % len(self.ROWS)
        elif key in DOWN or key == pygame.K_TAB:
            self.row = (self.row + 1) % len(self.ROWS)
        elif key in LEFT + RIGHT:
            step = 1 if key in RIGHT else -1
            if row in ("sire", "dam"):
                self.cycle(row, step)
            elif row == "criterion":
                kinds = list(stable.CRITERIA)
                self.criterion = kinds[(kinds.index(self.criterion) + step) % len(kinds)]
        elif key in ACCEPT:
            if row == "start":
                self.start()
            elif row == "back":
                self.back()
            else:
                self.row += 1

    def start(self) -> None:
        if not self.name.strip():
            self.message = "Name the foal first."
            return
        if self.app.training_dir():
            self.message = "Another racer is training. Wait for it, or stop it from its card."
            return
        foal = stable.mate(self.app.stable_root, self.parents[self.sire], self.parents[self.dam],
                           self.name, self.criterion)
        pygame.key.stop_text_input()
        self.app.audio.play("select")
        self.app.start_breeding(foal)
        self.app.show(RacerScreen(self.app, foal))

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        ui.text(screen, "big", "BREED TWO RACERS", C_HUD_ACCENT, 6, 4, shadow=True)
        sire, dam = stable.load(self.parents[self.sire]), stable.load(self.parents[self.dam])
        y = 15.0
        for i, row in enumerate(self.ROWS):
            selected = i == self.row
            colour = C_HUD_ACCENT if selected else C_HUD_TEXT
            if selected:
                ui.text(screen, "mid", ">", C_PINK, 4, y)
            if row in ("sire", "dam"):
                parent = sire if row == "sire" else dam
                ui.text(screen, "mid", row.upper(), C_HUD_DIM, 7, y)
                ui.text(screen, "mid", f"<  {parent['name'].upper()}  >", colour, 30, y)
                self.tap_row(i, 3, y - 0.5, 27, 8, attr="row", keys=())
                self.tap_value(i, 30, y - 0.5, 60, 8, attr="row")
                bar(ui, screen, 30, y + 4.4, 18, parent["aggression"], C_PINK)
                bar(ui, screen, 51, y + 4.4, 18, parent["caution"], C_CYAN)
                c = parent["career"]
                ui.text(screen, "small", f"{c['races']} races, {c['wins']} wins", C_HUD_DIM, 72, y + 4.0)
                y += 9
            elif row == "name":
                ui.text(screen, "mid", "FOAL'S NAME", C_HUD_DIM, 7, y)
                cursor = "_" if selected and (pygame.time.get_ticks() // 400) % 2 else ""
                ui.text(screen, "mid", (self.name or ("type a name" if not selected else "")) + cursor,
                        colour if self.name else C_HUD_DIM, 40, y)
                self.tap_row(i, 3, y - 0.5, 90, 6, attr="row", keys=())
                y += 7
            elif row == "criterion":
                self.tap_row(i, 3, y - 0.5, 37, 8, attr="row", keys=())
                self.tap_value(i, 40, y - 0.5, 56, 8, attr="row")
                ui.text(screen, "mid", "PICK BY", C_HUD_DIM, 7, y)
                ui.text(screen, "mid", {"fastest": "<  FASTEST LAP  >", "learner": "<  QUICKEST LEARNER  >",
                                        "academy": "<  ACADEMY TESTS  >", "tyres": "<  TYRE SAVER  >"}[self.criterion],
                        colour, 40, y)
                ui.text(screen, "small", stable.CRITERIA[self.criterion], C_HUD_DIM, 40, y + 4.2)
                y += 10
            elif row == "start":
                ui.text(screen, "big", "BREED", colour, 7, y, shadow=True)
                self.tap_row(i, 3, y - 0.5, 50, 6.5, attr="row")
                y += 7
            else:
                ui.text(screen, "mid", "BACK", colour, 7, y)
                self.tap_row(i, 3, y - 0.5, 50, 5, attr="row")
        if self.message:
            ui.text(screen, "small", self.message, C_PINK, 7, 87.5, "bottomleft")
        a = (sire["aggression"] + dam["aggression"]) / 2
        c = (sire["caution"] + dam["caution"]) / 2
        ui.panel(screen, 100, 13, 56, 56)
        lines = [
            ("THE FOAL", C_HUD_ACCENT, ""),
            ("", C_HUD_TEXT, f"Personality near aggression {a:.1f}, caution {c:.1f}"),
            ("", C_HUD_TEXT, "(its parents' average, give or take)."),
            ("HOW IT IS PICKED", C_HUD_ACCENT, ""),
            ("", C_HUD_TEXT, f"A litter of {stable.LITTER} foals, each mixing whole"),
            ("", C_HUD_TEXT, "neurons from both parents."),
            ("", C_HUD_TEXT, f"Round 1: all {stable.LITTER} drive and race once;"),
            ("", C_HUD_TEXT, f"the best {stable.SHORTLIST} go through."),
            ("", C_HUD_TEXT, f"Round 2: {stable.CAMP_GENERATIONS} generations of training each;"),
            ("", C_HUD_TEXT, "the winner is your foal."),
            ("", C_HUD_DIM, "Takes a few minutes, in the background."),
        ]
        y = 16.0
        for head, colour, text in lines:
            if head:
                ui.text(screen, "small", head, colour, 103, y)
            else:
                ui.text(screen, "small", text, colour, 103, y)
            y += 3.4


class CertificateScreen(Screen):
    """The foal's breeding certificate."""

    def __init__(self, app, racer_dir):
        super().__init__(app)
        self.racer_dir = racer_dir
        self.page = "certificate"

    def buttons(self) -> list[tuple]:
        return ([("ACADEMY / CERTIFICATE", pygame.K_a)] if self.academy_rows() is not None else []) + (
            [("OFFSPRING", pygame.K_o)] if self.offspring() else []) + [("BACK", pygame.K_ESCAPE)]

    def handle_event(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_a and self.academy_rows() is not None:
            self.page = "academy" if self.page == "certificate" else "certificate"
        elif event.key == pygame.K_o and self.offspring():
            from .offspring_screen import OffspringScreen
            self.app.show(OffspringScreen(self.app, self.racer_dir,
                                          back=lambda: self.app.show(CertificateScreen(self.app, self.racer_dir))))
        elif event.key in ACCEPT + (pygame.K_ESCAPE, pygame.K_BACKSPACE):
            self.app.show(RacerScreen(self.app, self.racer_dir))

    def offspring(self) -> bool:
        """Whether this foal has bred in turn (its line has an offspring record)."""
        if not hasattr(self, "_offspring"):
            from ai import offspring
            self._offspring = offspring.has_offspring(Path(self.racer_dir).parent, Path(self.racer_dir).name)
        return self._offspring

    def academy_rows(self) -> dict | None:
        """The foal's Academy scores by module: at birth (the tests that picked
        it) and, once it has taken the course, after it.  None for a foal that
        was not picked by the Academy tests."""
        from ai import academy
        racer = stable.load(self.racer_dir)
        birth = racer["certificate"]["winner"].get("academy_modules")
        if birth is None:
            return None
        s = academy.summary(Path(self.racer_dir).name)
        done = bool(s and s["after"] is not None)
        rows = []
        for m, title in academy.MODULES.items():
            after = next(r for r in s["modules"] if r["module"] == m) if done else None
            rows.append({"module": m, "title": title, "birth": after["before"] if done else birth[str(m)],
                         "after": after["after"] if done else None, "change": after["change"] if done else ""})
        stage = academy.status(Path(self.racer_dir).name).get("stage", "not enrolled")
        return {"rows": rows, "birth": s["before"] if done else racer["certificate"]["winner"]["academy"],
                "after": s["after"] if done else None, "change": s["change"] if done else "",
                "stage": stage, "promoted": bool(racer.get("academy")), "why": s["why"] if done else ""}

    def draw_academy(self, screen, racer) -> None:
        ui = self.app.ui
        a = self.academy_rows()
        ui.text(screen, "big", f"ACADEMY SCORES: {racer['name'].upper()}", C_HUD_ACCENT, 80, 4.5, "midtop")
        ui.text(screen, "small", "Share of the Academy's unseen scenarios passed, by module: when the foal was born, "
                "and after it took the Academy course.", C_HUD_DIM, 7, 13)
        y = 20.0
        for x, head in ((7, "MODULE"), (88, "AT BIRTH"), (106, "AFTER ACADEMY"), (128, "CHANGE")):
            ui.text(screen, "small", head, C_HUD_DIM, x, y)
        for r in a["rows"] + [{"title": "OVERALL", "birth": a["birth"], "after": a["after"], "change": a["change"]}]:
            y += 5.2 if "module" not in r else 4.6
            name = f"{r['module']}. {r['title']}" if "module" in r else r["title"]
            ui.text(screen, "mid" if "module" not in r else "small", name, C_HUD_ACCENT if "module" not in r else C_HUD_TEXT, 7, y)
            ui.text(screen, "small", f"{r['birth']:.0%}", C_HUD_TEXT, 88, y)
            bar(ui, screen, 95, y + 0.3, 8, r["birth"], C_CYAN)
            if r["after"] is not None:
                real = "real" in r["change"]
                up = r["change"].startswith("+")
                ui.text(screen, "small", f"{r['after']:.0%}", C_HUD_TEXT, 106, y)
                bar(ui, screen, 113, y + 0.3, 8, r["after"], C_PINK)
                ui.text(screen, "small", r["change"], (60, 220, 110) if real and up else (240, 90, 90) if real else C_HUD_DIM,
                        128, y)
            else:
                ui.text(screen, "small", "-", C_HUD_DIM, 106, y)
        y += 8
        if a["after"] is None:
            note = {"not enrolled": "The Academy course has not started yet."}.get(
                a["stage"], f"The Academy course is under way ({a['stage']}); scores appear here when it finishes.")
        elif a["promoted"]:
            note = "The Academy brain was better: it is now this racer's driver (shown with a *)."
        else:
            note = f"The foal kept the brain it was born with: {a['why']}."
        ui.text(screen, "small", note, C_HUD_TEXT, 7, y)
        ui.text(screen, "small", "A certificate    " + ("O offspring record    " if self.offspring() else "")
                + "ENTER or ESC to go back", C_HUD_DIM, 80, 86.5, "midbottom")

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        racer = stable.load(self.racer_dir)
        cert = racer["certificate"]
        ui.panel(screen, 3, 2, 154, 86, border=C_HUD_ACCENT)
        if self.page == "academy":
            self.draw_academy(screen, racer)
            return
        ui.text(screen, "big", f"BREEDING CERTIFICATE: {racer['name'].upper()}", C_HUD_ACCENT, 80, 4.5, "midtop")

        # Pedigree
        y = 12.5
        ui.text(screen, "small", "PEDIGREE", C_HUD_ACCENT, 7, y)
        for k, role in enumerate(("sire", "dam")):
            p = cert[role]
            x = 7 + k * 50
            ui.text(screen, "mid", f"{role.upper()}: {p['name']}", C_HUD_TEXT, x, y + 3)
            lap = f"{p['lap_alone']:.2f}s alone" if p.get("lap_alone") else "no lap time"
            ui.text(screen, "small", f"{p.get('wins', 0)} wins in {p.get('races', 0)} races, {lap}"
                    + (f", RATING {p['rating']['rating']:.0f}" if p.get("rating") else ""),
                    C_HUD_DIM, x, y + 7)
            grand = cert["grandparents"].get(p["name"]) or []
            ui.text(screen, "small", "by " + " out of ".join(grand) if grand else "a founder",
                    C_HUD_DIM, x, y + 9.8)
        if cert.get("traits"):
            src = cert.get("traits_from", {})
            parts = [f"{cartraits.LABELS[k]} {cert['traits'][k]}"
                     f"{' (' + src[k][0].upper() + ')' if k in src else ''}" for k in cartraits.STARS]
            weight = cert["traits"]["weight"]
            parts.append(weight + (f" ({src['weight'][0].upper()})" if "weight" in src else ""))
            if cartraits.balance_of(cert["traits"]):
                parts.append(cartraits.BALANCE_NAMES[cartraits.balance_of(cert["traits"])]
                             + (f" ({src['balance'][0].upper()})" if "balance" in src else ""))
            ui.text(screen, "small", "CAR  (S = from sire, D = from dam): " + "  ".join(parts), C_HUD_TEXT, 7, 25)
        t = cert["temperament"]
        ui.text(screen, "small", "TEMPERAMENT", C_HUD_ACCENT, 110, y)
        ui.text(screen, "small", "aggression", C_HUD_DIM, 110, y + 3.4)
        bar(ui, screen, 126, y + 3.6, 26, t["aggression"], C_PINK)
        ui.text(screen, "small", "caution", C_HUD_DIM, 110, y + 6.6)
        bar(ui, screen, 126, y + 6.8, 26, t["caution"], C_CYAN)

        # Litter
        y = 29.5
        target = (f"target: {stable.pace_text(cert['target_pace'])}" if "target_pace" in cert
                  else f"target {cert.get('target_lap', 0):.2f}s")
        made = {"mixed": "half blended, half mostly one parent", "blend": "blended", "dominant": "mostly one parent",
                "neuron": "neuron by neuron"}.get(cert.get("method", "neuron"), cert.get("method", ""))
        ui.text(screen, "small", f"THE LITTER: {cert['litter']} foals ({made}), {cert['shortlist']} to camp.", C_HUD_ACCENT, 7, y)
        y += 3.4
        score = cert["winner"].get("academy")
        tyres = cert["winner"].get("tyres")
        ui.text(screen, "small", f"Picked by: {cert['criterion_text']} "
                + (f"(score {score:.0%})" if score is not None else
                   f"(tyres {tyres['wear_per_min']:.0%} worn a minute)" if tyres and tyres.get("wear_per_min") else
                   f"({target})"), C_HUD_TEXT, 7, y)
        trial = cert.get("trial")
        if trial:
            y += 3.4
            vs = trial["vs_parents"]
            sc = lambda v: f"{(1 - v) * 100:+.0f}%"
            ui.text(screen, "small", f"AT BIRTH (time trials): {abs(vs):.1%} {'quicker' if vs < 0 else 'slower'} than "
                    f"its parents' average.  V scripted: parents {sc(trial['parents_pace'][0])} / "
                    f"{sc(trial['parents_pace'][1])}, quickest foal {sc(trial['litter_best'])}",
                    C_CYAN if vs < 0 else C_HUD_TEXT, 7, y)
        y += 3.6
        for x, head in ((9, "FOAL"), (24, "TIME TRIAL" if trial else "ROUND 1"), (46, "PACE V SCRIPTED"), (68, "GENS TO TARGET"),
                        (92, "AVG PLACE"), (110, "PASSES"), (126, "HITS"), (140, "DAMAGE")):
            ui.text(screen, "small", head, C_HUD_DIM, x, y)
        for c in cert["candidates"]:
            y += 3.4
            colour = C_HUD_ACCENT if c["chosen"] else C_HUD_TEXT
            if c["chosen"]:
                ui.text(screen, "small", ">", C_PINK, 6, y)
            if "pace" in c:
                lap = f"{(1 - c['pace']) * 100:+.0f}%" if c["pace"] else "-"
            else:
                lap = f"{c['best_lap']:.2f}s" if c.get("best_lap") else "-"
            gens = str(c["gens_to_target"]) if c["gens_to_target"] else "not reached"
            place = f"{c['race_place']:.1f}" if isinstance(c["race_place"], float) else f"P{c['race_place']}"
            for x, value in ((9, f"no. {c['foal']}"), (24, f"{c['trial_rank']} of {cert['litter']}" + (f"  {c['made_by']}" if c.get("made_by") else "")), (46, lap),
                             (68, gens), (92, place), (110, str(c["passes"])),
                             (126, f"{c['hits']:g}"), (140, f"{c['damage'] * 100:.0f}%")):
                ui.text(screen, "small", value, colour, x, y)

        # Expectations
        y += 4.6
        ui.text(screen, "small", "WHAT TO EXPECT  (predictions from the family; its races will tell)",
                C_HUD_ACCENT, 7, y)
        for note in cert["expectations"]:
            y += 3.1
            ui.text(screen, "small", "- " + note, C_HUD_TEXT, 7, y)
        ui.text(screen, "small", ("A Academy scores    " if cert["winner"].get("academy_modules") else "")
                + ("O offspring record    " if self.offspring() else "")
                + "ENTER or ESC to go back", C_HUD_DIM, 80, 86.5, "midbottom")


class HallScreen(Screen):
    """The Hall of Fame: all-time results of every car that has raced a
    championship, by track, every season's champion, and the legends (dead
    racers).  Left/Right: tab.  Up/Down, PgUp/PgDn: scroll.  Enter: a car's
    full record (a legend's card).  S: sort.  F: filter (all-time, by track
    and champions; e.g. only your racers, without the house rivals; kept for
    the session).  W: wins / win %."""

    TABS = ["ALL-TIME", "BY TRACK", "CHAMPIONS", "LEGENDS"]
    VISIBLE = 15

    def __init__(self, app, tab: int = 0, row: int = 0):
        super().__init__(app)
        from ai import halloffame
        root = app.stable_root
        self.legends = stable.hall_of_fame(root)
        self.records = records.load(root)
        self.cars = halloffame.stats(root)
        self.champions = halloffame.champions(root)
        self.tab, self.row, self.top = tab, row, 0
        self.sort, self.percent = "wins", False
        self.show = getattr(app, "hall_show", "all")       # the filter is kept while the game runs

    def rows(self) -> list:
        from ai import halloffame
        if self.tab == 0:
            return halloffame.table(self.cars, self.sort, self.show)
        if self.tab == 1:
            return sorted(((k, c) for k, c in self.cars.items() if halloffame.shown(c, self.show)),
                          key=lambda kc: (-kc[1]["wins"], -kc[1]["podiums"]))
        if self.tab == 2:
            return [c for c in self.champions
                    if self.show == "all" or (c.get("key") in self.cars and halloffame.shown(self.cars[c["key"]], self.show))]
        return self.legends

    def buttons(self) -> list[tuple]:
        out = [("< TAB", pygame.K_LEFT), ("TAB >", pygame.K_RIGHT)]
        if self.tab == 0:
            out.append(("SORT", pygame.K_s))
        if self.tab in (0, 1, 2):
            out.append(("FILTER", pygame.K_f))
        if self.tab == 1:
            out.append(("WINS / %", pygame.K_w))
        return out + [("PG UP", pygame.K_PAGEUP), ("PG DN", pygame.K_PAGEDOWN), ("BACK", pygame.K_ESCAPE)]

    def handle_event(self, event) -> None:
        from ai import halloffame
        from .screens import BACK
        if event.type != pygame.KEYDOWN:
            return
        rows = self.rows()
        if event.key in BACK:
            self.app.show(StableScreen(self.app))
        elif event.key in LEFT + RIGHT:
            self.tab = (self.tab + (1 if event.key in RIGHT else -1)) % len(self.TABS)
            self.row = self.top = 0
        elif event.key in UP + DOWN and rows:
            self.row = (self.row + (1 if event.key in DOWN else -1)) % len(rows)
        elif event.key in (pygame.K_PAGEDOWN, pygame.K_PAGEUP) and rows:
            step = self.VISIBLE if event.key == pygame.K_PAGEDOWN else -self.VISIBLE
            self.row = max(0, min(len(rows) - 1, self.row + step))
        elif event.key == pygame.K_s and self.tab == 0:
            self.sort = halloffame.SORTS[(halloffame.SORTS.index(self.sort) + 1) % len(halloffame.SORTS)]
            self.row = self.top = 0
        elif event.key == pygame.K_f and self.tab in (0, 1, 2):
            self.show = halloffame.FILTERS[(halloffame.FILTERS.index(self.show) + 1) % len(halloffame.FILTERS)]
            self.app.hall_show = self.show
            self.row = self.top = 0
        elif event.key == pygame.K_w and self.tab == 1:
            self.percent = not self.percent
        elif event.key in ACCEPT and rows:
            choice = rows[self.row]
            if self.tab in (0, 1):
                self.app.show(CarRecordScreen(self.app, choice[0], self.cars, back=(self.tab, self.row)))
            elif self.tab == 3:
                self.app.show(RacerScreen(self.app, choice))

    def visible(self, rows) -> list:
        self.row = min(self.row, max(0, len(rows) - 1))
        if self.row < self.top:
            self.top = self.row
        elif self.row >= self.top + self.VISIBLE:
            self.top = self.row - self.VISIBLE + 1
        return list(enumerate(rows))[self.top:self.top + self.VISIBLE]

    def scrollbar(self, screen, count: int, y0: float = 21.5, height: float = 15 * 3.9) -> None:
        if count <= self.VISIBLE:
            return
        ui = self.app.ui
        pygame.draw.rect(screen, (50, 44, 80), ui.rect(156.5, y0, 1.2, height))
        frac = self.VISIBLE / count
        start = self.top / count
        pygame.draw.rect(screen, C_HUD_ACCENT, ui.rect(156.5, y0 + start * height, 1.2, max(1.5, frac * height)))

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        ui.text(screen, "big", "HALL OF FAME", C_HUD_ACCENT, 6, 3, shadow=True)
        x = 6
        for k, name in enumerate(self.TABS):
            ui.text(screen, "mid", name, C_HUD_ACCENT if k == self.tab else C_HUD_DIM, x, 11)
            x += text_width(ui, "mid", name) + 6
        if self.tab in (0, 1, 2):                    # the filter, plainly: which cars are listed
            label = {"all": "ALL CARS", "your racers": "YOUR RACERS ONLY (no house rivals)"}.get(
                self.show, self.show.upper() + " ONLY")
            text = f"SHOWING: {label}   (F to change)"
            ui.text(screen, "small", text, C_PINK if self.show != "all" else C_HUD_DIM, 156, 11.6, "topright")
        [self.draw_alltime, self.draw_tracks, self.draw_champions, self.draw_legends][self.tab](screen)
        keys = {0: "S sort   F filter   Enter: the car's record", 1: "F filter   W wins / win %   Enter: the car's record",
                2: "F filter", 3: "Enter: the racer's card"}[self.tab]
        ui.text(screen, "small", f"Left/Right tab   Up/Down PgUp/PgDn scroll   {keys}   Esc back", C_HUD_DIM, 6, 87)

    def _row_marker(self, screen, i, y):
        if self.tab != 2:                              # click a row: its record (champions: none)
            self.tap_row(i, 3, y - 0.3, 152.5, 3.6, attr="row")
        if i == self.row:
            pygame.draw.rect(screen, (60, 40, 100), self.app.ui.rect(3, y - 0.3, 152.5, 3.6))

    def draw_alltime(self, screen) -> None:
        from ai import halloffame
        ui = self.app.ui
        rows = self.rows()
        ui.text(screen, "small", f"sorted by {self.sort.upper()}    "
                f"(rates from {halloffame.MIN_RACES} races)", C_CYAN, 6, 15.5)
        cols = ((5, "#"), (9, "CAR"), (52, "RACES"), (62, "WINS"), (71, "WIN%"), (80, "PODS"), (89, "POD%"),
                (98, "AVG"), (106, "PTS/R"), (115, "DNF"), (122, "TITLES"), (134, "PEAK"),
                (143, "TYRES/LAP" if self.sort == "tyre saver" else "BEST LAP"))
        for x, head in cols:
            ui.text(screen, "small", head, C_HUD_DIM, x, 18.5)
        if not rows:
            ui.text(screen, "small", "No championship races yet.", C_HUD_DIM, 9, 24)
        y = 22.0
        pct = lambda v: "-" if v is None else f"{v:.0%}"
        for i, (key, c) in self.visible(rows):
            self._row_marker(screen, i, y)
            colour = C_HUD_ACCENT if i == self.row else C_HUD_TEXT
            tag = {"house": " (house)", "scripted": " (scripted)", "dead": " +", "retired": " (retired)"}.get(
                c["status"], "") if c["kind"] != "racer" or c["status"] != "racing" else ""
            draw_chip(ui, screen, c["livery"], 9, y + 0.3, 3.4)
            avg, ppr = halloffame.rate(c, "place"), halloffame.rate(c, "points")
            for x, value in ((5, str(i + 1)), (13.5, (c["name"] + tag)[:28]), (52, str(c["races"])), (62, str(c["wins"])),
                             (71, pct(halloffame.rate(c))), (80, str(c["podiums"])), (89, pct(halloffame.rate(c, "podiums"))),
                             (98, "-" if avg is None else f"{avg:.2f}"), (106, "-" if ppr is None else f"{ppr:.1f}"),
                             (115, str(c["dnf"])), (134, "-" if c["peak"] is None else f"{c['peak']:.0f}"),
                             (143, (f"{halloffame.tyre_rate(c):.1%}" if halloffame.tyre_rate(c) is not None else "-")
                              if self.sort == "tyre saver" else
                              format_time(c["best_lap"]) if c["best_lap"] else "-")):
                ui.text(screen, "small", value, colour, x, y)
            draw_stars(ui, screen, c["titles"], 122, y - 0.2, 2.0, 5)
            y += 3.9
        self.scrollbar(screen, len(rows))

    def draw_tracks(self, screen) -> None:
        from ai import halloffame
        ui = self.app.ui
        rows = self.rows()
        tracks = list(championship.TRACK_POOL)
        ui.text(screen, "small", ("WIN % at each track (from " + str(halloffame.MIN_RACES) + " races there)")
                if self.percent else "WINS at each track (races there in brackets)", C_CYAN, 6, 15.5)
        xs = [52 + 16 * k for k in range(len(tracks))]        # six championship tracks (one sits out a season)
        for x, t in zip(xs, tracks):
            ui.text(screen, "small", stable.TRACK_NAMES[t].upper(), C_HUD_DIM, x, 18.5)
            rec = self.records.get(t)
            if rec:
                ui.text(screen, "small", f"{format_time(rec['time'])} {rec['name'][:5]}", C_HUD_DIM, x, 81.5)
        ui.text(screen, "small", "CAR", C_HUD_DIM, 9, 18.5)
        ui.text(screen, "small", "TOTAL", C_HUD_DIM, 147, 18.5)
        ui.text(screen, "small", "track records:", C_HUD_DIM, 6, 81.5)
        best = {t: max((c["tracks"].get(t, {}).get("wins", 0) for _, c in rows), default=0) for t in tracks}
        y = 22.0
        for i, (key, c) in self.visible(rows):
            self._row_marker(screen, i, y)
            colour = C_HUD_ACCENT if i == self.row else C_HUD_TEXT
            draw_chip(ui, screen, c["livery"], 9, y + 0.3, 3.4)
            ui.text(screen, "small", c["name"][:24], colour, 13.5, y)
            for x, t in zip(xs, tracks):
                tr = c["tracks"].get(t)
                if not tr:
                    ui.text(screen, "small", "-", C_HUD_DIM, x, y)
                    continue
                if self.percent:
                    value = f"{tr['wins'] / tr['races']:.0%}" if tr["races"] >= halloffame.MIN_RACES else "-"
                else:
                    value = f"{tr['wins']}  ({tr['races']})"
                top = tr["wins"] and tr["wins"] == best[t]
                ui.text(screen, "small", value, (60, 220, 110) if top else colour, x, y)
            ui.text(screen, "small", str(c["wins"]), colour, 147, y)
            y += 3.9
        self.scrollbar(screen, len(rows))

    def draw_champions(self, screen) -> None:
        ui = self.app.ui
        rows = self.rows()
        for x, head in ((6, "SEASON"), (22, "CHAMPION"), (68, "POINTS"), (82, "RACE WINS"), (98, "RUNNER-UP"),
                        (138, "MARGIN")):
            ui.text(screen, "small", head, C_HUD_DIM, x, 18.5)
        if not rows:
            ui.text(screen, "small", "No season finished yet.", C_HUD_DIM, 6, 24)
        y = 22.0
        for i, c in self.visible(rows):
            self._row_marker(screen, i, y)
            colour = C_HUD_ACCENT if i == self.row else C_HUD_TEXT
            draw_chip(ui, screen, c["livery"], 22, y + 0.3, 3.4)
            for x, value in ((6, str(c["season"])), (26.5, c["name"][:26]), (68, str(c["points"])),
                             (82, str(c["wins"])), (98, c["runner_up"][:24]), (138, f"+{c['margin']}")):
                ui.text(screen, "small", value, colour, x, y)
            y += 3.9
        self.scrollbar(screen, len(rows))

    def draw_legends(self, screen) -> None:
        ui = self.app.ui
        root = self.app.stable_root
        rows = self.rows()
        for x, head in ((9, "LEGEND"), (50, "RACES"), (62, "WINS"), (72, "TITLES"), (84, "PEAK"),
                        (98, "BEST LAP"), (116, "FOALS"), (127, "DIED")):
            ui.text(screen, "small", head, C_HUD_DIM, x, 18.5)
        if not rows:
            ui.text(screen, "small", "No racer has died yet.", C_HUD_DIM, 9, 24)
        y = 22.0
        for i, d in self.visible(rows):
            self._row_marker(screen, i, y)
            colour = C_HUD_ACCENT if i == self.row else C_HUD_TEXT
            r = stable.load(d)
            c = r["career"]
            best = min(c["best_laps"].values()) if c["best_laps"] else None
            skill = rating.summary(root, f"racer:{r['id']}")
            for x, value in ((9, r["name"].upper()[:20]), (50, str(c["races"])), (62, str(c["wins"])),
                             (84, f"{skill['peak']:.0f}" if skill else "-"),
                             (98, format_time(best)), (116, str(len(stable.offspring(root, r["id"]))))):
                ui.text(screen, "small", value, colour, x, y)
            ui.text(screen, "small", r.get("death_cause", "")[:22], C_HUD_DIM, 127, y)
            draw_stars(ui, screen, c.get("titles", 0), 72, y - 0.2, 2.0, 4)
            y += 3.9
        self.scrollbar(screen, len(rows))


class CarRecordScreen(Screen):
    """One car's all-time record: per track, every season, highlights and
    head to head against the cars it has raced most."""

    def __init__(self, app, key: str, cars: dict, back=(0, 0)):
        super().__init__(app)
        self.key, self.cars, self.back = key, cars, back
        self.car = cars[key]

    def buttons(self) -> list[tuple]:
        return [("BACK", pygame.K_ESCAPE)]

    def handle_event(self, event) -> None:
        if event.type == pygame.KEYDOWN and event.key in ACCEPT + (pygame.K_ESCAPE, pygame.K_BACKSPACE):
            self.app.show(HallScreen(self.app, tab=self.back[0], row=self.back[1]))

    def draw(self, screen) -> None:
        from ai import halloffame
        ui = self.app.ui
        ui.backdrop(screen)
        c = self.car
        draw_chip(ui, screen, c["livery"], 6, 4.2, 7)
        ui.text(screen, "big", c["name"].upper(), C_HUD_ACCENT, 15, 3, shadow=True)
        status = {"racing": "still racing", "retired": "retired to stud", "dead": "legend (died)",
                  "house": "house rival", "scripted": "scripted car", "gone": "no longer in the stable"}[c["status"]]
        n = c["races"]
        pct = lambda v: "-" if v is None else f"{v:.0%}"
        ui.text(screen, "small", f"{status}    {n} races   {c['wins']} wins ({pct(halloffame.rate(c))})   "
                f"{c['podiums']} podiums ({pct(halloffame.rate(c, 'podiums'))})   {c['titles']} titles   "
                f"{c['dnf']} DNFs   longest winning run {c['win_streak']}"
                + (f"   peak rating {c['peak']:.0f}" if c["peak"] else ""), C_HUD_TEXT, 6, 12)
        per, end = halloffame.tyre_rate(c), halloffame.tyre_end(c)
        ui.text(screen, "small", f"TYRES: {per:.1%} wear per lap over {c['tyre_laps']} laps in {c['tyre_races']} "
                f"races with tyre wear on; {end:.0%} worn at the flag on average" if per is not None else
                "TYRES: no championship races with tyre wear on yet", C_CYAN if per is not None else C_HUD_DIM, 6, 14.2)
        # By track
        ui.panel(screen, 3, 16, 96, 32)
        ui.text(screen, "small", "BY TRACK", C_HUD_ACCENT, 6, 17.3)
        for x, head in ((6, "TRACK"), (30, "RACES"), (41, "WINS"), (51, "WIN%"), (61, "PODS"), (71, "AVG"),
                        (81, "BEST LAP")):
            ui.text(screen, "small", head, C_HUD_DIM, x, 21)
        y = 24.5
        for t in championship.TRACK_POOL + [k for k in c["tracks"] if k not in championship.TRACK_POOL]:
            tr = c["tracks"].get(t)
            ui.text(screen, "small", stable.TRACK_NAMES.get(t, t).upper(), C_HUD_TEXT, 6, y)
            if tr:
                for x, value in ((30, str(tr["races"])), (41, str(tr["wins"])),
                                 (51, f"{tr['wins'] / tr['races']:.0%}"), (61, str(tr["podiums"])),
                                 (71, f"{tr['places'] / tr['races']:.2f}"),
                                 (81, format_time(tr["best_lap"]) if tr["best_lap"] else "-")):
                    ui.text(screen, "small", value, C_HUD_TEXT, x, y)
            else:
                ui.text(screen, "small", "not raced", C_HUD_DIM, 30, y)
            y += 3.8
        # Seasons
        ui.panel(screen, 102, 16, 55, 32)
        ui.text(screen, "small", "SEASONS", C_HUD_ACCENT, 105, 17.3)
        y = 21
        for s in c["seasons"][-7:][::-1]:
            mark = "CHAMPION" if s["done"] and s["position"] == 1 else ("" if s["done"] else "(in progress)")
            ui.text(screen, "small", f"Season {s['season']}:  {s['position']} of {s['of']},  {s['points']} pts  {mark}",
                    C_HUD_ACCENT if mark == "CHAMPION" else C_HUD_TEXT, 105, y)
            y += 3.6
        if len(c["seasons"]) > 7:
            ui.text(screen, "small", f"... and {len(c['seasons']) - 7} earlier", C_HUD_DIM, 105, y)
        # Head to head
        ui.panel(screen, 3, 51, 154, 33)
        ui.text(screen, "small", "HEAD TO HEAD  (races together: finished ahead - behind)", C_HUD_ACCENT, 6, 52.3)
        opponents = sorted(c["h2h"].items(), key=lambda kv: -sum(kv[1]))[:12]
        for k, (other, (ahead, behind)) in enumerate(opponents):
            o = self.cars.get(other, {"name": other, "livery": None})
            x, y = 6 + (k // 6) * 76, 56.5 + (k % 6) * 4.4
            draw_chip(ui, screen, o["livery"], x, y + 0.3, 3.4)
            colour = (60, 220, 110) if ahead > behind else (240, 90, 90) if ahead < behind else C_HUD_TEXT
            ui.text(screen, "small", o["name"][:24], C_HUD_TEXT, x + 4.5, y)
            ui.text(screen, "small", f"{ahead} - {behind}", colour, x + 44, y)
            bar(ui, screen, x + 55, y + 0.3, 14, ahead / max(1, ahead + behind), colour)
        if not opponents:
            ui.text(screen, "small", "No championship races yet.", C_HUD_DIM, 6, 57)
        ui.text(screen, "small", "Enter or Esc: back to the Hall of Fame", C_HUD_DIM, 6, 87)


# -------------------------------------------------------------- championship

class ChampionshipSetupScreen(Screen):
    """Choose up to MAX_OWN of your racers for a new championship.  The list
    of racers scrolls (Up/Down, PgUp/PgDn, Home/End); START and BACK stay put
    below it."""

    VISIBLE = 9            # racers shown at once

    def __init__(self, app, preselect=None):
        super().__init__(app)
        self.candidates = championship.eligible(app.stable_root)
        self.chosen = [Path(preselect)] if preselect and Path(preselect) in self.candidates else []
        self.row = self.candidates.index(Path(preselect)) if self.chosen else 0
        self.top = 0
        self.message = ""

    def rows(self) -> list:
        return self.candidates + ["start", "back"]

    def handle_event(self, event) -> None:
        from .screens import BACK
        if event.type != pygame.KEYDOWN:
            return
        rows = self.rows()
        if event.key in BACK:
            self.app.show(StableScreen(self.app))
        elif event.key in UP:
            self.row = (self.row - 1) % len(rows)
        elif event.key in DOWN:
            self.row = (self.row + 1) % len(rows)
        elif event.key in (pygame.K_PAGEUP, pygame.K_PAGEDOWN, pygame.K_HOME, pygame.K_END):
            step = {pygame.K_PAGEUP: -self.VISIBLE, pygame.K_PAGEDOWN: self.VISIBLE,
                    pygame.K_HOME: -len(rows), pygame.K_END: len(rows)}[event.key]
            self.row = max(0, min(len(rows) - 1, self.row + step))
        elif event.key in ACCEPT or event.key in LEFT + RIGHT:
            choice = rows[self.row]
            if choice == "back":
                self.app.show(StableScreen(self.app))
            elif choice == "start":
                self.start()
            elif choice in self.chosen:
                self.chosen.remove(choice)
            elif len(self.chosen) >= championship.MAX_OWN:
                self.message = f"At most {championship.MAX_OWN} of your racers can enter."
            else:
                self.chosen.append(choice)
                self.message = ""
            self.app.audio.play("blip")

    def start(self) -> None:
        if not self.chosen:
            self.message = "Tick at least one racer to enter."
            return
        championship.start(self.app.stable_root, self.chosen)
        self.app.audio.play("select")
        self.app.show(ChampionshipHub(self.app))

    def field(self) -> list[dict]:
        """Who would be on the grid: the entered racers, then house rivals, then scripted cars."""
        out = [{"name": stable.load(d)["name"], "livery": stable.livery_of(d), "kind": "yours",
                "titles": stable.load(d)["career"].get("titles", 0)} for d in self.chosen]
        for rival in championship.house_field(self.app.stable_root):
            if len(out) < championship.FIELD:
                out.append({"name": rival["name"], "livery": rival["livery"], "kind": "house rival",
                            "titles": rating.titles_of(self.app.stable_root, f"house:{rival['id']}")})
        n = 1
        while len(out) < championship.FIELD:
            out.append({"name": f"Scripted {n}", "livery": None, "kind": "scripted"})
            n += 1
        return out

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        ui.text(screen, "big", "ENTER A CHAMPIONSHIP", C_HUD_ACCENT, 6, 4, shadow=True)
        ui.text(screen, "small", "Five races (five of the six tracks, one sits out each season), six cars. Enter up to five of your racers; the best-rated house rival always races.", C_HUD_DIM, 6, 11)
        n = len(self.candidates)
        # the racers scroll in a window that follows the selection
        if self.row < n:
            if self.row < self.top:
                self.top = self.row
            elif self.row >= self.top + self.VISIBLE:
                self.top = self.row - self.VISIBLE + 1
        self.top = max(0, min(self.top, n - self.VISIBLE)) if n > self.VISIBLE else 0
        ui.text(screen, "small", f"{len(self.chosen)} of {championship.MAX_OWN} entered    {n} racers eligible"
                + ("    Up/Down PgUp/PgDn to scroll" if n > self.VISIBLE else ""), C_CYAN, 7, 14.3)
        if self.top > 0:
            ui.text(screen, "small", f"^ {self.top} more above", C_HUD_DIM, 80, 14.3)
        window = list(enumerate(self.candidates))[self.top:self.top + self.VISIBLE]
        below = n - self.top - len(window)
        if n > self.VISIBLE:                          # scrollbar beside the list
            h = self.VISIBLE * 6 - 1
            pygame.draw.rect(screen, (50, 44, 80), ui.rect(100.5, 18, 1.2, h))
            pygame.draw.rect(screen, C_HUD_ACCENT, ui.rect(100.5, 18 + h * self.top / n,
                                                           1.2, max(1.5, h * self.VISIBLE / n)))
        y = 18.0
        rows = window + [(n, "start"), (n + 1, "back")]
        for i, row in rows:
            selected = i == self.row
            colour = C_HUD_ACCENT if selected else C_HUD_TEXT
            if row == "start":
                y = 18.0 + self.VISIBLE * 6
                if below > 0:
                    ui.text(screen, "small", f"v {below} more below", C_HUD_DIM, 80, y + 0.6)
                y += 1.5
            if selected:
                ui.text(screen, "mid", ">", C_PINK, 4, y)
            if row == "start":
                ui.text(screen, "big", "START THE CHAMPIONSHIP", colour, 7, y + 1, shadow=True)
                self.tap_row(i, 3, y + 0.5, 90, 6.5, attr="row")
                y += 8
            elif row == "back":
                ui.text(screen, "mid", "BACK", colour, 7, y)
                self.tap_row(i, 3, y - 0.5, 50, 5, attr="row")
            else:
                self.tap_row(i, 3, y - 0.5, 96, 6, attr="row")          # click: tick / untick
                tick = "[x]" if row in self.chosen else "[ ]"
                draw_chip(ui, screen, stable.livery_of(row), 16, y + 0.2, 5.5)
                ui.text(screen, "mid", f"{tick}  {stable.load(row)['name'].upper()}", colour, 24, y)
                draw_stars(ui, screen, stable.load(row)["career"].get("titles", 0),
                           25.5 + text_width(ui, "mid", f"{tick}  {stable.load(row)['name'].upper()}"), y + 0.5, 2.4, 4)
                career = stable.load(row)["career"]
                ui.text(screen, "small", f"race {career['races']} of {stable.CAREER_RACES}", C_HUD_DIM, 80, y + 0.8)
                y += 6
        if self.message:
            ui.text(screen, "small", self.message, C_PINK, 7, 87.5, "bottomleft")
        ui.panel(screen, 104, 13, 52, 64)
        ui.text(screen, "mid", "THE FIELD", C_HUD_ACCENT, 107, 15)
        y = 21.0
        for entry in self.field():
            draw_chip(ui, screen, entry["livery"], 107, y, 6)
            ui.text(screen, "small", entry["name"].upper(), C_HUD_TEXT, 115, y - 0.2)
            draw_stars(ui, screen, entry.get("titles", 0), 116.5 + text_width(ui, "small", entry["name"].upper()),
                       y - 0.4, 2.0, 3)
            ui.text(screen, "small", entry["kind"], C_HUD_DIM, 115, y + 2.6)
            y += 6.5
        ui.text(screen, "small", "TRACKS", C_HUD_ACCENT, 107, y + 1)
        season = championship.next_season_tracks(self.app.stable_root)
        out = [t for t in championship.TRACK_POOL if t not in season]
        ui.text(screen, "small", ", ".join(stable.TRACK_NAMES[t] for t in season), C_HUD_DIM, 107, y + 4)
        if out:
            ui.text(screen, "small", f"({', '.join(stable.TRACK_NAMES[t] for t in out)} sits out this season)",
                    C_HUD_DIM, 107, y + 6.6)
            y += 2.6
        ui.text(screen, "small", f"{championship.RACE_LAPS} laps each. 10-7-5-3 points, +1 fastest lap.", C_HUD_DIM,
                107, y + 8)
        ui.text(screen, "small", "Reverse grid: the leader starts last.", C_HUD_DIM, 107, y + 11)


def _names(ch: dict) -> list[str]:
    return [e["name"] for e in ch["entrants"]]


def draw_table(ui, screen, ch, x, y, width, rows, with_arrows=True, elo=None) -> float:
    """The championship table (points and Elo); returns the y below it.
    `elo` maps entrant index -> (rating, change or None)."""
    for hx, head in ((2, "POS"), (20, "RACER"), (width - 24, "PTS"), (width - 12, "RATING")):
        ui.text(screen, "small", head, C_HUD_DIM, x + hx, y)
    y += 3.6
    step = 6.2 if len(rows) <= 4 else 4.3
    for row in rows:
        e = ch["entrants"][row["entrant"]]
        mine = e["kind"] == "racer"
        colour = C_HUD_ACCENT if mine else C_HUD_TEXT
        ui.text(screen, "mid", str(row["position"]), colour, x + 2, y)
        if with_arrows and row["moved"]:
            ui.text(screen, "small", ("+" if row["moved"] > 0 else "-") + str(abs(row["moved"])),
                    C_CYAN if row["moved"] > 0 else C_PINK, x + 7, y + 0.8)
        draw_chip(ui, screen, e["livery"], x + 13, y + 0.2, 5)
        ui.text(screen, "mid", e["name"].upper()[:14], colour, x + 20, y)
        ui.text(screen, "mid", str(row["points"]), C_HUD_ACCENT, x + width - 24, y)
        if elo and row["entrant"] in elo:
            value, change = elo[row["entrant"]]
            ui.text(screen, "mid", f"{value:.0f}", C_HUD_TEXT, x + width - 12, y)
            if change is not None:
                cx, cy = (x + width - 12, y + 3.7) if step > 5 else (x + width - 4.5, y + 0.8)
                ui.text(screen, "small", f"{change:+.0f}", C_CYAN if change >= 0 else C_PINK, cx, cy)
        y += step
    return y


class ChampionshipHub(Screen):
    """The season: table, the next race, and whether to watch or simulate it."""

    ROWS = ["watch", "sim", "abandon"]

    def __init__(self, app):
        super().__init__(app)
        self.root = app.stable_root
        self.ch = championship.active(self.root)
        self.row = 0
        self.confirm = False
        self.thumb = None
        self.next = championship.next_race(self.ch) if self.ch else None
        self.track = Track.load(self.next["track"]) if self.next else None

    def buttons(self) -> list[tuple]:
        return [("BACK", pygame.K_ESCAPE)]

    def handle_event(self, event) -> None:
        from .screens import BACK
        if event.type != pygame.KEYDOWN:
            return
        if event.key in BACK or self.ch is None:
            self.app.show(StableScreen(self.app))
        elif event.key in UP:
            self.row = (self.row - 1) % len(self.ROWS)
            self.confirm = False
        elif event.key in DOWN:
            self.row = (self.row + 1) % len(self.ROWS)
            self.confirm = False
        elif event.key in ACCEPT:
            choice = self.ROWS[self.row]
            if choice == "abandon":
                if self.confirm:
                    championship.abandon(self.root)
                    self.app.show(StableScreen(self.app))
                self.confirm = True
            else:
                self.app.audio.play("select")
                self.run_race(watch=choice == "watch")

    def run_race(self, watch: bool) -> None:
        app, root, ch = self.app, self.root, self.ch
        race = championship.build_race(root, ch)
        k = len(ch["races"])

        def on_over(finished) -> list[str]:
            championship.finish_race(root, ch, finished)      # scores it and updates careers
            return []

        def to_standings() -> None:
            app.show(StandingsScreen(app, ch, k))

        if watch:
            app.show(RaceScreen(app, race, on_over=on_over, on_continue=to_standings,
                                back=lambda a: ChampionshipHub(a)))
        else:
            race.run(max_seconds=800)
            on_over(race)
            to_standings()

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        ch = self.ch
        if ch is None or self.next is None:
            ui.text(screen, "mid", "No championship under way. Press Esc.", C_HUD_TEXT, 8, 20)
            return
        ui.text(screen, "big", f"CHAMPIONSHIP: SEASON {ch['season']}", C_HUD_ACCENT, 6, 4, shadow=True)
        rows = championship.standings(ch)
        ui.text(screen, "small", f"after {len(ch['races'])} of {len(ch['tracks'])} races", C_HUD_DIM, 6, 10.5)
        current = {i: (rating.rating_of(self.root, e), None) for i, e in enumerate(ch["entrants"])}
        y = draw_table(ui, screen, ch, 4, 15, 84, rows, elo=current)
        nxt = self.next
        ui.text(screen, "mid", f"NEXT: RACE {nxt['number']} OF {len(ch['tracks'])}", C_HUD_ACCENT, 6, y + 3)
        ui.text(screen, "mid", f"{stable.TRACK_NAMES[nxt['track']].upper()}  ({championship.RACE_LAPS} laps)",
                C_HUD_TEXT, 6, y + 8)
        ui.text(screen, "small", "STARTING GRID  (front to back)", C_HUD_DIM, 6, y + 13.5)
        gy = y + 17
        for slot, e in enumerate(nxt["grid"], start=1):
            ent = ch["entrants"][e]
            cx, cy = 6 + ((slot - 1) % 2) * 42, gy + ((slot - 1) // 2) * 5.5
            draw_chip(ui, screen, ent["livery"], cx, cy, 5)
            ui.text(screen, "small", f"{slot}. {ent['name'][:16]}", C_HUD_TEXT, cx + 7, cy + 0.6)
        size = (int(ui.unit * 62), int(ui.unit * 36))
        if self.thumb is None or self.thumb[0] != size:
            self.thumb = (size, self.app.track_thumbnail(self.track, size))
        frame = ui.panel(screen, 90, 13, 66, 38)
        screen.blit(self.thumb[1], self.thumb[1].get_rect(center=frame.center))
        labels = {"watch": "WATCH THE RACE", "sim": "SIMULATE THE RACE",
                  "abandon": "ABANDON THE CHAMPIONSHIP" if not self.confirm else "PRESS AGAIN TO CONFIRM"}
        y = 56.0
        for i, row in enumerate(self.ROWS):
            selected = i == self.row
            if selected:
                ui.text(screen, "mid", ">", C_PINK, 90, y)
            ui.text(screen, "mid", labels[row], (C_PINK if row == "abandon" else C_HUD_ACCENT) if selected
                    else C_HUD_TEXT, 94, y, shadow=True)
            self.tap_row(i, 89, y - 0.5, 66, 5.6, attr="row")
            y += 6
        ui.text(screen, "small", "Simulating skips the visuals and shows the result.", C_HUD_DIM, 94, y + 1)
        ui.text(screen, "small", "ESC leaves; the season is saved.", C_HUD_DIM, 94, y + 4.5)


class StandingsScreen(Screen):
    """After every race: how it went, and the championship table."""

    def __init__(self, app, ch: dict, k: int):
        super().__init__(app)
        self.ch = ch
        self.k = k
        self.record = ch["races"][k]
        self.table = championship.standings(ch, k + 1)       # the table as it stood after this race
        self.done = bool(ch.get("done")) and k + 1 == len(ch["tracks"])

    def buttons(self) -> list[tuple]:
        return [("CONTINUE", pygame.K_RETURN)]

    def handle_event(self, event) -> None:
        if event.type == pygame.KEYDOWN and event.key in ACCEPT + (pygame.K_ESCAPE,):
            self.app.audio.play("select")
            if self.done:
                self.app.show(StableScreen(self.app))
            else:
                self.app.show(ChampionshipHub(self.app))

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        ch, rec = self.ch, self.record
        total = len(ch["tracks"])
        ui.text(screen, "big", f"RACE {self.k + 1} OF {total}: {stable.TRACK_NAMES[rec['track']].upper()}",
                C_HUD_ACCENT, 6, 3, shadow=True)
        # The race
        many = len(rec["results"]) > 4             # six cars: tighter rows, taller panels
        top_h = 46 if many else 40
        ui.panel(screen, 3, 12, 68, top_h)
        ui.text(screen, "small", "RESULT", C_HUD_ACCENT, 6, 13.5)
        if any(r.get("contacts") for r in rec["results"]):
            ui.text(screen, "small", "hits by/to/both   passes/clean", C_HUD_DIM, 69, 13.5, "topright")
        for hx, head in ((2, "POS"), (15, "RACER"), (55, "PTS")):
            ui.text(screen, "small", head, C_HUD_DIM, 3 + hx, 17.5)
        y = 20.0
        for res in sorted(rec["results"], key=lambda r: r["place"]):
            e = ch["entrants"][res["entrant"]]
            colour = C_HUD_ACCENT if e["kind"] == "racer" else C_HUD_TEXT
            ui.text(screen, "mid", str(res["place"]), colour, 5, y)
            draw_chip(ui, screen, e["livery"], 11, y + 0.2, 5)
            ui.text(screen, "mid", e["name"].upper()[:15], colour, 18, y)
            when = format_time(res["time"]) if res["finished"] else "did not finish"
            hits = res.get("contacts")               # seasons raced before the measure have none
            hit_text = f"   hits {hits['caused']}/{hits['received']}/{hits['shared']}" if hits else ""
            if hits and "passes" in hits:
                hit_text += f"   passes {hits['passes']}/{hits['clean_overtakes']}"
            ui.text(screen, "small", f"started {res['grid']}   {when}{hit_text}", C_HUD_DIM, 18,
                    y + (3.3 if many else 4))
            pts = f"+{res['points']}" + (" *" if res["fastest"] else "")
            ui.text(screen, "mid", pts, C_HUD_ACCENT if res["points"] else C_HUD_DIM, 58, y)
            y += 5.0 if many else 6.4
        quick = next((r for r in rec["results"] if r["fastest"]), None)
        if quick:
            e = ch["entrants"][quick["entrant"]]
            line = f"FASTEST LAP  {e['name'].upper()}  {format_time(quick['best_lap'])}"
            fy = 51.6 if many else 45.8
            draw_chip(ui, screen, e["livery"], 6, fy, 3.6)
            ui.text(screen, "small", line, C_HUD_ACCENT, 11, fy + 0.6)
            if quick.get("track_record"):
                ui.text(screen, "small", "NEW TRACK RECORD", C_PINK, 11, fy + 3.8)
            else:
                best = records.load(self.app.stable_root).get(rec["track"])
                if best:
                    ui.text(screen, "small", f"record {format_time(best['time'])} {best['name']}",
                            C_HUD_DIM, 11, fy + 3.8)
        # The table
        ui.panel(screen, 74, 12, 83, top_h)
        ui.text(screen, "small", "CHAMPIONSHIP TABLE", C_HUD_ACCENT, 77, 13.5)
        elo = {r["entrant"]: (r["rating"][1], r["rating"][1] - r["rating"][0]) for r in rec["results"]
               if "rating" in r}
        draw_table(ui, screen, ch, 75, 17.5, 81, self.table, elo=elo)
        # What next
        y = 63.0 if many else 57.0
        low = y - 2.0                                # top of the bottom panel
        if self.done:
            champ = ch["entrants"][ch["champion"]]
            ui.panel(screen, 3, low, 154, 88 - low, border=C_HUD_ACCENT)
            draw_chip(ui, screen, champ["livery"], 8, low + 3, 12)
            ui.text(screen, "big", f"CHAMPION: {champ['name'].upper()}", C_HUD_ACCENT, 24, low + 3, shadow=True)
            draw_stars(ui, screen, championship.titles_of(self.app.stable_root, champ),
                       26 + text_width(ui, "big", f"CHAMPION: {champ['name'].upper()}"), low + 3.6, 4.0, 6)
            ny = low + 10.5
            for line in ch.get("news", [])[1:5 if many else 6]:
                ui.text(screen, "small", line, C_HUD_TEXT, 24, ny)
                ny += 3.4
            ui.text(screen, "mid", "CONTINUE", C_HUD_ACCENT, 128, 81 if many else 75, shadow=True)
        else:
            nxt = championship.next_race(ch)
            ui.panel(screen, 3, low, 154, 88 - low)
            ui.text(screen, "mid", f"NEXT: RACE {nxt['number']}  {stable.TRACK_NAMES[nxt['track']].upper()}",
                    C_HUD_ACCENT, 8, y)
            ui.text(screen, "small", "Starting order (leader of the table starts last):", C_HUD_DIM, 8, y + 5)
            per_row = 3 if many else 4
            for slot, e in enumerate(nxt["grid"], start=1):
                ent = ch["entrants"][e]
                cx = 8 + ((slot - 1) % per_row) * 36
                cy = y + 9 + ((slot - 1) // per_row) * 5
                draw_chip(ui, screen, ent["livery"], cx, cy, 6)
                ui.text(screen, "small", f"{slot}. {ent['name'][:14]}", C_HUD_TEXT, cx + 7.5, cy + 1)
            for line in ch.get("news", [])[:2]:
                ui.text(screen, "small", line, C_PINK, 8, y + (20 if many else 18))
            ui.text(screen, "mid", "CONTINUE", C_HUD_ACCENT, 128, 81 if many else 75, shadow=True)


class RatingsScreen(Screen):
    """Every rated car, scripted ones included, best first (Up/Down scrolls)."""

    PAGE = 9

    def __init__(self, app):
        super().__init__(app)
        self.rows = rating.table(app.stable_root)
        self.racers = {d.name: d for d in stable.list_racers(app.stable_root, include_dead=True)}
        self.top = 0

    def buttons(self) -> list[tuple]:
        return [("UP", pygame.K_UP), ("DOWN", pygame.K_DOWN), ("BACK", pygame.K_ESCAPE)]

    def handle_event(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key in UP:
            self.top = max(0, self.top - 1)
        elif event.key in DOWN:
            self.top = max(0, min(len(self.rows) - self.PAGE, self.top + 1))
        elif event.key in ACCEPT + (pygame.K_ESCAPE, pygame.K_BACKSPACE):
            self.app.show(StableScreen(self.app))

    def kind_text(self, row) -> str:
        if row["kind"] == "racer":
            racer_dir = self.racers.get(row["key"].split(":", 1)[1])
            return "yours" + (f", {stable.status(racer_dir)}" if racer_dir else "")
        return {"house": "house rival", "scripted": "scripted"}.get(row["kind"], row["kind"])

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        ui.text(screen, "big", "RATINGS", C_HUD_ACCENT, 6, 4, shadow=True)
        ui.text(screen, "small", "TrueSkill: every car starts at 1000 and every championship race moves everyone "
                "in it. The +/- is how unsure the rating still is.", C_HUD_DIM, 6, 10.5)
        if not self.rows:
            ui.text(screen, "mid", "No rated races yet. Enter a championship.", C_HUD_TEXT, 8, 22)
            return
        for x, head in ((4, "#"), (20, "CAR"), (66, "RATING"), (86, "PEAK"), (97, "RACES"), (109, "BEST TRACK")):
            ui.text(screen, "small", head, C_HUD_DIM, x, 15)
        y = 19.0
        for pos, row in enumerate(self.rows[self.top:self.top + self.PAGE], start=self.top + 1):
            colour = C_HUD_ACCENT if row["kind"] == "racer" else C_HUD_TEXT
            ui.text(screen, "mid", str(pos), colour, 4, y)
            draw_chip(ui, screen, row["livery"], 12, y + 0.4, 5)
            ui.text(screen, "mid", row["name"].upper()[:15], colour, 20, y)
            ui.text(screen, "small", self.kind_text(row), C_HUD_DIM, 20, y + 4.0)
            draw_stars(ui, screen, stable.titles_for_key(self.app.stable_root, row["key"]),
                       21.5 + text_width(ui, "small", self.kind_text(row)), y + 4.0, 2.2, 5)
            ui.text(screen, "mid", f"{row['rating']:.0f}", colour, 66, y)
            ui.text(screen, "small", f"+/-{row['sigma']:.0f}", C_HUD_DIM, 66, y + 4.0)
            ui.text(screen, "small", f"{row['peak']:.0f}", C_HUD_DIM, 86, y + 0.8)
            ui.text(screen, "small", str(row["races"]), C_HUD_DIM, 97, y + 0.8)
            if row["tracks"]:
                best = max(row["tracks"], key=row["tracks"].get)
                ui.text(screen, "small", f"{stable.TRACK_NAMES.get(best, best)} {row['tracks'][best]:.0f}",
                        C_HUD_DIM, 109, y + 0.8)
            y += 7.3
        more = len(self.rows) - self.PAGE
        hint = "UP/DOWN scroll    " if more > 0 else ""
        ui.text(screen, "small", hint + "ENTER or ESC to go back", C_HUD_DIM, 80, 88, "midbottom")
