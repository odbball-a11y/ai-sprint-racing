"""OFFSPRING RECORD (racer card, and O on its breeding certificate): how the
racer's line has raced, generation by generation (ai/offspring.py).

Top: one row per generation (itself, children, grandchildren, ...): racers,
races, wins, podiums, average finish and the track where it did best.
Up/Down picks a generation; below, its record track by track (average finish,
wins, best lap and who set it, beside the racer's own) and its racers.
"""
from __future__ import annotations

from pathlib import Path

import pygame

from ai import offspring, stable

from .render import C_CYAN, C_HUD_ACCENT, C_HUD_DIM, C_HUD_TEXT, C_PINK, WORLD_W
from .render import format_time
from .screens import ACCEPT, BACK, DOWN, UP, Screen

C_GOOD = (90, 230, 120)
TRACK_ORDER = ["oval", "speedway", "esses", "technical", "grandprix", "national"]


def finish(avg, field) -> str:
    if avg is None:
        return "-"
    return f"{avg:.2f} of {field:.0f}" if field else f"{avg:.2f}"


class OffspringScreen(Screen):
    def __init__(self, app, racer_dir, back=None):
        super().__init__(app)
        self.racer_dir = Path(racer_dir)
        self.back_to = back
        self.record = offspring.record(self.racer_dir.parent, self.racer_dir.name)
        self.gens = self.record["generations"]
        self.sel = 1 if len(self.gens) > 1 else 0

    def buttons(self) -> list[tuple]:
        return [("UP", pygame.K_UP), ("DOWN", pygame.K_DOWN), ("BACK", pygame.K_ESCAPE)]

    def handle_event(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key in UP + DOWN:
            self.sel = (self.sel + (1 if event.key in DOWN else -1)) % len(self.gens)
        elif event.key in BACK + ACCEPT + (pygame.K_BACKSPACE,):
            if self.back_to:
                self.back_to()
            else:
                from .stable_screens import RacerScreen
                self.app.show(RacerScreen(self.app, self.racer_dir))

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        ui.text(screen, "big", f"OFFSPRING RECORD: {self.record['name'].upper()}", C_HUD_ACCENT, 6, 4, shadow=True)
        ui.text(screen, "small", "Championship races of its line, by generation. AVG FINISH is the measure "
                "(1 = always won; fields grew from 4 cars to 6, so it shows 'of' the average field).",
                C_HUD_DIM, 6, 12)
        # Generations
        heads = (("GENERATION", 6), ("RACERS", 52), ("RACES", 66), ("WINS", 78), ("PODIUMS", 89),
                 ("AVG FINISH", 104), ("BEST TRACK", 128))
        y = 17.0
        for h, x in heads:
            ui.text(screen, "small", h, C_HUD_DIM, x, y)
        for i, g in enumerate(self.gens):
            y += 3.6
            sel = i == self.sel
            colour = C_HUD_ACCENT if sel else (C_HUD_TEXT if g["races"] else C_HUD_DIM)
            if sel:
                ui.text(screen, "small", ">", C_PINK, 3.5, y)
            racers = "-" if g["n"] == 0 else f"{g['raced']}/{len(g['racers'])}"
            for text, x in ((g["name"], 6), (racers, 52), (str(g["races"]), 66), (str(g["wins"]), 78),
                            (str(g["podiums"]), 89), (finish(g["avg_place"], g["avg_field"]), 104),
                            (stable.TRACK_NAMES.get(g["best_track"], "-") if g["best_track"] else "-", 128)):
                ui.text(screen, "small", text, colour, x, y)
        if len(self.gens) == 1:
            ui.text(screen, "mid", "No offspring yet.", C_HUD_TEXT, 6, y + 7)
            self.footer(ui, screen)
            return
        g = self.gens[self.sel]
        own = self.gens[0]["tracks"]
        # Track by track
        y += 6.5
        ui.text(screen, "small", f"{g['name']}: TRACK BY TRACK", C_CYAN, 6, y)
        y += 3.4
        heads = (("TRACK", 6), ("RACES", 30), ("WINS", 41), ("AVG FINISH", 50), ("BEST LAP", 68), ("SET BY", 82))
        for h, x in heads:
            ui.text(screen, "small", h, C_HUD_DIM, x, y)
        if g["n"] > 0:
            ui.text(screen, "small", "ITSELF: AVG / BEST", C_HUD_DIM, 112, y)
        tracks = [t for t in TRACK_ORDER if t in g["tracks"]] + sorted(t for t in g["tracks"] if t not in TRACK_ORDER)
        for t in tracks:
            y += 3.3
            s = g["tracks"][t]
            best = t == g["best_track"]
            colour = C_GOOD if best else C_HUD_TEXT
            ui.text(screen, "small", stable.TRACK_NAMES.get(t, t) + ("  (best)" if best else ""), colour, 6, y)
            for text, x in ((str(s["races"]), 30), (str(s["wins"]), 41), (finish(s["avg_place"], s["avg_field"]), 50),
                            (format_time(s["best_lap"]) if s["best_lap"] else "-", 68), ((s["best_by"] or "-")[:18], 82)):
                ui.text(screen, "small", text, colour, x, y)
            if g["n"] > 0:
                mine = own.get(t)
                text = (f"{mine['avg_place']:.2f} / {format_time(mine['best_lap'])}" if mine and mine["avg_place"]
                        and mine["best_lap"] else "-")
                quicker = mine and mine.get("best_lap") and s["best_lap"] and s["best_lap"] < mine["best_lap"]
                ui.text(screen, "small", text + ("  line quicker" if quicker else ""), C_HUD_DIM, 112, y)
        if not tracks:
            y += 3.3
            ui.text(screen, "small", "No championship races yet.", C_HUD_DIM, 6, y)
        # Its racers
        if g["n"] > 0:
            y += 5.0
            ui.text(screen, "small", f"{g['name']} ({len(g['racers'])}), best average finish first", C_CYAN, 6, y)
            y += 3.2
            lines = max(1, int((85.0 - y) / 3.0))
            cols = 1 if len(g["racers"]) <= lines else 2 if len(g["racers"]) <= 2 * lines else 3
            slots = cols * lines
            shown_racers = g["racers"] if len(g["racers"]) <= slots else g["racers"][:slots - 1]
            width = 150 / cols
            for k, m in enumerate(shown_racers):
                col, line = divmod(k, lines)
                x, yy = 6 + width * col, y + 3.0 * line
                best = stable.TRACK_NAMES.get(m["best_track"], "") if m["best_track"] else ""
                if not m["races"]:
                    text = f"{m['name'][:16]}  no races yet"
                elif cols == 3:
                    text = f"{m['name'][:16]}  {finish(m['avg_place'], m['avg_field'])}, {m['wins']}W" + (
                        f", {best}" if best else "")
                else:
                    text = (f"{m['name'][:18]}  {finish(m['avg_place'], m['avg_field'])}, {m['wins']} wins in "
                            f"{m['races']}" + (f", best {best}" if best else ""))
                ui.text(screen, "small", text, C_HUD_TEXT if m["races"] else C_HUD_DIM, x, yy)
            if len(shown_racers) < len(g["racers"]):
                col, line = divmod(len(shown_racers), lines)
                ui.text(screen, "small", f"+{len(g['racers']) - len(shown_racers)} more", C_HUD_DIM,
                        6 + width * col, y + 3.0 * line)
        self.footer(ui, screen)

    def footer(self, ui, screen) -> None:
        ui.text(screen, "small", "Up/Down: generation    Enter or Esc: back", C_HUD_DIM, WORLD_W / 2, 88, "midbottom")
