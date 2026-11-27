"""The training-partner picker, opened from the TRAINING PARTNERS line of Create / Upskill
(user, 27 Nov 2026: START was hidden below 104 partner names; "filtered picker", built from
the mock-ups in mockups/upskill_picker_*.png).

The filtered list of game/name_picker.py with tick boxes: CURRENT (racing and stud) or ALL
(legends too), what is picked along the top, SAME AS LAST TIME, CLEAR and DONE.  It ticks the
owner screen's partners directly: closing it keeps whatever is ticked.
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

import pygame

from ai import stable

from .name_picker import EDGE, TAGS, NamePicker, racer_folder
from .render import C_CYAN, C_HUD_ACCENT, C_HUD_DIM, C_HUD_TEXT, C_PINK
from .stable_screens import text_width

FIXED = {"scripted": "Scripted car", "self": "Itself"}    # always offered above the names
TICKED = (60, 220, 110)


def last_partners(racer_dir, options: list[dict]) -> set[str] | None:
    """The keys of whoever the racer trained against last time and are still on offer; None
    if no round of it recorded any partners.  A stored partner is found by its brain file,
    else by its folder (the racer has trained since), else by name."""
    for version in reversed(stable.load(racer_dir).get("versions", [])):
        if version.get("partners"):
            break
    else:
        return None
    keys = {o["key"] for o in options}
    found = set()
    for p in version["partners"]:
        if p.get("kind") in FIXED:
            found.add(p["kind"])
            continue
        file = p.get("file") or ""
        parts = Path(file).parts                                  # stable/<folder>/<run>/<brain>
        folder = f"racer:{parts[-3]}" if len(parts) >= 3 else None
        match = ([o["key"] for o in options if file and o.get("file") == file]
                 or ([folder] if folder in keys else [])
                 or [o["key"] for o in options if o.get("kind") == "file" and o["name"] == p.get("name")])
        found.update(match[:1])
    return found & keys


class PartnerPicker(NamePicker):
    HINT = "click a name to tick it  -  type to find  -  Esc or right click when done"

    def __init__(self, app, owner):
        self.owner = owner                       # the CreateScreen: its partners and chosen
        rivals = {f"house:{r['id']}": r for r in stable.house_rivals()}
        self.fixed = [p["key"] for p in owner.partners if p["kind"] in FIXED]
        people = []                              # read once: status and car picture of everyone
        for p in owner.partners:
            key = p["key"]
            if p["kind"] in FIXED:
                continue
            if key.startswith("racer:"):
                d = racer_folder(app.stable_root, key)
                status, livery = stable.status(d), stable.livery_of(d)
            else:
                status, livery = "house", rivals.get(key, {}).get("livery")
            people.append({"key": key, "name": p["name"], "status": status, "livery": livery})
        self.names = {c["key"]: c["name"] for c in people} | FIXED
        self.last = last_partners(owner.racer_dir, owner.partners) if owner.racer_dir else None
        self.picked_list: list[str] = []         # who "+ N more" lists (kept while it is shown)
        super().__init__(app, people)

    def shown(self) -> list[dict]:
        if self.tab == "picked" and not self.typed:
            return [c for c in self.people if c["key"] in self.picked_list]
        return super().shown()

    def heading(self) -> str:
        if not self.people:
            return "No other racers to train against yet."
        if self.tab == "picked" and not self.typed:
            return f"{len(self.shown())} racers picked"
        return super().heading()

    def head_items(self) -> list[str]:
        return (["last"] if self.last is not None else []) + ["clear"] + self.fixed

    def act(self, item: str) -> None:
        if item == "picked":
            self.tab, self.letter, self.typed = "picked", None, ""
            self.picked_list = [c["key"] for c in self.people if c["key"] in self.owner.chosen]
            self.to_first()
        elif item == "last":
            self.owner.chosen = set(self.last)
            self.cursor = item
        elif item == "clear":
            self.owner.chosen = set()
            self.cursor = item
        else:
            self.move_to(item)
            self.owner.toggle(item)              # (it blips)
            return
        self.app.audio.play("blip")

    def back_to(self):
        return self.owner

    def done(self) -> None:
        self.owner.message = ""
        super().done()
        if not self.owner.racer_dir:
            pygame.key.start_text_input()        # a new racer is still being named

    # ---- drawing

    def mark(self, person: dict) -> tuple[str | None, bool]:
        return TAGS.get(person["status"]), person["key"] in self.owner.chosen

    def box(self, screen, person: dict, x: float, y: float) -> None:
        self.tick(screen, x, y, person["key"] in self.owner.chosen)

    def tick(self, screen, x, y, ticked):
        ui = self.app.ui
        r = ui.rect(x, y, 2.4, 2.4)
        pygame.draw.rect(screen, TICKED if ticked else (34, 26, 70), r, border_radius=int(ui.unit * 0.4))
        pygame.draw.rect(screen, TICKED if ticked else (120, 104, 180), r, max(2, int(ui.unit * 0.25)),
                         border_radius=int(ui.unit * 0.4))
        if ticked:
            pts = [ui.px(x + 0.45, y + 1.25), ui.px(x + 1.0, y + 1.8), ui.px(x + 2.0, y + 0.6)]
            pygame.draw.lines(screen, (10, 30, 20), False, pts, max(3, int(ui.unit * 0.4)))

    def draw_picked(self, screen) -> None:
        ui = self.app.ui
        ui.panel(screen, 5, 9.5, 150, 9.5)
        picked = [k for k in self.fixed + [c["key"] for c in self.people] if k in self.owner.chosen]
        ui.text(screen, "small", f"PICKED  {len(picked)}   (click to remove)" if picked else
                "NOTHING PICKED: tick at least one before START", C_HUD_DIM if picked else C_PINK, 7, 10.8)
        widths = [text_width(ui, "small", self.names[k]) + 6.0 for k in picked]
        end = 106.0
        if 7.0 + sum(w + 1.2 for w in widths) > end:
            end -= 15.0                                          # room for "+ N more"
        x = 7.0
        for n, (k, w) in enumerate(zip(picked, widths)):
            if x + w > end:
                self.button(screen, "picked", x, 13.8, 13.0, 3.8, f"+ {len(picked) - n} more", C_HUD_ACCENT)
                break
            self.button(screen, None, x, 13.8, w, 3.8, f"{self.names[k]}   x")
            ui.tap_units(x, 13.8, w, 3.8, (), partial(self.owner.toggle, k))
            x += w + 1.2
        if self.last is not None:
            racers = sum(k not in FIXED for k in self.last)
            self.button(screen, "last", 108, 12.0, 31, 5.2, f"SAME AS LAST TIME ({racers})", C_CYAN)
        self.button(screen, "clear", 141, 12.0, 12, 5.2, "CLEAR", C_PINK)

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        racer = stable.load(self.owner.racer_dir)["name"] if self.owner.racer_dir else self.owner.name.strip()
        ui.text(screen, "big", f"TRAINING PARTNERS FOR {(racer or 'a new racer').upper()}", C_HUD_ACCENT, 6, 3,
                shadow=True)
        self.draw_picked(screen)
        self.draw_filters(screen)
        for x, key in zip((7, 58), self.fixed):
            self.tick(screen, x, 36.0, key in self.owner.chosen)
            ui.text(screen, "mid", FIXED[key], C_HUD_TEXT, x + 4.2, 36.0)
            if key == "self":
                ui.text(screen, "small", "its own best so far", C_HUD_DIM,
                        x + 5.4 + text_width(ui, "mid", FIXED[key]), 36.7)
            self.outline(screen, key, x, 36.0, 48)
        pygame.draw.line(screen, EDGE, ui.px(5, 40.6), ui.px(155, 40.6), 2)
        self.draw_names(screen)
        self.draw_footer(screen)
