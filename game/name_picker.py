"""A screen of names to pick from, shared by the training-partner picker
(game/partner_picker.py) and the car picker of Race and Race Academy (game/car_picker.py).

CURRENT or ALL, an A-Z letter row, type to find (searches everyone), three columns in A-Z
order, pages (mouse wheel, PgUp / PgDn), DONE.  Arrows, Enter, Tab and Esc reach everything.
A subclass says what sits above the names and what picking one does.
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

import pygame

from ai import stable

from .render import C_CYAN, C_HUD_ACCENT, C_HUD_DIM, C_HUD_TEXT, C_PINK
from .screens import DOWN, LEFT, RIGHT, UP, Screen
from .stable_screens import draw_chip, text_width

COLUMNS = 3
SEARCH_LIMIT = 24
ENTER = (pygame.K_RETURN, pygame.K_KP_ENTER)
EDGE = (96, 80, 160)
TAGS = {"dead": "legend", "stud": "stud", "house": "house", "guest": "guest", "lab": "lab"}


def plain(name: str) -> str:
    """A name as it is searched: any case, "_" and space alike."""
    return " ".join(name.lower().replace("_", " ").split())


def racer_folder(root, key: str) -> Path:
    """The folder of a "racer:..." key, which holds either its folder name or its path."""
    path = Path(key[6:])
    return path if (path / "racer.json").exists() else Path(root) / path


class NamePicker(Screen):
    ROWS = 9
    HIDDEN = ("dead",)                   # statuses only under ALL (and found by typing)
    FILTERS_Y = 21.5                     # CURRENT / ALL and the search box; letters 7 below
    NAMES_Y, ROW_HEIGHT = 46.0, 4.1
    NAME_X = 9.0                         # a name, from the left of its column
    WHO = ("current racers", "racers, legends included")
    HINT = ""

    def __init__(self, app, people: list[dict]):
        """`people`: [{"key", "name", "status", "livery"}]."""
        super().__init__(app)
        self.people = sorted(people, key=lambda c: c["name"].lower())
        self.tab = "current" if self.current() or not self.people else "all"
        self.letter = None
        self.typed = ""
        self.page = 0
        self.cursor = ""
        self.to_first()
        pygame.key.start_text_input()

    # ---- what is shown

    @property
    def per_page(self) -> int:
        return COLUMNS * self.ROWS

    def current(self) -> list[dict]:
        return [c for c in self.people if c["status"] not in self.HIDDEN]

    def base(self) -> list[dict]:
        """The people the letter row is about."""
        return self.current() if self.tab == "current" and not self.typed else self.people

    def shown(self) -> list[dict]:
        if self.typed:
            return [c for c in self.people if plain(self.typed) in plain(c["name"])]
        return [c for c in self.base() if self.letter is None or c["name"].upper().startswith(self.letter)]

    def pages(self) -> int:
        return max(1, -(-len(self.shown()) // self.per_page))

    def rows_used(self) -> int:
        n = len(self.shown())
        return self.ROWS if n > self.per_page else max(1, -(-n // COLUMNS))

    def head_items(self) -> list[str]:
        """What the arrow keys reach between the tabs and the names."""
        return []

    def items(self) -> list[str]:
        """Everything the arrow keys can reach, in order."""
        return ["tab:current", "tab:all"] + self.head_items() + [c["key"] for c in self.shown()] + ["done"]

    def to_first(self) -> None:
        """Highlight the first name shown (or DONE) and show its page."""
        shown = self.shown()
        self.cursor = shown[0]["key"] if shown else "done"
        self.page = 0

    def move_to(self, item) -> None:
        self.cursor = item
        keys = [c["key"] for c in self.shown()]
        if item in keys:
            self.page = keys.index(item) // self.per_page

    def turn(self, step: int) -> None:
        page = max(0, min(self.pages() - 1, self.page + step))
        if page != self.page:
            self.page = page
            if self.cursor in {c["key"] for c in self.shown()}:
                self.cursor = self.shown()[page * self.per_page]["key"]
            self.app.audio.play("blip")

    # ---- doing

    def act(self, item) -> None:
        """Enter on, or a click of, anything that is not a tab, a letter or DONE."""
        raise NotImplementedError

    def activate(self, item) -> None:
        """Enter on, or a click of, an item."""
        text = item if isinstance(item, str) else ""
        if text.startswith("tab:"):
            self.tab, self.letter, self.typed, self.page = text[4:], None, "", 0
            self.cursor = item
        elif text.startswith("letter:"):
            letter = text[7:]
            if self.typed or self.tab not in ("current", "all"):      # a letter then looks through everyone
                self.tab, self.typed = "all", ""
                self.letter = letter
            else:
                self.letter = None if self.letter == letter else letter
            self.to_first()
        elif item == "done":
            self.done()
            return
        else:
            self.act(item)
            return
        self.app.audio.play("blip")

    def back_to(self):
        """The screen DONE returns to."""
        raise NotImplementedError

    def done(self) -> None:
        pygame.key.stop_text_input()
        self.app.audio.play("select")
        self.app.show(self.back_to())

    def search(self, typed: str) -> None:
        self.typed = typed
        self.letter = None
        if self.tab not in ("current", "all"):
            self.tab = "current"
        self.to_first()

    def handle_event(self, event) -> None:
        if event.type == pygame.TEXTINPUT:
            text = (self.typed + event.text).lstrip()[:SEARCH_LIMIT]     # a first space chooses instead
            if text != self.typed:
                self.search(text)
            return
        if event.type != pygame.KEYDOWN:
            return
        key = event.key
        items = self.items()
        at = items.index(self.cursor) if self.cursor in items else len(items) - 1
        if key == pygame.K_ESCAPE:
            if self.typed:
                self.search("")
            else:
                self.done()
        elif key == pygame.K_BACKSPACE:
            if self.typed:
                self.search(self.typed[:-1])
        elif key in UP + DOWN:
            self.move_to(items[(at + (1 if key in DOWN else -1)) % len(items)])
            self.app.audio.play("blip")
        elif key in LEFT + RIGHT:
            step = 1 if key in RIGHT else -1
            names = [c["key"] for c in self.shown()]
            if self.cursor in names:                       # across the columns
                k = names.index(self.cursor) + step * self.rows_used()
                self.move_to(names[max(0, min(len(names) - 1, k))])
            else:
                self.move_to(items[(at + step) % len(items)])
            self.app.audio.play("blip")
        elif key in (pygame.K_PAGEUP, pygame.K_PAGEDOWN):
            self.turn(1 if key == pygame.K_PAGEDOWN else -1)
        elif key == pygame.K_TAB:
            self.activate("tab:all" if self.tab == "current" else "tab:current")
            self.to_first()
        elif key in ENTER or (key == pygame.K_SPACE and not self.typed):
            self.activate(items[at])

    def handle_mouse(self, event) -> bool:
        """The wheel turns the pages; clicks are the usual tap areas."""
        if event.type != pygame.MOUSEWHEEL:
            return False
        if event.y:
            self.turn(-1 if event.y > 0 else 1)
        return True

    # ---- drawing

    def button(self, screen, item, x, y, w, h, label, colour=C_HUD_TEXT, on=False, font="small"):
        """`item` None: only a picture of a button (the caller makes it clickable)."""
        ui = self.app.ui
        r = ui.rect(x, y, w, h)
        edge = C_PINK if item is not None and item == self.cursor else C_HUD_ACCENT if on else EDGE
        pygame.draw.rect(screen, (74, 56, 140) if on else (34, 26, 70), r, border_radius=int(ui.unit))
        pygame.draw.rect(screen, edge, r, max(2, int(ui.unit * (0.45 if edge == C_PINK else 0.25))),
                         border_radius=int(ui.unit))
        ui.text(screen, font, label, colour, x + w / 2, y + h / 2, "center")
        if item is not None:
            ui.tap_units(x, y, w, h, (), partial(self.activate, item))

    def outline(self, screen, item, x, y, w):
        """The highlight and click area of one line."""
        ui = self.app.ui
        height = min(4.0, self.ROW_HEIGHT - 0.1)
        if item == self.cursor:
            pygame.draw.rect(screen, C_PINK, ui.rect(x - 1.0, y - 0.8, w, height), max(2, int(ui.unit * 0.3)),
                             border_radius=int(ui.unit))
        ui.tap_units(x - 1.0, y - 0.8, w, height, (), partial(self.activate, item))

    def fitted(self, font: str, text: str, width: float) -> str:
        if text_width(self.app.ui, font, text) <= width:
            return text
        while text and text_width(self.app.ui, font, text + "..") > width:
            text = text[:-1]
        return text + ".."

    def draw_filters(self, screen) -> None:
        """CURRENT / ALL, the search box and the letters."""
        ui = self.app.ui
        top = self.FILTERS_Y
        for tab, x, label, count in (("current", 5, "CURRENT", len(self.current())),
                                     ("all", 34, "ALL", len(self.people))):
            on = self.tab == tab and not self.typed
            self.button(screen, f"tab:{tab}", x, top, 27, 5.0, f"{label}  ({count})",
                        C_HUD_ACCENT if on else C_HUD_TEXT, on, "mid")
        ui.text(screen, "mid", "TYPE TO FIND", C_HUD_DIM, 80, top + 1.2)
        ui.panel(screen, 104, top, 51, 5.0, border=C_PINK if self.typed else EDGE)
        ui.text(screen, "mid", self.typed + "_" if self.typed else "just start typing...",
                C_HUD_ACCENT if self.typed else C_HUD_DIM, 106.5, top + 1.2)
        letters = {c["name"][0].upper() for c in self.base()}
        for k, ch in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
            x = 5 + k * 5.78
            if ch in letters:
                on = ch == self.letter
                self.button(screen, f"letter:{ch}", x, top + 7.0, 5.2, 4.6, ch,
                            C_HUD_ACCENT if on else C_HUD_TEXT, on, "mid")
            else:
                ui.text(screen, "mid", ch, (74, 62, 112), x + 2.6, top + 9.3, "center")

    def heading(self) -> str:
        shown = self.shown()
        if self.typed:
            return f'{len(shown)} names contain "{self.typed}"  (searches everyone)'
        if not shown:
            return "No current racers: ALL lists the legends." if self.people else "No names to pick from."
        who = self.WHO[self.tab != "current"]
        return f"{len(shown)} {who}, A to Z" + (f", starting with {self.letter}" if self.letter else "")

    def mark(self, person: dict) -> tuple[str | None, bool]:
        """(a tag after the name, whether it is shown as chosen)."""
        return TAGS.get(person["status"]), False

    def box(self, screen, person: dict, x: float, y: float) -> None:
        """What sits left of the car picture (a tick box)."""

    def draw_names(self, screen) -> None:
        ui = self.app.ui
        ui.text(screen, "small", self.heading(), C_HUD_DIM, 7, self.NAMES_Y - 3.8)
        rows = self.rows_used()
        first = self.page * self.per_page
        for k, c in enumerate(self.shown()[first:first + self.per_page]):
            x, y = 7 + (k // rows) * 50.0, self.NAMES_Y + (k % rows) * self.ROW_HEIGHT
            self.box(screen, c, x, y)
            draw_chip(ui, screen, c["livery"], x + self.NAME_X - 5.2, y - 0.2, 4.6)
            tag, chosen = self.mark(c)
            tag_w = text_width(ui, "small", tag) + 0.8 if tag else 0.0
            name = self.fitted("mid", c["name"], 49.4 - self.NAME_X - tag_w)
            colour = C_HUD_ACCENT if chosen else C_HUD_DIM if c["status"] == "dead" else C_HUD_TEXT
            ui.text(screen, "mid", name, colour, x + self.NAME_X, y)
            if tag:
                ui.text(screen, "small", tag,
                        C_HUD_ACCENT if chosen else C_HUD_DIM if tag == "legend" else C_CYAN,
                        x + self.NAME_X + 0.8 + text_width(ui, "mid", name), y + 0.7)
            self.outline(screen, c["key"], x, y, 49.5)

    def draw_footer(self, screen) -> None:
        """DONE, how to use it, and the pages."""
        ui = self.app.ui
        self.button(screen, "done", 5, 83.5, 24, 5.4, "DONE", C_HUD_ACCENT, True, "mid")
        ui.text(screen, "small", self.HINT, C_HUD_DIM, 32, 85.4)
        if self.pages() > 1:
            ui.text(screen, "small", f"PAGE {self.page + 1} of {self.pages()}", C_HUD_TEXT, 134, 86.2, "center")
            for x, label, step in ((112, "< PREV", -1), (144, "NEXT >", 1)):
                self.button(screen, None, x, 83.5, 11, 5.4, label)
                ui.tap_units(x, 83.5, 11, 5.4, (), partial(self.turn, step))
