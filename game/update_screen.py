"""CHECK FOR UPDATES (game/updater.py): opened with U or the UPDATES button on the main menu
of a downloaded copy."""
from __future__ import annotations

import threading

import pygame

from . import updater
from .render import C_CYAN, C_HUD_ACCENT, C_HUD_DIM, C_HUD_TEXT, C_PINK, WORLD_W
from .screens import ACCEPT, BACK, Screen


class UpdateScreen(Screen):
    def __init__(self, app):
        super().__init__(app)
        self.state = "checking"          # checking, latest, available, working, done, error
        self.lines: list[str] = []
        self.remote: dict | None = None
        self._thread(self._check)

    def _thread(self, job) -> None:
        threading.Thread(target=job, daemon=True).start()

    def _check(self) -> None:
        try:
            self.remote = updater.remote()
            updater.LATEST = self.remote
            self.state = "available" if updater.newer(self.remote) else "latest"
        except Exception as e:                              # noqa: BLE001
            self.state, self.lines = "error", ["Could not reach GitHub. Check the internet and try again.", str(e)[:90]]

    def _update(self) -> None:
        try:
            self.lines = [updater.update(say=self.lines.append)]
            self.state = "done"
        except Exception as e:                              # noqa: BLE001
            self.state = "error"
            self.lines += ["The update did not finish; the game you have still works.", str(e)[:90]]

    def busy(self) -> str | None:
        """Why updating must wait, or None."""
        academy = __import__("sys").modules.get("game.raceacademy_screen")
        if self.app.training_dir() or (academy and getattr(academy, "TRAINERS", None)):
            return "Something is training. Stop it (or let it finish) before updating."
        return None

    def buttons(self) -> list[tuple]:
        return [("BACK", pygame.K_ESCAPE)]

    def handle_event(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key in BACK and self.state != "working":
            from .screens import MainMenu
            self.app.show(MainMenu(self.app))
        elif event.key in ACCEPT:
            if self.state == "available":
                why = self.busy()
                if why:
                    self.lines = [why]
                    return
                self.state, self.lines = "working", []
                self._thread(self._update)
            elif self.state == "done":
                updater.restart()
                self.app.quit()
            elif self.state == "error":
                self.state, self.lines = "checking", []
                self._thread(self._check)

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        ui.text(screen, "big", "UPDATES", C_HUD_ACCENT, 6, 4, shadow=True)
        here = updater.info() or {}
        ui.text(screen, "mid", f"This version: {here.get('version', '?')}", C_HUD_TEXT, 8, 18)
        ui.text(screen, "small", "An update changes the game only. Your racers, their training and history, "
                "your settings and records are kept.", C_HUD_DIM, 8, 24)
        headline, colour, action = {
            "checking": ("Checking GitHub for a newer version...", C_HUD_TEXT, None),
            "latest": ("You have the newest version.", C_CYAN, None),
            "available": (f"A newer version is ready: {(self.remote or {}).get('version', '?')}", C_HUD_ACCENT,
                          "ENTER: UPDATE NOW"),
            "working": ("Updating... (keep the game open)", C_HUD_ACCENT, None),
            "done": ("Updated. Restart the game to use the new version.", C_CYAN, "ENTER: RESTART NOW"),
            "error": ("Something went wrong.", C_PINK, "ENTER: TRY AGAIN"),
        }[self.state]
        ui.text(screen, "big", headline, colour, 8, 34, shadow=True)
        y = 44.0
        for line in self.lines[-8:]:
            ui.text(screen, "small", line, C_PINK if self.state == "error" else C_HUD_TEXT, 8, y)
            y += 3.4
        if action:
            ui.text(screen, "big", action, C_HUD_ACCENT, 8, 74, shadow=True)
            self.tap_key(6, 73, 80, 7, pygame.K_RETURN)
        ui.text(screen, "small", "Esc back" if self.state != "working" else "", C_HUD_DIM, WORLD_W / 2, 86, "center")
