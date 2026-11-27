"""Human-like hands for AI drivers: reaction delay and input limits.

Without this an AI driver sees the world as it is now and can move its
steering from full left to full right, or its pedal from full throttle to
full brake, between one decision and the next.  A human player cannot: the
keyboard steering and pedals are rate-limited (game/input.py).  With hands on:

- reaction delay: the brain sees the world `delay` seconds late (whole
  decisions, DECISION_TICKS apart), except its own hands ("steering now",
  "pedal now", input version 9), which it always feels as they are;
- input limits: the steering and the pedal (one axis, -1 = full brake,
  +1 = full throttle) move toward what the brain asks for at most
  `steer_rate` / `pedal_rate` of their full range per second, every tick.

Hands belong to a driver: a brain whose arch carries "hands" (settings
like DEFAULTS) always drives with them, in training (ai/evolve.py), races,
the Academy and Scouting; stable racers keep it in racer.json ("hands") and
stable.arch_of adds it.  Every other brain drives as before.  The global
switch (`configure(on=True)`) forces hands on every brain without them, for
experiments such as hands_ablation.py.
"""
from __future__ import annotations

from collections import deque

from sim import tuning

# Rates match the player's keyboard (tuning.KEY_STEER_RATE, KEY_PEDAL_RATE).
DEFAULTS = {"on": False, "delay": 0.10, "steer_rate": tuning.KEY_STEER_RATE, "pedal_rate": tuning.KEY_PEDAL_RATE,
            "limits": True}
SETTINGS = dict(DEFAULTS)


def configure(**changes) -> dict:
    """Change the settings (e.g. configure(on=True, delay=0.15)); returns them."""
    unknown = set(changes) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown hands settings {sorted(unknown)}")
    SETTINGS.update(changes)
    return dict(SETTINGS)


def reset() -> None:
    SETTINGS.clear()
    SETTINGS.update(DEFAULTS)


HUMAN = {"delay": DEFAULTS["delay"], "steer_rate": DEFAULTS["steer_rate"], "pedal_rate": DEFAULTS["pedal_rate"],
         "limits": True}                  # what a driver brought up with hands stores


def effective(arch: dict | None) -> dict | None:
    """The hands a brain drives with: its own (arch["hands"]), else the global
    switch's when it is on, else None (instant inputs, no delay)."""
    own = (arch or {}).get("hands")
    if own:
        return dict(HUMAN, **own)
    return {k: v for k, v in SETTINGS.items() if k != "on"} if SETTINGS["on"] else None


def lag_decisions(delay: float, decision_ticks: int) -> int:
    """The delay in whole decisions (rounded)."""
    return max(0, int(round(delay / (decision_ticks * tuning.DT))))


class Hands:
    """One driver's hands: what it saw (for the delay) and where its
    steering and pedal are."""

    _GLOBAL = object()

    def __init__(self, own: tuple[int, int] | None = None, settings=_GLOBAL):
        self.own = own                    # observation indices of "steering now", "pedal now" (never delayed)
        self.s = effective(None) if settings is Hands._GLOBAL else settings      # None: off
        self.reset()

    def reset(self) -> None:
        self.steer = 0.0
        self.pedal = 0.0
        self.seen: deque = deque()

    def see(self, obs: list[float], decision_ticks: int) -> list[float]:
        """The observation the brain gets: the one from `delay` ago (the oldest
        there is at the start), with its own hands as they are now."""
        if not self.s:
            return obs
        lag = lag_decisions(self.s["delay"], decision_ticks)
        self.seen.append(list(obs))
        while len(self.seen) > lag + 1:
            self.seen.popleft()
        out = list(self.seen[0])
        if self.own is not None:
            for k in self.own:
                out[k] = obs[k]
        return out

    def move(self, steer: float, pedal: float) -> tuple[float, float]:
        """One tick: move the hands toward what the brain asks for."""
        if not (self.s and self.s["limits"]):
            self.steer, self.pedal = steer, pedal
            return steer, pedal
        ds = self.s["steer_rate"] * tuning.DT
        dp = self.s["pedal_rate"] * tuning.DT
        self.steer += max(-ds, min(ds, steer - self.steer))
        self.pedal += max(-dp, min(dp, pedal - self.pedal))
        return self.steer, self.pedal
