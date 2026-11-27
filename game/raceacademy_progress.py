"""Race Academy progress (user: "metrics after each race that show how the racers
are improving ... race results data and the data from the training ... small
infographics for each car"; benchmark: the control cars; overview cards then
detail; shown automatically after each race).

ProgressScreen: one card per car -- its headline numbers against race 1 and
mini charts across the races (best lap, place, tyre wear per lap, with the
control cars' average as a dim line) and, for a training car, its training
score by generation.  Enter on a card: CarProgressScreen, every metric in
columns RACE 1 | CONTROL | PREVIOUS | THIS RACE | LAST 5 | CHANGE, the round of
training before the race (ROUND 1 | PREVIOUS | THIS ROUND), and this race's
laps against race 1's.

Control cars are the cars that do not train: they drive the same brain every
race, so they show how much a result moves on luck alone.  Older races only
have place, best lap and tyres; the rest is "-" for them.
"""
from __future__ import annotations

from pathlib import Path

import pygame

from ai import evolve, raceacademy

from .render import C_CYAN, C_HUD_ACCENT, C_HUD_DIM, C_HUD_TEXT, C_PINK, WORLD_H, WORLD_W
from .screens import ACCEPT, BACK, DOWN, LEFT, RIGHT, UP, Screen

PROGRESS_SECONDS = 15.0       # shown after each race, then the next race starts (unless a key is pressed)
CARDS = 6                     # car cards on one page of the overview
C_GOOD = (90, 230, 120)
C_BAD = (240, 90, 90)
C_CONTROL = (110, 110, 150)
LAST = 5

# (key, label, better, format): better "low" / "high" / None
RACE_ROWS = [
    ("place", "Finishing place", "low", "{:.1f}"),
    ("best_lap", "Best lap (s)", "low", "{:.2f}"),
    ("avg_lap", "Average lap (s)", "low", "{:.2f}"),
    ("spread", "Lap-time spread (s)", "low", "{:.2f}"),
    ("fade", "Tyre fade, last 3 v laps 2-4 (s)", "low", "{:+.2f}"),
    ("wear_per_lap", "Tyre wear per lap (%)", "low", "{:.1f}"),
    ("wear", "Tyres used at the end (%)", "low", "{:.0f}"),
    ("slide", "Skidding (% of the time)", "low", "{:.1f}"),
    ("offtrack", "Off the track (%)", "low", "{:.1f}"),
    ("walls", "Wall hits", "low", "{:.1f}"),
    ("caused", "Collisions it caused", "low", "{:.1f}"),
    ("received", "Collisions caused by others", "low", "{:.1f}"),
    ("shared", "Collisions both at fault", "low", "{:.1f}"),
    ("damage", "Damage (%)", "low", "{:.0f}"),
    ("passes", "Overtakes, lapping included", "high", "{:.1f}"),
    ("lap_passes", "... of them lapping a car", "high", "{:.1f}"),
    ("clean_overtakes", "Clean overtakes", "high", "{:.1f}"),
    ("overtaken", "Times overtaken", "low", "{:.1f}"),
]
TRAIN_ROWS = [
    ("gens", "Generations trained", None, "{:.0f}"),
    ("best", "Best training score", "high", "{:.2f}"),
    ("mean", "Population average score", "high", "{:.2f}"),
    ("exam_lap", "Exam: solo best lap (s)", "low", "{:.2f}"),
    ("exam_slide", "Exam: skidding share", "low", "{:.3f}"),
    ("exam_jitter", "Exam: twitchiness", "low", "{:.3f}"),
    ("place", "Training races: place", "low", "{:.2f}"),
    ("clean_passes", "Training races: clean passes", "high", "{:.2f}"),
    ("fault", "Training races: touches blamed", "low", "{:.2f}"),
]
PERCENT = {"wear_per_lap", "wear", "slide", "offtrack", "damage"}
# A rotation (all tracks): lap times as % of each track's scripted lap, so races on
# different tracks share one scale (100 = the scripted driver's pace, lower = faster).
LAP_KEYS = {"best_lap", "avg_lap"}


def lap_scale(race: dict) -> float | None:
    """Rotation races (history "rotation"): 100 / that track's scripted lap; else None."""
    if not race.get("rotation"):
        return None
    from ai.stable import SCRIPTED_LAPS
    ref = SCRIPTED_LAPS.get(race.get("track"))
    return 100.0 / ref if ref else None


def metric(race: dict, k: int, key: str):
    """One car's value of a race metric in a history record (None when not recorded)."""
    direct = {"place": "places", "best_lap": "best_laps", "wear_per_lap": "wear_per_lap", "wear": "wear"}
    if key in direct:
        values = race.get(direct[key]) or []
        v = values[k] if k < len(values) else None
        if key == "place" and v is not None and not (race.get("finished") or [True] * (k + 1))[k]:
            return v                     # did not finish: still its place
    else:
        cars = race.get("cars") or []
        v = cars[k].get(key) if k < len(cars) and cars[k] else None
    if v is None:
        return None
    if key in LAP_KEYS and lap_scale(race):
        return float(v) * lap_scale(race)
    return v * 100.0 if key in PERCENT else float(v)


def control_cars(info: dict, race: dict) -> list[int]:
    flags = race.get("train") or [c["train"] for c in info["cars"]]
    return [k for k, t in enumerate(flags) if not t]


def control_value(info: dict, race: dict, key: str):
    vals = [metric(race, k, key) for k in control_cars(info, race)]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def fmt(spec: str, v) -> str:
    return "-" if v is None else spec.format(v)


def better_colour(better, change):
    if change is None or better is None or abs(change) < 1e-9:
        return C_HUD_TEXT
    good = change < 0 if better == "low" else change > 0
    return C_GOOD if good else C_BAD


def smooth(vals, window: int, points: int = 80) -> list:
    """Rolling average over `window` values (gaps skipped), then at most `points` points:
    one race or generation on its own is mostly luck; the trend is what matters."""
    out = []
    for i in range(len(vals)):
        out.append(mean(vals[max(0, i - window + 1):i + 1]))
    if len(out) > points:
        step = len(out) / points
        out = [out[min(len(out) - 1, int(round(j * step)))] for j in range(points)] + [out[-1]]
    return out


def thin(vals: list, points: int = 80) -> list:
    """At most `points` points (and the last), as `smooth` does."""
    if len(vals) <= points:
        return list(vals)
    step = len(vals) / points
    return [vals[min(len(vals) - 1, int(round(j * step)))] for j in range(points)] + [vals[-1]]


SCORE_WINDOW = 20         # generations in the training score's rolling average


def training_charts(info: dict, scores: dict) -> dict:
    """Per training car: its training score line, the average line of the OTHER cars
    training on the same scoring (generation by generation), and one (lo, hi) scale for
    every car on that scoring (user: "the same scale ... so we could visually compare
    ... an average line of other cars' training, so we have a comparator").  A+C points
    and seconds are different units, so each scoring has its own scale."""
    raw = {k: smooth(v, SCORE_WINDOW, points=10 ** 9) for k, v in scores.items()}
    out = {}
    for k, mine in raw.items():
        group = list(raw)
        others = [raw[j] for j in group if j != k]
        avg = [mean([o[i] for o in others if i < len(o)]) for i in range(len(mine))] if others else None
        everything = [v for j in group for v in raw[j] if v is not None]
        scale = (min(everything), max(everything)) if everything else None
        out[k] = {"mine": thin(mine), "others": thin(avg) if avg else None, "scale": scale,
                  "shared": len(group) - 1}
    return out


_GEN_BEST: dict = {}      # (generation file, mtime) -> its best score, read once


def training_scores(session: Path, k: int) -> list[float]:
    """Best score of each finished generation.  history.json lags: with the GPU a generation's
    entry is filed only after the NEXT generation, and the trainer restarts at each race, so
    entries go missing (user: "the graph for reward scores doesn't show ... but we do have
    generations completed").  Any generation not in the history is read from its own file
    (fitness[0] is the history's "best")."""
    run = raceacademy.run_path(session, k)
    if not run.exists():
        return []
    try:
        best = {h["gen"]: h["best"] for h in evolve.load_history(run) if "best" in h}
    except (OSError, ValueError, KeyError, TypeError):
        best = {}
    out = []
    for gen in evolve.list_generations(run):
        if gen in best:
            out.append(best[gen])
            continue
        path = evolve.gen_path(run, gen)
        try:
            key = (str(path), path.stat().st_mtime)
            if key not in _GEN_BEST:
                _GEN_BEST[key] = round(float(evolve.load_generation(run, gen)["fitness"][0]), 4)
            out.append(_GEN_BEST[key])
        except (OSError, ValueError, EOFError, KeyError, IndexError):
            continue                     # still being written
    return out


def sparkline(screen, ui, values, x, y, w, h, colour, invert=False, others=None, label="", scale=None):
    """A small line chart; `others` (the control average) drawn dim behind it; `scale`
    (lo, hi) fixes the range, so charts sharing it can be compared by eye."""
    pygame.draw.rect(screen, (40, 30, 70), ui.rect(x, y, w, h), max(1, int(ui.unit * 0.15)))
    if label:
        ui.text(screen, "small", label, C_HUD_DIM, x, y - 2.6)
    series = [v for v in values if v is not None] + [v for v in (others or []) if v is not None]
    if len(series) < 1:
        ui.text(screen, "small", "-", C_HUD_DIM, x + w / 2, y + h / 2, "center")
        return
    lo, hi = scale if scale else (min(series), max(series))
    span = (hi - lo) or 1.0

    def pts(vals):
        n = len(vals)
        out = []
        for i, v in enumerate(vals):
            if v is None:
                continue
            fx = x + (w * i / (n - 1) if n > 1 else w / 2)
            frac = (v - lo) / span
            fy = y + h * (frac if invert else 1.0 - frac) * 0.9 + h * 0.05
            out.append(ui.px(fx, fy))
        return out
    width = max(1, int(ui.unit * 0.25))
    for vals, col in ((others, C_CONTROL), (values, colour)):
        if not vals:
            continue
        p = pts(vals)
        if len(p) >= 2:
            pygame.draw.lines(screen, col, False, p, width)
        elif p:
            pygame.draw.circle(screen, col, (int(p[0][0]), int(p[0][1])), width + 1)


def car_colour(info: dict, k: int):
    from ai import livery as liv
    look = info["cars"][k].get("livery") or {}
    try:
        return liv.rgb(look["colour"]) if look.get("colour") else C_HUD_TEXT
    except Exception:          # noqa: BLE001 - an unknown colour name: plain text
        return C_HUD_TEXT


class ProgressScreen(Screen):
    """Overview: one card per car."""

    def __init__(self, app, session, back=None, next_race=None, automatic: bool = False, sel: int = 0):
        super().__init__(app)
        self.session = Path(session)
        self.info = raceacademy.meta(self.session)
        self.history = self.info.get("history") or []
        self.back_to = back
        self.next_race = next_race
        self.sel = sel
        self.countdown = PROGRESS_SECONDS if automatic and next_race else None
        self.scores = {k: training_scores(self.session, k) for k, c in enumerate(self.info["cars"]) if c["train"]}
        self.charts = training_charts(self.info, self.scores)

    def update(self, seconds: float) -> None:
        if self.countdown is None:
            return
        self.countdown -= seconds
        if self.countdown <= 0 and self.app.current is self:
            self.countdown = None
            self.next_race()

    def handle_event(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        self.countdown = None
        n = len(self.info["cars"])
        if event.key in LEFT:
            self.sel = (self.sel - 1) % n
        elif event.key in RIGHT:
            self.sel = (self.sel + 1) % n
        elif event.key in UP + DOWN:
            self.sel = (self.sel + 3) % n
        elif event.key in ACCEPT:
            self.app.show(CarProgressScreen(self.app, self.session, self.sel, overview=self))
        elif event.key == pygame.K_n and self.next_race:
            self.next_race()
        elif event.key in BACK + (pygame.K_BACKSPACE,):
            if self.back_to:
                self.back_to()

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        last = self.history[-1]["race"] if self.history else 0
        cars = len(self.info["cars"])
        first = self.sel // CARDS * CARDS                    # six cards a page; the arrows move on
        pages = f"   (cars {first + 1}-{min(cars, first + CARDS)} of {cars})" if cars > CARDS else ""
        ui.text(screen, "big", f"RACE ACADEMY PROGRESS: AFTER RACE {last}{pages}", C_HUD_ACCENT, 6, 3, shadow=True)
        ui.text(screen, "small", "Each card: this car against race 1. Charts: 5-race averages; dim lines the control "
                "cars' average (cars that do not train: what luck alone does).", C_HUD_DIM, 6, 10.5)
        for k in range(first, min(cars, first + CARDS)):
            col, row = (k - first) % 3, (k - first) // 3
            self.draw_card(screen, ui, k, 3 + col * 52.0, 14.0 + row * 34.5, 50.0, 33.0)
            self.tap_row(k, 3 + col * 52.0, 14.0 + row * 34.5, 50.0, 33.0, attr="sel")    # click: its details
        if self.countdown is not None:
            ui.text(screen, "small", f"Next race in {max(0, int(self.countdown + 0.99))} s: press any key to stay",
                    C_GOOD, WORLD_W / 2, 85.0, "midbottom")
        ui.text(screen, "small", "Arrows choose a car   Enter its details   N next race   Esc back",
                C_HUD_DIM, WORLD_W / 2, 88, "midbottom")
        from .screens import draw_button
        if self.next_race:
            draw_button(ui, screen, "NEXT RACE", 126, 84.6, pygame.K_n)
        draw_button(ui, screen, "BACK", 146, 84.6, pygame.K_ESCAPE)

    def draw_card(self, screen, ui, k, x, y, w, h) -> None:
        car = self.info["cars"][k]
        sel = k == self.sel
        ui.panel(screen, x, y, w, h, border=C_HUD_ACCENT if sel else (60, 50, 100))
        name = car["name"]
        room = 15 if car["train"] else 26                  # the TRAINS tag takes the rest of the line
        ui.text(screen, "small", name if len(name) <= room else name[:room - 1] + "~", car_colour(self.info, k),
                x + 2, y + 1.2)
        if car["train"]:
            rnd = (self.history[-1].get("training") or [None] * (k + 1))[k] if self.history else None
            extra = f" (+{rnd['gens']})" if rnd else ""
            tag = f"TRAINS  gen {car['gen']}{extra}"
            ui.text(screen, "small", tag, C_GOOD, x + w - 2, y + 1.2, "topright")
        else:
            ui.text(screen, "small", "CONTROL", C_CONTROL, x + w - 2, y + 1.2, "topright")
        races = self.history
        first = races[0] if races else None
        recent = races[-LAST:]
        lap_head = "BEST LAP % REF" if self.info.get("tracks") else "BEST LAP"
        heads = (("place", "PLACE (last 5)", "{:.1f}"), ("best_lap", lap_head, "{:.2f}"),
                 ("wear_per_lap", "TYRE/LAP %", "{:.1f}"))
        for i, (key, label, spec) in enumerate(heads):
            cx = x + 2 + i * 16.2
            now = mean([metric(r, k, key) for r in recent])
            start = metric(first, k, key) if first else None
            ui.text(screen, "small", label, C_HUD_DIM, cx, y + 4.6)
            ui.text(screen, "mid", fmt(spec, now), C_HUD_TEXT, cx, y + 7.2)
            change = None if now is None or start is None else now - start
            if change is not None and len(races) > 1:
                better = "low"
                arrow = ("= " if abs(change) < 0.005 else "v " if change < 0 else "^ ") + spec.format(abs(change))
                ui.text(screen, "small", arrow + " v race 1", better_colour(better, change), cx, y + 11.0)
        charts = (("best_lap", "best lap", False), ("place", "place", True), ("wear_per_lap", "tyre/lap", False))
        for i, (key, label, invert) in enumerate(charts):
            cx = x + 2 + i * 16.2
            vals = smooth([metric(r, k, key) for r in races], LAST)
            ctrl = smooth([control_value(self.info, r, key) for r in races], LAST)
            sparkline(screen, ui, vals, cx, y + 16.5, 14.5, 7.0, car_colour(self.info, k), invert=invert,
                      others=ctrl if not (key == "place") else None, label=label)
        if car["train"]:
            scores = self.scores.get(k) or []
            chart = self.charts.get(k) or {"mine": [], "others": None, "scale": None, "shared": 0}
            n = chart["shared"]
            if not n:
                note = "the only car training"
            elif n == 1:
                note = "dim: the other training car"
            else:
                note = f"dim: other {n} training cars' avg"
            sparkline(screen, ui, chart["mine"], x + 2, y + 27.0, w - 4, 4.6, C_GOOD, others=chart["others"],
                      scale=chart["scale"], label=f"training score, {len(scores)} gens   {note}")
        else:
            ui.text(screen, "small", "same brain every race: the benchmark", C_CONTROL, x + 2, y + 26.5)


class CarProgressScreen(Screen):
    """One car in full: every metric in columns, its training rounds, and its laps."""

    def __init__(self, app, session, k: int, overview: ProgressScreen):
        super().__init__(app)
        self.session = Path(session)
        self.info = raceacademy.meta(self.session)
        self.history = self.info.get("history") or []
        self.k = k
        self.overview = overview

    def handle_event(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        n = len(self.info["cars"])
        if event.key in LEFT + UP:
            self.k = (self.k - 1) % n
        elif event.key in RIGHT + DOWN:
            self.k = (self.k + 1) % n
        elif event.key == pygame.K_n and self.overview.next_race:
            self.overview.next_race()
        elif event.key in BACK + ACCEPT + (pygame.K_BACKSPACE,):
            self.overview.sel = self.k
            self.app.show(self.overview)

    def draw(self, screen) -> None:
        ui = self.app.ui
        ui.backdrop(screen)
        k, car = self.k, self.info["cars"][self.k]
        races = self.history
        self.tap_key(0, 0, WORLD_W, WORLD_H, pygame.K_RETURN)        # a click: back to the cards
        from .screens import draw_button
        draw_button(ui, screen, "< PREV CAR", 112, 84.6, pygame.K_LEFT)
        draw_button(ui, screen, "NEXT CAR >", 134, 84.6, pygame.K_RIGHT)
        tag = (f"trains, gen {car['gen']}" if car["train"]
               else "control car: the same brain every race")
        ui.text(screen, "big", car["name"].upper(), car_colour(self.info, k), 6, 3, shadow=True)
        ui.text(screen, "small", f"{tag}.   {len(races)} races.   CONTROL = the cars that do not train, this race "
                "(their spread is luck).   LAST 5 = average of the last 5 races.   CHANGE = last 5 v race 1.",
                C_HUD_DIM, 6, 11)
        if not races:
            ui.text(screen, "mid", "No races yet.", C_HUD_TEXT, 6, 20)
            return
        first, this = races[0], races[-1]
        prev = races[-2] if len(races) > 1 else None
        recent = races[-LAST:]
        cols = (("RACE 1", 58), ("CONTROL", 71), ("PREVIOUS", 84), ("THIS RACE", 97), ("LAST 5", 111), ("CHANGE", 124))
        y = 14.5
        ui.text(screen, "small", f"RACES ({first['race']} to {this['race']})", C_CYAN, 6, y)
        for h, x in cols:
            ui.text(screen, "small", h, C_HUD_DIM, x, y)
        for key, label, better, spec in RACE_ROWS:
            if key in LAP_KEYS and self.info.get("tracks"):
                label = label.replace("(s)", "(% of the scripted lap)")
            y += 2.55
            v1 = metric(first, k, key)
            vc = control_value(self.info, this, key)
            vp = metric(prev, k, key) if prev else None
            vt = metric(this, k, key)
            vl = mean([metric(r, k, key) for r in recent])
            change = None if v1 is None or vl is None or len(races) < 2 else vl - v1
            ui.text(screen, "small", label, C_HUD_TEXT, 6, y)
            for v, (_, x) in zip((v1, vc, vp, vt, vl), cols):
                ui.text(screen, "small", fmt(spec, v), C_CONTROL if x == 71 else C_HUD_TEXT, x, y)
            ui.text(screen, "small", "-" if change is None else ("{:+" + spec[2:].lstrip("+")).format(change),
                    better_colour(better, change), 124, y)
        if car["train"]:
            self.draw_training(screen, ui, y + 3.4)
        self.draw_laps(screen, ui, first, this)
        ui.text(screen, "small", "Left/Right another car   Enter or Esc the overview   N next race",
                C_HUD_DIM, WORLD_W / 2, 88, "midbottom")

    def draw_training(self, screen, ui, y) -> None:
        k = self.k
        rounds = [r.get("training")[k] for r in self.history
                  if r.get("training") and k < len(r["training"]) and r["training"][k]]
        cols = (("ROUND 1", 58), ("PREVIOUS", 71), ("THIS ROUND", 84), ("CHANGE", 97))
        ui.text(screen, "small", "TRAINING BEFORE EACH RACE (its best brain)", C_CYAN, 6, y)
        for h, x in cols:
            ui.text(screen, "small", h, C_HUD_DIM, x, y)
        if not rounds:
            ui.text(screen, "small", "recorded from the next race on", C_HUD_DIM, 6, y + 2.75)
            return
        first, this = rounds[0], rounds[-1]
        prev = rounds[-2] if len(rounds) > 1 else None
        for key, label, better, spec in TRAIN_ROWS:
            y += 2.55
            if y > 84.5:
                break
            v1, vp, vt = first.get(key), prev.get(key) if prev else None, this.get(key)
            change = None if v1 is None or vt is None or len(rounds) < 2 or better is None else vt - v1
            ui.text(screen, "small", label, C_HUD_TEXT, 6, y)
            for v, (_, x) in zip((v1, vp, vt), cols):
                ui.text(screen, "small", fmt(spec, v), C_HUD_TEXT, x, y)
            ui.text(screen, "small", "-" if change is None else ("{:+" + spec[2:].lstrip("+")).format(change),
                    better_colour(better, change), 97, y)

    def draw_laps(self, screen, ui, first, this) -> None:
        """This race's laps against race 1's (and the control cars' average this race)."""
        k = self.k
        x, y, w, h = 138.0, 18.0, 19.0, 22.0
        ui.text(screen, "small", "LAP TIMES", C_HUD_DIM, x, y - 3.0)

        def laps(race, kk):
            lt = race.get("lap_times") or []
            return lt[kk] if kk < len(lt) else []
        mine, start = laps(this, k), laps(first, k)
        ctrl_cars = control_cars(self.info, this)
        ctrl = []
        for i in range(max((len(laps(this, c)) for c in ctrl_cars), default=0)):
            ctrl.append(mean([laps(this, c)[i] for c in ctrl_cars if i < len(laps(this, c))]))
        if not mine:
            pygame.draw.rect(screen, (40, 30, 70), ui.rect(x, y, w, h), max(1, int(ui.unit * 0.15)))
            ui.text(screen, "small", "from the", C_HUD_DIM, x + 1, y + 2)
            ui.text(screen, "small", "next race", C_HUD_DIM, x + 1, y + 5)
            return
        sparkline(screen, ui, mine, x, y, w, h, car_colour(self.info, k), others=ctrl or None)
        if start:
            sparkline(screen, ui, start, x, y + h + 6.0, w, h * 0.6, C_PINK, label="race 1")
        ui.text(screen, "small", "this race", car_colour(self.info, k), x, y + h + 0.6)
        ui.text(screen, "small", "dim: control", C_CONTROL, x + w, y + h + 0.6, "topright")
