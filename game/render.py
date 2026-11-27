"""Drawing: fixed overhead camera, procedural track, cars and HUD.

Everything is drawn with pygame primitives.  The one kind of image file is a
track's scenery picture (`scenery_path`), used in place of the plain painting.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pygame

from ai import livery as liv

from sim import tuning
from sim.track import Track

WORLD_W = 160.0
WORLD_H = 90.0
HUD_H = 11.0          # world units reserved at the top of the screen

# Heat haze behind fast cars (drawing only): it starts at HAZE_FROM of the
# car's top speed and at full speed stretches HAZE_LENGTH units behind it,
# the track wobbling by up to HAZE_AMPLITUDE units.
HAZE_ON = False       # heat haze behind every fast car (replaced by the tow ripples; user choice)
HAZE_FROM = 0.55
# Tow ripples: curved waves rolling back from a car giving a tow to the car
# taking it, TOW_WAVES at a time, each taking TOW_WAVE_SECONDS to arrive.
TOW_WAVES = 4
TOW_WAVE_SECONDS = 0.45
TOW_ALPHA = 170
HAZE_LENGTH = 9.0
HAZE_STEP = 1.1
HAZE_AMPLITUDE = 0.22
HAZE_RIPPLE_ALPHA = 46
FLASH_LIFE = 0.12     # seconds the contact flash lasts
SMOKE_ALPHA = 95      # opacity of a fresh smoke puff (0-255; was 150), fading as it grows
DEBRIS_LIFE = 4.0     # seconds bits of bodywork lie on the track after a big hit

# 1980s arcade palette
C_BACKDROP = (26, 18, 54)
C_BACKDROP_GRID = (48, 30, 92)
C_GRASS = (38, 168, 74)
C_GRASS_DARK = (30, 146, 64)
C_TARMAC = (74, 74, 90)
C_LINE = (240, 240, 240)
C_KERB_A = (232, 48, 56)
C_KERB_B = (245, 245, 245)
C_WALL_A = (255, 214, 10)
C_WALL_B = (20, 20, 28)
C_HUD_BG = (12, 8, 28)
C_HUD_TEXT = (255, 255, 255)
C_HUD_DIM = (150, 140, 200)
C_HUD_ACCENT = (255, 214, 10)
CAR_COLOURS = [(236, 52, 60), (48, 140, 255), (255, 214, 10), (60, 220, 110), (170, 90, 255), (40, 215, 225)]
CAR_NAMES = ["RED", "BLUE", "YELLOW", "GREEN", "PURPLE", "CYAN"]
PLACES = ["1ST", "2ND", "3RD"] + [f"{n}TH" for n in range(4, tuning.MAX_RACE_CARS + 1)]
HUD_CARS = 6          # rows the HUD has: a bigger field shows its leaders and the fastest lap
BRAKE_LIGHT_FROM = 0.05      # brake pedal above this: the rear lights come on, brighter the harder
C_PANEL = (20, 14, 44)
C_PINK = (255, 64, 160)
C_CYAN = (64, 220, 255)


def tyre_colour(wear: float) -> tuple[int, int, int]:
    """HUD tyre bar colour from the grip the tyres have lost: green on new tyres, yellow
    halfway, red at the lowest grip.  Follows the grip curve, so with the cliff setting it
    stays green until the grip really starts to go."""
    w = min(1.0, max(0.0, float(wear)))
    g = w if tuning.TYRE_GRIP_CURVE == 1.0 else w ** tuning.TYRE_GRIP_CURVE   # 0 new .. 1 lowest grip
    if g < 0.5:                                   # green (60, 220, 90) -> yellow (240, 210, 50)
        t = g / 0.5
        return int(60 + 180 * t), int(220 - 10 * t), int(90 - 40 * t)
    t = (g - 0.5) / 0.5                           # yellow -> red (235, 50, 50)
    return int(240 - 5 * t), int(210 - 160 * t), 50


def format_time(seconds) -> str:
    if seconds is None:
        return "--:--.---"
    minutes = int(seconds // 60)
    return f"{minutes}:{seconds - minutes * 60:06.3f}"


class Camera:
    """Maps a world onto the window, letterboxed: the 160 x 90 one that screens
    and text are laid out in, or a bigger track's own `world` (drawn zoomed out).
    `origin` is the world point at the picture's top left (not 0, 0 when a track
    is shown with more around it than its own world)."""

    def __init__(self, size: tuple[int, int], world: tuple[float, float] = (WORLD_W, WORLD_H),
                 origin: tuple[float, float] = (0.0, 0.0)):
        self.world = world
        self.origin = origin
        self.resize(size)

    def resize(self, size: tuple[int, int]) -> None:
        self.size = size
        w, h = size
        world_w, world_h = self.world
        self.scale = min(w / world_w, h / world_h)
        self.ox = (w - world_w * self.scale) / 2.0 - self.origin[0] * self.scale
        self.oy = (h - world_h * self.scale) / 2.0 - self.origin[1] * self.scale

    def to_screen(self, x: float, y: float) -> tuple[float, float]:
        return self.ox + x * self.scale, self.oy + y * self.scale

    def points(self, pts: np.ndarray, factor: float = 1.0) -> list:
        out = np.empty_like(pts)
        out[:, 0] = (self.ox + pts[:, 0] * self.scale) * factor
        out[:, 1] = (self.oy + pts[:, 1] * self.scale) * factor
        return out.tolist()


def _loop_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) / 2.0)


SCENERY_DIR = Path(__file__).resolve().parent.parent / "assets" / "scenery"


def scenery_path(track: Track) -> Path:
    """Where a track's scenery picture lives.  The name carries the track's shape, so a
    track that is changed goes back to the plain painting until its picture is remade."""
    return SCENERY_DIR / f"{track.key}-{track.fingerprint()}.png"


SCENERY_ON = True     # the player's choice (OPTIONS: TRACK BACKGROUNDS), kept in settings.json


def load_scenery_choice() -> bool:
    global SCENERY_ON
    from . import carart
    SCENERY_ON = carart.recall("scenery") is not False
    return SCENERY_ON


def toggle_scenery() -> bool:
    """Switch the track backgrounds on or off and remember it."""
    global SCENERY_ON
    from . import carart
    SCENERY_ON = not SCENERY_ON
    carart.remember("scenery", SCENERY_ON)
    return SCENERY_ON


def scenery_view(track: Track) -> tuple[float, float, float, float]:
    """(x, y, width, height) of the world a track's picture covers: the track's own
    world, unless a file beside the picture says it was painted with more around it
    (the oval's grandstands)."""
    try:
        data = json.loads(scenery_path(track).with_suffix(".json").read_text(encoding="utf-8"))
        x, y, w, h = (float(v) for v in data["view"])
        if w > 0.0 and h > 0.0:
            return x, y, w, h
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return 0.0, 0.0, track.world[0], track.world[1]


def camera_for(track: Track, size: tuple[int, int]) -> Camera:
    """The camera a track is drawn with: its own world, or the wider view of its
    background picture while backgrounds are on."""
    if SCENERY_ON and scenery_path(track).is_file():
        x, y, w, h = scenery_view(track)
        return Camera(size, (w, h), (x, y))
    return Camera(size, track.world)


def scenery_track(track: Track, camera: Camera) -> pygame.Surface | None:
    """The scenery picture (road, verges and walls included) placed for the camera, or
    None if backgrounds are off, the track has no picture or it cannot be read."""
    path = scenery_path(track)
    if not SCENERY_ON or not path.is_file():
        return None
    try:
        picture = pygame.image.load(str(path))
    except pygame.error:
        return None
    out = pygame.Surface(camera.size)
    out.fill(C_BACKDROP)                    # shows only in a window of another shape
    x, y, w, h = scenery_view(track)
    size = (round(w * camera.scale), round(h * camera.scale))
    if picture.get_bitsize() not in (24, 32):
        picture = picture.convert(24)
    left, top = camera.to_screen(x, y)
    out.blit(pygame.transform.smoothscale(picture, size), (round(left), round(top)))
    return out


def render_track(track: Track, camera: Camera) -> pygame.Surface:
    """Paint the whole circuit once; the result is blitted every frame."""
    picture = scenery_track(track, camera)
    if picture is not None:
        return picture
    ss = 2  # supersample, then smooth-scale down, for clean edges
    w, h = camera.size
    big = pygame.Surface((w * ss, h * ss))
    big.fill(C_BACKDROP)
    px = camera.scale * ss  # pixels per world unit on the big surface

    # Backdrop grid
    step = 5.0
    gx = 0.0
    while gx <= camera.world[0]:
        x = (camera.ox + gx * camera.scale) * ss
        pygame.draw.line(big, C_BACKDROP_GRID, (x, 0), (x, h * ss), ss)
        gx += step
    gy = 0.0
    while gy <= camera.world[1]:
        y = (camera.oy + gy * camera.scale) * ss
        pygame.draw.line(big, C_BACKDROP_GRID, (0, y), (w * ss, y), ss)
        gy += step

    def loops(a: np.ndarray, b: np.ndarray):
        return (a, b) if _loop_area(a) >= _loop_area(b) else (b, a)

    wall_w = 0.9
    off = (track.limit + wall_w)[:, None]
    band_out, band_in = loops(track.center - track.normal * off, track.center + track.normal * off)
    grass_out, grass_in = loops(track.left_wall, track.right_wall)
    road_out, road_in = loops(track.left_edge, track.right_edge)

    def fill(pts, colour):
        pygame.draw.polygon(big, colour, camera.points(pts, ss))

    # Nested fills from the outside in, then back out through the infield.
    fill(band_out, C_WALL_B)
    fill(grass_out, C_GRASS)
    fill(road_out, C_TARMAC)
    fill(road_in, C_GRASS)
    fill(grass_in, C_WALL_B)
    fill(band_in, C_BACKDROP)

    # Mown stripes on the grass: darker bands across the verge.
    stripe = max(2, int(round(3.0 / track.ds)))
    for wall, edge in ((track.left_wall, track.left_edge), (track.right_wall, track.right_edge)):
        sw = camera.points(wall, ss)
        se = camera.points(edge, ss)
        for i in range(0, track.n, stripe * 2):
            j = min(i + stripe, track.n - 1)
            pygame.draw.polygon(big, C_GRASS_DARK, [sw[i], sw[j], se[j], se[i]])

    # Barrier: yellow/black blocks.
    block = max(2, int(round(2.0 / track.ds)))
    for sign in (-1.0, 1.0):
        inner = camera.points(track.center + sign * track.normal * track.limit[:, None], ss)
        outer = camera.points(track.center + sign * track.normal * off, ss)
        for i in range(0, track.n, block * 2):
            idx = [(i + k) % track.n for k in range(block + 1)]
            poly = [inner[k] for k in idx] + [outer[k] for k in reversed(idx)]
            pygame.draw.polygon(big, C_WALL_A, poly)

    # Road edges: white line, red/white kerbs through the corners.
    kerb_w = 0.7
    kerb = max(2, int(round(1.5 / track.ds)))
    curv = np.abs(track.curvature)
    for sign, edge in ((-1.0, track.left_edge), (1.0, track.right_edge)):
        pts = camera.points(edge, ss)
        pygame.draw.lines(big, C_LINE, True, pts, max(2, int(px * 0.3)))
        inner = camera.points(edge - sign * track.normal * kerb_w, ss)
        for i in range(0, track.n, kerb):
            if curv[i] < 0.045:
                continue
            idx = [(i + k) % track.n for k in range(kerb + 1)]
            poly = [pts[k] for k in idx] + [inner[k] for k in reversed(idx)]
            colour = C_KERB_A if (i // kerb) % 2 == 0 else C_KERB_B
            pygame.draw.polygon(big, colour, poly)

    # Dashed centre line.
    centre = camera.points(track.center, ss)
    dash = max(2, int(round(2.0 / track.ds)))
    for i in range(0, track.n, dash * 3):
        j = (i + dash) % track.n
        if j > i:
            pygame.draw.line(big, (120, 120, 136), centre[i], centre[j], max(1, int(px * 0.18)))

    # Grid boxes.
    for gx, gy, heading in track.grid:
        c, s = math.cos(heading), math.sin(heading)
        front = tuning.CAR_LENGTH * 0.65
        half = tuning.CAR_WIDTH * 0.8
        corners = [(front, -half), (front, half)]
        line = [camera.to_screen(gx + c * a - s * b, gy + s * a + c * b) for a, b in corners]
        line = [(x * ss, y * ss) for x, y in line]
        pygame.draw.line(big, C_LINE, line[0], line[1], max(2, int(px * 0.25)))

    # Chequered start/finish line across the tarmac.
    idx = track.checkpoint_indices[0]
    cx, cy = track.center[idx]
    tx, ty = track.tangent[idx]
    nx, ny = track.normal[idx]
    hw = track.half_width[idx]
    size = 0.75
    cols = int(math.ceil(2 * hw / size))
    for row in range(2):
        for col in range(cols):
            a0 = -hw + col * size
            a1 = min(a0 + size, hw)
            b0 = (row - 1) * size
            b1 = b0 + size
            quad = [(a0, b0), (a1, b0), (a1, b1), (a0, b1)]
            poly = []
            for a, b in quad:
                x, y = camera.to_screen(cx + nx * a + tx * b, cy + ny * a + ty * b)
                poly.append((x * ss, y * ss))
            colour = (245, 245, 245) if (row + col) % 2 == 0 else (16, 16, 20)
            pygame.draw.polygon(big, colour, poly)

    return pygame.transform.smoothscale(big, (w, h))


# Livery badges that glow.  Pace-first racers ("pace") used to glow gold; no longer
# (user: "take off the yellow glow ... they are part of the game now").
BADGE_GLOW: dict[str, tuple[int, int, int]] = {}


def make_car_sprite(colour, pixels_per_unit: float, trim: str = "stripe",
                    trim_colour=(250, 250, 250), number=None, badge=None, helmet=(250, 250, 250)) -> pygame.Surface:
    """The car sprite; a car with a `badge` gets a glowing outline in the
    badge's colour, so it stands out from every other car on track."""
    surf = _car_sprite(colour, pixels_per_unit, trim, trim_colour, number, helmet)
    glow = BADGE_GLOW.get(badge)
    if not glow:
        return surf
    o = max(2, int(surf.get_height() * 0.09))
    out = pygame.Surface((surf.get_width() + 2 * o, surf.get_height() + 2 * o), pygame.SRCALPHA)
    edge = pygame.mask.from_surface(surf, 40).to_surface(setcolor=(*glow, 255), unsetcolor=(0, 0, 0, 0))
    step = max(1, o // 2)
    for dx in range(-o, o + 1, step):
        for dy in range(-o, o + 1, step):
            if dx * dx + dy * dy <= o * o:
                out.blit(edge, (o + dx, o + dy))
    out.blit(surf, (o, o))
    return out


def _car_sprite(colour, pixels_per_unit: float, trim: str = "stripe",
                trim_colour=(250, 250, 250), number=None, helmet=(250, 250, 250)) -> pygame.Surface:
    """A little open-wheel racer pointing right (+x), drawn large for rotation.

    `trim` is the racer's defining feature (see ai/livery.py): stripe, twin
    stripes, a coloured nose, a coloured rear wing or a band across the body."""
    k = max(pixels_per_unit, 4.0) * 3.0   # oversample; rotozoom scales it down
    length = tuning.CAR_LENGTH * k
    width = tuning.CAR_WIDTH * k
    from . import carart
    if carart.STYLE != "classic":         # the player's chosen body style (looks only)
        return carart.draw(carart.STYLE, colour, length, width, trim, trim_colour, number, helmet)
    surf = pygame.Surface((int(length) + 4, int(width) + 4), pygame.SRCALPHA)
    ox, oy = 2, 2
    dark = tuple(int(c * 0.55) for c in colour)

    def rect(x0, y0, x1, y1, col, radius=0.0):
        r = pygame.Rect(ox + x0 * length, oy + y0 * width, (x1 - x0) * length, (y1 - y0) * width)
        pygame.draw.rect(surf, col, r, border_radius=int(radius * width))

    tyre = (18, 18, 22)
    for x0, x1 in ((0.06, 0.28), (0.66, 0.86)):          # rear, front tyres
        rect(x0, 0.0, x1, 0.24, tyre, 0.06)
        rect(x0, 0.76, x1, 1.0, tyre, 0.06)
    rect(0.0, 0.10, 0.10, 0.90, trim_colour if trim == "wing" else dark, 0.04)    # rear wing
    rect(0.90, 0.06, 1.0, 0.94, dark, 0.04)               # front wing
    rect(0.05, 0.19, 0.97, 0.81, (245, 245, 245), 0.27)   # light rim, so any colour stands out
    rect(0.08, 0.22, 0.94, 0.78, colour, 0.25)            # body
    rect(0.30, 0.34, 0.80, 0.66, dark, 0.14)              # shadow line
    rect(0.52, 0.30, 0.94, 0.70, colour, 0.18)            # nose
    rect(0.34, 0.32, 0.56, 0.68, (20, 20, 30), 0.14)      # cockpit
    centre = (int(ox + 0.44 * length), int(oy + 0.5 * width))
    pygame.draw.circle(surf, (12, 12, 16), centre, int(0.175 * width))                     # helmet rim
    pygame.draw.circle(surf, tuple(helmet), centre, int(0.15 * width))                      # helmet (livery.HELMETS)
    if trim == "stripe":
        rect(0.56, 0.46, 0.92, 0.54, trim_colour, 0.02)
    elif trim == "twin":
        rect(0.12, 0.36, 0.40, 0.42, trim_colour, 0.02)
        rect(0.12, 0.58, 0.40, 0.64, trim_colour, 0.02)
        rect(0.56, 0.38, 0.92, 0.44, trim_colour, 0.02)
        rect(0.56, 0.56, 0.92, 0.62, trim_colour, 0.02)
    elif trim == "nose":
        rect(0.80, 0.30, 0.94, 0.70, trim_colour, 0.18)
        rect(0.90, 0.06, 1.0, 0.94, trim_colour, 0.04)
    elif trim == "band":
        rect(0.58, 0.23, 0.68, 0.77, trim_colour, 0.02)
    return surf


def lerp_angle(a: float, b: float, t: float) -> float:
    d = (b - a + math.pi) % (2.0 * math.pi) - math.pi
    return a + d * t


class UI:
    """Fonts and text helpers scaled to the window (shared by all screens)."""

    def __init__(self, size: tuple[int, int]):
        pygame.font.init()
        self.camera = Camera(size)
        u = self.camera.scale
        self.unit = u
        self.fonts = {
            "title": pygame.font.Font(None, max(20, int(u * 13))),
            "huge": pygame.font.Font(None, max(20, int(u * 22))),
            "big": pygame.font.Font(None, max(14, int(u * 5.6))),
            "mid": pygame.font.Font(None, max(12, int(u * 3.9))),
            "small": pygame.font.Font(None, max(10, int(u * 2.7))),
        }
        # Click / tap areas drawn this frame (user: "implement click"): (rect, keys, select).
        # A click on one runs select() (e.g. moves the highlight to that row), then presses
        # the keys, exactly as if typed; App clears the list before each draw.
        self.hot: list[tuple[pygame.Rect, tuple, object]] = []

    def tap(self, rect: pygame.Rect, keys=(), select=None) -> None:
        """A clickable area (pixels): click = select() then these keys."""
        self.hot.append((pygame.Rect(rect), tuple(keys), select))

    def tap_units(self, x: float, y: float, w: float, h: float, keys=(), select=None) -> None:
        """tap() for an area in world units."""
        self.tap(self.rect(x, y, w, h), keys, select)

    def hit(self, pos) -> tuple | None:
        """The topmost (last drawn) area under pos."""
        for area in reversed(self.hot):
            if area[0].collidepoint(pos):
                return area
        return None

    def px(self, x: float, y: float) -> tuple[float, float]:
        return self.camera.to_screen(x, y)

    def rect(self, x: float, y: float, w: float, h: float) -> pygame.Rect:
        sx, sy = self.px(x, y)
        return pygame.Rect(int(sx), int(sy), int(w * self.unit), int(h * self.unit))

    def text(self, screen, font: str, string: str, colour, x: float, y: float,
             anchor: str = "topleft", shadow: bool = False) -> pygame.Rect:
        """Draw text at world-unit position (x, y)."""
        f = self.fonts[font]
        pos = self.px(x, y)
        if shadow:
            img = f.render(string, True, (0, 0, 0))
            off = max(1, int(self.unit * 0.3))
            screen.blit(img, img.get_rect(**{anchor: (pos[0] + off, pos[1] + off)}))
        img = f.render(string, True, colour)
        rect = img.get_rect(**{anchor: pos})
        screen.blit(img, rect)
        return rect

    def dim(self, screen, alpha: int = 150) -> None:
        veil = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        veil.fill((8, 4, 24, alpha))
        screen.blit(veil, (0, 0))

    def panel(self, screen, x, y, w, h, border=C_HUD_ACCENT) -> pygame.Rect:
        r = self.rect(x, y, w, h)
        pygame.draw.rect(screen, C_PANEL, r, border_radius=int(self.unit * 1.2))
        pygame.draw.rect(screen, border, r, max(2, int(self.unit * 0.35)), border_radius=int(self.unit * 1.2))
        return r

    def chart(self, screen, x, y, w, h, title: str, xs: list, series: list,
              fmt="{:.1f}", marker=None, floor=None) -> None:
        """Line chart.  `series` is [(label, colour, values)], values aligned
        with `xs` and possibly None.  `marker` = (x value, label) draws a
        vertical line.  `floor` forces the bottom of the y axis."""
        self.panel(screen, x, y, w, h, border=(70, 56, 120))
        self.text(screen, "small", title, C_HUD_TEXT, x + 2, y + 1.2)
        lx = x + 2
        for label, colour, _ in series:
            r = self.text(screen, "small", label, colour, lx, y + 3.9)
            lx += r.width / self.unit + 2.5
        values = [v for _, _, vals in series for v in vals if v is not None]
        if not values or len(xs) < 1:
            self.text(screen, "small", "no data yet", C_HUD_DIM, x + w / 2, y + h / 2, "center")
            return
        lo = min(values) if floor is None else floor
        hi = max(values)
        if hi - lo < 1e-9:
            hi = lo + 1.0
        pad = (hi - lo) * 0.08
        lo, hi = (lo - pad if floor is None else lo), hi + pad
        left, right, top, bottom = x + 9, x + w - 2.5, y + 8.5, y + h - 4.5
        x0, x1 = xs[0], max(xs[-1], xs[0] + 1)

        def pos(xv, yv):
            return self.px(left + (xv - x0) / (x1 - x0) * (right - left),
                           bottom - (yv - lo) / (hi - lo) * (bottom - top))

        for frac in (0.0, 0.5, 1.0):
            yv = lo + (hi - lo) * frac
            a, b = pos(x0, yv), pos(x1, yv)
            pygame.draw.line(screen, (56, 44, 100), a, b)
            self.text(screen, "small", fmt.format(yv), C_HUD_DIM, left - 1, bottom - (bottom - top) * frac,
                      "midright")
        self.text(screen, "small", str(x0), C_HUD_DIM, left, bottom + 0.6, "midtop")
        self.text(screen, "small", f"gen {x1}", C_HUD_DIM, right, bottom + 0.6, "topright")
        if marker and x0 <= marker[0] <= x1:
            a, b = pos(marker[0], lo), pos(marker[0], hi)
            pygame.draw.line(screen, C_HUD_ACCENT, a, b)
            mx = left + (marker[0] - x0) / (x1 - x0) * (right - left)
            if mx > (left + right) / 2:     # keep the label inside the chart
                self.text(screen, "small", marker[1], C_HUD_ACCENT, mx - 0.6, bottom - 2.6, "topright")
            else:
                self.text(screen, "small", marker[1], C_HUD_ACCENT, mx + 0.6, bottom - 2.6)
        for label, colour, vals in reversed(series):
            pts = [pos(xv, v) for xv, v in zip(xs, vals) if v is not None]
            if len(pts) > 1:
                pygame.draw.lines(screen, colour, False, pts, max(2, int(self.unit * 0.35)))
            elif pts:
                pygame.draw.circle(screen, colour, pts[0], max(2, int(self.unit * 0.5)))

    def backdrop(self, screen) -> None:
        """Plain menu background: night-sky grid with a sunset stripe band."""
        screen.fill(C_BACKDROP)
        u = self.unit
        cam = self.camera
        for i in range(0, 161, 5):
            x = cam.ox + i * u
            pygame.draw.line(screen, C_BACKDROP_GRID, (x, cam.oy), (x, cam.oy + WORLD_H * u))
        for j in range(0, 91, 5):
            y = cam.oy + j * u
            pygame.draw.line(screen, C_BACKDROP_GRID, (cam.ox, y), (cam.ox + WORLD_W * u, y))


class RaceRenderer:
    def __init__(self, track: Track, size: tuple[int, int]):
        self.track = track
        self.ui = UI(size)                               # the HUD and text: always 160 x 90
        self.camera = camera_for(track, size)            # the track and cars: the track's own size
        self._build()

    def _build(self) -> None:
        cam = self.camera
        self.track_surface = render_track(self.track, cam)
        self.skid_layer = pygame.Surface(cam.size, pygame.SRCALPHA)
        self.haze_layer = pygame.Surface(cam.size, pygame.SRCALPHA)
        self.sprite_cache: dict = {}
        self.sprite_zoom = cam.scale * tuning.CAR_LENGTH / (self.sprite_for(None).get_width() - 4)
        size = int(cam.scale * 5)
        self.shadow = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.ellipse(self.shadow, (0, 0, 0, 70),
                            pygame.Rect(size * 0.08, size * 0.28, size * 0.84, size * 0.44))
        # Smoke puffs, pre-drawn at a few ages (bigger and fainter as they age).
        self.lamps = []                      # brake lights at a few strengths: a red glow and a hot core
        for k in range(5):
            strength = (k + 1) / 5.0
            radius = max(3, int(cam.scale * (0.45 + 0.35 * strength)))
            lamp = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
            pygame.draw.circle(lamp, (255, 30, 20, int(60 + 90 * strength)), (radius, radius), radius)
            pygame.draw.circle(lamp, (255, int(60 + 90 * strength), 40, 255), (radius, radius),
                               max(2, int(cam.scale * 0.24)))
            self.lamps.append(lamp)
        self.puffs = []
        for k in range(6):
            radius = max(2, int(cam.scale * (0.5 + 0.28 * k)))
            puff = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
            shade = 70 + 18 * k
            pygame.draw.circle(puff, (shade, shade, shade + 6, SMOKE_ALPHA - 16 * k), (radius, radius), radius)
            self.puffs.append(puff)
        self.smoke: list[list] = []          # [x, y, vx, vy, age]
        self.sparks: list[list] = []         # [x, y, vx, vy, age, life]
        self.debris: list[list] = []         # [x, y, vx, vy, age, size]
        self.flashes: list[list] = []        # [x, y, age, size]
        self.fx_random = random.Random(7)    # visual only, never touches the sim
        # Ghost-pack sprites: translucent runner, bright leader, faded retiree.
        self.ghost = make_car_sprite((120, 225, 255), cam.scale)
        self.ghost.set_alpha(120)
        self.ghost_leader = make_car_sprite((255, 214, 10), cam.scale)
        self.ghost_out = make_car_sprite((150, 60, 80), cam.scale)
        self.ghost_out.set_alpha(70)

    def sprite_for(self, livery: dict | None):
        """The car sprite for a livery (cached); None = a plain red car."""
        if livery is None:
            livery = {"colour": "red", "trim": "stripe", "trim_colour": "white"}
        from . import carart
        key = (livery["colour"], livery.get("trim", "stripe"), livery.get("trim_colour", "white"),
               livery.get("number"), carart.STYLE, livery.get("badge"), liv.helmet_of(livery))
        if key not in self.sprite_cache:
            self.sprite_cache[key] = make_car_sprite(liv.rgb(key[0]), self.camera.scale, key[1], liv.trim_rgb(livery),
                                                     key[3], badge=key[5], helmet=liv.HELMETS[key[6]])
        return self.sprite_cache[key]

    def clear_skids(self) -> None:
        self.skid_layer.fill((0, 0, 0, 0))
        self.smoke = []
        self.sparks = []
        self.debris = []
        self.flashes = []

    def on_tick(self, world, events=()) -> None:
        """Visual effects that build up over time; call once per sim tick with
        the tick's events (car-to-car contact throws sparks)."""
        self.add_skid_marks(world)
        rnd = self.fx_random
        for ev in events:
            if ev[0] == "car":
                self.add_sparks(world, ev[1], ev[2], ev[3])
        for car in world.cars:
            # Damaged cars smoke: the worse the damage, the thicker.
            if car.damage > 0.12 and rnd.random() < car.damage * 0.3:
                c, s = math.cos(car.heading), math.sin(car.heading)
                self.smoke.append([car.x - c * 1.6, car.y - s * 1.6,
                                   car.vx * 0.25 + rnd.uniform(-1.5, 1.5),
                                   car.vy * 0.25 + rnd.uniform(-1.5, 1.5) - 1.0, 0.0])
        dt = tuning.DT
        for p in self.smoke:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[4] += dt
        if self.smoke and self.smoke[0][4] > 0.9:
            self.smoke = [p for p in self.smoke if p[4] <= 0.9]
        for p in self.sparks:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[2] *= 0.97
            p[3] *= 0.97
            p[4] += dt
        self.sparks = [p for p in self.sparks if p[4] < p[5]]
        for f in self.flashes:
            f[2] += dt
        self.flashes = [f for f in self.flashes if f[2] < FLASH_LIFE]
        for p in self.debris:                      # bits of bodywork slide to a stop, then fade
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[2] *= 0.94
            p[3] *= 0.94
            p[4] += dt
        self.debris = [p for p in self.debris if p[4] < DEBRIS_LIFE]

    def add_sparks(self, world, a: int, b: int, impact: float) -> None:
        """Sparks where two cars touched: a rub throws a couple, a big hit a
        burst, plus a few bits of debris that lie on the track for a while."""
        ca, cb = world.cars[a], world.cars[b]
        dx, dy = cb.x - ca.x, cb.y - ca.y
        dist = math.hypot(dx, dy) or 1.0
        nx, ny = dx / dist, dy / dist
        share = ca.params.radius / (ca.params.radius + cb.params.radius)
        px, py = ca.x + dx * share, ca.y + dy * share            # the contact point
        vx, vy = (ca.vx + cb.vx) / 2, (ca.vy + cb.vy) / 2
        hit = max(0.0, impact - tuning.DAMAGE_MIN_IMPACT)        # what does damage
        rnd = self.fx_random
        self.flashes.append([px, py, 0.0, 0.5 + min(1.5, hit * 0.12)])
        count = min(45, 3 + int(hit * 2.5))
        for _ in range(count):
            side = rnd.choice((-1.0, 1.0))                      # sprayed sideways off the contact
            spray = rnd.uniform(4.0, 9.0 + hit * 1.2)
            along = rnd.uniform(-0.6, 0.6)
            tx, ty = -ny, nx
            self.sparks.append([px, py,
                                vx * 0.75 + (tx * along + nx * side * 0.6) * spray + rnd.uniform(-1, 1),
                                vy * 0.75 + (ty * along + ny * side * 0.6) * spray + rnd.uniform(-1, 1),
                                0.0, rnd.uniform(0.12, 0.25 + min(0.3, hit * 0.03))])
        if hit > 6.0:
            for _ in range(min(6, int(hit / 4))):
                self.debris.append([px, py, vx * 0.5 + rnd.uniform(-5, 5), vy * 0.5 + rnd.uniform(-5, 5),
                                    0.0, rnd.uniform(0.25, 0.5)])

    def draw_haze(self, screen, world, poses) -> None:
        """Heat haze behind every fast car: the track in its wake shimmers, more
        and further the faster it goes.  A car taking a tow sits in it."""
        cam = self.camera
        t = world.tick * tuning.DT
        followers = {}
        for i, car in enumerate(world.cars):
            if car.draft > 0.08 and car.draft_source >= 0 and not car.finished:
                followers.setdefault(car.draft_source, []).append(i)
        bounds = screen.get_rect()
        for i, car in enumerate(world.cars):
            if car.retired or car.finished:
                continue
            power = (car.speed / max(1.0, car.params.top_speed) - HAZE_FROM) / (1.0 - HAZE_FROM)
            if power <= 0.0:
                continue
            power = min(1.0, power)
            x, y, h = poses[i]
            c, sn = math.cos(h), math.sin(h)
            length = HAZE_LENGTH * power
            for j in followers.get(i, ()):          # reach back to the car in the tow
                fx, fy, _ = poses[j]
                length = max(length, min(tuning.DRAFT_LENGTH, math.hypot(fx - x, fy - y) + 1.0))
            steps = max(2, int(length / HAZE_STEP))
            for k in range(steps):
                d = 2.0 + k * HAZE_STEP
                fade = 1.0 - k / steps
                width = tuning.CAR_WIDTH * (0.9 + 0.5 * d / max(length, 1.0))
                cx, cy = x - c * d, y - sn * d
                sx, sy = cam.to_screen(cx, cy)
                half = max(2, int(width * cam.scale / 2))
                rect = pygame.Rect(int(sx) - half, int(sy) - half, half * 2, half * 2).clip(bounds)
                if rect.width < 3 or rect.height < 3:
                    continue
                wobble = math.sin(t * 13.0 - d * 0.9 + i) * HAZE_AMPLITUDE * cam.scale * power * fade
                patch = screen.subsurface(rect).copy()
                patch.set_alpha(int(150 * fade * power + 40))
                screen.blit(patch, (rect.x + int(round(-sn * wobble)), rect.y + int(round(c * wobble))))
            # Shimmer: faint bright ripples drifting back through the wake.
            spacing = 2.2
            drift = (t * 14.0) % spacing
            n = int(length / spacing) + 1
            for k in range(n):
                d = 2.4 + k * spacing + drift
                if d > length + 2.0:
                    break
                fade = (1.0 - (d - 2.0) / (length + 2.0)) * power
                half = tuning.CAR_WIDTH * (0.45 + 0.3 * d / max(length, 1.0))
                bend = 0.35 + 0.25 * math.sin(t * 9.0 + d + i)
                pts = []
                for u in (-1.0, -0.5, 0.0, 0.5, 1.0):
                    back = d + bend * (1.0 - u * u)          # the middle trails: a soft arc
                    pts.append(cam.to_screen(x - c * back - sn * u * half, y - sn * back + c * u * half))
                alpha = int(HAZE_RIPPLE_ALPHA * fade)
                if alpha > 4:
                    self.haze_layer.fill((0, 0, 0, 0))
                    pygame.draw.lines(self.haze_layer, (225, 238, 255, alpha), False, pts,
                                      max(1, int(cam.scale * 0.22)))
                    screen.blit(self.haze_layer, (0, 0))

    def draw_tows(self, screen, world, poses) -> None:
        """A tow: ripples rolling back from the lead car's tail to the car
        behind, curved like a wave front, stronger the deeper the tow."""
        cam = self.camera
        layer = self.haze_layer
        drawn = False
        for i, car in enumerate(world.cars):
            j = car.draft_source
            if car.draft <= 0.08 or j < 0 or car.finished:
                continue
            if not drawn:
                layer.fill((0, 0, 0, 0))
                drawn = True
            lx, ly, lh = poses[j]
            fx, fy, fh = poses[i]
            ax, ay = lx - math.cos(lh) * 2.3, ly - math.sin(lh) * 2.3      # the leader's tail
            bx, by = fx + math.cos(fh) * 2.1, fy + math.sin(fh) * 2.1      # the follower's nose
            dx, dy = bx - ax, by - ay
            dist = math.hypot(dx, dy)
            if dist < 0.6:
                continue
            ux, uy = dx / dist, dy / dist              # from the leader back to the follower
            nx, ny = -uy, ux
            phase = (world.tick * tuning.DT / TOW_WAVE_SECONDS) % 1.0
            width = max(1, int(cam.scale * (0.16 + 0.22 * car.draft)))
            for k in range(TOW_WAVES):
                t = (phase + k / TOW_WAVES) % 1.0     # 0 at the leader, 1 arriving at the follower
                fade = min(1.0, t * 4.0) * min(1.0, (1.0 - t) * 3.0)
                alpha = int(TOW_ALPHA * fade * (0.45 + 0.55 * car.draft))
                if alpha < 6:
                    continue
                cx, cy = ax + dx * t, ay + dy * t
                half = tuning.CAR_WIDTH * (0.35 + 0.45 * t)          # spreading as it travels
                bulge = 0.5 + 0.6 * t                                 # the front leads in the middle
                pts = []
                for u in (-1.0, -0.6, -0.25, 0.0, 0.25, 0.6, 1.0):
                    along = bulge * (1.0 - u * u)
                    pts.append(cam.to_screen(cx + ux * along + nx * u * half, cy + uy * along + ny * u * half))
                pygame.draw.lines(layer, (170, 235, 255, alpha), False, pts, width)
        if drawn:
            screen.blit(layer, (0, 0))

    def draw_effects(self, screen, world, poses) -> None:
        """Tow ripples, sparks and smoke, drawn over the cars."""
        cam = self.camera
        self.draw_tows(screen, world, poses)
        for x, y, _, _, age in self.smoke:
            puff = self.puffs[min(int(age / 0.9 * len(self.puffs)), len(self.puffs) - 1)]
            screen.blit(puff, puff.get_rect(center=cam.to_screen(x, y)))
        # Sparks: short bright streaks along their flight, white-hot to orange.
        width = max(1, int(cam.scale * 0.26))
        for x, y, vx, vy, age, life in self.sparks:
            k = age / life
            colour = (255, int(250 - 120 * k), int(200 - 190 * k))
            tail = 0.05
            pygame.draw.line(screen, colour, cam.to_screen(x - vx * tail, y - vy * tail), cam.to_screen(x, y), width)
        for x, y, age, size in self.flashes:          # the moment of contact: a quick white-hot flash
            k = age / FLASH_LIFE
            r = max(2, int(cam.scale * size * (0.45 + 0.4 * k)))
            glow = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
            pygame.draw.circle(glow, (255, 200, 90, int(170 * (1 - k))), (r, r), r)
            pygame.draw.circle(glow, (255, 255, 255, int(255 * (1 - k))), (r, r), max(1, r // 2))
            screen.blit(glow, glow.get_rect(center=cam.to_screen(x, y)))

    def draw_pack(self, screen, world, alpha: float, leader: int) -> None:
        """A whole generation at once: translucent ghosts, the current leader
        in gold, retired drivers faded where they stopped."""
        cam = self.camera
        screen.blit(self.track_surface, (0, 0))
        cars = world.cars
        order = sorted(range(len(cars)), key=lambda i: (i == leader, not cars[i].retired))
        for i in order:
            car = cars[i]
            if car.retired:
                x, y, heading, sprite = car.x, car.y, car.heading, self.ghost_out
            else:
                x = car.prev_x + (car.x - car.prev_x) * alpha
                y = car.prev_y + (car.y - car.prev_y) * alpha
                heading = lerp_angle(car.prev_heading, car.heading, alpha)
                sprite = self.ghost_leader if i == leader else self.ghost
            image = pygame.transform.rotozoom(sprite, -math.degrees(heading), self.sprite_zoom)
            if sprite is not self.ghost_leader:
                image.set_alpha(sprite.get_alpha())
            screen.blit(image, image.get_rect(center=cam.to_screen(x, y)))

    # ------------------------------------------------------------- drawing

    def add_skid_marks(self, world) -> None:
        """Called once per sim tick: sliding cars leave rubber behind."""
        cam = self.camera
        width = max(1, int(cam.scale * 0.32))
        for car in world.cars:
            if not (car.sliding or car.locked):      # sideways slides and locked wheels leave rubber
                continue
            for side in (-1.0, 1.0):
                pts = []
                for x, y, h in ((car.prev_x, car.prev_y, car.prev_heading), (car.x, car.y, car.heading)):
                    c, s = math.cos(h), math.sin(h)
                    bx = -tuning.CAR_LENGTH * 0.32
                    by = side * tuning.CAR_WIDTH * 0.40
                    pts.append(cam.to_screen(x + c * bx - s * by, y + s * bx + c * by))
                pygame.draw.line(self.skid_layer, (20, 20, 24, 110), pts[0], pts[1], width)

    def draw_world(self, screen: pygame.Surface, world, alpha: float = 1.0, liveries=None) -> None:
        """`alpha` in 0..1 blends each car from its previous tick to its current one."""
        cam = self.camera
        screen.blit(self.track_surface, (0, 0))
        screen.blit(self.skid_layer, (0, 0))
        poses = []
        for car in world.cars:
            x = car.prev_x + (car.x - car.prev_x) * alpha
            y = car.prev_y + (car.y - car.prev_y) * alpha
            poses.append((x, y, lerp_angle(car.prev_heading, car.heading, alpha)))
        if HAZE_ON:
            self.draw_haze(screen, world, poses)
        for x, y, _, _, age, size in self.debris:
            fade = max(0.0, 1.0 - max(0.0, age - DEBRIS_LIFE + 1.0))
            colour = (int(60 + 40 * fade), int(60 + 40 * fade), int(66 + 40 * fade))
            pygame.draw.circle(screen, colour, cam.to_screen(x, y), max(1, int(cam.scale * size * 0.5)))
        for x, y, heading in poses:
            sx, sy = cam.to_screen(x, y)
            shadow = pygame.transform.rotate(self.shadow, -math.degrees(heading))
            screen.blit(shadow, shadow.get_rect(center=(sx + cam.scale * 0.3, sy + cam.scale * 0.4)))
        # Parked (finished) cars first and faded: they are no longer solid.
        for i in sorted(range(len(poses)), key=lambda k: not world.cars[k].retired):
            x, y, heading = poses[i]
            sprite = self.sprite_for(liveries[i] if liveries else
                                     {"colour": liv.SLOT_COLOURS[world.slots[i] % len(liv.SLOT_COLOURS)], "trim": "stripe",
                                      "trim_colour": "white"})
            # Heavy cars are drawn bigger and light cars smaller.
            mass = world.cars[i].params.mass
            size = 1.12 if mass > 1.1 else 0.9 if mass < 0.9 else 1.0
            image = pygame.transform.rotozoom(sprite, -math.degrees(heading), self.sprite_zoom * size)
            if world.cars[i].retired:
                image.set_alpha(90)
            screen.blit(image, image.get_rect(center=cam.to_screen(x, y)))
            self.draw_brake_lights(screen, world.cars[i], x, y, heading, size)
        self.draw_effects(screen, world, poses)

    def draw_brake_lights(self, screen, car, x: float, y: float, heading: float, size: float) -> None:
        """Two red lights on the tail of a braking car."""
        if car.retired or car.brake <= BRAKE_LIGHT_FROM:
            return
        lamp = self.lamps[min(len(self.lamps) - 1, int(car.brake * len(self.lamps)))]
        c, s = math.cos(heading), math.sin(heading)
        back = -tuning.CAR_LENGTH * 0.52 * size
        for side in (-1.0, 1.0):
            off = side * tuning.CAR_WIDTH * 0.30 * size
            at = self.camera.to_screen(x + c * back - s * off, y + s * back + c * off)
            screen.blit(lamp, lamp.get_rect(center=at))

    def draw_ghost(self, screen: pygame.Surface, x: float, y: float, heading: float) -> None:
        """A see-through white car: where the record lap was at this point of the lap."""
        sprite = self.sprite_for({"colour": "white", "trim": "stripe", "trim_colour": "dark"})
        image = pygame.transform.rotozoom(sprite, -math.degrees(heading), self.sprite_zoom)
        image.set_alpha(110)
        screen.blit(image, image.get_rect(center=self.camera.to_screen(x, y)))

    def draw_hud(self, screen: pygame.Surface, race, banner: str = "", liveries=None) -> None:
        """Top strip: a timing screen.  One row per car in race order (1st,
        2nd, ... down the left column, then the right), each with its colour,
        name, lap, the lap it is on (or its finishing time), last lap, best
        lap and damage.  The race's fastest lap so far is shown in pink.

        More than HUD_CARS cars (user: "top 6 appear in hud, with a fastest lap
        shown on some area but not covering the track"): the first six, in
        narrower rows without the last lap, and the fastest lap in a box at the
        right of the strip.  A player's car further back takes the last row."""
        ui = self.ui
        world = race.world
        strip = ui.rect(0, 0, WORLD_W, HUD_H)
        pygame.draw.rect(screen, C_HUD_BG, strip)
        pygame.draw.line(screen, C_HUD_ACCENT, strip.bottomleft, strip.bottomright, max(1, int(ui.unit * 0.3)))
        order = world.standings()
        big = len(order) > HUD_CARS
        shown = list(enumerate(order))
        if big:
            shown = shown[:HUD_CARS]
            humans = [(p, i) for p, i in enumerate(order)
                      if p >= HUD_CARS and type(race.drivers[i]).__name__ in ("KeyboardDriver", "GamepadDriver")]
            if humans:
                shown[-len(humans[:HUD_CARS]):] = humans[:HUD_CARS]
        per_column = max(2, (len(shown) + 1) // 2)
        row_h = (HUD_H - 1.0) / per_column
        col_w = 64.0 if big else WORLD_W / 2.0
        # where each row's lap, time, "best" and bars start, from the row's left edge
        at_lap, at_time, at_best, at_bar = (28.5, 33.5, 43.5, 56.5) if big else (30.0, 37.0, 60.0, 73.0)
        laps = [c.best_lap for c in world.cars if c.best_lap]
        fastest = min(laps) if laps else None
        for row, (place, i) in enumerate(shown):
            car = world.cars[i]
            slot = world.slots[i]
            look = liveries[i] if liveries else {"colour": liv.SLOT_COLOURS[slot % len(liv.SLOT_COLOURS)], "number": slot + 1}
            colour = liv.rgb(look["colour"])
            x0 = (row // per_column) * col_w + 1.0
            y = 0.5 + (row % per_column) * row_h
            ty = y + (row_h - 2.7) / 2.0                      # small text centred in the row
            if row % 2:
                pygame.draw.rect(screen, (30, 26, 52), ui.rect(x0 - 0.6, y, col_w - 0.8, row_h))
            ui.text(screen, "small", PLACES[place] if place < len(PLACES) else f"{place + 1}TH", colour, x0, ty)
            pygame.draw.rect(screen, colour, ui.rect(x0 + 6.0, y + 0.4, 1.2, row_h - 0.8))
            name = race.drivers[i].label.upper()[:11 if big else 13]
            towed = car.draft > 0.08 and not car.finished           # in a tow: the name turns cyan
            label = ui.text(screen, "small", name, C_CYAN if towed else C_HUD_TEXT, x0 + 8.4, ty)
            # A little picture of the car just after the name, to match it to the car on track.
            sprite = self.sprite_for(look if "trim" in look else
                                     {"colour": look["colour"], "trim": "stripe", "trim_colour": "white"})
            height = row_h * ui.unit * 0.78
            icon = pygame.transform.smoothscale(
                sprite, (max(1, int(sprite.get_width() * height / sprite.get_height())), max(1, int(height))))
            left = min(label.right + ui.unit * 1.0, ui.px(x0 + at_lap - 0.5, 0)[0] - icon.get_width() - ui.unit * 0.4)
            screen.blit(icon, (int(left), int(ui.px(0, y + row_h / 2)[1] - icon.get_height() / 2)))
            lap_now = min(car.laps + 1, world.laps)
            timed = getattr(race, "time_limit", None)
            ui.text(screen, "small", "FIN" if car.finished else f"L{car.laps + 1}" if timed else f"L{lap_now}/{world.laps}",
                    C_HUD_ACCENT,
                    x0 + at_lap, ty)
            if car.finished:
                ui.text(screen, "small", format_time(car.finish_time), C_CYAN, x0 + at_time, ty)
            else:
                ui.text(screen, "small", format_time(max(0.0, world.time - car.lap_start_time)), C_HUD_TEXT,
                        x0 + at_time, ty)
            if not big:
                ui.text(screen, "small", "last", C_HUD_DIM, x0 + 47.0, ty)
                ui.text(screen, "small", format_time(car.last_lap), C_HUD_TEXT, x0 + 51.5, ty)
            ui.text(screen, "small", "best", C_HUD_DIM, x0 + at_best, ty)
            best_colour = C_PINK if car.best_lap and car.best_lap == fastest else C_HUD_ACCENT
            ui.text(screen, "small", format_time(car.best_lap), best_colour, x0 + at_best + 4.5, ty)
            # Damage bar: green to red as the car is wrecked.  With tyre wear on, the bar
            # splits: damage on top, tyre left underneath (user: "full green when tyres are
            # full ... turns gradually to red which means lowest grip").
            wear_on = car.params.tyre_wear > 0.0
            top = y + row_h / 2.0 - (1.25 if wear_on else 0.6)
            bar = ui.rect(x0 + at_bar, top, 5.0, 1.2)
            pygame.draw.rect(screen, (50, 44, 80), bar)
            if car.damage > 0.0:
                d = car.damage
                fill = pygame.Rect(bar.left, bar.top, max(1, int(bar.width * d)), bar.height)
                pygame.draw.rect(screen, (int(90 + 165 * min(1.0, d * 2)), int(220 - 180 * d), 60), fill)
            pygame.draw.rect(screen, C_HUD_DIM, bar, 1)
            if wear_on:
                tyre = ui.rect(x0 + at_bar, top + 1.3, 5.0, 1.2)
                pygame.draw.rect(screen, (50, 44, 80), tyre)
                left = 1.0 - min(1.0, max(0.0, car.wear))
                if left > 0.0:
                    fill = pygame.Rect(tyre.left, tyre.top, max(1, int(tyre.width * left)), tyre.height)
                    pygame.draw.rect(screen, tyre_colour(car.wear), fill)
                pygame.draw.rect(screen, C_HUD_DIM, tyre, 1)
        pygame.draw.line(screen, C_HUD_DIM, ui.px(col_w, 0.6), ui.px(col_w, HUD_H - 0.6), 1)
        if big:                                       # the fastest lap, right of the two columns
            x = 2.0 * col_w
            pygame.draw.line(screen, C_HUD_DIM, ui.px(x, 0.6), ui.px(x, HUD_H - 0.6), 1)
            ui.text(screen, "small", "FASTEST LAP", C_HUD_DIM, x + 2.0, 0.9)
            ui.text(screen, "small", f"TOP {len(shown)} OF {len(order)}", C_HUD_DIM, WORLD_W - 1.5, 0.9, "topright")
            ui.text(screen, "mid", format_time(fastest), C_PINK if fastest else C_HUD_DIM, x + 2.0, 3.9)
            if fastest:
                holder = next(i for i, c in enumerate(world.cars) if c.best_lap == fastest)
                ui.text(screen, "small", race.drivers[holder].label.upper()[:22], C_HUD_TEXT, x + 2.0, 7.7)
        if banner:
            ui.text(screen, "small", banner, C_HUD_TEXT, WORLD_W / 2, WORLD_H - 0.8, "midbottom", shadow=True)

    def draw_countdown(self, screen, race) -> None:
        """Start lights and the 3-2-1-GO numerals."""
        ui = self.ui
        number = race.countdown_number
        go = number == 0 and race.world.time < 0.9
        if number == 0 and not go:
            return
        lit = 4 - number if number else 3
        cx, cy = WORLD_W / 2, 30.0
        ui.panel(screen, cx - 17, cy - 6.5, 34, 13, border=(60, 60, 80))
        for k in range(3):
            centre = ui.px(cx - 10 + k * 10, cy)
            if go:
                colour = (60, 240, 110)
            else:
                colour = (255, 48, 56) if k < lit else (60, 24, 32)
            pygame.draw.circle(screen, colour, centre, int(ui.unit * 3.6))
            pygame.draw.circle(screen, (0, 0, 0), centre, int(ui.unit * 3.6), max(1, int(ui.unit * 0.3)))
        ui.text(screen, "huge", "GO!" if go else str(number), (60, 240, 110) if go else C_HUD_ACCENT,
                cx, 52, "center", shadow=True)

    def draw_debug(self, screen, world, focus: int = 0) -> None:
        car = world.cars[focus]
        lines = [
            f"forward {car.forward_speed:6.2f}   slip {car.slip:5.2f} {'SLIDING' if car.sliding else ''}",
            f"steer {car.steering:+.2f}  throttle {car.throttle:.2f}  brake {car.brake:.2f}",
            f"s {car.s:6.1f}  lateral {car.lateral:+5.2f}  {'grass' if car.surface else 'tarmac'}",
            f"next gate {car.next_checkpoint}  tick {world.tick}",
        ]
        y = HUD_H + 1.5
        for line in lines:
            self.ui.text(screen, "small", line, (255, 255, 255), 2, y, shadow=True)
            y += 2.6
