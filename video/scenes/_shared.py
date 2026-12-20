"""Shared recurring visuals for "Arena Fighters: The Agent That Would Not Move".
Orchestrator-owned, READ-ONLY for scene authors.

    import sys; from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from lib import *
    from scenes._shared import *

Builders return plain VGroups/Groups; nothing sets a position unless noted.

Colour roles: A0 (orange, agent_0 / learner) · A1 (pink, agent_1 / opponent) · ROW tiles &
observations · GRAPH network/snapshots · PROJ fixes/gains · HOT bugs/failures · HILITE emphasis.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

VIDEO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VIDEO_DIR))
from lib import *  # noqa: E402,F401,F403
from script import (GRID_W, GRID_H, SPAWNS, SPAWN_ROW, MAPS, CLASSIC_OLD, CYCLES,  # noqa: E402,F401
                    ACTIONS, GRID_CHANNELS, VECTOR_FIELDS, REWARDS, GREEDY_VS_STOCH,
                    SPATIAL, SCHEDULE, MATCH_DIR)

A0 = DOC          # agent_0 / learner (orange, as in the repo renderer)
A1 = "#F27BB0"    # agent_1 / opponent (pink, as in the repo renderer)
TILE_FILL = "#1E3A52"


# ============================================================================ arena
class Arena(VGroup):
    """The 40×20 tile arena. Centred at ORIGIN at construction.

    attrs: cell, frame, lines, platforms (VGroup of platform runs; the floor is platforms[0])
    methods: c(x, y) -> scene point of tile centre (x col 0..39, y row 0..19, y=0 TOP)
             platforms_for(map_name or list) -> new VGroup of platform runs for crossfades
    """

    def __init__(self, map_name="classic", cell: float = 0.3, grid_lines: bool = True):
        super().__init__()
        self.cell = cell
        w, h = GRID_W * cell, GRID_H * cell
        self.origin = np.array([-w / 2, h / 2, 0.0])  # top-left corner of tile (0,0)
        self.frame = Rectangle(width=w, height=h, stroke_color=FAINT, stroke_width=2)
        self.lines = VGroup()
        if grid_lines:
            for i in range(1, GRID_W):
                x = -w / 2 + i * cell
                self.lines.add(Line([x, -h / 2, 0], [x, h / 2, 0], stroke_color=FAINT,
                                    stroke_width=0.6, stroke_opacity=0.55))
            for j in range(1, GRID_H):
                y = h / 2 - j * cell
                self.lines.add(Line([-w / 2, y, 0], [w / 2, y, 0], stroke_color=FAINT,
                                    stroke_width=0.6, stroke_opacity=0.55))
        self.platforms = self.platforms_for(map_name)
        self.add(self.lines, self.frame, self.platforms)

    def c(self, x, y):
        """Scene point of the centre of tile (x, y). Follows the arena when it moves/scales."""
        scale = self.frame.width / (GRID_W * self.cell)
        tl = self.frame.get_corner(UL)
        return tl + np.array([(x + 0.5) * self.cell * scale, -(y + 0.5) * self.cell * scale, 0.0])

    def tile_size(self) -> float:
        return self.frame.width / GRID_W

    def platforms_for(self, layout, color=ROW) -> VGroup:
        runs = MAPS[layout] if isinstance(layout, str) else layout
        s = self.tile_size() if hasattr(self, "frame") else self.cell
        g = VGroup()
        for x0, x1, y in runs:
            left, right = self.c(x0, y), self.c(x1, y)
            run = Rectangle(width=(x1 - x0 + 1) * s, height=s, stroke_color=color, stroke_width=2,
                            fill_color=TILE_FILL if color == ROW else color,
                            fill_opacity=1.0 if color == ROW else 0.35)
            run.move_to((left + right) / 2)
            rim = Line(run.get_corner(UL), run.get_corner(UR), stroke_color=color, stroke_width=3.5)
            g.add(VGroup(run, rim))
        return g


def arena_grid(map_name="classic", cell: float = 0.3, grid_lines: bool = True) -> Arena:
    return Arena(map_name, cell, grid_lines)


# ============================================================================ fighters & bullets
class Fighter(VGroup):
    """A small capsule fighter with a facing chevron, one tile wide, ~1 tile tall.

    attrs: body, eye, chevron, accent, facing. Place with `f.place(arena, x, y)` (bottom on the
    tile's bottom edge) or move_to. Duck with `f.duck_anim()` / `f.stand_anim()` (squash to 55 %
    about the bottom edge).
    """

    def __init__(self, accent=A0, facing: int = 1, size: float = 0.3):
        super().__init__()
        self.accent, self.facing, self.size = accent, facing, size
        self.body = RoundedRectangle(corner_radius=size * 0.28, width=size * 0.72, height=size * 0.98,
                                     stroke_color=WHITE, stroke_width=1.2, stroke_opacity=0.6,
                                     fill_color=accent, fill_opacity=1.0)
        self.eye = Rectangle(width=size * 0.22, height=size * 0.12, stroke_width=0,
                             fill_color=BLACK, fill_opacity=0.85)
        self.eye.move_to(self.body.get_center() + np.array([facing * size * 0.14, size * 0.18, 0]))
        tip = self.body.get_center() + np.array([facing * size * 0.62, 0, 0])
        self.chevron = Polygon(tip, tip + np.array([-facing * size * 0.18, size * 0.12, 0]),
                               tip + np.array([-facing * size * 0.18, -size * 0.12, 0]),
                               stroke_width=0, fill_color=INK, fill_opacity=0.9)
        self.add(self.body, self.eye, self.chevron)
        self._ducked = False

    def place(self, arena: Arena, x, y):
        s = arena.tile_size() / self.size
        if abs(s - 1) > 1e-6:
            self.scale(s)
            self.size *= s
        bottom = arena.c(x, y) + np.array([0, -arena.tile_size() / 2, 0])
        self.move_to(bottom, aligned_edge=DOWN)
        return self

    def duck_anim(self, run_time=0.2):
        return self.animate(run_time=run_time).stretch(0.55, 1, about_edge=DOWN)

    def stand_anim(self, run_time=0.2):
        return self.animate(run_time=run_time).stretch(1 / 0.55, 1, about_edge=DOWN)


def fighter(accent=A0, facing: int = 1, size: float = 0.3) -> Fighter:
    return Fighter(accent, facing, size)


def bullet(color=A0, size: float = 0.3) -> VGroup:
    """Glowing bullet: bright core + soft halo, ~0.35 tile."""
    core = Dot(radius=size * 0.16, color=color).set_fill(WHITE, 0.95).set_stroke(color, 2)
    halo = Dot(radius=size * 0.34, color=color).set_fill(color, 0.28).set_stroke(width=0)
    return VGroup(halo, core)


def cross_mark(size: float = 0.3, color=HOT, stroke: float = 5) -> VGroup:
    a = Line(UL * size / 2, DR * size / 2, stroke_color=color, stroke_width=stroke)
    b = Line(UR * size / 2, DL * size / 2, stroke_color=color, stroke_width=stroke)
    return VGroup(a, b)


def check_mark(size: float = 0.3, color=PROJ, stroke: float = 5) -> VMobject:
    return VMobject(stroke_color=color, stroke_width=stroke).set_points_as_corners(
        [np.array([-0.5, 0.0, 0]) * size, np.array([-0.15, -0.4, 0]) * size, np.array([0.55, 0.45, 0]) * size])


# ============================================================================ cycle strip
class CycleStrip(VGroup):
    """22 square cells, one per logged improvement cycle (docs/improvement-log.md), numbered below.

    Built all-FAINT; `colour_anim()` returns the animation that fills them by verdict
    (PROJ gain, HOT no-gain, cycle 22 stays a FAINT outline = planned).
    attrs: cells (list, index 0 = cycle 1), nums, planned_label; cell(i) for cycle i (1-based).
    """

    def __init__(self, size: float = 0.42, gap: float = 0.1):
        super().__init__()
        self.cells = VGroup(*[Square(side_length=size, stroke_color=FAINT, stroke_width=2,
                                     fill_color=PANEL, fill_opacity=1.0) for _ in range(22)])
        self.cells.arrange(RIGHT, buff=gap)
        self.nums = VGroup(*[T(str(i + 1), SMALL - 2 if size < 0.4 else SMALL, MUTED).next_to(c, DOWN, buff=0.1)
                             for i, c in enumerate(self.cells)])
        self.add(self.cells, self.nums)

    def cell(self, i: int) -> Square:
        return self.cells[i - 1]

    def colour_anim(self, lag: float = 0.04, run_time: float = 1.2):
        anims = []
        for i, c in enumerate(self.cells, start=1):
            v = CYCLES[i]
            if v == "gain":
                anims.append(c.animate.set_fill(PROJ, 0.85).set_stroke(PROJ))
            elif v == "nogain":
                anims.append(c.animate.set_fill(HOT, 0.85).set_stroke(HOT))
            else:
                anims.append(c.animate.set_stroke(MUTED).set_fill(PANEL, 1.0))
        return LaggedStart(*anims, lag_ratio=lag, run_time=run_time)

    def coloured(self):
        """Apply verdict colours instantly (for scenes that show the strip already filled)."""
        for i, c in enumerate(self.cells, start=1):
            v = CYCLES[i]
            if v == "gain":
                c.set_fill(PROJ, 0.85).set_stroke(PROJ)
            elif v == "nogain":
                c.set_fill(HOT, 0.85).set_stroke(HOT)
            else:
                c.set_stroke(MUTED)
        return self


def cycle_strip(size: float = 0.42, gap: float = 0.1) -> CycleStrip:
    return CycleStrip(size, gap)


# ============================================================================ stand-still meter
class StillMeter(VGroup):
    """Horizontal 0..1 gauge for stand-still rate. attrs: tracker, track, fill, marker, value, title, ticks.

    Animate with `meter.tracker.animate.set_value(v)`. Fill colour = `meter.fill_color_now`
    (set it before animating, e.g. meter.fill_color_now = HOT); the value label is a DecimalNumber
    (3 decimals) that follows the marker.
    """

    def __init__(self, width: float = 8.0, value: float = 0.0, title: str = "stand-still rate",
                 color=HILITE):
        super().__init__()
        self.tracker = ValueTracker(value)
        self.fill_color_now = color
        self.w = width
        self.track = RoundedRectangle(corner_radius=0.12, width=width, height=0.36,
                                      stroke_color=MUTED, stroke_width=2, fill_color=PANEL, fill_opacity=1)
        self.ticks = VGroup()
        for v in (0.0, 0.5, 1.0):
            x = self.track.get_left()[0] + v * width
            tk = Line([x, self.track.get_bottom()[1] - 0.05, 0], [x, self.track.get_bottom()[1] - 0.2, 0],
                      stroke_color=MUTED, stroke_width=2)
            lab = T(f"{v:g}", SMALL, MUTED).next_to(tk, DOWN, buff=0.08)
            self.ticks.add(VGroup(tk, lab))
        self.title = T(title, LABEL, INK).next_to(self.track, UP, buff=0.55).align_to(self.track, LEFT)

        def _fill():
            v = max(0.0, min(1.0, self.tracker.get_value()))
            wd = max(0.001, v * (self.w - 0.08))
            r = Rectangle(width=wd, height=0.26, stroke_width=0, fill_color=self.fill_color_now, fill_opacity=0.85)
            r.move_to(self.track.get_left() + RIGHT * (0.04 + wd / 2))
            if v <= 0.0005:
                r.set_fill(opacity=0)
            return r

        def _marker():
            v = max(0.0, min(1.0, self.tracker.get_value()))
            x = self.track.get_left()[0] + v * self.w
            return Triangle(color=self.fill_color_now).set_fill(self.fill_color_now, 1).set_stroke(width=0) \
                .scale(0.12).rotate(PI).move_to([x, self.track.get_top()[1] + 0.16, 0])

        self.fill = always_redraw(_fill)
        self.marker = always_redraw(_marker)
        self.value = DecimalNumber(value, num_decimal_places=3, font_size=LABEL + 2, color=INK)
        self.value.add_updater(lambda m: m.set_value(self.tracker.get_value()).next_to(self.marker, UP, buff=0.08))
        self.add(self.track, self.ticks, self.title, self.fill, self.marker, self.value)


def still_meter(width: float = 8.0, value: float = 0.0, title: str = "stand-still rate") -> StillMeter:
    return StillMeter(width, value, title)


# ============================================================================ match footage
def match_frames(name: str, step: int = 1, start: int = 0, stop: int | None = None) -> list[Path]:
    """Sorted PNG frame paths of assets/matches/<name>/frames (rendered by scripts/render_episode.py)."""
    frames = sorted((VIDEO_DIR / MATCH_DIR / name / "frames").glob("frame_*.png"))
    return frames[start:stop:step]


class MatchPlayer(Group):
    """Plays real repo-rendered match frames. attrs: image, border, tracker, frames, n.

    `player.tracker` holds the (float) frame index; animate it, e.g.
    `self.play(player.tracker.animate.set_value(player.n - 1), run_time=4, rate_func=linear)`.
    `player.load(name, step=..)` swaps to another match (same width; call outside animations).
    """

    def __init__(self, name: str, width: float = 12.0, step: int = 1, start: int = 0, stop=None):
        super().__init__()
        self.width_target = width
        self.tracker = ValueTracker(0)
        self._cur = -1
        self.image = ImageMobject(np.zeros((4, 4, 4), dtype=np.uint8))
        self.border = Rectangle(stroke_color=FAINT, stroke_width=2)
        self.add(self.image, self.border)
        self.load(name, step, start, stop)
        self.image.add_updater(lambda m: self._sync())

    def load(self, name: str, step: int = 1, start: int = 0, stop=None):
        self.frames = match_frames(name, step, start, stop)
        if not self.frames:
            raise FileNotFoundError(f"no frames for match {name!r}")
        self.n = len(self.frames)
        self.arrays = [np.array(Image.open(p).convert("RGBA")) for p in self.frames]
        center = self.image.get_center() if self._cur >= 0 else ORIGIN
        new = ImageMobject(self.arrays[0])
        new.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bilinear"])
        new.scale_to_fit_width(self.width_target).move_to(center)
        self.image.pixel_array = new.pixel_array
        self.image.orig_alpha_pixel_array = new.pixel_array[:, :, 3].copy()
        self.image.points = new.points.copy()
        self.border.stretch_to_fit_width(new.width).stretch_to_fit_height(new.height).move_to(new.get_center())
        self._cur = 0
        self.tracker.set_value(0)
        return self

    def _sync(self):
        i = int(round(max(0, min(self.n - 1, self.tracker.get_value()))))
        if i != self._cur:
            self.image.pixel_array = self.arrays[i]
            self._cur = i


def match_player(name: str, width: float = 12.0, step: int = 1, start: int = 0, stop=None) -> MatchPlayer:
    return MatchPlayer(name, width, step, start, stop)
