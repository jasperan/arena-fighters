import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *


def at(b, t):
    """Hold until absolute beat offset t (seconds from beat start)."""
    d = t - b.elapsed()
    if d > 0.03:
        b.wait(d)


# ----------------------------------------------------------------------------- action chip
class ActChip(VGroup):
    """Pill '<idx> <name>' with an optional diagonal arrow drawn as a shape (CMU Serif lacks the arrow glyphs)."""

    def __init__(self, idx: int, name: str, arrow: int = 0, w: float = 3.3, h: float = 0.8, fs: float = 30):
        super().__init__()
        self.box = RoundedRectangle(corner_radius=h / 2, width=w, height=h, stroke_color=ROW, stroke_width=2.5,
                                    fill_color=ROW, fill_opacity=0.1)
        self.idx = T(str(idx), fs, MUTED)
        self.name = T(name, fs, INK)
        self.idx.move_to(self.box.get_left() + RIGHT * 0.5)
        self.name.move_to(self.box.get_left() + RIGHT * 0.95, aligned_edge=LEFT)
        parts = [self.box, self.idx, self.name]
        self.arrow = None
        if arrow:
            a = self.name.get_right() + RIGHT * 0.25
            self.arrow = Arrow(a + np.array([0, -0.17 * arrow, 0]), a + np.array([0.34, 0.17 * arrow, 0]), buff=0,
                               color=INK, stroke_width=4, max_tip_length_to_length_ratio=0.5,
                               max_stroke_width_to_length_ratio=20)
            parts.append(self.arrow)
        self.add(*parts)

    def fade_to(self, a: float):
        self.box.set_stroke(opacity=a).set_fill(opacity=0.1 * a)
        for m in (self.idx, self.name):
            m.set_fill(opacity=a)
        if self.arrow is not None:
            self.arrow.set_stroke(opacity=a).set_fill(opacity=a)
        return self


# ----------------------------------------------------------------------------- vector cell
class VCell(VGroup):
    """Gauge cell of the vector column: outline + left-anchored bar driven by a ValueTracker (0..max)."""

    def __init__(self, value=0.0, vmax=1.0, color=ROW, w=1.0, h=0.46):
        super().__init__()
        self.tracker = ValueTracker(value)
        self.vmax, self.inner_w = vmax, w - 0.12
        self.box = Rectangle(width=w, height=h, stroke_color=ROW, stroke_width=2.5,
                             fill_color=PANEL, fill_opacity=1.0)
        self.bar = Rectangle(width=self.inner_w, height=h - 0.12, stroke_width=0, fill_color=color, fill_opacity=0.9)
        self.bar.move_to(self.box.get_left() + RIGHT * 0.06, aligned_edge=LEFT)

        def upd(m):
            frac = self.tracker.get_value() / self.vmax
            m.stretch_to_fit_width(max(frac * self.inner_w, 1e-3))
            m.move_to(self.box.get_left() + RIGHT * 0.06, aligned_edge=LEFT)
            m.set_fill(opacity=0.9 if frac > 0.01 else 0)
        self.bar.add_updater(upd)
        self.bar.z_index = 1
        self.num = Integer(0, font_size=28, color=INK)
        self.num.move_to(self.box.get_center())
        self.num.z_index = 3
        self.num.set_opacity(0)
        self.add(self.box, self.bar, self.num)

    def show_number(self):
        c = self.num.get_center()
        self.num.add_updater(lambda m: m.set_value(int(round(self.tracker.get_value()))).move_to(c))
        return self.num.animate.set_opacity(1)


class S04_Senses(NarratedScene):
    def construct(self):
        # ============================================================== b01: nine actions
        chips = []
        for i, name in enumerate(ACTIONS):
            if "↗" in name:
                c = ActChip(i, "shoot", arrow=+1)
            elif "↘" in name:
                c = ActChip(i, "shoot", arrow=-1)
            else:
                c = ActChip(i, name)
            chips.append(c)
        grid = VGroup(*chips).arrange_in_grid(3, 3, buff=(0.4, 0.35))
        grid.move_to([0, -0.2, 0])
        heading = T("action space", HEADING, MUTED).move_to([0, 2.6, 0])
        rule = Line(heading.get_left() + DOWN * 0.45, heading.get_right() + DOWN * 0.45,
                    stroke_color=FAINT, stroke_width=2)
        # word -> chip index lighting times (seconds from beat start), from the synthesized word timings
        light = [(2.70, 0), (3.19, 1), (3.76, 2), (4.38, 3), (4.76, 4), (5.20, 5), (5.44, 6), (5.80, 7), (6.26, 8)]

        with self.beat("b01") as b:
            b.play(Write(heading), Create(rule), run_time=1.0)
            b.wait_until("nine")
            for c in chips:
                c.fade_to(0.3)
            b.play(LaggedStart(*[FadeIn(c, scale=0.85) for c in chips], lag_ratio=0.1), run_time=1.0)
            for t, i in light:
                at(b, t)
                c = chips[i]
                ring = c.box.copy().set_fill(opacity=0).set_stroke(HILITE, 5)
                b.play(c.animate(run_time=0.3).fade_to(1.0), ShowPassingFlash(ring, time_width=0.9), run_time=0.4)

        # ============================================================== b02: the grid stack
        PW, PH, TS = 4.4, 2.2, 0.11
        X0, Y0 = -6.1, 3.07
        DX, DY = 0.24, 0.55
        planes, contents, labels, links = [], [], [], []
        names = GRID_CHANNELS
        colors = [ROW, A0, A1, A0, A1, HILITE]

        def tl(k):
            return np.array([X0 + DX * k, Y0 - DY * k, 0])

        def tile(k, col, row):
            p = tl(k)
            return np.array([p[0] + (col + 0.5) * TS, p[1] - (row + 0.5) * TS, 0])

        for k in range(6):
            r = Rectangle(width=PW, height=PH, stroke_color=ROW, stroke_width=2, fill_color=PANEL, fill_opacity=1.0)
            r.move_to(tl(k) + np.array([PW / 2, -PH / 2, 0]))
            r.z_index = 10 - k
            planes.append(r)
        stack = VGroup(*planes)

        # contents (marks are exaggerated beyond one 0.09 tile so they read at thumbnail size)
        plat = VGroup()
        for x0, x1, y in MAPS["classic"]:
            run = Rectangle(width=(x1 - x0 + 1) * TS, height=TS, stroke_color=ROW, stroke_width=1,
                            fill_color=TILE_FILL, fill_opacity=1.0)
            run.move_to((tile(0, x0, y) + tile(0, x1, y)) / 2)
            plat.add(run)
        own = RoundedRectangle(corner_radius=0.04, width=0.2, height=0.29, stroke_width=0, fill_color=A0,
                               fill_opacity=1).move_to(tile(1, 5, 18))
        opp = RoundedRectangle(corner_radius=0.04, width=0.2, height=0.29, stroke_width=0, fill_color=A1,
                               fill_opacity=1).move_to(tile(2, 34, 18))
        obul = VGroup(*[Dot(tile(3, c, 17), radius=0.08, color=A0) for c in (13, 19)])
        pbul = VGroup(*[Dot(tile(4, c, 17), radius=0.08, color=A1) for c in (26, 20)])
        face = Square(0.17, stroke_width=0, fill_color=HILITE, fill_opacity=1).move_to(tile(5, 6, 18))
        contents = [plat, own, opp, obul, pbul, face]
        for m in contents:
            m.set_z_index(30)

        LX = -0.35

        def strip_y(k):
            return Y0 - DY * k - PH + 0.275

        for k in range(6):
            lb = T(names[k], 26, colors[k]).move_to([LX, strip_y(k), 0], aligned_edge=LEFT)
            labels.append(lb)
            x_r = X0 + DX * k + PW
            ln = Line([x_r + 0.05, strip_y(k), 0], [LX - 0.12, strip_y(k), 0], stroke_color=colors[k],
                      stroke_width=1.5, stroke_opacity=0.6)
            ln.set_z_index(40)
            links.append(ln)

        grid_lbl = VGroup(T("grid", 28, MUTED), T("6 × 20 × 40", 28, ROW)).arrange(RIGHT, buff=0.3)
        grid_lbl.move_to([X0 + (PW + 5 * DX) / 2, -2.3, 0])

        def land(b, k, extra=None, run=0.6):
            """Channel label k lands: label + link + plane content + plane outline flash."""
            flash = ShowPassingFlash(Rectangle(width=PW, height=PH, stroke_color=HILITE, stroke_width=5)
                                     .move_to(planes[k]).set_z_index(50), time_width=0.7)
            anims = [FadeIn(labels[k], shift=RIGHT * 0.2), Create(links[k]), flash]
            if extra is not None:
                anims.append(extra)
            b.play(*anims, run_time=run)

        with self.beat("b02") as b:
            b.play(FadeOut(grid, shift=LEFT * 1.5), FadeOut(heading, shift=LEFT * 1.5), FadeOut(rule, shift=LEFT * 1.5),
                   run_time=0.9)
            b.wait_until("grid")
            b.play(LaggedStart(*[FadeIn(planes[k], shift=LEFT * 4 + UP * 0.6) for k in (5, 4, 3, 2, 1, 0)],
                               lag_ratio=0.15), run_time=1.3)
            at(b, 2.7)
            b.play(FadeIn(grid_lbl, shift=UP * 0.2), run_time=0.6)
            b.wait_until("plat")
            land(b, 0, LaggedStart(*[FadeIn(r, scale=0.6) for r in plat], lag_ratio=0.12))
            b.wait_until("own")
            land(b, 1, GrowFromCenter(own))
            b.wait_until("opp")
            land(b, 2, GrowFromCenter(opp))
            at(b, 6.39)
            land(b, 3, LaggedStart(*[GrowFromCenter(d) for d in obul], lag_ratio=0.3))
            at(b, 7.32)
            land(b, 4, LaggedStart(*[GrowFromCenter(d) for d in pbul], lag_ratio=0.3))
            at(b, 8.6)
            land(b, 5, GrowFromCenter(face))

        # ============================================================== b03: the vector
        CX, CY0, PITCH = 3.3, 1.5, 0.55
        vfields = VECTOR_FIELDS
        vcols = [A0, A1, ROW, ROW, ROW, ROW]
        vinit = [(1.0, 1.0), (1.0, 1.0), (0.0, 5.0), (0.0, 3.0), (0.0, 1.0), (0.0, 1.0)]
        cells = []
        for k in range(6):
            cell = VCell(vinit[k][0], vinit[k][1], vcols[k])
            cell.move_to([CX, CY0 - PITCH * k, 0])
            cells.append(cell)
        vcolumn = VGroup(*cells)
        vlabels = [T(vfields[k], 24, vcols[k]).move_to([CX + 0.68, CY0 - PITCH * k, 0], aligned_edge=LEFT)
                   for k in range(6)]
        vtitle = VGroup(T("vector", 28, MUTED), T("6", 28, ROW)).arrange(RIGHT, buff=0.3)
        vtitle.move_to([CX + 1.5, -2.3, 0])
        shoot, melee = cells[2], cells[3]

        def drain_steps(t):
            return float(np.floor(t * 5)) / 5

        with self.beat("b03") as b:
            # lead-in: the column's outlines draw in before the mark
            b.play(LaggedStart(*[Create(c.box) for c in cells], lag_ratio=0.12), until="vector")
            b.play(FadeIn(vtitle, shift=UP * 0.2), *[FadeIn(c.bar) for c in cells[:2]], run_time=0.6)
            at(b, 2.12)
            b.play(FadeIn(vlabels[0], shift=LEFT * 0.2), Indicate(cells[0].box, color=HILITE), run_time=0.6)
            at(b, 3.15)
            b.play(FadeIn(vlabels[1], shift=LEFT * 0.2), Indicate(cells[1].box, color=HILITE), run_time=0.6)
            at(b, 4.32)
            b.play(FadeIn(vlabels[2], shift=LEFT * 0.2), run_time=0.5)
            b.play(FadeIn(vlabels[3], shift=LEFT * 0.2), Indicate(cells[2].box, color=HILITE),
                   Indicate(cells[3].box, color=HILITE), run_time=0.6)
            at(b, 5.25)
            b.play(FadeIn(vlabels[4], shift=LEFT * 0.2), Indicate(cells[4].box, color=HILITE), run_time=0.6)
            at(b, 6.83)
            b.play(FadeIn(vlabels[5], shift=LEFT * 0.2), Indicate(cells[5].box, color=HILITE), run_time=0.6)
            b.wait_until("cooldown")
            # shoot cooldown: 5 -> 0 in five steps
            b.play(shoot.tracker.animate.set_value(5), shoot.show_number(), run_time=0.25)
            self.play(shoot.tracker.animate(rate_func=drain_steps).set_value(0), run_time=1.5)
            at(b, 10.44)
            b.play(melee.tracker.animate.set_value(3), melee.show_number(), Indicate(vlabels[3], color=HILITE, scale_factor=1.0),
                   run_time=0.4)

        # ============================================================== b04: me / them, one network
        own_labels = VGroup(labels[1], labels[3], vlabels[0])
        opp_labels = VGroup(labels[2], labels[4], vlabels[1])
        glyph0 = fighter(A0, 1, 0.6).move_to([-3.6, -3.0, 0])
        glyph1 = fighter(A1, -1, 0.6).move_to([3.6, -3.0, 0])
        cap = T("acting fighter", 24, MUTED).next_to(glyph0, RIGHT, buff=0.3)
        net = Chip("one network", GRAPH, filled=True, font_size=30).move_to([0.0, -3.0, 0])
        arr0 = Arrow(net.get_left() + LEFT * 0.05, glyph0.get_right() + RIGHT * 0.15, buff=0, color=GRAPH, stroke_width=4)
        arr1 = Arrow(net.get_right() + RIGHT * 0.05, glyph1.get_left() + LEFT * 0.15, buff=0, color=GRAPH, stroke_width=4)

        with self.beat("b04") as b:
            b.play(FadeIn(glyph0, shift=UP * 0.2), FadeIn(cap, shift=UP * 0.2), run_time=0.7)
            b.play(ShowPassingFlash(Rectangle(width=PW + 5 * DX + 0.3, height=PH + 5 * DY + 0.3, stroke_color=A0,
                                              stroke_width=4).move_to(stack).set_z_index(60), time_width=0.6),
                   run_time=1.8)
            b.wait_until("me")
            b.play(*[Indicate(m, color=HILITE, scale_factor=1.1) for m in own_labels], run_time=0.8)
            b.wait_until("them")
            b.play(FadeOut(cap), *[Indicate(m, color=HILITE, scale_factor=1.1) for m in opp_labels], run_time=0.8)
            b.wait_until("single")
            b.play(FadeIn(net, scale=0.85), Create(arr0), Create(arr1), FadeIn(glyph1, shift=UP * 0.2), run_time=0.8)
            b.play(Indicate(net.label, color=HILITE), run_time=0.6)
        self.silence(0.6)
        self.play(FadeOut(*self.mobjects), run_time=0.8)
