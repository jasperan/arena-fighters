import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *

# ---------------------------------------------------------------- roster data
CARDS = [("random", "uniform actions"), ("idle", "never acts"),
         ("scripted", "chase, shoot level"), ("aggressive", "+ diagonal shots"),
         ("evasive", "never attacks"), ("zoner", "lane 3 to 9 tiles"),
         ("camper", "holds high ground"), ("rusher", "duck-march + melee")]
CW, CH = 2.85, 1.25


class RosterCard(VGroup):
    def __init__(self, name, desc, x, y):
        super().__init__()
        self.rect = RoundedRectangle(corner_radius=0.12, width=CW, height=CH, stroke_color=FAINT,
                                     stroke_width=2).set_fill(PANEL, 0).move_to([x, y, 0])
        self.name = T(name, LABEL + 2, A1, weight=BOLD).move_to([x, y + 0.24, 0])
        self.desc = T(desc, 22, MUTED).move_to([x, y - 0.24, 0])
        self.name.set_z_index(3)
        self.desc.set_z_index(3)
        self.add(self.rect, self.name, self.desc)

    def fill(self, run_time=0.5):
        return AnimationGroup(self.rect.animate(run_time=run_time).set_stroke(A1, 2.5).set_fill(PANEL, 1),
                              FadeIn(self.name, shift=UP * 0.1, run_time=run_time),
                              FadeIn(self.desc, shift=UP * 0.1, run_time=run_time))


# ---------------------------------------------------------------- vignette helpers
def smooth01(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def kf(points):
    """Piecewise smooth-eased interpolation through [(t, value), ...]."""
    def f(t):
        if t <= points[0][0]:
            return points[0][1]
        for (t0, v0), (t1, v1) in zip(points, points[1:]):
            if t <= t1:
                return v0 + (v1 - v0) * smooth01((t - t0) / (t1 - t0))
        return points[-1][1]
    return f


def lin(t0, p0, speed, t):
    return p0 + (t - t0) * speed


class Strip:
    """One-row side-view strip: faint air grid, a floor row of tiles, optional platforms."""

    def __init__(self, cell, ncols, air, cx, floor_y):
        self.cell, self.n, self.fy = cell, ncols, floor_y
        self.x0 = cx - ncols * cell / 2
        lines = VGroup()
        top = floor_y + air * cell
        for i in range(ncols + 1):
            x = self.x0 + i * cell
            lines.add(Line([x, floor_y, 0], [x, top, 0], stroke_color=FAINT, stroke_width=0.6, stroke_opacity=0.55))
        for j in range(1, air + 1):
            y = floor_y + j * cell
            lines.add(Line([self.x0, y, 0], [self.x0 + ncols * cell, y, 0], stroke_color=FAINT,
                           stroke_width=0.6, stroke_opacity=0.55))
        self.floor = self.tiles(0, ncols - 1, 0, floor=True)
        self.g = VGroup(lines, self.floor)

    def x(self, c):
        return self.x0 + (c + 0.5) * self.cell

    def y(self, h):
        return self.fy + h * self.cell

    def tiles(self, c0, c1, h, floor=False):
        """Platform whose TOP is h tiles above the floor top."""
        w = (c1 - c0 + 1) * self.cell
        r = Rectangle(width=w, height=self.cell, stroke_color=ROW, stroke_width=2, fill_color=TILE_FILL,
                      fill_opacity=1).move_to([(self.x(c0) + self.x(c1)) / 2, self.y(h) - self.cell / 2, 0])
        rim = Line(r.get_corner(UL), r.get_corner(UR), stroke_color=ROW, stroke_width=3.5)
        return VGroup(r, rim)


class Actor(VGroup):
    """Fighter whose pose is rebuilt from scratch each frame (x centre, bottom y, squash, facing)."""

    def __init__(self, accent, facing, cell):
        super().__init__()
        self.base = fighter(accent, facing, cell)
        self.fig = self.base.copy()
        self.add(self.fig)

    def pose(self, x, yb, sq=1.0, face=None):
        new = self.base.copy()
        if face is not None and face != self.base.facing:
            new.flip(UP)
        new.stretch(sq, 1, about_edge=DOWN)
        body = new.submobjects[0]
        new.shift(np.array([x - body.get_center()[0], yb - body.get_bottom()[1], 0.0]))
        self.fig.become(new)
        return self

    def body_center(self):
        return self.fig.submobjects[0].get_center()


def drive(actor, strip, tt, xf, hf=None, sf=None, ff=None):
    def up(m):
        t = tt.get_value()
        m.pose(strip.x(xf(t)), strip.y(hf(t) if hf else 0.0), sf(t) if sf else 1.0, ff(t) if ff else None)
    actor._up = up
    up(actor)
    return actor


def arm(*actors):
    """Start driving actors from the clock (after their FadeIn: updaters would reset the fade opacity)."""
    for a in actors:
        a.add_updater(a._up)


def shot(color, cell, tt, fn):
    """Bullet whose centre follows fn(t) -> (x, y) or None (parked off-screen)."""
    bl = bullet(color, cell * 0.9)

    def up(m):
        p = fn(tt.get_value())
        m.move_to([p[0], p[1], 0] if p else [-30, 0, 0])
    bl.add_updater(up)
    up(bl)
    return bl


def window_shot(strip, t0, t1, c0, c1, h):
    """Straight horizontal flight from column c0 to c1 between beat times t0 and t1."""
    def fn(t):
        if t0 <= t <= t1:
            u = (t - t0) / (t1 - t0)
            return strip.x(c0 + (c1 - c0) * u), strip.y(h)
        return None
    return fn


def point_shot(t0, t1, p0, p1):
    def fn(t):
        if t0 <= t <= t1:
            u = (t - t0) / (t1 - t0)
            return (p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u)
        return None
    return fn


class S10_Archetypes(NarratedScene):
    # -------- beat clock helpers
    def seg(self, b, tt, t_to, *extra):
        """Advance the vignette clock tt (beat seconds) to t_to in real time, with optional extra animations."""
        d = t_to - b.elapsed()
        if d <= 0.04:
            return
        tt.set_value(b.elapsed())
        self.play(tt.animate(rate_func=linear).set_value(t_to), *extra, run_time=d)

    def construct(self):
        play_chapter_card(self, "Part 3", "Measuring a fighter")

        cards = []
        for i, (nm, ds) in enumerate(CARDS):
            cards.append(RosterCard(nm, ds, -4.5 + 3.0 * (i % 4), 1.45 - 1.4 * (i // 4)))
        heading = T("built-in opponents", LABEL, MUTED).move_to([0, 2.75, 0])
        roster = VGroup(heading, *cards)

        # ============================================================ b01
        with self.beat("b01") as b:
            b.play(FadeIn(heading, shift=DOWN * 0.2), run_time=0.6)
            self.play(LaggedStart(*[Create(c.rect) for c in cards], lag_ratio=0.3), run_time=b.until_word("eight") - 0.2)
            self.play(Indicate(heading, color=HILITE), run_time=0.7)
            for nm in ("random", "idle", "scripted", "aggressive"):
                i = [c[0] for c in CARDS].index(nm)
                b.wait_until(nm)
                self.play(cards[i].fill(0.5), run_time=0.5)

        # ============================================================ b02
        with self.beat("b02") as b:
            cell, nc = 0.45, 16
            strip = Strip(cell, nc, 2, 0, -2.5)
            a0 = Actor(A0, 1, cell)
            ev = Actor(A1, -1, cell)
            tt = ValueTracker(0)
            drive(a0, strip, tt, kf([(0, 1), (4.1, 1), (5.5, 4)]))
            drive(ev, strip, tt, kf([(0, 9), (3.0, 9), (3.9, 12), (4.3, 12), (5.4, 14)]),
                  kf([(0, 0), (2.5, 0), (2.75, 1.5), (3.0, 0)]),
                  kf([(0, 1), (1.85, 1), (2.05, 0.55), (2.4, 0.55), (2.55, 1)]))
            sp = 6.5
            bul = [shot(A0, cell, tt, window_shot(strip, 1.1, 1.1 + 12.5 / sp, 2, 14.5, 0.7)),
                   shot(A0, cell, tt, window_shot(strip, 1.65, 1.65 + 12.5 / sp, 2, 14.5, 0.7)),
                   shot(A0, cell, tt, window_shot(strip, 3.3, 3.3 + 8.4 / sp, 2, 10.4, 0.7))]
            chip = Chip("every policy so far: draw", MUTED, font_size=SMALL).move_to([0, -1.1, 0])
            self.add(*bul)
            b.play(cards[4].fill(0.5), run_time=0.5)
            self.seg(b, tt, 0.6)
            self.play(FadeIn(strip.g), FadeIn(a0), FadeIn(ev), run_time=0.6)
            arm(a0, ev)
            self.seg(b, tt, b.at_word("draws") - 0.1)
            self.seg(b, tt, b.at_word("draws") + 0.4, FadeIn(chip, shift=UP * 0.15))
            self.seg(b, tt, 6.5)
            # --- zoner
            for m in (a0, ev, *bul):
                m.clear_updaters()
            self.play(FadeOut(a0), FadeOut(ev), FadeOut(chip), run_time=0.4)
            b.wait_until("zoner")
            tz = ValueTracker(b.elapsed())
            a0 = Actor(A0, 1, cell)
            zn = Actor(A1, -1, cell)
            drive(a0, strip, tz, kf([(0, 1), (9.8, 1), (10.6, 6)]))
            drive(zn, strip, tz, kf([(0, 8), (10.2, 8), (10.6, 9)]))
            band = Rectangle(width=7 * cell, height=2 * cell, stroke_color=ROW, stroke_width=1.5,
                             fill_color=ROW, fill_opacity=0.16)
            band.add_updater(lambda m: m.move_to([a0.body_center()[0] + 6 * cell, strip.y(1.0), 0]))
            band.move_to([strip.x(1) + 6 * cell, strip.y(1.0), 0])
            lane = T("firing lane: 3 to 9 tiles", 22, ROW).move_to([0, -1.1, 0])
            zs = shot(A1, cell, tz, window_shot(strip, 8.8, 9.7, 7, 2, 0.7))
            self.add(zs)
            self.play(cards[5].fill(0.5), FadeIn(a0), FadeIn(zn), run_time=0.6)
            arm(a0, zn)
            self.seg(b, tz, b.at_word("lane") + 0.0)
            self.seg(b, tz, b.at_word("lane") + 0.5, FadeIn(band))
            self.seg(b, tz, b.at_word("three") - 0.1)
            self.seg(b, tz, b.at_word("three") + 0.4, FadeIn(lane, shift=UP * 0.15))
            self.seg(b, tz, b.duration)

        # ============================================================ b03
        with self.beat("b03") as b:
            for m in (a0, zn, band, zs):
                m.clear_updaters()
            old = VGroup(strip.g, a0, zn, band, lane, zs)
            b.play(cards[6].fill(0.5), FadeOut(old), run_time=0.5)
            cell = 0.45
            st = Strip(cell, 16, 4, 0, -2.5)
            plat = st.tiles(8, 11, 2)
            a0 = Actor(A0, 1, cell)
            cp = Actor(A1, 1, cell)
            tt = ValueTracker(0)
            drive(a0, st, tt, kf([(0, 1), (2.7, 1), (5.0, 5)]))
            drive(cp, st, tt, kf([(0, 5), (2.7, 5), (3.5, 7), (3.8, 7), (4.9, 8)]),
                  kf([(0, 0), (3.8, 0), (4.15, 3), (4.9, 2)]), None,
                  lambda t: 1 if t < 4.95 else -1)
            s1 = shot(A1, cell, tt, point_shot(5.1, 5.65, (st.x(7.6), st.y(2.55)), (st.x(5.0), st.y(0.55))))
            s2 = shot(A1, cell, tt, point_shot(6.1, 6.65, (st.x(7.6), st.y(2.55)), (st.x(5.0), st.y(0.55))))
            self.add(s1, s2)
            self.seg(b, tt, 0.6)
            self.play(FadeIn(st.g), FadeIn(a0), FadeIn(cp), run_time=0.6)
            arm(a0, cp)
            self.seg(b, tt, b.at_word("highest") + 0.1)
            self.seg(b, tt, b.at_word("highest") + 0.8, Create(plat))
            self.seg(b, tt, 5.65, )
            self.seg(b, tt, 5.85, Flash(st.x(5.0) * RIGHT + st.y(0.55) * UP, color=HOT, flash_radius=0.3,
                                        line_length=0.12))
            self.seg(b, tt, 6.65)
            self.seg(b, tt, 6.85, Flash(st.x(5.0) * RIGHT + st.y(0.55) * UP, color=HOT, flash_radius=0.3,
                                        line_length=0.12))
            self.seg(b, tt, 7.0)
            for m in (a0, cp, s1, s2):
                m.clear_updaters()
            self.play(FadeOut(VGroup(st.g, plat, a0, cp, s1, s2)), roster.animate.shift(UP * 0.55), run_time=0.5)
            player = match_player("camper-vs-scripted", width=4.5, step=10)
            player.tracker.set_value(20)
            player._sync()
            player.move_to([0, -1.3, 0])
            cnt = ValueTracker(0)
            num = DecimalNumber(0, num_decimal_places=0, font_size=LABEL + 6, color=HILITE)
            tail = T("/ 200 ticks elevated", LABEL, INK)
            num.set_value(196)
            cap = VGroup(num, tail).arrange(RIGHT, buff=0.15, aligned_edge=DOWN).move_to([0, -2.7, 0])
            num.set_value(0)
            num.add_updater(lambda m: m.set_value(cnt.get_value()).next_to(tail, LEFT, buff=0.15, aligned_edge=DOWN))
            num.next_to(tail, LEFT, buff=0.15, aligned_edge=DOWN)
            b.wait_until("held")
            self.play(AnimationGroup(FadeIn(player, run_time=0.4), FadeIn(cap, run_time=0.4),
                                     Succession(Wait(0.5), cnt.animate(run_time=1.0, rate_func=linear).set_value(196))))
            self.play(Indicate(num, color=HILITE), run_time=0.6)
            num.clear_updaters()

        # ============================================================ b04
        with self.beat("b04") as b:
            b.play(cards[7].fill(0.5), run_time=0.5)
            cell, nc = 0.7, 16
            fy = -0.9
            st = Strip(cell, nc, 3, 0, fy)
            T0, T1 = 2.85, 6.95
            dt = (T1 - T0) / 14
            rx = [(T0, 9)]
            for m in range(7):
                rx += [(T0 + (2 * m + 1) * dt, 9 - m), (T0 + (2 * m + 2) * dt, 8 - m)]
            rx += [(7.2, 2), (7.4, 1.5), (7.65, 2), (8.9, 2), (9.4, 4)]
            rx_f = kf(rx)
            rusher_sq = kf([(0, 1), (2.64, 1), (2.85, 0.55), (7.0, 0.55), (7.25, 1), (9.4, 1), (9.6, 0.55)])
            tt = ValueTracker(0)
            shooter = Actor(A0, 1, cell)       # static, KO'd by the melee
            shooter.pose(st.x(1), st.y(0), 1.0)
            rusher = Actor(A1, -1, cell)
            drive(rusher, st, tt, lambda t: rx_f(t) if t > T0 else 9, None, rusher_sq)
            raised = Actor(A0, 1, cell)        # second life, jumps for the diagonal shot
            drive(raised, st, tt, lambda t: 1, kf([(0, 0), (9.35, 0), (9.7, 2)]))
            SPEED = 3.2
            fire = [T0 + 4 * j * dt for j in range(4)]
            win = 13.7 / (SPEED / dt)

            def bfn(j):
                def fn(t):
                    if fire[j] <= t <= fire[j] + win:
                        return st.x(1.8 + (t - fire[j]) / dt * SPEED), st.y(0.78)
                    return None
                return fn
            bl = [shot(A0, cell, tt, bfn(j)) for j in range(4)]

            def passed(t):
                n = 0
                for j in range(4):
                    p = bfn(j)(t)
                    if t >= fire[j] and (p is None or p[0] >= st.x(rx_f(t) if t > T0 else 9)):
                        n += 1
                return n
            diag = shot(A0, cell, tt, point_shot(9.84, 10.2, (st.x(1) + 0.55 * cell, st.y(2.5)), (st.x(4), st.y(0.35))))
            self.add(*bl, diag)

            # tick counter, pass counter, tick log
            tick_n = DecimalNumber(0, num_decimal_places=0, font_size=LABEL + 6, color=INK)
            tick_n.add_updater(lambda m: m.set_value(min(14, max(0, int((tt.get_value() - T0) / dt)))))
            tick_lab = T("tick", LABEL, MUTED)
            tick_grp = VGroup(tick_lab, tick_n).arrange(RIGHT, buff=0.2, aligned_edge=DOWN).move_to([4.6, 2.35, 0])
            pass_n = DecimalNumber(0, num_decimal_places=0, font_size=LABEL + 6, color=A1)
            pass_n.add_updater(lambda m: m.set_value(passed(tt.get_value())))
            pass_lab = T("bullets passed over", LABEL, MUTED)
            pass_grp = VGroup(pass_lab, pass_n).arrange(RIGHT, buff=0.2, aligned_edge=DOWN).move_to([-3.4, 2.35, 0])
            log = VGroup()
            for k in range(14):
                col = GRAPH if k % 2 == 0 else A1
                cell_r = Rectangle(width=0.5, height=0.46, stroke_color=FAINT, stroke_width=1.5,
                                   fill_color=col, fill_opacity=0)
                letter = Mono("D" if k % 2 == 0 else "S", 20, INK)
                letter.set_opacity(0)
                cell_r.letter = letter
                cell_r.col = col
                log.add(cell_r)
            log.arrange(RIGHT, buff=0.04).move_to([-1.4, -2.2, 0])
            for k, c in enumerate(log):
                c.letter.move_to(c.get_center())

                def upd(m, k=k):
                    on = tt.get_value() >= T0 + k * dt
                    m.set_fill(m.col, 0.85 if on else 0)
                    m.set_stroke(INK if on else FAINT, 1.5)
                    m.letter.set_opacity(1 if on else 0)
                c.add_updater(upd)
            legend = VGroup(Chip("D  duck", GRAPH, font_size=SMALL), Chip("S  step", A1, font_size=SMALL)) \
                .arrange(DOWN, buff=0.15).move_to([4.9, -2.2, 0])
            note = Chip("a duck lasts 2 ticks", GRAPH, font_size=LABEL).move_to([0, 2.35, 0])

            tt.set_value(b.elapsed())
            self.seg(b, tt, 0.9)
            self.play(FadeOut(roster), FadeOut(player), FadeOut(cap), run_time=0.5)
            self.seg(b, tt, 1.5)
            self.play(FadeIn(st.g), FadeIn(shooter), FadeIn(rusher), FadeIn(note, shift=DOWN * 0.15), run_time=0.6)
            arm(rusher)
            self.seg(b, tt, 2.64)
            # march: counters and tick log appear together with the first duck
            self.add(log.set_z_index(0))
            for c in log:
                self.add(c.letter)
            self.seg(b, tt, 2.64 + 0.4, FadeOut(note), FadeIn(tick_grp), FadeIn(pass_grp), FadeIn(legend))
            self.seg(b, tt, T1)
            # melee
            self.seg(b, tt, 7.29)
            arc = Arc(radius=0.45, start_angle=PI * 0.75, angle=PI * 0.5, color=A1, stroke_width=6) \
                .move_to([st.x(1.25), st.y(0.5), 0])
            melee_lab = T("melee: no duck blocks it", LABEL, HOT).move_to([0, 1.75, 0])
            ko = cross_mark(cell * 0.7).move_to([st.x(1), st.y(0.5), 0])
            self.seg(b, tt, 7.65, Create(arc), FadeIn(melee_lab, shift=UP * 0.15),
                     Flash(shooter.get_center(), color=HOT, flash_radius=0.45, line_length=0.15))
            self.seg(b, tt, 8.0, FadeOut(arc), shooter.animate.set_opacity(0.15), FadeIn(ko))
            self.seg(b, tt, 8.9)
            self.seg(b, tt, 9.3, FadeOut(melee_lab), FadeOut(ko), FadeOut(shooter), FadeIn(raised))
            arm(raised)
            self.seg(b, tt, 9.84)
            counter = T("counter: diagonal", LABEL + 2, PROJ).move_to([st.x(4), 1.75, 0])
            self.seg(b, tt, 10.2, FadeIn(counter, shift=UP * 0.15))
            self.seg(b, tt, 10.5, Flash(rusher.get_center(), color=HOT, flash_radius=0.4, line_length=0.14))
            self.seg(b, tt, b.duration - 0.3)
            for m in self.mobjects:
                for sub in m.get_family():
                    sub.clear_updaters()
            self.play(FadeOut(*self.mobjects), run_time=max(0.3, b.remaining() + 0.25))
