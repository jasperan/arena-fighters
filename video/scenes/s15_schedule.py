import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *

X0, XW = -5.4, 10.8      # step axis: x of step 0, width for 1M steps
AY, UNIT = 0.5, 0.75     # axis baseline y (top mode), height of one cooldown tick
OFF = [0.0]              # vertical plot offset (0 = top mode, -0.7 = centred mode)
SHIFT = 0.7


def X(step):
    return X0 + XW * step / 1_000_000


def Y(v):
    return AY + OFF[0] + UNIT * v


def AYn():
    return AY + OFF[0]


def P(step, v):
    return np.array([X(step), Y(v), 0.0])


def poly(pts, color, width=5):
    m = VMobject(stroke_color=color, stroke_width=width, stroke_opacity=1.0)
    m.set_points_as_corners([P(s, v) for s, v in pts])
    return m


def at(b, t):
    d = t - b.elapsed()
    if d > 0.03:
        b.wait(d)


class S15_Schedule(NarratedScene):
    def swap_header(self, b, old, text, color=INK, run_time=0.5):
        new = T(text, 34, color).move_to([-6.4, 3.3, 0], aligned_edge=LEFT)
        return new, [FadeOut(old), FadeIn(new, shift=RIGHT * 0.15)]

    def construct(self):
        # ---------------------------------------------------------------- shared furniture
        axis = Line([X0 - 0.1, AY, 0], [X(1_000_000) + 0.4, AY, 0], stroke_color=MUTED, stroke_width=2.5)
        tick_defs = [(0, "0"), (100_000, "100K"), (300_000, "300K"), (500_000, "500K"), (1_000_000, "1M")]
        ticks = VGroup()
        tick_labels = {}
        for s, lab in tick_defs:
            tk = Line([X(s), AY - 0.07, 0], [X(s), AY + 0.07, 0], stroke_color=MUTED, stroke_width=2.5)
            tl = T(lab, SMALL, MUTED).move_to([X(s), AY - 0.35, 0])
            tick_labels[s] = tl
            ticks.add(VGroup(tk, tl))
        axis_title = T("training steps", SMALL, MUTED).move_to([X(1_000_000) + 0.4, AY - 0.8, 0], aligned_edge=RIGHT)
        plot_base = VGroup(axis, ticks, axis_title)

        cs = ValueTracker(0.0)

        def mk_cursor():
            x = X(cs.get_value())
            ln = Line([x, AYn(), 0], [x, Y(3) + 0.25, 0], stroke_color=INK, stroke_width=3)
            dot = Dot([x, AYn(), 0], radius=0.09, color=INK)
            return VGroup(ln, dot)

        cursor = always_redraw(mk_cursor)

        meter = still_meter(9.0, 0.0, "stand-still rate").move_to([-1.6, -2.5, 0])
        meter.title.shift(UP * 0.75)

        def meter_colour(m):
            hot = meter.tracker.get_value() > 0.9
            meter.fill_color_now = HOT if hot else PROJ
            m.set_color(HOT if hot else PROJ)

        meter.value.add_updater(meter_colour)
        meter.fill_color_now = PROJ

        trav = ValueTracker(0.0)
        trav_num = DecimalNumber(0.0, num_decimal_places=2, font_size=44, color=PROJ)
        trav_num.move_to([4.5, -2.45, 0])
        trav_num.add_updater(lambda m: m.set_value(trav.get_value()).set_color(
            HOT if meter.tracker.get_value() > 0.9 else PROJ).move_to([4.5, -2.45, 0]))
        trav_lab = T("travel per episode", SMALL, MUTED).move_to([5.0, -1.75, 0])
        trav_tiles = T("tiles", LABEL, MUTED).move_to([5.3, -2.5, 0], aligned_edge=LEFT)
        travel = VGroup(trav_lab, trav_num, trav_tiles)

        # ------------------------------------------------------------------ b01
        with self.beat("b01") as b:
            header = T("Cycle 18", 34, INK).move_to([-6.4, 3.3, 0], aligned_edge=LEFT)
            shots = VGroup(*[Circle(radius=0.17, stroke_color=A1, stroke_width=3, fill_color=A1, fill_opacity=0.9)
                             for _ in range(12)]).arrange(RIGHT, buff=0.3).move_to([0, 2.3, 0])
            shot_lab = T("incoming shots", SMALL, MUTED).next_to(shots, UP, buff=0.12)
            blocked = Chip("blocked shots 12/12 → 6/12", HOT, font_size=LABEL).move_to([0, 1.4, 0])
            b.play(FadeIn(header, shift=RIGHT * 0.15), Create(axis), run_time=1.0)
            b.play(LaggedStart(*[FadeIn(t, shift=UP * 0.1) for t in ticks], lag_ratio=0.2), run_time=1.0)
            at(b, b.at_word("refuses"))
            b.play(FadeIn(shot_lab, shift=UP * 0.1),
                   LaggedStart(*[FadeIn(s, scale=0.5) for s in shots], lag_ratio=0.12), run_time=1.6)
            at(b, b.at_word("blocked"))
            b.play(*[s.animate.set_fill(PROJ, 0.9).set_stroke(PROJ) for s in shots], run_time=0.4)
            b.wait_until("half")
            b.play(*[s.animate.set_fill(HOT, 0.9).set_stroke(HOT) for s in shots[6:]],
                   FadeIn(blocked, shift=UP * 0.15), run_time=0.5)
            at(b, b.at_word("instead"))
            b.play(Indicate(blocked.label, color=HILITE), run_time=0.9)
            at(b, b.at_word("hundred"))
            cs.set_value(100_000)
            b.play(FadeOut(VGroup(shots, shot_lab, blocked)), FadeIn(cursor),
                   Indicate(tick_labels[100_000], color=HILITE, scale_factor=1.25), run_time=0.8)
            b.wait_until("moved")
            b.play(FadeIn(meter, shift=UP * 0.2), run_time=0.4)
            b.play(meter.tracker.animate.set_value(0.699), run_time=1.4)
            at(b, b.at_word("six"))
            b.play(FadeIn(travel, shift=UP * 0.15), trav.animate.set_value(6.41), run_time=1.1)
            at(b, b.at_word("By") if False else b.at_word("million") - 0.5)
            b.play(cs.animate.set_value(1_000_000), meter.tracker.animate.set_value(1.0),
                   trav.animate.set_value(0.01), until="gone", rate_func=smooth)
            b.play(Indicate(meter.value, color=HOT, scale_factor=1.25), run_time=0.45)

        # ------------------------------------------------------------------ b02
        with self.beat("b02") as b:
            header2, hanims = self.swap_header(b, header, "Cycle 20")
            b.play(FadeOut(VGroup(meter, travel, cursor)), *hanims, plot_base.animate.shift(DOWN * SHIFT),
                   run_time=0.7)
            OFF[0] = -SHIFT
            cs.set_value(0)
            ylabs = VGroup(*[T(str(v), 24, MUTED).move_to([X0 - 0.4, Y(v), 0]) for v in range(4)])
            guides = VGroup(*[Line([X0, Y(v), 0], [X(1_000_000), Y(v), 0], stroke_color=FAINT, stroke_width=1,
                                   stroke_opacity=0.6) for v in (1, 2, 3)])
            yaxis = Line([X0, AYn(), 0], [X0, Y(3) + 0.25, 0], stroke_color=MUTED, stroke_width=2.5)
            ytitle = T("duck cooldown", SMALL, MUTED).move_to([-3.9, Y(3) + 0.4, 0], aligned_edge=LEFT)
            c20_a = poly([(0, 3), (300_000, 3)], HILITE)
            c20_b = poly([(300_000, 3), (300_000, 0)], HILITE)
            c20_c = poly([(300_000, 0), (1_000_000, 0)], HILITE)
            flags = Mono("--duck-cooldown 3 --duck-cooldown-until 300000", 24, INK).move_to([0, -2.3, 0])
            lab_p = T("pressure", LABEL, HILITE).move_to([(X(0) + X(300_000)) / 2, Y(1.5), 0])
            lab_f = T("freedom", LABEL, PROJ).move_to([(X(300_000) + X(1_000_000)) / 2, Y(1.5), 0])
            glow_p = Rectangle(width=X(300_000) - X(0), height=Y(3) - AYn(), stroke_width=0, fill_color=HILITE,
                               fill_opacity=0.1).move_to([(X(0) + X(300_000)) / 2, (AYn() + Y(3)) / 2, 0])
            glow_f = Rectangle(width=X(1_000_000) - X(300_000), height=Y(3) - AYn(), stroke_width=0,
                               fill_color=PROJ, fill_opacity=0.16).move_to(
                [(X(300_000) + X(1_000_000)) / 2, (AYn() + Y(3)) / 2, 0])
            b.play(Create(yaxis), FadeIn(ylabs, shift=RIGHT * 0.1), FadeIn(guides), FadeIn(ytitle, shift=UP * 0.1),
                   run_time=1.2)
            b.wait_until("schedule")
            b.play(Create(c20_a, rate_func=linear), until="release")
            b.play(Create(c20_b), Flash(P(300_000, 1.5), color=HILITE, flash_radius=0.5), FadeIn(flags, shift=UP * 0.15),
                   run_time=0.5)
            at(b, 6.0)
            b.play(Create(c20_c, rate_func=linear), run_time=max(0.5, b.mark("freedom") - 6.0 - 0.05))
            # pressure label comes in on its word, in the gap while the line draws
            b.wait_until("freedom")
            b.play(FadeIn(glow_f), FadeIn(lab_f, shift=UP * 0.1), FadeIn(glow_p), FadeIn(lab_p, shift=UP * 0.1),
                   run_time=0.7)

        # ------------------------------------------------------------------ b03
        with self.beat("b03") as b:
            def bar_row(label, y, color):
                v = ValueTracker(0.0)
                lab = T(label, 28, color).move_to([-6.4, y, 0], aligned_edge=LEFT)
                left = -4.7

                def mk():
                    wd = max(0.001, v.get_value() * 7.0)
                    r = Rectangle(width=wd, height=0.45, stroke_width=0, fill_color=color,
                                  fill_opacity=0.9 if v.get_value() > 0.0005 else 0.0)
                    return r.move_to([left + wd / 2, y, 0])
                bar = always_redraw(mk)
                n = DecimalNumber(0.0, num_decimal_places=3, font_size=28, color=color)
                n.add_updater(lambda m: m.set_value(v.get_value()).next_to(bar, RIGHT, buff=0.2))
                return v, lab, bar, n

            v9, lab9, bar9, n9 = bar_row("cycle 9", -1.2, MUTED)
            v20, lab20, bar20, n20 = bar_row("cycle 20", -2.05, PROJ)
            rank_title = T("rank score", SMALL, MUTED).move_to([-4.7, -0.65, 0], aligned_edge=LEFT)
            gate = Chip("rank_gate: passed", PROJ, font_size=26).move_to([-2.3, -2.95, 0])
            lose = Chip("vs rusher: loses", HOT, font_size=26).move_to([2.6, -2.95, 0])

            b.play(FadeOut(VGroup(flags, glow_f, glow_p, lab_f, lab_p)), VGroup(plot_base, ylabs, guides, yaxis, ytitle, c20_a, c20_b, c20_c).animate.shift(UP * SHIFT),
                   run_time=0.6)
            OFF[0] = 0.0
            meter.tracker.set_value(0)
            trav.set_value(0)
            cs.set_value(0)
            b.play(FadeIn(meter, shift=UP * 0.2), FadeIn(travel, shift=UP * 0.2), FadeIn(cursor), run_time=0.7)
            b.wait_until("repo")
            b.play(cs.animate.set_value(1_000_000), meter.tracker.animate.set_value(0.691),
                   trav.animate.set_value(7.73), until="s691", rate_func=smooth)
            b.play(Indicate(meter.value, color=PROJ, scale_factor=1.25), run_time=0.7)
            at(b, b.at_word("eight"))
            b.play(Indicate(trav_num, color=HILITE, scale_factor=1.2), run_time=0.8)
            at(b, b.at_word("Its") - 0.1)
            b.play(FadeOut(VGroup(meter, travel, cursor)), run_time=0.5)
            self.add(bar9, n9, bar20, n20)
            b.play(FadeIn(lab9, shift=RIGHT * 0.1), FadeIn(rank_title), run_time=0.4)
            at(b, b.at_word("from"))
            b.play(FadeIn(n9), v9.animate.set_value(0.938), run_time=1.5)
            b.wait_until("rank")
            b.play(FadeIn(lab20, shift=RIGHT * 0.1), FadeIn(n20), v20.animate.set_value(0.979), run_time=1.2)
            at(b, b.at_word("gate") - 0.2)
            b.play(FadeIn(gate, shift=LEFT * 0.2), run_time=0.5)
            b.wait_until("rusher")
            b.play(FadeIn(lose, shift=LEFT * 0.2), run_time=0.4)

        # ------------------------------------------------------------------ b04
        with self.beat("b04") as b:
            header3, hanims = self.swap_header(b, header2, "Cycle 21")
            c21_a = poly([(0, 3), (500_000, 3)], MUTED)
            c21_b = poly([(500_000, 3), (500_000, 0)], MUTED)
            c21_c = poly([(500_000, 0), (1_000_000, 0)], MUTED)
            lab20_f = T("cycle 20", SMALL, MUTED).move_to([X(400_000), Y(1.0), 0])
            lab21 = T("cycle 21", SMALL, MUTED).move_to([X(500_000) + 1.0, Y(1.0), 0])
            flags53 = Chip("53 stand-still flags", HOT, font_size=26).move_to([3.3, 2.0, 0])
            b.play(FadeOut(VGroup(lab9, rank_title, n9, bar9, lab20, n20, bar20, gate, lose)), *hanims, run_time=0.6)
            b.wait_until("five")
            b.play(c20_a.animate.set_color(FAINT), c20_b.animate.set_color(FAINT), c20_c.animate.set_color(FAINT),
                   Create(c21_a, rate_func=linear), run_time=1.2)
            b.play(Create(c21_b), run_time=0.4)
            b.play(Create(c21_c, rate_func=linear), FadeIn(lab20_f), FadeIn(lab21), run_time=1.0)
            b.wait_until("lost")
            meter.tracker.set_value(0)
            b.play(FadeIn(meter, shift=UP * 0.2), run_time=0.4)
            b.play(meter.tracker.animate.set_value(0.994), run_time=1.2)
            at(b, b.at_word("fifty-three"))
            b.play(FadeIn(flags53, shift=UP * 0.15), run_time=0.5)
            b.play(Indicate(flags53.label, color=HILITE), run_time=0.8)
            b.wait_until("staged")
            header4, hanims = self.swap_header(b, header3, "Cycle 22")
            b.play(FadeOut(VGroup(meter, flags53, c21_a, c21_b, c21_c, lab20_f, lab21)),
                   FadeOut(VGroup(c20_a, c20_b, c20_c)), *hanims,
                   VGroup(plot_base, ylabs, guides, yaxis, ytitle).animate.shift(DOWN * SHIFT),
                   run_time=0.6)
            OFF[0] = -SHIFT
            q_box = DashedVMobject(Rectangle(width=1.6, height=1.3, stroke_color=FAINT, stroke_width=4),
                                   num_dashes=28)
            q_mark = T("?", 64, MUTED).move_to(ORIGIN)
            q_cap = T("cycle 22 · result not logged", 26, MUTED)
            q = VGroup(q_box, q_mark).move_to([0, -2.0, 0])
            q_cap.next_to(q, DOWN, buff=0.25)
            stair = [poly([(0, 3), (200_000, 3)], HILITE), poly([(200_000, 3), (200_000, 2), (350_000, 2)], HILITE),
                     poly([(350_000, 2), (350_000, 1), (500_000, 1)], HILITE),
                     poly([(500_000, 1), (500_000, 0), (1_000_000, 0)], HILITE)]
            b.play(Create(stair[0], rate_func=linear), run_time=max(0.5, b.at_word("two") - b.elapsed() - 0.5))
            at(b, b.at_word("two") - 0.05)
            b.play(Create(stair[1], rate_func=linear), run_time=0.5)
            at(b, b.at_word("one") - 0.05)
            b.play(Create(stair[2], rate_func=linear), run_time=0.45)
            at(b, b.at_word("zero") - 0.05)
            b.play(Create(stair[3], rate_func=linear), run_time=0.8)
            b.wait_until("open")
            b.play(FadeIn(q, shift=UP * 0.1), FadeIn(q_cap, shift=UP * 0.1), run_time=0.6)
        self.silence(1.4)
        self.play(FadeOut(*self.mobjects), run_time=0.9)
