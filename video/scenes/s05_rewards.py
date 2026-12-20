import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *


def at(b, t):
    """Hold until absolute beat offset t (seconds from beat start)."""
    d = t - b.elapsed()
    if d > 0.03:
        b.wait(d)


class S05_Rewards(NarratedScene):
    def construct(self):
        # ------------------------------------------------------------------ table geometry
        terms = list(REWARDS["default"].keys())
        rows = [[k, REWARDS["default"][k], REWARDS["anti_stall"][k]] for k in terms]
        CW = [3.7, 2.2, 2.5]
        B = RowTable(["term", "default", "anti_stall"], rows, col_widths=CW, font_size=28)
        B.move_to([0, 0.95, 0])
        RH, W, H = B.row_h, sum(CW), B.frame.height
        xl, yt = B.frame.get_left()[0], B.frame.get_top()[1]

        def make_panel(x0, x1, color):
            pan = Rectangle(width=x1 - x0, height=H, stroke_color=color, stroke_width=2.5,
                            fill_color=PANEL, fill_opacity=0.1).move_to([(x0 + x1) / 2, yt - H / 2, 0])
            rules = VGroup(Line([x0, yt - RH, 0], [x1, yt - RH, 0], stroke_color=color, stroke_width=2))
            for i in range(1, len(rows)):
                rules.add(Line([x0, yt - RH * (i + 1), 0], [x1, yt - RH * (i + 1), 0], stroke_color=FAINT,
                               stroke_width=1))
            return pan, rules

        xa1 = xl + CW[0] + CW[1]
        panA, rulesA = make_panel(xl, xa1, ROW)
        panB, rulesB = make_panel(xa1, xl + W, PROJ)
        vrule = Line([xl + CW[0], yt, 0], [xl + CW[0], yt - H, 0], stroke_color=FAINT, stroke_width=1)

        hdr_term, hdr_def, hdr_anti = B.header_cell(0), B.header_cell(1), B.header_cell(2)
        hdr_def.set_color(MUTED)
        hdr_anti.set_color(PROJ)
        term_c = [B.cell(r, 0) for r in range(len(rows))]
        def_c = [B.cell(r, 1) for r in range(len(rows))]
        anti_c = [B.cell(r, 2) for r in range(len(rows))]
        def_cols = [PROJ, HOT, HOT, INK, HOT]
        anti_cols = [PROJ, HOT, HOT, HOT, HOT]
        for r in range(len(rows)):
            def_c[r].set_color(def_cols[r])
            anti_c[r].set_color(anti_cols[r])
        A_parts = [panA, rulesA, vrule, hdr_term, hdr_def] + term_c + def_c
        d = CW[2] / 2
        for m in A_parts:                     # before the anti_stall column arrives the table is centred on 2 columns
            m.shift(RIGHT * d)

        def row_rect(r):
            rect = Rectangle(width=panA.width - 0.06, height=RH - 0.04, stroke_color=HILITE, stroke_width=3,
                             fill_color=HILITE, fill_opacity=0.12)
            return rect.move_to([panA.get_center()[0], yt - RH * (r + 1.5), 0])

        # ------------------------------------------------------------------ b01: default preset
        cap_hit = T("hit:", 26, MUTED)
        cap_att = T("attacker", 26, MUTED)
        cap_plus = T("+", 32, PROJ, weight=BOLD)
        cap_vic = T("victim", 26, MUTED)
        cap_minus = T("−", 32, HOT, weight=BOLD)
        cap = VGroup(cap_hit, cap_att, cap_plus, cap_vic, cap_minus).arrange(RIGHT, buff=0.18)
        cap.move_to([0, -2.0, 0])
        cap_hit.move_to(cap_hit.get_center())

        with self.beat("b01") as b:
            b.play(FadeIn(panA), FadeIn(vrule), Create(rulesA), FadeIn(hdr_term), FadeIn(hdr_def),
                   LaggedStart(*[FadeIn(c, shift=RIGHT * 0.2) for c in term_c], lag_ratio=0.2), run_time=1.6)
            b.wait_until("default")
            b.play(hdr_def.animate.set_color(ROW), run_time=0.3)
            b.play(Indicate(hdr_def, color=HILITE), run_time=0.6)
            b.wait_until("win")
            b.play(FadeIn(def_c[0], shift=UP * 0.15), run_time=0.3)
            b.play(Indicate(def_c[0], color=HILITE), run_time=0.6)
            at(b, 5.57)
            b.play(FadeIn(def_c[1], shift=UP * 0.15), run_time=0.3)
            b.play(Indicate(def_c[1], color=HILITE), run_time=0.6)
            b.wait_until("draw")
            b.play(FadeIn(def_c[2], shift=UP * 0.15), FadeIn(def_c[3], shift=UP * 0.15), run_time=0.3)
            b.play(Indicate(def_c[2], color=HILITE), run_time=0.7)
            at(b, 8.08)
            b.play(FadeIn(cap_hit, shift=UP * 0.15), FadeIn(cap_att, shift=UP * 0.15), run_time=0.5)
            at(b, 9.32)
            b.play(GrowFromCenter(cap_plus), run_time=0.4)
            at(b, 10.75)
            b.play(FadeIn(cap_vic, shift=UP * 0.15), run_time=0.4)
            at(b, 11.4)
            b.play(GrowFromCenter(cap_minus), run_time=0.4)

        # ------------------------------------------------------------------ b02: terminal signal and the idle cost
        cap2 = T("a hit is also a knockout", 26, MUTED).move_to([0, -2.0, 0])
        BAR_L, SC, BAR_Y = -4.2, 0.8, -2.65
        cost_tr = ValueTracker(0.0)
        track = Rectangle(width=10 * SC, height=0.3, stroke_color=FAINT, stroke_width=1.5)
        track.move_to([BAR_L + 5 * SC, BAR_Y, 0])
        bar = always_redraw(lambda: Rectangle(width=max(cost_tr.get_value() * SC, 1e-3), height=0.3,
                                              stroke_width=0, fill_color=HOT, fill_opacity=0.95)
                            .move_to([BAR_L, BAR_Y, 0], aligned_edge=LEFT))

        def value_label():
            v = int(round(cost_tr.get_value()))
            m = T(f"−{v}", 36, HOT if v > 1 else MUTED, weight=BOLD)
            m.set_opacity(min(1.0, cost_tr.get_value()))
            return m.next_to([BAR_L + cost_tr.get_value() * SC, BAR_Y, 0], RIGHT, buff=0.25)
        val = always_redraw(value_label)
        cost_lbl = T("silent 500-tick timeout", 28, MUTED).move_to([BAR_L, BAR_Y + 0.55, 0], aligned_edge=LEFT)

        tick_tr = ValueTracker(0)
        tick_word = T("tick", 36, MUTED).move_to([-0.6, -2.3, 0])
        tick_num = Integer(0, font_size=40, color=INK)
        tick_num.add_updater(lambda m: m.set_value(int(round(tick_tr.get_value()))).next_to(tick_word, RIGHT, buff=0.25))
        tick_num.next_to(tick_word, RIGHT, buff=0.25)

        with self.beat("b02") as b:
            b.play(FadeOut(cap, shift=DOWN * 0.1), run_time=0.3)
            b.play(FadeIn(cap2, shift=UP * 0.15), run_time=0.5)
            b.wait_until("terminal")
            r0, r1 = row_rect(0), row_rect(1)
            b.play(FadeOut(cap2), FadeIn(r0), FadeIn(r1), Indicate(def_c[0], color=HILITE),
                   Indicate(def_c[1], color=HILITE), run_time=0.6)
            b.play(FadeOut(r0), FadeOut(r1), run_time=0.5)
            at(b, 4.48)
            b.play(Indicate(term_c[4], color=HILITE), run_time=0.7)
            b.wait_until("idle")
            b.play(FadeIn(def_c[4], shift=UP * 0.15), run_time=0.3)
            b.play(Indicate(def_c[4], color=HILITE), run_time=0.6)
            at(b, 7.68)
            b.play(FadeIn(tick_word, shift=UP * 0.15), FadeIn(tick_num, shift=UP * 0.15), run_time=0.4)
            b.play(tick_tr.animate(rate_func=linear).set_value(500), run_time=2.5)
            at(b, 10.25)
            b.play(FadeOut(tick_word), FadeOut(tick_num), run_time=0.3)
            tick_num.clear_updaters()
            b.wait_until("one")
            self.add(bar, val)
            b.play(FadeIn(track), FadeIn(cost_lbl, shift=UP * 0.15), cost_tr.animate.set_value(1.0), run_time=0.6)

        # ------------------------------------------------------------------ b03: anti_stall
        with self.beat("b03") as b:
            shifts = [m.animate.shift(LEFT * d) for m in A_parts]
            b.play(*shifts, FadeIn(panB, shift=LEFT * d), FadeIn(rulesB, shift=LEFT * d),
                   FadeIn(hdr_anti, shift=LEFT * d), run_time=0.9)
            at(b, 1.77)
            b.play(Indicate(hdr_anti, color=HILITE), run_time=0.7)
            at(b, 2.56)
            b.play(FadeIn(anti_c[0], shift=UP * 0.15), run_time=0.5)
            at(b, 3.07)
            b.play(FadeIn(anti_c[1], shift=UP * 0.15), run_time=0.5)
            at(b, 4.72)
            b.play(FadeIn(anti_c[2], shift=UP * 0.15), run_time=0.3)
            b.play(Indicate(anti_c[2], color=HILITE), run_time=0.6)
            b.wait_until("extra")
            b.play(FadeIn(anti_c[3], shift=UP * 0.15), run_time=0.4)
            b.play(Indicate(anti_c[3], color=HILITE, scale_factor=1.3), run_time=0.8)
            at(b, 8.2)
            b.play(FadeIn(anti_c[4], shift=UP * 0.15), run_time=0.5)
            at(b, 9.13)
            b.play(Indicate(cost_lbl, color=HILITE), run_time=0.7)
            b.wait_until("ten")
            b.play(cost_tr.animate(rate_func=smooth).set_value(10), run_time=1.1)

        # ------------------------------------------------------------------ b04: the double-KO bug
        f0 = fighter(A0, 1, 1.1).move_to([-2.4, 2.4, 0])
        f1 = fighter(A1, -1, 1.1).move_to([2.4, 2.4, 0])
        ko = T("double KO", 40, HOT, weight=BOLD).move_to([0, 2.4, 0])
        AX, SC2 = 0.0, 0.38
        y0, y1 = 0.85, -0.25
        ra, rb = ValueTracker(-9.5), ValueTracker(10.5)
        grow = ValueTracker(0.0)          # 0 -> 1 reveals the bars

        def bar_mob(tr, y, color):
            def f():
                v = tr.get_value() * grow.get_value()
                w = max(abs(v) * SC2, 1e-3)
                return Rectangle(width=w, height=0.65, stroke_width=0, fill_color=color, fill_opacity=0.95).move_to(
                    [AX + (SC2 * v) / 2, y, 0])
            return always_redraw(f)

        def num_mob(tr, y, col):
            def f():
                v = tr.get_value()
                s = f"{v:+.1f}".replace("-", "−")
                m = T(s, 34, col, weight=BOLD)
                x_end = AX + SC2 * v * grow.get_value()
                m.next_to([x_end, y, 0], LEFT if v < 0 else RIGHT, buff=0.25)
                m.set_opacity(min(1.0, grow.get_value() * 2))
                return m
            return always_redraw(f)

        bar_a, bar_b = bar_mob(ra, y0, A0), bar_mob(rb, y1, A1)
        num_a, num_b = num_mob(ra, y0, HOT), num_mob(rb, y1, PROJ)
        axis = Line([AX, y0 + 0.6, 0], [AX, y1 - 0.6, 0], stroke_color=FAINT, stroke_width=2)
        name_a = T("agent_0", 28, A0).move_to([-6.5, y0, 0], aligned_edge=LEFT)
        name_b = T("agent_1", 28, A1).move_to([-6.5, y1, 0], aligned_edge=LEFT)

        GY = -1.3
        gap_alpha = ValueTracker(0.0)

        def gap_mob():
            xa, xb = AX + SC2 * ra.get_value(), AX + SC2 * rb.get_value()
            col = HOT if abs(rb.get_value() - ra.get_value()) > 0.5 else PROJ
            g = VGroup(Line([xa, GY, 0], [xb, GY, 0], stroke_color=col, stroke_width=4),
                       Line([xa, GY - 0.12, 0], [xa, GY + 0.12, 0], stroke_color=col, stroke_width=4),
                       Line([xb, GY - 0.12, 0], [xb, GY + 0.12, 0], stroke_color=col, stroke_width=4))
            g.set_stroke(opacity=gap_alpha.get_value())
            return g
        gap = always_redraw(gap_mob)
        gap_lbl = T("gap +20.0", 40, HOT, weight=BOLD).move_to([0.2, GY - 0.7, 0])
        gap_ok = T("gap 0.000", 40, PROJ, weight=BOLD).move_to([0.2, GY - 0.7, 0])
        ok_mark = check_mark(0.45).next_to(gap_ok, RIGHT, buff=0.3)

        with self.beat("b04") as b:
            bar.clear_updaters()
            val.clear_updaters()
            b.play(FadeOut(*self.mobjects), run_time=0.7)
            b.play(FadeIn(f0, shift=RIGHT * 0.3), FadeIn(f1, shift=LEFT * 0.3), run_time=0.8)
            at(b, 2.25)
            b.play(f0.body.animate.set_fill(HOT), f1.body.animate.set_fill(HOT),
                   Flash(f0, color=HOT, flash_radius=0.7), Flash(f1, color=HOT, flash_radius=0.7),
                   FadeIn(ko, scale=0.8), run_time=0.7)
            b.wait_until("winner")
            self.add(bar_a, bar_b, num_a, num_b, gap)
            b.play(FadeIn(axis), FadeIn(name_a, shift=RIGHT * 0.2), FadeIn(name_b, shift=RIGHT * 0.2), FadeIn(gap_lbl, shift=UP * 0.15),
                   grow.animate(rate_func=smooth).set_value(1.0), gap_alpha.animate.set_value(1.0), run_time=1.0)
            at(b, 6.18)
            b.play(Indicate(gap_lbl, color=HILITE), run_time=0.8)
            b.wait_until("symmetric")
            b.play(FadeOut(gap_lbl, shift=DOWN * 0.1), gap_alpha.animate.set_value(0.0), ra.animate.set_value(-1.0), rb.animate.set_value(-1.0),
                   run_time=0.6)
            b.play(FadeIn(gap_ok, shift=UP * 0.15), Create(ok_mark), run_time=0.5)
        self.silence(0.9)
        for m in (bar_a, bar_b, num_a, num_b, gap):
            m.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.8)
