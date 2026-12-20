import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *


def bez_arrow(s, c1, c2, e, color, width=5):
    path = CubicBezier(s, c1, c2, e, stroke_color=color, stroke_width=width)
    tip = ArrowTriangleFilledTip(color=color, length=0.28)
    tip.rotate(angle_of_vector(e - c2))
    tip.shift(e - tip.get_end())
    return VGroup(path, tip)


def at(b, t):
    """Hold until t seconds after the beat start (no-op if already past)."""
    d = t - b.elapsed()
    if d > 0.04:
        b.wait(d)


def atw(b, word, n=1, off=0.0):
    at(b, b.at_word(word, n) + off)


def mono_chip(text, color, size=26, text_color=None):
    lab = Mono(text, size, text_color or color)
    box = RoundedRectangle(corner_radius=0.22, width=lab.width + 0.55, height=0.62, stroke_color=color,
                           stroke_width=2.5, fill_color=color, fill_opacity=0.1)
    lab.move_to(box)
    lab.set_z_index(box.z_index + 2)
    g = VGroup(box, lab)
    g.box, g.lab = box, lab
    return g


# illustrative policy logits for the 9 actions (idle … melee); peaked at "shoot"
LOGITS = np.array([0.2, 0.3, 0.3, 0.1, -0.4, 2.4, 0.6, 0.5, 0.7])


def probs(mix):
    z = np.exp(LOGITS / (1.0 + 3.0 * mix))
    return z / z.sum()


class S08_PPO(NarratedScene):
    def construct(self):
        # ------------------------------------------------------------------ b01: rollout -> minibatches -> epochs
        title = T("PPO", TITLE, INK).move_to([0, 2.7, 0])
        sub = Mono("proximal policy optimization", 26, MUTED).move_to([0, 1.95, 0])

        N, W, H = 8, 1.375, 0.75
        steps = ValueTracker(0)
        outlines = VGroup(*[Rectangle(width=W, height=H, stroke_color=ROW, stroke_width=2.5,
                                      fill_color=BLACK, fill_opacity=0) for _ in range(N)])
        outlines.arrange(RIGHT, buff=0).move_to([0, 0.3, 0])

        def make_fill(i):
            def f():
                v = steps.get_value()
                frac = min(1.0, max(0.0, (v - i * 256) / 256))
                o = outlines[i]
                if frac < 0.004:
                    return Rectangle(width=0.001, height=0.001, stroke_width=0, fill_opacity=0).move_to(o.get_left())
                r = Rectangle(width=W * frac, height=H, stroke_width=0, fill_color=ROW, fill_opacity=0.55)
                r.move_to(o.get_left() + RIGHT * W * frac / 2)
                return r
            return f

        fills = VGroup(*[always_redraw(make_fill(i)) for i in range(N)])

        cnt_anchor = np.array([0.15, 1.35, 0])
        num = DecimalNumber(0, num_decimal_places=0, font_size=56, color=ROW)
        num.add_updater(lambda m: m.set_value(steps.get_value()).move_to(cnt_anchor, aligned_edge=LEFT))
        num.move_to(cnt_anchor, aligned_edge=LEFT)
        cnt_lab = T("steps played", 34, MUTED).next_to(num, LEFT, buff=0.3)
        cnt_lab.add_updater(lambda m: m.next_to(num, LEFT, buff=0.3))

        mb_lab = T("8 minibatches of 256", 38, INK).move_to([0, 1.35, 0])
        seg_labs = VGroup(*[T("256", 28, ROW).move_to(outlines[i]) for i in range(N)])
        offs = [(i - 3.5) * 0.14 for i in range(N)]
        for i in range(N):
            seg_labs[i].shift(RIGHT * offs[i])

        s_pt, e_pt = np.array([5.0, -0.2, 0]), np.array([-5.0, -0.2, 0])
        loop = bez_arrow(s_pt, s_pt + DOWN * 2.2, e_pt + DOWN * 2.2, e_pt, GRAPH)
        epochs = T("×4 epochs", 40, HILITE).move_to([0, -1.2, 0])

        with self.beat("b01") as b:
            self.play(Write(title), run_time=0.8)
            atw(b, "proximal")
            self.play(FadeIn(sub, shift=UP * 0.15), run_time=0.7)
            at(b, 2.4)
            self.play(Create(outlines), run_time=1.0)
            at(b, 3.5)
            self.play(FadeIn(num), FadeIn(cnt_lab, shift=RIGHT * 0.15), run_time=0.5)
            self.add(fills)
            b.wait_until("roll")
            self.play(steps.animate(rate_func=linear).set_value(2048), run_time=2.7)
            self.play(Indicate(num, color=HILITE), run_time=0.5)
            b.wait_until("mini")
            num.clear_updaters(); cnt_lab.clear_updaters()
            self.play(*[outlines[i].animate.shift(RIGHT * offs[i]) for i in range(N)],
                      FadeOut(num), FadeOut(cnt_lab), FadeIn(mb_lab, shift=UP * 0.15), run_time=0.8)
            self.play(LaggedStart(*[FadeIn(s) for s in seg_labs], lag_ratio=0.12), run_time=1.0)
            b.wait_until("four")
            self.play(Create(loop), run_time=0.8)
            self.play(FadeIn(epochs, shift=UP * 0.15), run_time=0.5)
            self.play(Indicate(epochs, color=HILITE), run_time=0.6)

        # ------------------------------------------------------------------ b02: advantage, gamma, lambda
        tgt_title = title.copy().scale(0.5).move_to([-6.5, 3.55, 0], aligned_edge=UL)
        tgt_sub = sub.copy().scale(0.75).next_to(tgt_title, DOWN, buff=0.1, aligned_edge=LEFT)

        strip = VGroup(*[Square(0.5, stroke_color=ROW, stroke_width=2.5, fill_color=ROW, fill_opacity=0.15)
                         for _ in range(10)]).arrange(RIGHT, buff=0.2).move_to([0, 2.15, 0])
        cursor = Square(0.62, stroke_color=HILITE, stroke_width=4).move_to(strip[0])
        t_lab = Tx("t", size=30, color=HILITE).next_to(strip[3], DOWN, buff=0.15)

        f1 = Tx(r"\delta_t", "=", "r_t", "+", r"\gamma", "V(s_{t+1})", "-", "V(s_t)", size=54).move_to([0, 0.75, 0])
        br_a = Brace(VGroup(f1[2], f1[3], f1[4], f1[5]), DOWN, buff=0.12, color=ROW)
        br_a_t = T("what happened", 26, ROW).next_to(br_a, DOWN, buff=0.1)
        br_b = Brace(f1[7], DOWN, buff=0.12, color=ROW)
        br_b_t = T("what the value head expected", 26, ROW).next_to(br_b, DOWN, buff=0.1)
        br_b_t.shift(RIGHT * 0.9)

        g_tx = Tx(r"\gamma = 0.99", size=58).move_to([-3.1, -1.8, 0])
        g_cap = T("discount future rewards", 26, MUTED).next_to(g_tx, DOWN, buff=0.2)
        l_tx = Tx(r"\lambda = 0.95", size=58).move_to([3.1, -1.8, 0])
        l_cap = T("smooth the estimate", 26, MUTED).next_to(l_tx, DOWN, buff=0.2)
        gae = Tx(r"\hat A_t", "=", r"\sum_{l \ge 0}", "(", r"\gamma", r"\lambda", ")^l", r"\,\delta_{t+l}",
                 size=50).move_to([0, -0.5, 0])

        with self.beat("b02") as b:
            self.play(FadeOut(outlines), FadeOut(fills), FadeOut(mb_lab), FadeOut(seg_labs), FadeOut(loop),
                      FadeOut(epochs),
                      Transform(title, tgt_title), Transform(sub, tgt_sub),
                      FadeIn(strip, lag_ratio=0.1), run_time=0.8)
            self.add(cursor)
            self.play(cursor.animate.move_to(strip[3]), FadeIn(t_lab, shift=UP * 0.1), run_time=0.5)
            b.wait_until("adv")
            self.play(Write(f1), run_time=1.0)
            atw(b, "better", off=-0.1)
            self.play(Create(br_a), FadeIn(br_a_t, shift=UP * 0.1), run_time=0.7)
            atw(b, "expected?", off=-0.2)
            self.play(Create(br_b), FadeIn(br_b_t, shift=UP * 0.1), run_time=0.7)
            at(b, b.at_word("Future") + 0.1)
            self.play(FadeOut(br_a), FadeOut(br_a_t), FadeOut(br_b), FadeOut(br_b_t),
                      Indicate(f1[5], color=HILITE), run_time=0.8)
            atw(b, "discounted")
            self.play(Indicate(f1[4], color=HILITE), run_time=0.6)
            b.wait_until("gamma")
            self.play(Write(g_tx), FadeIn(g_cap, shift=UP * 0.1), run_time=0.8)
            self.play(Indicate(g_tx, color=HILITE), run_time=0.5)
            atw(b, "smoothed", off=-0.3)
            self.play(Write(gae), run_time=1.0)
            b.wait_until("lambda")
            self.play(Write(l_tx), FadeIn(l_cap, shift=UP * 0.1), Indicate(gae[5], color=HILITE), run_time=0.8)
            self.play(Indicate(l_tx, color=HILITE), run_time=0.5)

        # ------------------------------------------------------------------ b03: clipped objective
        axes = Axes(x_range=[0, 2, 0.5], y_range=[0, 2, 0.5], x_length=7.0, y_length=4.0,
                    axis_config={"color": MUTED, "stroke_width": 2.5, "include_numbers": True, "font_size": 36,
                                 "include_tip": False,
                                 "decimal_number_config": {"num_decimal_places": 1}}
                    ).move_to([-1.3, -0.15, 0])
        x_lab = Tx(r"r = \pi_{\text{new}} / \pi_{\text{old}}", size=34).next_to(axes, DOWN, buff=0.2)
        y_lab = T("objective", 26, MUTED).next_to(axes.c2p(0, 2), UP, buff=0.12).shift(RIGHT * 0.5)
        a_pos = VGroup(Tx(r"A > 0", size=44), T("better than expected", 26, MUTED))
        a_pos.arrange(DOWN, buff=0.15).move_to([4.6, 0.1, 0])
        unclipped = axes.plot(lambda r: r, x_range=[0, 2], color=ROW, stroke_width=5)
        un_lab = Tx(r"r\,A", size=40, color=ROW).move_to(axes.c2p(1.62, 1.95))
        cx0, cx1 = axes.c2p(0.8, 0), axes.c2p(1.2, 0)
        band = Rectangle(width=cx1[0] - cx0[0], height=axes.y_length, stroke_width=0, fill_color=HILITE,
                         fill_opacity=0.16).move_to(axes.c2p(1.0, 1.0))
        edges = VGroup(*[DashedLine(axes.c2p(x, 0), axes.c2p(x, 2), stroke_color=HILITE, stroke_width=2.5,
                                    dash_length=0.12) for x in (0.8, 1.2)])
        band_labs = VGroup(T("0.8", 26, HILITE).next_to(edges[0], RIGHT, buff=0.08).align_to(edges[0], UP).shift(DOWN * 0.1),
                           T("1.2", 26, HILITE).next_to(edges[1], LEFT, buff=0.08).align_to(edges[1], UP).shift(DOWN * 0.1))
        band_cap = T("clip range", 28, HILITE).next_to(axes.c2p(1.0, 2.0), UP, buff=0.12)
        clipped = axes.plot(lambda r: min(r, 1.2), x_range=[0, 2], color=GRAPH, stroke_width=7)
        cl_lab = T("clipped", 30, GRAPH).move_to(axes.c2p(1.72, 0.95))
        lr = Tx(r"\text{lr} = 3 \times 10^{-4}", size=44).move_to([4.4, 2.75, 0])

        with self.beat("b03") as b:
            self.play(FadeOut(strip), FadeOut(cursor), FadeOut(t_lab), FadeOut(f1), FadeOut(g_tx), FadeOut(g_cap),
                      FadeOut(l_tx), FadeOut(l_cap), FadeOut(gae), run_time=0.6)
            self.play(Create(axes), run_time=1.0)
            self.play(FadeIn(x_lab, shift=UP * 0.1), FadeIn(y_lab), run_time=0.6)
            self.play(FadeIn(a_pos, shift=LEFT * 0.2), Create(unclipped), FadeIn(un_lab), run_time=1.0)
            b.wait_until("clip")
            self.play(FadeIn(band), Create(edges), FadeIn(band_labs), FadeIn(band_cap, shift=UP * 0.1),
                      run_time=0.7)
            self.play(Create(clipped), unclipped.animate.set_stroke(opacity=0.3), run_time=1.0)
            self.play(FadeIn(cl_lab, shift=UP * 0.1), run_time=0.5)
            self.play(Indicate(band_cap, color=HILITE), run_time=0.6)
            at(b, b.mark("lr") - 0.15)
            self.play(Write(lr), run_time=0.9)

        # ------------------------------------------------------------------ b04: entropy bonus
        mix = ValueTracker(0)
        grow = ValueTracker(0)
        BASE_Y, MAXH, PITCH = -0.9, 2.3, 1.2
        p0max = probs(0).max()
        xs = [(i - 4) * PITCH for i in range(9)]

        def make_bar(i):
            def f():
                h = max(0.001, MAXH * probs(mix.get_value())[i] / p0max * grow.get_value())
                return Rectangle(width=0.8, height=h, stroke_color=GRAPH, stroke_width=2,
                                 fill_color=GRAPH, fill_opacity=0.75).move_to([xs[i], BASE_Y, 0], aligned_edge=DOWN)
            return f

        bars = VGroup(*[always_redraw(make_bar(i)) for i in range(9)])
        act_labs = VGroup(*[Mono(ACTIONS[i].replace(" ", ""), 20, MUTED).move_to([xs[i], BASE_Y - 0.3, 0]) for i in range(9)])
        bars_cap = T("policy: probability of each of the 9 actions", 26, MUTED).move_to([0, -1.85, 0])

        SX0, SX1, SY = -0.6, 3.4, 2.3
        track = Line([SX0, SY, 0], [SX1, SY, 0], stroke_color=FAINT, stroke_width=5)
        knob_dot = Dot(radius=0.14, color=GRAPH)
        sl = ValueTracker(0)
        knob_dot.add_updater(lambda m: m.move_to([SX0 + (SX1 - SX0) * sl.get_value(), SY, 0]))
        knob_dot.move_to([SX0, SY, 0])
        sl_name = Mono("ent_coef", 26, GRAPH).move_to([SX0 - 1.4, SY, 0])
        readout = DecimalNumber(0, num_decimal_places=3, font_size=34, color=GRAPH)
        readout.add_updater(lambda m: m.set_value(0.01 * sl.get_value()).move_to([SX1 + 1.0, SY, 0], aligned_edge=LEFT))
        readout.move_to([SX1 + 1.0, SY, 0], aligned_edge=LEFT)
        mix.add_updater(lambda m: m.set_value(sl.get_value()))

        chip_a = mono_chip("--ent-coef 0.01", GRAPH).move_to([-2.4, -2.75, 0])
        chip_b = VGroup(T("default", 28, MUTED), Mono("0.0", 26, MUTED)).arrange(RIGHT, buff=0.2).move_to([2.9, -2.75, 0])

        with self.beat("b04") as b:
            self.play(FadeOut(axes), FadeOut(x_lab), FadeOut(y_lab), FadeOut(a_pos), FadeOut(unclipped),
                      FadeOut(un_lab), FadeOut(band), FadeOut(edges), FadeOut(band_labs), FadeOut(band_cap),
                      FadeOut(clipped), FadeOut(cl_lab), FadeOut(lr), run_time=0.5)
            self.add(mix, bars)
            b.wait_until("ent")
            self.play(FadeIn(act_labs), grow.animate.set_value(1), run_time=1.0)
            self.play(FadeIn(bars_cap, shift=UP * 0.1), FadeIn(track), FadeIn(sl_name), FadeIn(knob_dot),
                      FadeIn(readout), run_time=0.6)
            atw(b, "stay", off=-0.1)
            self.play(sl.animate.set_value(1), run_time=1.2)
            atw(b, "defaults")
            self.play(sl.animate.set_value(0), run_time=0.9)
            atw(b, "Later,", off=0.1)
            self.play(sl.animate.set_value(1), run_time=1.2)
            at(b, b.mark("knob") - 0.5)
            self.play(FadeIn(chip_a, shift=UP * 0.15), FadeIn(chip_b, shift=UP * 0.15), run_time=0.5)
            self.play(Indicate(chip_a.lab, color=HILITE), run_time=0.5)
        self.silence(0.5)
        self.play(FadeOut(*self.mobjects), run_time=0.8)
