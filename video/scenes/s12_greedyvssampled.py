import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *

# Illustrative action distributions (not measured): b01 hero, b04 mini.
PROBS = [0.04, 0.06, 0.08, 0.05, 0.147, 0.383, 0.10, 0.06, 0.08]   # sums to 1.0; shoot is the mode
PROBS_DUCK = [0.04, 0.05, 0.07, 0.04, 0.42, 0.20, 0.08, 0.04, 0.06]  # sums to 1.0; duck is the mode
DOTS_PER_BAR = {2: 1, 4: 2, 5: 6, 6: 2, 7: 1, 8: 1}                  # 13 samples, roughly proportional


def at(b, t):
    """Hold until t seconds after the beat start."""
    b.wait(max(0.0, t - b.elapsed()))


def action_label(i, size=24):
    name = ACTIONS[i]
    if "↗" in name or "↘" in name:
        d = UR if "↗" in name else DR
        arrow = Arrow(ORIGIN, d * 0.3, buff=0, stroke_width=3, max_tip_length_to_length_ratio=0.5, color=MUTED)
        return VGroup(T("shoot", size, MUTED), arrow).arrange(RIGHT, buff=0.08)
    return T(name, size, MUTED)


def make_dist(probs, base_y, scale, dx, bar_w, labels=True):
    """9 GRAPH bars standing on y=base_y, centred on x=0. Returns bars, centres, labels."""
    xs = [(i - 4) * dx for i in range(9)]
    bars = VGroup(*[Rectangle(width=bar_w, height=p * scale, stroke_color=GRAPH, stroke_width=3,
                              fill_color=GRAPH, fill_opacity=0.55).move_to([x, base_y + p * scale / 2, 0])
                    for x, p in zip(xs, probs)])
    labs = VGroup(*[action_label(i).move_to([x, base_y - 0.38, 0]) for i, x in enumerate(xs)]) if labels else VGroup()
    return bars, xs, labs


def value_bar(v, cx, color, w, base, H):
    return always_redraw(lambda: Rectangle(width=w, height=max(v.get_value() * H, 1e-3), stroke_width=0,
                                           fill_color=color, fill_opacity=0.9)
                         .move_to([cx, base + max(v.get_value() * H, 1e-3) / 2, 0]))


def value_label(v, cx, color, base, H, size=26):
    lab = DecimalNumber(0, num_decimal_places=3, font_size=size, color=color)
    lab.add_updater(lambda m: m.set_value(v.get_value()).move_to([cx, base + max(v.get_value() * H, 0) + 0.27, 0]))
    lab.update()
    return lab


class S12_GreedyVsSampled(NarratedScene):
    def construct(self):
        # ------------------------------------------------------------ b01
        with self.beat("b01") as b:
            base, SC = -1.8, 7.8
            bars, xs, labs = make_dist(PROBS, base, SC, 1.2, 0.95)
            axis = Line([-5.6, base, 0], [5.6, base, 0], color=FAINT, stroke_width=2)
            title = Tx(r"\pi(a \mid s)", size=HEADING, color=GRAPH).move_to([-3.6, 2.7, 0])
            b.play(Create(axis), Write(title), run_time=1.2)
            b.wait_until("dist")
            b.play(LaggedStart(*[AnimationGroup(GrowFromEdge(bars[i], DOWN), FadeIn(labs[i], shift=UP * 0.1))
                                 for i in range(9)], lag_ratio=0.12), run_time=1.8)
            at(b, 3.9)
            note = T("nine probabilities, summing to 1", 24, MUTED).move_to([3.2, 2.75, 0])
            b.play(FadeIn(note, shift=UP * 0.15), run_time=0.7)
            b.wait_until("greedy")
            top = bars[5]
            outline = SurroundingRectangle(top, color=HILITE, buff=0.07, stroke_width=5)
            lab_a = VGroup(T("argmax", 30, HILITE), Mono("(deterministic=True)", 20, MUTED)).arrange(DOWN, buff=0.1)
            lab_a.move_to([-4.0, 0.8, 0])
            ptr = Arrow(lab_a.get_right() + RIGHT * 0.1, [outline.get_left()[0] - 0.05, 0.8, 0], buff=0,
                        stroke_width=4, color=HILITE)
            b.play(Create(outline), FadeIn(lab_a, shift=RIGHT * 0.2), GrowArrow(ptr), FadeOut(note), run_time=0.9)
            b.wait_until("sample")
            lab_s = VGroup(T("sample", 30, ROW), Mono("(--stochastic)", 20, MUTED)).arrange(DOWN, buff=0.1)
            lab_s.move_to(lab_a)
            dots, anims = [], []
            for i, n in DOTS_PER_BAR.items():
                for k in range(n):
                    land = base + PROBS[i] * SC + 0.3 + 0.22 * k
                    d = Dot(radius=0.09, color=A0).move_to([xs[i], 3.0, 0]).set_opacity(0)
                    dots.append(d)
                    anims.append(d.animate(rate_func=rush_into).set_opacity(1).move_to([xs[i], land, 0]))
            order = np.random.RandomState(7).permutation(len(anims))
            b.play(FadeOut(lab_a), FadeOut(ptr), FadeIn(lab_s, shift=RIGHT * 0.2),
                   LaggedStart(*[anims[j] for j in order], lag_ratio=0.12), run_time=1.7)

        # ------------------------------------------------------------ b02
        with self.beat("b02") as b:
            b.play(FadeOut(*self.mobjects), run_time=0.7)
            cap1 = T("during training · sampled", 26, MUTED).move_to([0, 2.15, 0])
            b.play(FadeIn(cap1, shift=DOWN * 0.15), run_time=0.4)
            b.wait_until("healthy")
            c_ent = Chip("entropy 0.837", PROJ, font_size=32).move_to([-3.4, 1.2, 0])
            b.play(FadeIn(c_ent, shift=UP * 0.2), run_time=0.7)
            b.wait(b.until_word("top"))
            c_top = Chip("top action: shoot 0.383", PROJ, font_size=32).move_to([3.4, 1.2, 0])
            b.play(FadeIn(c_top, shift=UP * 0.2), run_time=0.7)
            b.wait(b.until_word("greedy"))
            cap2 = T("evaluation · greedy", 26, MUTED).move_to([0, -0.2, 0])
            b.play(FadeIn(cap2, shift=DOWN * 0.15), run_time=0.5)
            b.wait_until("ducked")
            p1 = RoundedRectangle(corner_radius=0.2, width=5.6, height=1.3, stroke_color=HOT, stroke_width=4,
                                  fill_color=HOT, fill_opacity=0.12).move_to([-3.1, -1.4, 0])
            t1 = T("greedy: duck 1.00", 38, HOT).move_to(p1).set_z_index(3)
            b.play(FadeIn(p1, scale=0.9), Write(t1), run_time=0.7)
            b.wait_until("nothing")
            p2 = RoundedRectangle(corner_radius=0.2, width=4.6, height=1.3, stroke_color=HOT, stroke_width=4,
                                  fill_color=HOT, fill_opacity=0.12).move_to([3.6, -1.4, 0])
            t2 = T("win rate 0.000", 38, HOT).move_to(p2).set_z_index(3)
            b.play(FadeIn(p2, scale=0.9), Write(t2), run_time=0.45)

        # ------------------------------------------------------------ b03
        with self.beat("b03") as b:
            b.play(FadeOut(*self.mobjects), run_time=0.5)
            base, H, w = -1.9, 4.6, 1.0
            cxs = [-3.9, -1.3, 1.3, 3.9]
            yaxis = Line([-5.5, base, 0], [-5.5, base + H, 0], color=MUTED, stroke_width=2)
            xaxis = Line([-5.5, base, 0], [5.5, base, 0], color=MUTED, stroke_width=2)
            ticks = VGroup(*[VGroup(Line([-5.6, base + v * H, 0], [-5.4, base + v * H, 0], color=MUTED, stroke_width=2),
                                    T(s, 22, MUTED).move_to([-6.0, base + v * H, 0]))
                             for v, s in ((0, "0"), (0.5, "0.5"), (1.0, "1")) ])
            ylab = T("mean win rate", 24, MUTED).move_to([-4.6, 3.3, 0])
            subs = {"2 maps, anti-stall": "2 maps,\nanti-stall", "4 maps, anti-stall": "4 maps,\nanti-stall",
                    "2 maps, mixed league": "2 maps,\nmixed league", "mixed league + rusher": "mixed league\n+ rusher"}
            glabs = VGroup()
            for cx, (name, desc, g, s) in zip(cxs, GREEDY_VS_STOCH):
                l1 = T(name, 26, INK).move_to([cx, base - 0.35, 0])
                l2 = T(subs[desc], 20, MUTED, line_spacing=0.7).next_to(l1, DOWN, buff=0.1)
                glabs.add(VGroup(l1, l2))
            gv = [ValueTracker(0) for _ in cxs]
            sv = [ValueTracker(0) for _ in cxs]
            gbars = [value_bar(gv[i], cxs[i] - 0.55, MUTED, w, base, H) for i in range(4)]
            sbars = [value_bar(sv[i], cxs[i] + 0.55, PROJ, w, base, H) for i in range(4)]
            glab_vals = [value_label(gv[i], cxs[i] - 0.55, HOT if GREEDY_VS_STOCH[i][2] == 0 else MUTED, base, H, 38)
                         for i in range(4)]
            slab_vals = [value_label(sv[i], cxs[i] + 0.55, MUTED if i == 0 else PROJ, base, H, 38) for i in range(4)]
            b.play(Create(VGroup(xaxis, yaxis)), FadeIn(ticks), FadeIn(ylab), FadeIn(glabs, lag_ratio=0.0),
                   run_time=0.6)
            self.add(*gbars, *sbars)
            b.play(*[gv[i].animate.set_value(GREEDY_VS_STOCH[i][2]) for i in range(4)],
                   *[FadeIn(l) for l in glab_vals], until="flip")
            sw1 = Square(0.22, stroke_width=0, fill_color=MUTED, fill_opacity=0.9)
            sw2 = Square(0.22, stroke_width=0, fill_color=PROJ, fill_opacity=0.9)
            legend = VGroup(VGroup(sw1, T("greedy", 26, MUTED).next_to(sw1, RIGHT, buff=0.12)),
                            VGroup(sw2, T("stochastic", 26, PROJ).next_to(sw2, RIGHT, buff=0.12))
                            ).arrange(RIGHT, buff=0.5).move_to([4.1, 3.3, 0])
            b.play(FadeIn(legend, shift=DOWN * 0.15), run_time=0.6)
            at(b, 2.4)
            b.play(Indicate(glab_vals[1], color=HOT), Indicate(glab_vals[3], color=HOT), run_time=0.9)
            b.wait_until("c6")
            b.play(sv[1].animate.set_value(GREEDY_VS_STOCH[1][3]), FadeIn(slab_vals[1]), run_time=1.1)
            b.wait_until("c11")
            b.play(sv[3].animate.set_value(GREEDY_VS_STOCH[3][3]), FadeIn(slab_vals[3]), run_time=1.1)
            b.wait_until("c9")
            b.play(sv[2].animate.set_value(GREEDY_VS_STOCH[2][3]), sv[0].animate.set_value(GREEDY_VS_STOCH[0][3]),
                   FadeIn(slab_vals[2]), FadeIn(slab_vals[0]), run_time=1.1)
            b.wait(b.until_word("regraded"))
            gain = Chip("regraded: gain", PROJ, font_size=24).move_to([cxs[2], 2.8, 0])
            down = VGroup(T("went down", 24, HOT),
                          Arrow(UP * 0.3, ORIGIN, buff=0, stroke_width=4, color=HOT,
                                max_tip_length_to_length_ratio=0.5)).arrange(RIGHT, buff=0.1).move_to([cxs[0] + 0.55, 2.75, 0])
            b.play(FadeIn(gain, shift=DOWN * 0.15), FadeIn(down, shift=DOWN * 0.15), run_time=0.7)

        # ------------------------------------------------------------ b04
        with self.beat("b04", tail=0.3) as b:
            b.play(FadeOut(*self.mobjects), run_time=0.6)
            base = -1.2
            bars, xs, _ = make_dist(PROBS_DUCK, base, 4.0, 0.8, 0.6, labels=False)
            axis = Line([-4.2, base, 0], [4.2, base, 0], color=FAINT, stroke_width=2)
            b.play(Create(axis), LaggedStart(*[GrowFromEdge(bar, DOWN) for bar in bars], lag_ratio=0.1),
                   run_time=1.0)
            mode_ring = SurroundingRectangle(bars[4], color=HILITE, buff=0.06, stroke_width=5)
            duck_l = T("duck", 24, HOT).move_to([xs[4], base - 0.32, 0])
            xm = cross_mark(0.35).move_to([xs[4], base + 4.0 * PROBS_DUCK[4] + 0.55, 0])
            b.play(Create(mode_ring), FadeIn(duck_l), Create(xm), run_time=0.6)
            b.wait_until("worst")
            motto = T("the greedy action is not the policy", 44, HILITE, slant=ITALIC).move_to([0, 0.7, 0])
            b.play(FadeOut(VGroup(bars, axis, mode_ring, duck_l, xm)), run_time=0.4)
            b.play(Write(motto), run_time=1.3)
            b.wait_until("mode")
            chip = Mono('suite_config.policy_sampling: "stochastic"', 24, PROJ)
            chip = VGroup(RoundedRectangle(corner_radius=0.25, width=chip.width + 0.6, height=0.7,
                                           stroke_color=PROJ, stroke_width=2.5, fill_color=PROJ, fill_opacity=0.1),
                          chip).move_to([0, -0.9, 0])
            b.play(FadeIn(chip, shift=UP * 0.2), run_time=0.8)
            at(b, b.duration - 1.0)
            b.play(FadeOut(*self.mobjects), run_time=0.7)
