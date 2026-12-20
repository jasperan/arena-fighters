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


def brain():
    layers = [[0.2, -0.2], [0.34, 0, -0.34], [0.2, -0.2]]
    xs = [-0.42, 0, 0.42]
    nodes = [[Dot(radius=0.07, color=GRAPH).move_to([xs[k], y, 0]) for y in layers[k]] for k in range(3)]
    lines = VGroup()
    for k in range(2):
        for a in nodes[k]:
            for c in nodes[k + 1]:
                lines.add(Line(a.get_center(), c.get_center(), stroke_color=GRAPH, stroke_width=1.6,
                               stroke_opacity=0.7))
    return VGroup(lines, *[d for layer in nodes for d in layer])


def snap_card(label):
    r = RoundedRectangle(corner_radius=0.1, width=1.6, height=0.65, stroke_color=GRAPH, stroke_width=2.5,
                         fill_color=GRAPH, fill_opacity=0.25)
    t = T(label, 24, INK).move_to(r)
    g = VGroup(r, t)
    g.rect, g.lab = r, t
    return g


def lock_icon(size=0.42, color=GRAPH):
    body = RoundedRectangle(corner_radius=0.05, width=size, height=size * 0.75, fill_color=color,
                            fill_opacity=1, stroke_width=0)
    sh = Arc(radius=size * 0.26, start_angle=0, angle=PI, stroke_color=color, stroke_width=4)
    sh.move_to(body.get_top() + UP * size * 0.2)
    return VGroup(sh, body)


class S09_League(NarratedScene):
    def construct(self):
        # ------------------------------------------------------------------ b01: snapshots join the pool
        L_C = np.array([-5.0, 0.3, 0])
        POOL_C = np.array([2.6, 0.3, 0])
        l_box = RoundedRectangle(corner_radius=0.15, width=2.0, height=3.0, stroke_color=GRAPH, stroke_width=3,
                                 fill_color=PANEL, fill_opacity=1).move_to(L_C)
        l_brain = brain().move_to(L_C + UP * 0.85)
        l_fig = fighter(A0, 1, 0.9).move_to(L_C + DOWN * 0.3)
        l_lab = T("learner", 28, INK).move_to(L_C + DOWN * 1.12)
        learner = VGroup(l_box, l_brain, l_fig, l_lab)

        loop = bez_arrow(np.array([-3.9, 1.0, 0]), np.array([-1.9, 1.6, 0]), np.array([-1.9, -0.9, 0]),
                         np.array([-3.9, -0.3, 0]), HOT)
        loop_lab = T("latest self only", 28, HOT).move_to([-0.55, 0.3, 0])

        names = ["snap 50", "snap 100", "snap 150", "snap 200", "snap 250", "snap 300"]
        slots = [POOL_C + np.array([-1.8 + 1.8 * (i % 3), 0.55 - 1.1 * (i // 3), 0]) for i in range(6)]
        cards = []
        for nm, s in zip(names, slots):
            c = snap_card(nm).move_to(s)
            cards.append(c)
        start_pt = L_C + RIGHT * 1.1
        for c in cards:
            c.save_state()
            c.scale(0.5).move_to(start_pt).set_opacity(0)
        pool_box = RoundedRectangle(corner_radius=0.2, width=6.0, height=2.9, stroke_color=GRAPH, stroke_width=4
                                    ).move_to(POOL_C)
        pool_lab = T("opponent pool · max 20", 30, GRAPH).next_to(pool_box, UP, buff=0.18)
        cap = T("every 50 rollouts · about 100K steps", 28, MUTED).move_to([1.4, -1.9, 0])

        with self.beat("b01") as b:
            self.play(FadeIn(learner, shift=RIGHT * 0.3), run_time=0.9)
            self.play(Indicate(l_lab, color=HILITE), run_time=0.5)
            atw(b, "chase", off=-0.3)
            self.play(Create(loop), FadeIn(loop_lab, shift=RIGHT * 0.15), run_time=0.9)
            at(b, 4.3)
            self.play(FadeOut(loop), FadeOut(loop_lab), run_time=0.5)
            self.add(*cards)
            b.wait_until("snap")
            self.play(FadeIn(cap, shift=UP * 0.1), Restore(cards[0]), run_time=0.9)
            at(b, 6.0)
            self.play(LaggedStart(*[Restore(c) for c in cards[1:]], lag_ratio=0.5), run_time=2.6)
            b.wait_until("pool")
            self.play(Create(pool_box), FadeIn(pool_lab, shift=DOWN * 0.1), run_time=0.8)
            atw(b, "twenty", off=-0.1)
            self.play(Indicate(pool_lab, color=HILITE), run_time=0.7)

        # ------------------------------------------------------------------ b02: 80 / 20 sampling
        pool = VGroup(pool_box, pool_lab, *cards)
        WB = 9.0
        bx0, by = -4.5, -1.6
        seg80 = Rectangle(width=0.8 * WB, height=0.7, stroke_color=GRAPH, stroke_width=2, fill_color=GRAPH,
                          fill_opacity=0.8)
        seg20 = Rectangle(width=0.2 * WB, height=0.7, stroke_color=MUTED, stroke_width=2, fill_color=MUTED,
                          fill_opacity=0.6)
        seg80.move_to([bx0 + 0.4 * WB, by, 0])
        seg20.move_to([bx0 + 0.9 * WB, by, 0])
        track = Rectangle(width=WB, height=0.7, stroke_color=FAINT, stroke_width=2).move_to([0, by, 0])
        lab80 = T("80 % · latest snapshot", 28, GRAPH).move_to([bx0, by - 0.7, 0], aligned_edge=LEFT)
        lab20 = T("20 % · random older", 28, MUTED).move_to([bx0 + 0.9 * WB - 0.25, by - 0.7, 0])
        lab20.move_to([bx0 + WB, by - 0.7, 0], aligned_edge=RIGHT)
        bar_title = T("opponent for each episode", 28, INK).move_to([0, by + 0.65, 0])

        frozen_c = np.array([5.2, 1.5, 0])
        frozen_box = DashedVMobject(RoundedRectangle(corner_radius=0.15, width=2.0, height=2.2, stroke_color=GRAPH,
                                                     stroke_width=3), num_dashes=40).move_to(frozen_c)
        frozen_solid = RoundedRectangle(corner_radius=0.15, width=2.0, height=2.2, stroke_color=GRAPH,
                                        stroke_width=4).move_to(frozen_c)
        a1_fig = fighter(A1, -1, 0.9).move_to(frozen_c + DOWN * 0.1)
        frozen_lab = T("frozen copy", 28, GRAPH).next_to(frozen_solid, DOWN, buff=0.15)
        lock = lock_icon().move_to(frozen_solid.get_corner(UR) + LEFT * 0.05 + UP * 0.02)

        with self.beat("b02") as b:
            self.play(learner.animate.scale(0.9).move_to([-5.4, 1.5, 0]),
                      pool.animate.move_to([-0.55, 1.5, 0]),
                      FadeOut(cap),
                      FadeIn(track), FadeIn(bar_title, shift=UP * 0.1), run_time=1.0)
            b.wait_until("latest")
            self.play(Circumscribe(cards[5].rect, color=HILITE, fade_out=True),
                      GrowFromEdge(seg80, LEFT), run_time=1.1)
            self.play(FadeIn(lab80, shift=UP * 0.1), run_time=0.5)
            b.wait_until("older")
            self.play(Circumscribe(cards[1].rect, color=HILITE, fade_out=True),
                      GrowFromEdge(seg20, LEFT), run_time=1.0)
            self.play(FadeIn(lab20, shift=UP * 0.1), run_time=0.5)
            atw(b, "Snapshots", off=0.05)
            self.play(Create(frozen_box), run_time=0.7)
            atw(b, "into", off=-0.2)
            ghost = cards[1].copy()
            self.add(ghost)
            self.play(ghost.animate.move_to(frozen_c + UP * 0.6), run_time=0.9)
            self.play(FadeOut(ghost), FadeIn(a1_fig, shift=DOWN * 0.2), run_time=0.5)
            at(b, b.mark("touched") - 0.1)
            l_check = check_mark(0.5).move_to(l_box.get_corner(UR) + RIGHT * 0.35)
            self.play(Create(frozen_solid), FadeOut(frozen_box), FadeIn(frozen_lab, shift=UP * 0.1),
                      FadeIn(lock, scale=0.5), FadeIn(l_check, scale=0.5), run_time=0.5)

        # ------------------------------------------------------------------ b03: the falsy-pool bug
        pool_mini_c = np.array([5.3, 2.85, 0])
        bug = CodeBlock(["self.opponent_pool = opponent_pool or OpponentPool()"], lang="js", font_size=24,
                        title="self_play.py · the first runs").move_to([-1.1, 2.1, 0])
        fix = CodeBlock(["self.opponent_pool = (",
                         "    opponent_pool if opponent_pool is not None",
                         "    else OpponentPool()",
                         ")"], lang="js", font_size=26, color=PROJ, title="after the fix").move_to([-1.1, -0.65, 0])
        ann1 = Mono("OpponentPool defines __len__", 24, MUTED).move_to([-1.1, 1.2, 0])
        ann2 = T("empty pool is falsy", 34, HOT).move_to([-1.1, 1.2, 0])
        ann3 = T("silently replaced by a private empty pool", 30, HOT).move_to([-1.1, 1.2, 0])
        hl = bug.highlight(0, color=HOT)
        hl.set_z_index(bug.text.z_index - 1)
        private = DashedVMobject(RoundedRectangle(corner_radius=0.12, width=1.9, height=0.85, stroke_color=HOT,
                                                  stroke_width=3), num_dashes=30).move_to([5.4, 1.35, 0])
        private_lab = T("private · empty", 20, HOT).move_to(private)
        s_lab = T("opponent samples", 38, MUTED)
        samples = ValueTracker(0)
        s_num = DecimalNumber(0, num_decimal_places=0, font_size=72, color=HOT)
        s_anchor = np.array([0.5, -2.45, 0])
        s_lab.move_to([-1.9, -2.45, 0])
        s_num.add_updater(lambda m: (m.set_value(samples.get_value()),
                                     m.set_color(PROJ if samples.get_value() > 0.5 else HOT),
                                     m.move_to(s_anchor, aligned_edge=LEFT)))
        s_num.move_to(s_anchor, aligned_edge=LEFT)

        with self.beat("b03") as b:
            self.play(FadeOut(learner), FadeOut(l_check), FadeOut(track), FadeOut(seg80), FadeOut(seg20),
                      FadeOut(lab80), FadeOut(lab20), FadeOut(bar_title), FadeOut(frozen_solid), FadeOut(a1_fig),
                      FadeOut(frozen_lab), FadeOut(lock),
                      pool.animate.scale(0.4).move_to(pool_mini_c), run_time=0.8)
            b.wait_until("never")
            self.play(FadeIn(bug, shift=UP * 0.15), run_time=0.7)
            atw(b, "defines", off=-0.1)
            self.play(FadeIn(ann1, shift=UP * 0.1), run_time=0.5)
            atw(b, "empty", off=-0.1)
            self.play(FadeOut(ann1), run_time=0.25)
            self.play(FadeIn(ann2, shift=UP * 0.1), run_time=0.4)
            self.play(Indicate(ann2, color=HILITE), run_time=0.5)
            at(b, b.mark("replaced") - 0.45)
            self.play(FadeOut(ann2), run_time=0.25)
            b.wait_until("replaced")
            self.play(FadeIn(hl), bug.chars(0, 21, 38).animate.set_color(HOT), FadeIn(ann3, shift=UP * 0.1),
                      run_time=0.6)
            self.play(Create(cross_mark(1.0).move_to(pool_mini_c)), run_time=0.4)
            self.play(Create(private), FadeIn(private_lab), run_time=0.5)
            atw(b, "samples", off=-0.2)
            self.play(FadeIn(s_lab, shift=RIGHT * 0.1), run_time=0.5)
            b.wait_until("zero")
            self.play(FadeIn(s_num, scale=1.3), run_time=0.4)
            atw(b, "After", off=-0.05)
            self.play(FadeOut(ann3), FadeIn(fix, shift=UP * 0.15), run_time=0.5)
            at(b, b.mark("fiftythree") - 0.85)
            self.play(samples.animate(rate_func=linear).set_value(53), run_time=max(0.4, b.remaining() - 0.05))
        s_num.clear_updaters()
        s_num.set_color(PROJ)

        # ------------------------------------------------------------------ b04: the mixed league
        W = 10.0
        X0, Y0, HB = -5.0, 1.0, 0.7
        p = ValueTracker(0)
        cols = [GRAPH, MUTED, A1]
        ops = [0.8, 0.5, 0.8]

        def widths():
            pv = p.get_value()
            return [0.8 * (1 - pv) * W, 0.2 * (1 - pv) * W, pv * W]

        def seg_fn(i):
            def f():
                ws = widths()
                st = X0 + sum(ws[:i])
                w = max(ws[i], 0.001)
                return Rectangle(width=w, height=HB, stroke_color=cols[i], stroke_width=2, fill_color=cols[i],
                                 fill_opacity=ops[i]).move_to([st + w / 2, Y0, 0])
            return f

        def center(i):
            ws = widths()
            return X0 + sum(ws[:i]) + ws[i] / 2

        static_a = Rectangle(width=0.8 * W, height=HB, stroke_color=GRAPH, stroke_width=2, fill_color=GRAPH,
                             fill_opacity=0.8).move_to([X0 + 0.4 * W, Y0, 0])
        static_b = Rectangle(width=0.2 * W, height=HB, stroke_color=MUTED, stroke_width=2, fill_color=MUTED,
                             fill_opacity=0.5).move_to([X0 + 0.9 * W, Y0, 0])
        segs = VGroup(*[always_redraw(seg_fn(i)) for i in range(3)])
        t_bar = T("opponent for each episode", 28, INK).move_to([0, Y0 + 0.75, 0])
        m_labs = [T("latest snapshot", 24, GRAPH), T("older", 24, MUTED), T("scripted archetypes", 24, A1)]
        for i, lb in enumerate(m_labs):
            lb.move_to([center(i), Y0 - 0.6, 0])
            lb.add_updater(lambda m, i=i: m.move_to([center(i), Y0 - 0.6, 0]))
        pct = [Tx(r"52\,\%", size=32), Tx(r"13\,\%", size=30), Tx(r"35\,\%", size=36, color=INK)]
        chips = VGroup(Chip("zoner", A1, font_size=24), Chip("camper", A1, font_size=24),
                       Chip("evasive", A1, font_size=24)).arrange(RIGHT, buff=0.2)
        chips.move_to([X0 + W * 0.65 + W * 0.175 + 0.15, -0.5, 0])
        chips.set_x(min(chips.get_center()[0], 6.0 - chips.width / 2))
        flag = Mono("--scripted-opponent-prob 0.35", 22, A1)
        flag_box = RoundedRectangle(corner_radius=0.22, width=flag.width + 0.55, height=0.6, stroke_color=A1,
                                    stroke_width=2.5, fill_color=A1, fill_opacity=0.1).move_to([-2.2, -2.85, 0])
        flag.move_to(flag_box)
        flag_g = VGroup(flag_box, flag)
        note = T("mixed-league-1m run", 24, MUTED).move_to([3.7, -2.85, 0])

        c_lab = T("scripted episodes", 34, MUTED).move_to([-2.3, -1.75, 0])
        c_tr = ValueTracker(0)
        c_anchor = np.array([-0.4, -1.75, 0])
        c_num = DecimalNumber(0, num_decimal_places=0, group_with_commas=True, font_size=64, color=A1)
        c_num.add_updater(lambda m: m.set_value(c_tr.get_value()).move_to(c_anchor, aligned_edge=LEFT))
        c_num.move_to(c_anchor, aligned_edge=LEFT)
        c_pct = Tx(r"35.2\,\%", size=64, color=HILITE).move_to([4.2, -1.75, 0])
        eq = Tx(r"=", size=48).move_to([2.55, -1.75, 0])

        def centre_pct():
            for i in range(3):
                pct[i].move_to([center(i), Y0, 0])

        with self.beat("b04") as b:
            self.play(FadeOut(bug), FadeOut(fix), FadeOut(ann3), FadeOut(hl), FadeOut(s_lab), FadeOut(s_num),
                      FadeOut(pool), FadeOut(private), FadeOut(private_lab),
                      run_time=0.55)
            self.clear()
            self.add(static_a, static_b)
            self.play(FadeIn(static_a), FadeIn(static_b), FadeIn(t_bar, shift=UP * 0.1), FadeIn(m_labs[0]),
                      FadeIn(m_labs[1]), run_time=0.5)
            b.wait_until("mixed")
            self.remove(static_a, static_b)
            self.add(segs)
            self.play(p.animate.set_value(0.35), FadeIn(m_labs[2], shift=UP * 0.1), run_time=1.3)
            atw(b, "archetypes", off=0.2)
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in chips], lag_ratio=0.35), run_time=1.1)
            atw(b, "fixed", off=-0.1)
            centre_pct()
            self.play(FadeIn(pct[0]), FadeIn(pct[1]), FadeIn(pct[2]), run_time=0.6)
            atw(b, "At", off=0.1)
            self.play(FadeIn(flag_g, shift=UP * 0.15), run_time=0.6)
            at(b, b.mark("count") - 0.1)
            self.play(FadeIn(c_lab, shift=RIGHT * 0.1), FadeIn(c_num), FadeIn(note), run_time=0.3)
            self.play(c_tr.animate(rate_func=smooth).set_value(3115), run_time=2.0)
            atw(b, "thirty-five", n=2, off=-0.15)
            self.play(FadeIn(eq), Write(c_pct), run_time=0.8)
            self.play(Indicate(c_pct, color=A1), run_time=0.6)
        self.silence(0.4)
        self.play(FadeOut(*self.mobjects), run_time=0.8)
