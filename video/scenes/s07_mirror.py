import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *

COLS, ROWS = 50, 24
N_CELLS = COLS * ROWS
GEOS, BLIND = 53428, 9398          # facts.md D6
HOT_FRAC = BLIND / GEOS            # 17.6 %


def checkpoint_box(width=4.6, size=26):
    """Same style as the S06 hand-off box."""
    label = T("ppo_final.zip · 2.6 MB", size, INK)
    box = RoundedRectangle(corner_radius=0.2, width=width, height=0.8, stroke_color=GRAPH, stroke_width=4,
                           fill_color=PANEL, fill_opacity=1.0)
    label.move_to(box)
    return VGroup(box, label)


def arr(a, b, color=MUTED, sw=4):
    return Arrow(np.array(a, dtype=float), np.array(b, dtype=float), buff=0, color=color, stroke_width=sw,
                 max_tip_length_to_length_ratio=0.3, max_stroke_width_to_length_ratio=8)


def action_chip(text, color=PROJ, fs=22):
    return Chip(text, color, font_size=fs)


class EnumGrid(VGroup):
    """COLS x ROWS squares recoloured from ONE ValueTracker (0..3):
       0..1 fills (ROW), 1..2 shifts BLIND share to HOT, 2..3 turns the HOT squares PROJ."""

    def __init__(self, cell, tracker, seed=7):
        super().__init__()
        self.tracker = tracker
        rng = np.random.default_rng(seed)
        self.order = rng.permutation(N_CELLS)         # fill order
        self.hot_rank = rng.permutation(N_CELLS)      # which squares are the blind ones
        self.sq = []
        for r in range(ROWS):
            for c in range(COLS):
                s = Square(cell * 0.82, stroke_width=0, fill_color=ROW, fill_opacity=0.0)
                s.move_to([(c - (COLS - 1) / 2) * cell, ((ROWS - 1) / 2 - r) * cell, 0])
                self.sq.append(s)
                self.add(s)
        self._last = None
        self.add_updater(lambda m: m._refresh())
        self._refresh()

    def _refresh(self):
        t = self.tracker.get_value()
        n_fill = int(round(min(t, 1.0) * N_CELLS))
        n_hot = int(round(min(max(t - 1, 0), 1) * HOT_FRAC * N_CELLS))
        fix = min(max(t - 2, 0), 1)
        key = (n_fill, n_hot, round(fix, 3))
        if key == self._last:
            return
        self._last = key
        for i, s in enumerate(self.sq):
            rank = self.order[i]
            if rank >= n_fill:
                s.set_fill(opacity=0.0)
            elif self.hot_rank[i] < n_hot:
                s.set_fill(color=interpolate_color(ManimColor(HOT), ManimColor(PROJ), fix), opacity=0.95)
            else:
                s.set_fill(color=ROW, opacity=0.55)


class S07_Mirror(NarratedScene):
    def construct(self):
        # ---------------------------------------------------------------- b01
        arena = arena_grid("classic", cell=0.27).shift(DOWN * 0.25)
        a0 = fighter(A0, 1, 0.27).place(arena, 5, 18)
        a1 = fighter(A1, -1, 0.27).place(arena, 34, 18)
        for f in (a0, a1):
            f.scale(2.8, about_point=f.get_bottom())
        world = VGroup(arena, a0, a1)
        box = checkpoint_box().move_to([0, 3.1, 0])
        axis = DashedLine([0, arena.get_top()[1] + 0.12, 0], [0, arena.get_bottom()[1] - 0.12, 0],
                          color=HILITE, stroke_width=3, dash_length=0.12)
        ar_a0 = arr([-2.3, 2.95, 0], [-3.7, a0.get_top()[1] + 0.1, 0], A0, 5)
        lab_a0 = T("canonical view", 24, A0).move_to([-1.4, -1.2, 0])
        ar_a1 = arr([2.3, 2.95, 0], [3.7, a1.get_top()[1] + 0.1, 0], A1, 5)
        lab_obs = Mono("mirror_obs", 24, HILITE).move_to([4.2, 3.1, 0])

        with self.beat("b01") as b:
            b.play(FadeIn(box, shift=DOWN * 0.2), Create(arena.frame), run_time=0.7)
            b.play(FadeIn(arena.lines), FadeIn(arena.platforms), run_time=0.6)
            b.play(FadeIn(a0, shift=UP * 0.2), FadeIn(a1, shift=UP * 0.2), run_time=0.5)
            b.wait_until("left")
            b.play(GrowArrow(ar_a0), FadeIn(lab_a0, shift=UP * 0.1),
                   Indicate(a0, color=HILITE, scale_factor=1.4), run_time=0.8)
            b.wait(b.until_word("controls"))
            b.play(FadeOut(ar_a0), FadeOut(lab_a0), run_time=0.3)
            b.play(GrowArrow(ar_a1), Indicate(a1, color=HILITE, scale_factor=1.4), run_time=0.7)
            b.wait(max(0.0, b.until("flip") - 0.5))
            b.play(Create(axis), FadeOut(ar_a1), run_time=0.5)
            b.wait_until("flip")
            b.play(Rotate(world, angle=PI, axis=UP, about_point=arena.get_center(), run_time=1.0),
                   FadeIn(lab_obs, shift=LEFT * 0.2), run_time=1.0)

        # ---------------------------------------------------------------- b02
        c_own = Chip("own position", A0, font_size=26).move_to([-3.0, 1.6, 0])
        c_opp = Chip("opponent position", A1, font_size=26).move_to([3.0, 1.6, 0])
        ax2 = DashedLine([0, 2.3, 0], [0, 0.95, 0], color=HILITE, stroke_width=3, dash_length=0.12)
        lab_obs2 = Mono("mirror_obs", 24, HILITE).move_to([0, 0.65, 0])
        lab_act = Mono("mirror_action", 24, HILITE).move_to([0, 0.1, 0])
        c_left = Chip("left", ROW, font_size=28).move_to([-2.8, -1.0, 0])
        c_right = Chip("right", ROW, font_size=28).move_to([2.8, -1.0, 0])
        pair = VGroup(arr([-1.0, -0.8, 0], [1.0, -0.8, 0], MUTED, 4), arr([1.0, -1.2, 0], [-1.0, -1.2, 0], MUTED, 4))
        sym_names = ["idle", "jump", "duck", "shoot", "shoot up", "shoot down", "melee"]
        sym = VGroup(*[action_chip(n) for n in sym_names]).arrange(RIGHT, buff=0.14).move_to([0, -2.4, 0])
        unchanged = T("unchanged", 26, PROJ).move_to([0, -3.05, 0])

        with self.beat("b02") as b:
            b.play(FadeOut(world), FadeOut(axis), FadeOut(lab_obs), run_time=0.7)
            b.play(FadeIn(c_own, shift=RIGHT * 0.3), FadeIn(c_opp, shift=LEFT * 0.3), run_time=0.7)
            b.wait(b.until_word("flip"))
            b.play(Create(ax2), FadeIn(lab_obs2, shift=UP * 0.1), run_time=0.6)
            b.play(Indicate(lab_obs2, color=WHITE), run_time=0.6)
            b.wait(b.until_word("chosen"))
            b.play(FadeIn(c_left, shift=RIGHT * 0.2), FadeIn(c_right, shift=LEFT * 0.2),
                   *[FadeIn(a) for a in pair], FadeIn(lab_act, shift=UP * 0.1), run_time=0.9)
            b.wait(max(0.0, b.until("swap") - 0.25))
            b.play(FadeOut(pair), run_time=0.25)
            b.play(Swap(c_left, c_right, path_arc=40 * DEGREES), run_time=0.9)
            b.wait(max(0.0, b.until("sym") - 0.6))
            b.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in sym], lag_ratio=0.1),
                   FadeIn(unchanged, shift=UP * 0.1), run_time=0.9)

        # ---------------------------------------------------------------- b03
        code = CodeBlock(["obs = flip(grid)", "obs = swap_own_opp(obs)"], "js", font_size=36,
                         color=HOT).move_to([0, 1.0, 0])
        strike = Line(code.line(1).get_left() + LEFT * 0.1, code.line(1).get_right() + RIGHT * 0.1,
                      stroke_color=HOT, stroke_width=5)
        why1 = T("positions: the reflection cancels", 30, HOT).move_to([0, -0.6, 0])
        why2 = T("bullets: bent in transit", 30, HOT).move_to([0, -1.4, 0])

        tracker = ValueTracker(0.0)
        cell = 0.16
        grid = EnumGrid(cell, tracker).move_to([-2.0, -0.15, 0])
        frame = Rectangle(width=COLS * cell + 0.1, height=ROWS * cell + 0.1, stroke_color=FAINT, stroke_width=2)
        frame.move_to(grid)
        cnt_geo = DecimalNumber(0, num_decimal_places=0, include_sign=False, font_size=52,
                                color=INK).move_to([4.5, 0.9, 0])
        cnt_geo.add_updater(lambda m: m.set_value(GEOS * min(tracker.get_value(), 1.0)).move_to([4.5, 0.9, 0]))
        cap_geo = T("bullet geometries", 24, MUTED).move_to([4.5, 0.2, 0])
        cnt_hot = DecimalNumber(0, num_decimal_places=0, font_size=52, color=HOT).move_to([4.5, -0.8, 0])
        cnt_hot.add_updater(lambda m: m.set_value(BLIND * min(max(tracker.get_value() - 1, 0), 1)).move_to([4.5, -0.8, 0]))
        pct = T("17.6 %", 36, HOT).move_to([4.5, -1.5, 0])
        cap_hot = T("blind to a bullet", 22, HOT).move_to([4.5, -1.95, 0])
        cap_hot2 = T("within 3 tiles", 22, HOT).move_to([4.5, -2.3, 0])

        with self.beat("b03") as b:
            b.play(FadeOut(VGroup(c_own, c_opp, ax2, lab_obs2, lab_act, c_left, c_right, pair, sym, unchanged)),
                   run_time=0.6)
            b.wait_until("double")
            b.play(FadeIn(code, shift=UP * 0.2), run_time=0.7)
            b.wait(b.until_word("swapped") + 0.3)
            b.play(Create(strike), run_time=0.5)
            b.wait(b.until_word("cancelled"))
            b.play(FadeIn(why1, shift=UP * 0.1), run_time=0.6)
            b.wait(b.until_word("bent"))
            b.play(FadeIn(why2, shift=UP * 0.1), run_time=0.6)
            b.wait(max(0.0, b.until("geos") - 0.5))
            b.play(FadeOut(code), FadeOut(strike), FadeOut(why1), FadeOut(why2), run_time=0.5)
            self.add(grid, cnt_geo, cnt_hot)
            self.play(Create(frame), FadeIn(cap_geo, shift=UP * 0.1), run_time=0.4)
            b.play(tracker.animate(rate_func=linear).set_value(1.0), run_time=min(2.6, max(0.5, b.until("blind") - 0.3)))
            b.wait_until("blind")
            self.play(FadeIn(pct, shift=UP * 0.1), FadeIn(cap_hot), FadeIn(cap_hot2), run_time=0.5)
            b.play(tracker.animate(rate_func=smooth).set_value(2.0), run_time=max(0.5, min(3.0, b.remaining() - 0.2)))

        # ---------------------------------------------------------------- b04
        fixed_cap = T("swap removed", 32, PROJ).move_to([4.5, 0.9, 0])
        test_cap = T("mirror invariance: tested", 26, PROJ).move_to([4.5, 0.2, 0])
        chip_names = ["classic", "flat", "split", "tower"]
        chips = VGroup()
        for n in chip_names:
            ch = Chip(n, ROW, font_size=26)
            ck = check_mark(0.3, PROJ, 5)
            ck.next_to(ch, RIGHT, buff=0.12)
            chips.add(VGroup(ch, ck))
        chips.arrange(RIGHT, buff=0.35).move_to([0, -2.85, 0])

        with self.beat("b04", tail=0.1) as b:
            b.play(tracker.animate(rate_func=smooth).set_value(3.0),
                   FadeOut(cnt_geo), FadeOut(cap_geo), FadeOut(cnt_hot), FadeOut(pct), FadeOut(cap_hot),
                   FadeOut(cap_hot2), run_time=1.4)
            b.play(FadeIn(fixed_cap, shift=UP * 0.1), run_time=0.5)
            b.wait(b.until_word("tested"))
            b.play(FadeIn(test_cap, shift=UP * 0.1), run_time=0.5)
            b.wait(max(0.0, b.until("all") - 0.3))
            b.play(LaggedStart(*[AnimationGroup(FadeIn(c[0], shift=UP * 0.15), Create(c[1])) for c in chips],
                               lag_ratio=0.25), run_time=1.0)
            b.play(FadeOut(*self.mobjects), run_time=max(0.3, min(0.6, b.remaining() + 0.2)))
