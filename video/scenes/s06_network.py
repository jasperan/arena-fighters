import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *

Y = 0.6            # main row
LABEL_Y = -0.95    # shape labels under the main row
VEC_Y = -2.35      # vector branch row
OFF = 0.1          # stack offset of the 3D-ish tensor blocks
LS = 24            # shape label size

# illustrative policy bar heights (sum = 1, NOT measured)
PROBS = [0.04, 0.10, 0.18, 0.06, 0.05, 0.30, 0.09, 0.08, 0.10]
POLICY_NAMES = ["idle", "left", "right", "jump", "duck", "shoot", "up", "down", "melee"]


def tensor_block(w, h, n, color):
    """3D-ish stack of n rectangles, front one lower-left, back ones offset up-right."""
    g = VGroup()
    for i in range(n):
        k = n - 1 - i
        r = Rectangle(width=w, height=h, stroke_color=color, stroke_width=2.5,
                      fill_color=color, fill_opacity=0.12 + 0.03 * (n - k) / n)
        r.shift(np.array([k * OFF, k * OFF, 0]))
        g.add(r)
    return g


def shape_label(text, x, y=LABEL_Y, color=INK, size=LS):
    return T(text, size, color).move_to([x, y, 0])


def bar(w, h, x, y, op=0.3):
    return Rectangle(width=w, height=h, stroke_color=GRAPH, stroke_width=2.5,
                     fill_color=GRAPH, fill_opacity=op).move_to([x, y, 0])


def arr(a, b, color=MUTED, sw=4):
    return Arrow(np.array(a, dtype=float), np.array(b, dtype=float), buff=0, color=color, stroke_width=sw,
                 max_tip_length_to_length_ratio=0.3, max_stroke_width_to_length_ratio=8)


def checkpoint_box(width=4.6, size=28):
    label = T("ppo_final.zip · 2.6 MB", size, INK)
    box = RoundedRectangle(corner_radius=0.2, width=width, height=0.9, stroke_color=GRAPH, stroke_width=4,
                           fill_color=PANEL, fill_opacity=1.0)
    label.move_to(box)
    return VGroup(box, label)


class S06_Network(NarratedScene):
    def construct(self):
        play_chapter_card(self, "Part 2", "One brain, two fighters")

        # ---------------------------------------------------------------- geometry
        b1 = tensor_block(1.4, 2.4, 3, ROW)
        b2 = tensor_block(1.4, 2.4, 5, GRAPH)
        b3 = tensor_block(0.9, 1.3, 7, GRAPH)
        b4 = tensor_block(0.5, 0.65, 7, GRAPH)
        blocks = [b1, b2, b3, b4]
        cursor = -6.2
        for blk in blocks:
            blk.move_to([cursor + blk.width / 2, Y, 0])
            cursor += blk.width + 1.0
        # centre of the front rectangle drives label positions
        def fx(blk):
            return blk.get_center()[0] - (len(blk) - 1) * OFF / 2
        l1 = shape_label("6 × 20 × 40", fx(b1), color=ROW)
        l2 = shape_label("16 × 20 × 40", fx(b2))
        l3 = shape_label("32 × 9 × 19", fx(b3))
        l4 = shape_label("32 × 4 × 9", fx(b4))
        labs = [l1, l2, l3, l4]
        arrows = [arr([a.get_right()[0] + 0.1, Y, 0], [b_.get_left()[0] - 0.1, Y, 0])
                  for a, b_ in zip(blocks[:-1], blocks[1:])]
        conv_lab = T("conv\n3×3", 22, MUTED, line_spacing=0.8).next_to(arrows[0], UP, buff=0.1)
        stride_lab = [T("stride 2", 22, HILITE).move_to([fx(b), -1.45, 0]) for b in (b3, b4)]

        # ---------------------------------------------------------------- b01
        with self.beat("b01") as b:
            b.wait(0.15)
            b.play(FadeIn(b1, shift=RIGHT * 0.3), FadeIn(l1, shift=UP * 0.15), run_time=0.9)
            b.wait_until("cnn")
            b.play(GrowArrow(arrows[0]), FadeIn(conv_lab, shift=UP * 0.1), run_time=0.6)
            b.wait_until("c16")
            b.play(FadeIn(b2, shift=RIGHT * 0.3), FadeIn(l2, shift=UP * 0.15), run_time=0.7)
            b.wait_until("c32")
            b.play(GrowArrow(arrows[1]), FadeIn(b3, shift=RIGHT * 0.3), FadeIn(l3, shift=UP * 0.15), run_time=0.7)
            b.wait(b.until_word("thirty-two", 2))
            b.play(GrowArrow(arrows[2]), FadeIn(b4, shift=RIGHT * 0.3), FadeIn(l4, shift=UP * 0.15), run_time=0.7)
            b.wait_until("stride")
            b.play(FadeIn(stride_lab[0], shift=DOWN * 0.1), FadeIn(stride_lab[1], shift=DOWN * 0.1),
                   Indicate(b3, color=HILITE, scale_factor=1.12), Indicate(b4, color=HILITE, scale_factor=1.2),
                   run_time=0.9)

        # ---------------------------------------------------------------- b02
        X1152, X128 = 3.95, 5.7
        bar1152 = bar(0.36, 2.6, X1152, Y)
        l1152 = shape_label("1152", X1152)
        bar128 = bar(0.4, 1.3, X128, Y)
        l128 = shape_label("128", X128)
        a_flat = arr([b4.get_right()[0] + 0.15, Y, 0], [X1152 - 0.4, Y, 0])
        a_128 = arr([X1152 + 0.4, Y, 0], [X128 - 0.4, Y, 0])
        cells = VGroup(*[Square(0.4, stroke_color=ROW, stroke_width=2, fill_color=ROW, fill_opacity=0.25 + 0.07 * i)
                         for i in range(6)]).arrange(RIGHT, buff=0.06).move_to([1.7, VEC_Y, 0])
        vec_lab = T("vector · 6", 24, ROW).next_to(cells, LEFT, buff=0.3)
        a_vec = arr([cells.get_right()[0] + 0.25, VEC_Y, 0], [X128 - 0.4, VEC_Y, 0])
        bar32 = bar(0.4, 0.5, X128, VEC_Y)
        l32 = T("32", LS, INK).next_to(bar32, UP, buff=0.12)

        with self.beat("b02") as b:
            b.play(Indicate(b4, color=HILITE, scale_factor=1.3), run_time=0.6)
            b.wait_until("flat")
            b.play(GrowArrow(a_flat), TransformFromCopy(b4, bar1152), FadeIn(l1152, shift=UP * 0.15), run_time=0.9)
            b.wait_until("c128")
            b.play(GrowArrow(a_128), FadeIn(bar128, shift=RIGHT * 0.2), FadeIn(l128, shift=UP * 0.15), run_time=0.7)
            b.wait(b.until_word("six-number"))
            b.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cells], lag_ratio=0.12),
                   FadeIn(vec_lab, shift=UP * 0.1), run_time=1.0)
            b.wait_until("mlp")
            b.play(GrowArrow(a_vec), FadeIn(bar32, shift=RIGHT * 0.2), FadeIn(l32, shift=UP * 0.1), run_time=0.8)

        # ---------------------------------------------------------------- b03
        SX, FX = -4.7, -2.4
        H128, H32, HFEAT = 2.0, 0.5, 2.0
        t128 = np.array([SX, Y + (H128 + H32) / 2 - H128 / 2 + 0.0, 0])   # 128 segment on top
        t32 = np.array([SX, Y - (H128 + H32) / 2 + H32 / 2, 0])
        stack_lab = shape_label("160", SX)
        feat = bar(0.45, HFEAT, FX, Y, 0.45)
        feat_lab = shape_label("128 features", FX)
        a_feat = arr([SX + 0.45, Y, 0], [FX - 0.45, Y, 0])
        heads_cap = T("heads added by Stable-Baselines3", 22, MUTED).move_to([-3.2, 2.45, 0])

        PX, PBASE, PH, PITCH = 3.9, 0.95, 6.0, 0.52
        pbars, plabs = VGroup(), VGroup()
        for i, p in enumerate(PROBS):
            x = PX + (i - 4) * PITCH
            rect = Rectangle(width=0.36, height=p * PH, stroke_color=GRAPH, stroke_width=2,
                             fill_color=GRAPH, fill_opacity=0.55)
            rect.move_to([x, PBASE + p * PH / 2, 0])
            pbars.add(rect)
            lab = T(POLICY_NAMES[i], 20, MUTED)
            lab.move_to([x, PBASE - (0.25 if i % 2 == 0 else 0.6), 0])
            plabs.add(lab)
        base_line = Line([PX - 2.45, PBASE, 0], [PX + 2.45, PBASE, 0], stroke_color=FAINT, stroke_width=2)
        pol_title = Tx(r"\pi(a \mid s)", size=36, color=INK).move_to([PX, 3.15, 0])
        pol_cap = T("9 actions", 22, MUTED).next_to(pol_title, RIGHT, buff=0.3)
        a_pol = arr([FX + 0.45, Y + 0.3, 0], [PX - 2.6, 1.9, 0], PROJ)
        v_box = RoundedRectangle(corner_radius=0.15, width=1.9, height=1.1, stroke_color=PROJ, stroke_width=3,
                                 fill_color=PANEL, fill_opacity=1.0).move_to([PX, -1.4, 0])
        v_txt = Tx(r"V(s)", size=40, color=INK).move_to(v_box)
        v_cap = T("value", 22, MUTED).next_to(v_box, DOWN, buff=0.15)
        a_val = arr([FX + 0.45, Y - 0.3, 0], [v_box.get_left()[0] - 0.1, -1.4, 0], PROJ)

        with self.beat("b03") as b:
            gone = VGroup(*blocks, *labs, *arrows, conv_lab, *stride_lab, a_flat, bar1152, l1152,
                          a_128, l128, cells, vec_lab, a_vec, l32)
            b.play(FadeOut(gone, shift=LEFT * 0.8),
                   bar128.animate.stretch_to_fit_height(H128).move_to(t128),
                   bar32.animate.stretch_to_fit_height(H32).move_to(t32), run_time=1.3)
            b.play(FadeIn(stack_lab, shift=UP * 0.15), Indicate(VGroup(bar128, bar32), color=HILITE), run_time=0.7)
            b.wait(b.until_word("squeezed") - 0.0)
            b.play(GrowArrow(a_feat), run_time=0.5)
            b.wait_until("feat")
            b.play(FadeIn(feat, shift=RIGHT * 0.2), FadeIn(feat_lab, shift=UP * 0.15), run_time=0.6)
            b.wait(b.until_word("Stable"))
            b.play(FadeIn(heads_cap, shift=DOWN * 0.1), GrowArrow(a_pol), GrowArrow(a_val), run_time=0.8)
            b.wait_until("policy")
            b.play(Create(base_line), FadeIn(pol_title, shift=DOWN * 0.1),
                   LaggedStart(*[GrowFromEdge(r, DOWN) for r in pbars], lag_ratio=0.08),
                   LaggedStart(*[FadeIn(l, shift=DOWN * 0.1) for l in plabs], lag_ratio=0.08),
                   FadeIn(pol_cap), run_time=1.4)
            b.wait_until("value")
            b.play(FadeIn(v_box, scale=0.8), FadeIn(v_txt, scale=0.8), FadeIn(v_cap, shift=UP * 0.1), run_time=0.6)

        # ---------------------------------------------------------------- b04
        diag = VGroup(bar128, bar32, stack_lab, a_feat, feat, feat_lab, a_pol, a_val, heads_cap, pbars, plabs,
                      base_line, pol_title, pol_cap, v_box, v_txt, v_cap)
        box = checkpoint_box(5.4, 32).move_to([0, 0.8, 0])
        fa0 = fighter(A0, 1, 1.4).move_to([-3.2, -2.0, 0])
        fa1 = fighter(A1, -1, 1.4).move_to([3.2, -2.0, 0])
        ar0 = arr([-0.8, box.get_bottom()[1] - 0.1, 0], [-3.0, -1.2, 0], A0, 5)
        ar1 = arr([0.8, box.get_bottom()[1] - 0.1, 0], [3.0, -1.2, 0], A1, 5)
        with self.beat("b04", tail=0.1) as b:
            b.wait(0.3)
            self.play(AnimationGroup(
                FadeOut(diag, target_position=box.get_center(), scale=0.12, run_time=2.4),
                Succession(Wait(1.5), FadeIn(box, scale=0.85, run_time=0.9)),
            ), run_time=2.4)
            b.wait(b.until_word("same"))
            b.play(Indicate(box[1], color=HILITE), run_time=0.8)
            b.wait_until("both")
            b.play(GrowArrow(ar0), GrowArrow(ar1), FadeIn(fa0, shift=UP * 0.2), FadeIn(fa1, shift=UP * 0.2),
                   run_time=0.7)
            b.play(FadeOut(*self.mobjects), run_time=max(0.3, min(0.6, b.remaining())))
