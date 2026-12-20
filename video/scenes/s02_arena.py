import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *


def at(b, t):
    """Hold until absolute beat offset t (seconds from beat start)."""
    d = t - b.elapsed()
    if d > 0.03:
        b.wait(d)


class S02_Arena(NarratedScene):
    def construct(self):
        play_chapter_card(self, "Part 1", "The arena")

        ar = arena_grid("classic", 0.3)
        ar.scale(0.85)
        ts = ar.tile_size()
        floor = ar.platforms[0]
        layer = VGroup(*ar.platforms[1:])          # the classic platforms above the floor
        centre = ar.frame.get_center()

        # ------------------------------------------------------------------ b01: the grid
        with self.beat("b01") as b:
            top = Brace(Line(ar.frame.get_corner(UL), ar.frame.get_corner(UR)), UP, buff=0.08, color=MUTED)
            t40 = T("40", LABEL + 4, HILITE).next_to(top, UP, buff=0.06)
            left = Brace(Line(ar.frame.get_corner(UL), ar.frame.get_corner(DL)), LEFT, buff=0.08, color=MUTED)
            t20 = T("20", LABEL + 4, HILITE).next_to(left, LEFT, buff=0.08)

            b.play(Create(ar.frame), Create(ar.lines, lag_ratio=0.02), until="w")
            b.play(GrowFromCenter(top), FadeIn(t40, shift=DOWN * 0.15), run_time=0.7)
            b.wait_until("h")
            b.play(GrowFromCenter(left), FadeIn(t20, shift=RIGHT * 0.15), run_time=0.7)

            cell = Square(side_length=ts, stroke_color=HILITE, stroke_width=4).move_to(ar.c(20, 5))
            at(b, 3.9)
            b.play(Create(cell), run_time=0.8)
            b.wait_until("empty")
            lab_e = T("empty", SMALL, HILITE).next_to(cell, UP, buff=0.12)
            b.play(FadeIn(lab_e, shift=UP * 0.1), Indicate(cell, color=HILITE, scale_factor=1.5), run_time=0.6)

            b.wait_until("solid")
            lab_s = T("solid", SMALL, ROW).move_to(ar.c(8, 7.2))
            b.play(FadeIn(floor), LaggedStart(*[FadeIn(r) for r in layer], lag_ratio=0.15),
                   FadeIn(lab_s, shift=UP * 0.1), run_time=1.0)
            at(b, 6.9)
            row0 = Rectangle(width=ar.frame.width, height=ts, stroke_color=HILITE, stroke_width=3,
                             fill_color=HILITE, fill_opacity=0.15).move_to(ar.c(19.5, 0))
            row19 = row0.copy().move_to(ar.c(19.5, 19))
            y0 = T("y = 0", SMALL + 2, HILITE).next_to(row0, RIGHT, buff=0.15)
            y19 = T("y = 19", SMALL + 2, HILITE).next_to(row19, RIGHT, buff=0.15)
            b.play(FadeOut(VGroup(cell, lab_e, lab_s)), FadeIn(row0), run_time=0.4)
            b.play(FadeIn(y0, shift=LEFT * 0.15), run_time=0.5)
            at(b, b.at_word("floor") - 0.1)
            b.play(FadeIn(row19), run_time=0.4)
            b.play(FadeIn(y19, shift=LEFT * 0.15), run_time=0.5)

        # ------------------------------------------------------------------ b02: four named maps
        with self.beat("b02") as b:
            pos = np.array([0, 3.05, 0])
            state = {"label": None, "layer": layer}

            def swap(key, rt=0.45):
                new_label = T(key, HEADING, INK).move_to(pos)
                anims = [FadeIn(new_label, shift=UP * 0.12)]
                if state["label"] is not None:
                    anims.insert(0, FadeOut(state["label"], shift=UP * 0.12))
                new_layer = VGroup(*ar.platforms_for(key)[1:])
                if len(state["layer"]):
                    anims.append(FadeOut(state["layer"]))
                if len(new_layer):
                    anims.append(FadeIn(new_layer))
                state["label"], state["layer"] = new_label, new_layer
                return AnimationGroup(*anims, lag_ratio=0.0), rt

            b.play(FadeOut(VGroup(top, t40, left, t20, row0, row19, y0, y19)), run_time=0.7)
            b.wait_until("classic")
            state["label"] = T("classic", HEADING, INK).move_to(pos)
            b.play(Write(state["label"]), ShowPassingFlash(
                VGroup(*[r[1].copy().set_stroke(HILITE, 6) for r in layer]), time_width=0.8), run_time=0.6)
            for key in ("flat", "split", "tower"):
                b.wait_until(key)
                a, rt = swap(key)
                b.play(a, run_time=rt)
            at(b, 3.9)
            b.play(Indicate(state["label"], color=HILITE), run_time=0.8)
            b.wait_until("random")
            chip = Chip("--randomize-maps", PROJ).move_to([4.5, 3.05, 0])
            b.play(FadeIn(chip, shift=LEFT * 0.2), run_time=0.4)
            for key in ("split", "classic"):
                a, rt = swap(key, 0.35)
                b.play(a, run_time=rt)
            layer = state["layer"]
            name_lab = state["label"]

        # ------------------------------------------------------------------ b03: mirror symmetry
        with self.beat("b03") as b:
            axis = DashedLine(ar.frame.get_top() + UP * 0.15, ar.frame.get_bottom() + DOWN * 0.15,
                              color=HILITE, dash_length=0.12, stroke_width=3)
            b.play(FadeOut(VGroup(chip, name_lab)), run_time=0.4)
            b.play(Create(axis), until="mirror")
            left_runs = VGroup(layer[0], layer[3]).copy()
            left_runs.set_stroke(HILITE, 3).set_fill(HILITE, 0.35)
            b.play(Indicate(VGroup(layer[0], layer[3]), color=HILITE), FadeIn(left_runs), run_time=0.5)
            b.play(Rotate(left_runs, PI, axis=UP, about_point=centre), run_time=1.2)
            at(b, 2.9)
            enforced = Chip("enforced by a test", PROJ).move_to([0, 3.05, 0])
            b.play(FadeIn(enforced, shift=DOWN * 0.15), FadeOut(left_runs), run_time=0.5)

            at(b, 4.2)
            a0 = fighter(A0, 1, ts).place(ar, 5, 18)
            a1 = fighter(A1, -1, ts).place(ar, 34, 18)
            b.play(FadeOut(enforced), FadeIn(a0, shift=DOWN * 0.15), FadeIn(a1, shift=DOWN * 0.15), run_time=0.6)
            world = VGroup(floor, layer, a0, a1)
            at(b, 5.4)
            b.play(Rotate(world, PI, axis=UP, about_point=centre), run_time=1.3)
            same = VGroup(check_mark(0.3), T("the world looks the same", LABEL, PROJ)).arrange(RIGHT, buff=0.2)
            same.move_to([0, 3.05, 0])
            at(b, 7.0)
            b.play(FadeIn(same, shift=DOWN * 0.15), run_time=0.6)
            at(b, 8.4)
            b.play(Rotate(world, PI, axis=UP, about_point=centre), FadeOut(same), run_time=0.8)
            b.play(FadeOut(VGroup(a0, a1)), run_time=0.4)

            b.wait_until("broke")
            old_layer = VGroup(*ar.platforms_for(CLASSIC_OLD, color=HOT)[1:])
            b.play(FadeOut(layer), FadeIn(old_layer), run_time=0.5)
            ghost = old_layer.copy()
            ghost.set_fill(opacity=0).set_stroke(HILITE, 3)
            b.play(FadeIn(ghost), run_time=0.2)
            b.play(Rotate(ghost, PI, axis=UP, about_point=centre), run_time=0.8)
            diverge = T("mirrored actions diverge at tick 12", LABEL, HOT).move_to([0, -3.0, 0])
            b.play(Write(diverge), run_time=0.9)
            b.wait_until("tick")
            new_layer = VGroup(*ar.platforms_for("classic")[1:])
            fixed = Chip("fixed", PROJ).move_to([0, 3.05, 0])
            b.play(ReplacementTransform(old_layer, new_layer), FadeOut(ghost), FadeOut(diverge),
                   FadeIn(fixed, shift=DOWN * 0.15), run_time=0.7)
            layer = new_layer

        # ------------------------------------------------------------------ b04: spawns
        with self.beat("b04") as b:
            world = VGroup(ar.lines, ar.frame, floor, layer)
            bottom = ar.frame.get_bottom()
            b.play(FadeOut(VGroup(fixed, axis)),
                   world.animate.scale(1.45, about_point=bottom).shift(UP * 0.65), run_time=1.2)
            ts = ar.tile_size()
            band = Rectangle(width=34 * ts, height=ts, stroke_color=HILITE, stroke_width=3,
                             fill_color=HILITE, fill_opacity=0.12).move_to(ar.c(19.5, 18))
            row_lab = T("row 18", LABEL, HILITE).move_to(ar.c(19.5, 15.6))
            at(b, 1.2)
            b.play(FadeIn(band), FadeIn(row_lab, shift=DOWN * 0.1), run_time=0.6)

            a0 = fighter(A0, 1, ts).place(ar, 5, 18)
            a1 = fighter(A1, -1, ts).place(ar, 34, 18)
            lab5 = T("column 5", SMALL + 2, A0).next_to(ar.c(5, 19) + DOWN * ts * 0.5, DOWN, buff=0.15)
            lab34 = T("column 34", SMALL + 2, A1).next_to(ar.c(34, 19) + DOWN * ts * 0.5, DOWN, buff=0.15)
            b.wait_until("spawn")
            b.play(FadeIn(a0, shift=DOWN * 0.2), FadeIn(lab5, shift=UP * 0.1), Flash(a0, color=A0, flash_radius=0.5),
                   run_time=0.5)
            at(b, 3.15)
            b.play(FadeIn(a1, shift=DOWN * 0.2), FadeIn(lab34, shift=UP * 0.1), Flash(a1, color=A1, flash_radius=0.5),
                   run_time=0.5)

            span0 = Rectangle(width=5 * ts, height=ts, stroke_color=HILITE, stroke_width=3).move_to(ar.c(5, 18))
            span1 = Rectangle(width=5 * ts, height=ts, stroke_color=HILITE, stroke_width=3).move_to(ar.c(34, 18))
            at(b, 4.4)
            b.play(FadeOut(band), FadeOut(row_lab), Create(span0), Create(span1), run_time=0.9)

            t = ValueTracker(0)
            x0, x1 = a0.get_center()[0], a1.get_center()[0]
            a0.add_updater(lambda m: m.set_x(x0 + t.get_value() * ts))
            a1.add_updater(lambda m: m.set_x(x1 - t.get_value() * ts))
            cap = Tx(r"\text{offset} \in [-2,\,2]", size=LABEL + 4, color=HILITE)
            now = T("this episode:", LABEL, MUTED)
            val = DecimalNumber(0, num_decimal_places=0, include_sign=True, font_size=36, color=HILITE)
            val.add_updater(lambda m: m.set_value(round(t.get_value())).next_to(now, RIGHT, buff=0.2))
            line1 = VGroup(cap, now, val)
            now.next_to(cap, RIGHT, buff=0.7)
            val.next_to(now, RIGHT, buff=0.2)
            line1.move_to([0, -2.55, 0])
            b.wait_until("jitter")
            b.play(FadeOut(VGroup(lab5, lab34)), FadeIn(line1, shift=UP * 0.15), run_time=0.4)
            b.play(t.animate.set_value(-2), run_time=0.9, rate_func=smooth)
            b.play(t.animate.set_value(2), run_time=1.0, rate_func=smooth)
            b.play(t.animate.set_value(0), run_time=0.7, rate_func=smooth)
            axis2 = DashedLine(ar.c(19.5, 19) + DOWN * ts * 0.5, ar.c(19.5, 5), color=HILITE,
                               dash_length=0.12, stroke_width=3)
            at(b, 10.4)
            b.play(Create(axis2), Indicate(a0, color=HILITE), Indicate(a1, color=HILITE), run_time=0.8)
            at(b, 11.5)
            b.play(FadeOut(axis2), FadeOut(line1), FadeOut(span0), FadeOut(span1), run_time=0.4)

            icons = VGroup()
            for i in range(6):
                box = RoundedRectangle(corner_radius=0.08, width=1.0, height=0.46, stroke_color=ROW, stroke_width=2.5)
                d0 = Dot(radius=0.07, color=A0).move_to(box.get_center() + LEFT * 0.3)
                d1 = Dot(radius=0.07, color=A1).move_to(box.get_center() + RIGHT * 0.3)
                icons.add(VGroup(box, d0, d1))
            icons.arrange(RIGHT, buff=0.3).move_to([0, -2.45, 0])
            at(b, 11.9)
            b.play(LaggedStart(*[FadeIn(ic, shift=UP * 0.1) for ic in icons], lag_ratio=0.15), run_time=1.2)
            before = T("before: N rounds = 1 episode replayed", LABEL, HOT).move_to([0, -3.1, 0])
            b.wait_until("replay")
            b.play(Write(before), *[ic[0].animate.set_stroke(HOT) for ic in icons], run_time=0.6)
            after = T("after: real variation", LABEL, PROJ).move_to([0, -3.1, 0])
            at(b, 14.35)
            shifts = [0.0, -0.14, 0.1, 0.16, -0.1, 0.05]
            b.play(FadeOut(before), run_time=0.2)
            b.play(FadeIn(after), *[ic[0].animate.set_stroke(PROJ) for ic in icons],
                   *[VGroup(ic[1]).animate.shift(RIGHT * s) for ic, s in zip(icons, shifts)],
                   *[ic[2].animate.shift(LEFT * s) for ic, s in zip(icons, shifts)], run_time=0.6)
            rem = b.remaining()
            at(b, b.elapsed() + max(0.0, rem - 0.5))
            self.play(FadeOut(*self.mobjects), run_time=0.6)
