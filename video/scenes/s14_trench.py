import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *


def at(b, t):
    """Hold until absolute beat offset t (seconds from beat start)."""
    d = t - b.elapsed()
    if d > 0.03:
        b.wait(d)


def lerp_pt(a, b_, t):
    return a + (b_ - a) * t


def window(a, a0, a1, a2, a3):
    """0 -> 1 between a0..a1, hold to a2, back to 0 by a3."""
    if a <= a0 or a >= a3:
        return 0.0
    if a < a1:
        return (a - a0) / (a1 - a0)
    if a <= a2:
        return 1.0
    return 1.0 - (a - a2) / (a3 - a2)


class S14_Trench(NarratedScene):
    def volley(self, ar, fl, fr, T=1.45, extra=()):
        """Both trench gunners fire along the floor row; each ducks as the other's bullet arrives."""
        ts = ar.tile_size()
        yb = ar.c(0, 18)[1] - ts / 2 + 0.8 * ts
        sL = np.array([ar.c(6, 18)[0], yb, 0])
        eL = np.array([ar.c(34, 18)[0], yb, 0])
        sR = np.array([ar.c(33, 18)[0], yb, 0])
        eR = np.array([ar.c(5, 18)[0], yb, 0])
        bl, br = bullet(A0, ts), bullet(A0, ts)
        bl.move_to(sL)
        br.move_to(sR)
        fl.save_state()
        fr.save_state()
        group = VGroup(bl, br, fl, fr)

        def upd(_m, a):
            bl.move_to(lerp_pt(sL, eL, a))
            br.move_to(lerp_pt(sR, eR, a))
            d = 1 - 0.45 * window(a, 0.66, 0.74, 0.9, 0.97)
            for f in (fl, fr):
                f.restore()
                f.stretch(d, 1, about_edge=DOWN)

        self.add(bl, br)
        self.play(UpdateFromAlphaFunc(group, upd, rate_func=linear), *extra, run_time=T)
        self.remove(bl, br)
        fl.restore()
        fr.restore()

    def construct(self):
        play_chapter_card(self, "Part 4", "The trench gunner", color=HOT)

        # ------------------------------------------------------------------ b01: the 0.845 bar
        with self.beat("b01") as b:
            header = T("Cycle 4 · the ducker", HEADING, INK).move_to([0, 3.05, 0])
            duck = Fighter(A0, 1, 0.7).next_to(header, LEFT, buff=0.5, aligned_edge=DOWN)
            duck.shift(DOWN * 0.04)
            chip_steps = Chip("1M steps", ROW, font_size=24)
            chip_rew = Chip("anti_stall", HOT, font_size=24)
            chip_maps = Chip("classic + flat", ROW, font_size=24)
            chips = VGroup(chip_steps, chip_rew, chip_maps).arrange(RIGHT, buff=0.5).move_to([0, 2.1, 0])

            bw = 9.0
            bar_track = RoundedRectangle(corner_radius=0.1, width=bw, height=0.5, stroke_color=MUTED,
                                         stroke_width=2, fill_color=PANEL, fill_opacity=1).move_to([0, -0.2, 0])
            win_v = ValueTracker(0.0)

            def mk_fill():
                v = float(np.clip(win_v.get_value(), 0, 1))
                wd = max(0.001, v * (bw - 0.1))
                r = Rectangle(width=wd, height=0.38, stroke_width=0,
                              fill_color=interpolate_color(ManimColor(HOT), ManimColor(PROJ), float(np.clip(v / 0.15, 0, 1))),
                              fill_opacity=0.9 if v > 0.0005 else 0.0)
                r.move_to(bar_track.get_left() + RIGHT * (0.05 + wd / 2))
                return r

            bar_fill = always_redraw(mk_fill)
            num = DecimalNumber(0.0, num_decimal_places=3, font_size=72, color=HOT)
            num.add_updater(lambda m: m.set_value(win_v.get_value()).set_color(
                interpolate_color(ManimColor(HOT), ManimColor(PROJ), float(np.clip(win_v.get_value() / 0.15, 0, 1)))))
            num.move_to([0, 1.0, 0])
            num.add_updater(lambda m: m.move_to([0, 1.0, 0]))
            ticks = VGroup()
            for v in (0, 0.5, 1.0):
                x = bar_track.get_left()[0] + v * bw
                tk = Line([x, bar_track.get_bottom()[1] - 0.05, 0], [x, bar_track.get_bottom()[1] - 0.2, 0],
                          stroke_color=MUTED, stroke_width=2)
                ticks.add(VGroup(tk, T(f"{v:g}", SMALL, MUTED).next_to(tk, DOWN, buff=0.08)))
            bar_title = T("mean win rate", LABEL, MUTED).next_to(bar_track, UP, buff=0.15).align_to(bar_track, LEFT)
            kill = Chip("every scripted archetype dead in 10–33 ticks", PROJ, font_size=26).move_to([0, -1.9, 0])

            b.play(FadeIn(header, shift=DOWN * 0.2), FadeIn(duck, shift=DOWN * 0.2), run_time=0.7)
            b.play(duck.duck_anim(0.25), run_time=0.25)
            at(b, 1.6)
            b.play(Indicate(header, color=HILITE, scale_factor=1.06), duck.stand_anim(0.25), run_time=0.8)
            b.wait_until("million")
            b.play(FadeIn(chip_steps, shift=UP * 0.15), run_time=0.45)
            at(b, b.at_word("anti-stall"))
            b.play(FadeIn(chip_rew, shift=UP * 0.15), run_time=0.45)
            at(b, b.at_word("classic"))
            b.play(FadeIn(chip_maps, shift=UP * 0.15), run_time=0.45)
            at(b, b.at_word("Mean"))
            b.play(FadeIn(bar_track), FadeIn(ticks), FadeIn(bar_title, shift=UP * 0.15), run_time=0.6)
            b.wait_until("zero")
            self.add(bar_fill)
            b.play(FadeIn(num, scale=1.2), run_time=0.5)
            b.wait_until("win")
            b.play(win_v.animate.set_value(0.845), run_time=1.6, rate_func=smooth)
            at(b, b.at_word("killed"))
            b.play(FadeIn(kill, shift=UP * 0.15), run_time=0.6)
            b.play(Indicate(kill.label, color=HILITE), run_time=0.9)

        # ------------------------------------------------------------------ b02: the trench gunner
        with self.beat("b02") as b:
            ar = arena_grid("flat", cell=0.3).move_to([0, 0.5, 0])
            fl = Fighter(A0, 1, 0.3).place(ar, 5, 18)
            fr = Fighter(A0, -1, 0.3).place(ar, 34, 18)
            world = VGroup(ar, fl, fr)
            caption = T("100K vs 500K vs 1M: 100% draws, 0 damage", 24, MUTED).move_to([0, -3.0, 0])
            map_tag = T("flat", SMALL, MUTED).next_to(ar, UP, buff=0.05).align_to(ar, LEFT)

            b.play(FadeOut(VGroup(header, duck, chips, bar_track, bar_fill, num, ticks, bar_title, kill)),
                   FadeIn(ar.frame), FadeIn(ar.lines), run_time=0.6)
            b.play(FadeIn(ar.platforms, shift=UP * 0.1), run_time=0.5)
            b.play(FadeIn(fl, shift=DOWN * 0.15), FadeIn(fr, shift=DOWN * 0.15), run_time=0.5)
            b.wait_until("draws")
            dl = ar.frame.get_corner(DL)
            b.play(world.animate.scale(2.0, about_point=dl).shift(np.array([-0.2, 0.7, 0])),
                   FadeIn(caption, shift=UP * 0.15), run_time=0.8)
            self.volley(ar, fl, fr, 1.45)
            while b.until("trench") > 1.75:
                self.volley(ar, fl, fr, 1.45)
            b.wait_until("trench")

            meter = still_meter(8.0, 0.0, "stand-still rate").move_to([-2.2, -2.3, 0])
            meter.title.shift(UP * 0.5)
            meter.fill_color_now = HOT
            target_c = np.array([-2.2, 1.3, 0])
            s = 0.72
            b.play(world.animate.scale(s / 2.0).move_to(target_c),
                   caption.animate.move_to([-2.2, 1.3 + 2.16 - 0.4, 0]),
                   FadeIn(meter, shift=UP * 0.2), run_time=0.9)
            b.play(meter.tracker.animate.set_value(1.0), run_time=1.0, rate_func=smooth)
            while b.until("rusher") > 1.7:
                self.volley(ar, fl, fr, 1.45)
            b.wait_until("rusher")
            chip_h = T("rusher beats it", 26, MUTED).move_to([4.5, 2.6, 0])
            chip_c = Chip("classic: 6 – 0", HOT, font_size=26).move_to([4.5, 1.8, 0])
            chip_f = Chip("flat: 6 – 0", HOT, font_size=26).move_to([4.5, 0.95, 0])
            b.play(FadeIn(chip_h, shift=LEFT * 0.2), run_time=0.3)
            b.play(FadeIn(chip_c, shift=LEFT * 0.2), run_time=0.45)
            b.play(FadeIn(chip_f, shift=LEFT * 0.2), run_time=0.45)
            at(b, b.at_word("nothing,"))
            b.play(Indicate(chip_c.label, color=HILITE), Indicate(chip_f.label, color=HILITE), run_time=0.9)

        # ------------------------------------------------------------------ b03: replay table
        with self.beat("b03") as b:
            rows = [list(r) for r in SPATIAL]
            table = RowTable(["run", "stand-still", "travel / ep", "spawn camp"], rows,
                             col_widths=[2.4, 2.7, 2.9, 2.7], header_color=ROW, font_size=30).move_to([0, 0.5, 0])
            b.play(FadeOut(VGroup(world, caption, meter, chip_h, chip_c, chip_f)), run_time=0.6)
            b.play(FadeIn(table.frame), FadeIn(table.rules), *[FadeIn(h, shift=DOWN * 0.1) for h in table.header_cells],
                   run_time=0.6)
            b.play(LaggedStart(*[FadeIn(table.row(r), shift=RIGHT * 0.15) for r in range(4)], lag_ratio=0.35),
                   run_time=1.6)
            b.wait_until("camp")
            rect_hot = table.row_rect(1, HOT)
            b.play(Create(rect_hot), Indicate(table.cell(1, 3), color=HOT, scale_factor=1.3), run_time=0.9)
            b.wait_until("less")
            rect_ok = table.row_rect(3, PROJ)
            b.play(FadeOut(rect_hot), Create(rect_ok), Indicate(table.cell(3, 3), color=PROJ, scale_factor=1.3),
                   run_time=0.9)
            b.wait_until("far")
            ratio = Chip("9.6 vs 4.0 · 2.4× as far", PROJ, font_size=LABEL).move_to([0, -2.45, 0])
            b.play(Indicate(table.cell(3, 2), color=PROJ, scale_factor=1.3),
                   Indicate(table.cell(0, 2), color=MUTED, scale_factor=1.3),
                   FadeIn(ratio, shift=UP * 0.15), run_time=1.0)

        # ------------------------------------------------------------------ b04: the levers
        with self.beat("b04") as b:
            strip = cycle_strip(0.42, 0.1).move_to([0, 3.0, 0])
            levers = [("league", "mixed league", [7, 9, 11]), ("jitter", "spawn jitter", [7]),
                      ("entropy", "entropy bonus", [15]), ("distance", "distance penalty", [16, 19]),
                      ("cooldown", "duck cooldown", [17, 18])]
            chips4 = [Chip(txt, ROW, font_size=26) for _, txt, _ in levers]
            row1 = VGroup(*chips4[:3]).arrange(RIGHT, buff=0.4).move_to([0, 1.55, 0])
            row2 = VGroup(*chips4[3:]).arrange(RIGHT, buff=0.4).move_to([0, 0.65, 0])
            crosses = [cross_mark(0.26, HOT, 5).move_to(c.box.get_corner(UR) + np.array([-0.02, 0.0, 0]))
                       for c in chips4]
            for x in crosses:
                x.set_z_index(5)

            def ring(i):
                cell = strip.cell(i)
                num_ = strip.nums[i - 1]
                top = cell.get_top()[1] + 0.07
                bot = num_.get_bottom()[1] - 0.07
                r = Rectangle(width=0.5, height=top - bot, stroke_color=HILITE, stroke_width=3)
                r.move_to([cell.get_center()[0], (top + bot) / 2, 0])
                return r

            b.play(FadeOut(VGroup(table, rect_ok, ratio)), FadeIn(strip), run_time=0.6)
            strip.cells.set_z_index(1)
            b.play(strip.colour_anim(lag=0.04, run_time=1.2))
            cur = VGroup()
            for k, (mark, _, cells) in enumerate(levers):
                b.wait_until(mark)
                rings = VGroup(*[ring(i) for i in cells])
                new = VGroup(rings)
                anims = [FadeIn(chips4[k], shift=UP * 0.15), FadeIn(new)]
                if len(cur):
                    anims.append(FadeOut(cur))
                b.play(*anims, run_time=0.4)
                b.play(Create(crosses[k]), run_time=0.3)
                cur = new
            at(b, 6.7)
            b.play(FadeOut(cur), run_time=0.4)
            meter2 = still_meter(9.0, 0.0, "stand-still rate").move_to([0, -1.75, 0])
            meter2.title.shift(UP * 0.5)
            meter2.fill_color_now = HOT
            cap = T("0.998 to 1.000, every run", 26, HOT).move_to([0, -3.0, 0])
            b.wait_until("one")
            b.play(FadeIn(meter2, shift=UP * 0.2), run_time=0.4)
            b.play(meter2.tracker.animate.set_value(1.0), FadeIn(cap, shift=UP * 0.15), run_time=0.8)
        self.silence(1.0)
        self.play(FadeOut(*self.mobjects), run_time=0.9)
