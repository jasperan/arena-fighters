import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *

PARTS = [
    ("1", "The arena", "tiles, physics, senses, rewards", ROW, INK),
    ("2", "One brain, two fighters", "network, mirror, PPO, league", GRAPH, INK),
    ("3", "Measuring a fighter", "rivals, diagnostics, gates", PROJ, INK),
    ("4", "The trench gunner", "twenty cycles to crack one failure", HOT, HOT),
]
NOGAIN = [i for i in range(1, 23) if CYCLES[i] == "nogain"]
GAINS = [i for i in range(1, 23) if CYCLES[i] == "gain"]


class S01_TheMap(NarratedScene):
    def construct(self):
        # ------------------------------------------------------------------ b01
        with self.beat("b01") as b:
            header = SectionHeader("Arena Fighters", "github.com/jasperan/arena-fighters")
            f0 = fighter(A0, 1, 1.1).move_to([-4.6, -0.05, 0])
            f1 = fighter(A1, -1, 1.1).move_to([4.6, -0.05, 0])
            floor = VGroup(*[Line([a, -0.65, 0], [a + 2.6, -0.65, 0], stroke_color=ROW, stroke_width=3) for a in (-5.9, 3.3)])
            backdrop = Group(f0, f1, floor)
            b.play(Write(header.title), FadeIn(header.subtitle, shift=RIGHT * 0.2), Create(floor),
                   FadeIn(f0, shift=UP * 0.3), FadeIn(f1, shift=UP * 0.3), run_time=1.2)
            header.set_z_index(2)
            chips = [Chip("PettingZoo ParallelEnv", ROW, font_size=BODY),
                     Chip("PPO · Stable-Baselines3", GRAPH, font_size=BODY),
                     Chip("one network, both sides", PROJ, font_size=BODY)]
            chip_g = VGroup(*chips).arrange(DOWN, buff=0.55).scale(1.2).move_to([0, 0.1, 0])
            for ch in chips:
                ch.set_z_index(5)
            b.wait_until("env")
            b.play(FadeIn(chips[0], shift=RIGHT * 0.3), run_time=0.7)
            b.wait_until("ppo")
            b.play(FadeIn(chips[1], shift=RIGHT * 0.3), run_time=0.7)
            b.wait_until("both")
            b.play(FadeIn(chips[2], shift=RIGHT * 0.3), run_time=0.7)
            b.play(Flash(f0, color=A0, flash_radius=0.7), Flash(f1, color=A1, flash_radius=0.7), run_time=0.8)

        # ------------------------------------------------------------------ b02
        with self.beat("b02") as b:
            b.play(*[FadeOut(m) for m in (*chips, backdrop, header)], run_time=0.7)
            items = []
            ys = [2.0, 0.7, -0.6, -1.9]
            for (num, title, sub, col, tcol), y in zip(PARTS, ys):
                n = T(num, 52, col, weight=BOLD)
                t = T(title, 48, tcol)
                s = T(sub, 28, MUTED)
                row = VGroup(n, VGroup(t, s).arrange(DOWN, buff=0.1, aligned_edge=LEFT)).arrange(
                    RIGHT, buff=0.45, aligned_edge=UP)
                row.move_to([-4.5 + row.width / 2, y, 0])
                items.append(row)
            for i, mark in enumerate(["p1", "p2", "p3", "p4"]):
                b.wait_until(mark)
                b.play(FadeIn(items[i], shift=RIGHT * 0.4), run_time=0.7)
                b.play(Indicate(items[i][1][0], color=HILITE if i < 3 else HOT, scale_factor=1.06), run_time=0.6)
            b.wait(b.remaining())

        # ------------------------------------------------------------------ b03
        with self.beat("b03") as b:
            strip = cycle_strip()
            strip.move_to([0, 0.3, 0])
            b.play(*[FadeOut(r) for r in items], run_time=0.6)
            step = T("one change → one measurement", LABEL + 2, MUTED).move_to([0, 1.6, 0])
            b.play(FadeIn(step, shift=DOWN * 0.15), run_time=0.6)
            b.wait_until("loop")
            b.play(LaggedStart(*[AnimationGroup(FadeIn(c, shift=UP * 0.2), FadeIn(n))
                                 for c, n in zip(strip.cells, strip.nums)], lag_ratio=0.12, run_time=2.0))
            hl = SurroundingRectangle(strip.cell(1), color=HILITE, buff=0.07, stroke_width=4)
            b.play(Create(hl), run_time=0.4)
            # a single cycle: the highlight steps along three cells while the narrator describes one cycle
            tgt = strip.cell(3)
            b.play(hl.animate.move_to(tgt), run_time=0.5)
            b.wait(max(0, b.until("gain") - 0.8))
            b.play(FadeOut(hl), FadeOut(step), run_time=0.4)
            b.wait_until("gain")
            planned = T("planned", SMALL + 2, MUTED).next_to(strip.nums[21], DOWN, buff=0.1)
            legend = VGroup(
                VGroup(Square(0.26, stroke_color=PROJ, stroke_width=2, fill_color=PROJ, fill_opacity=0.85),
                       T("gain", LABEL, PROJ)).arrange(RIGHT, buff=0.15),
                VGroup(Square(0.26, stroke_color=HOT, stroke_width=2, fill_color=HOT, fill_opacity=0.85),
                       T("no gain", LABEL, HOT)).arrange(RIGHT, buff=0.15),
            ).arrange(RIGHT, buff=0.8).move_to([0, 1.7, 0])
            b.play(strip.colour_anim(lag=0.06, run_time=1.6), FadeIn(legend, shift=DOWN * 0.15),
                   FadeIn(planned), run_time=1.6)
            b.wait_until("stop")
            cap = T("3 no-gain in a row → stop", LABEL + 4, MUTED).move_to([0, -1.7, 0])
            b.play(FadeIn(cap, shift=UP * 0.15), run_time=0.7)
            b.play(Indicate(cap, color=HILITE, scale_factor=1.06), run_time=0.7)
            b.wait(b.remaining())

        # ------------------------------------------------------------------ b04
        with self.beat("b04") as b:
            count = T("22 cycles logged", HEADING, INK).move_to([0, 2.6, 0])
            b.play(FadeOut(legend), FadeOut(cap), FadeIn(count, shift=DOWN * 0.2), run_time=0.8)
            b.wait_until("most")
            b.play(LaggedStart(*[Indicate(strip.cell(i), color=PROJ, scale_factor=1.35) for i in GAINS],
                               lag_ratio=0.06, run_time=1.2))
            b.wait_until("misses")
            ticks = VGroup(*[Triangle().scale(0.11).rotate(PI).set_fill(HOT, 1).set_stroke(width=0)
                             .next_to(strip.cell(i), UP, buff=0.12) for i in NOGAIN])
            b.play(LaggedStart(*[FadeIn(t, shift=DOWN * 0.25) for t in ticks], lag_ratio=0.12, run_time=0.9))
            b.play(LaggedStart(*[Indicate(strip.cell(i), color=HOT, scale_factor=1.35) for i in NOGAIN],
                               lag_ratio=0.1, run_time=0.9))
            b.wait(max(0, b.remaining() - 1.0))
            self.play(FadeOut(strip), FadeOut(ticks), FadeOut(count), FadeOut(planned), run_time=min(1.0, max(0.3, b.remaining())))
