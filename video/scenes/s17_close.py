import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *


class S17_Close(NarratedScene):
    def construct(self):
        # ------------------------------------------------------------------ b01
        with self.beat("b01") as b:
            title = T("Arena Fighters", TITLE, INK).move_to([0, 2.2, 0])
            b.play(Write(title), run_time=1.2)
            chips = [Chip("40 × 20", ROW, font_size=HEADING - 6),
                     Chip("9 actions", GRAPH, font_size=HEADING - 6),
                     Chip("1 HP", A0, font_size=HEADING - 6)]
            row = VGroup(*chips).arrange(RIGHT, buff=0.7).move_to([0, 0.0, 0])
            for c, word in zip(chips, ("forty", "nine", "one")):
                b.wait(max(0.0, b.at_word(word) - b.elapsed()))
                b.play(FadeIn(c, shift=UP * 0.25), run_time=0.6)
            b.wait_until("honest")
            claim = VGroup(T("every claim", HEADING, INK), Tx(r"\rightarrow", size=HEADING, color=INK),
                           T("a saved artifact", HEADING, PROJ)).arrange(RIGHT, buff=0.35).move_to([0, 0.8, 0])
            b.play(FadeOut(row), FadeOut(title), run_time=0.5)
            b.play(FadeIn(claim, shift=UP * 0.2), run_time=0.7)
            arts = []
            for name in ("eval.json", "rank.json", "gate.json", "strategy-report.json"):
                lab = Mono(name, 20, INK)
                box = RoundedRectangle(corner_radius=0.15, width=lab.width + 0.5, height=0.6,
                                       stroke_color=ROW, stroke_width=2.5, fill_color=ROW, fill_opacity=0.08)
                lab.move_to(box)
                arts.append(VGroup(box, lab))
            arow = VGroup(*arts).arrange(RIGHT, buff=0.3).move_to([0, -0.7, 0])
            b.wait(max(0.0, b.at_word("failure") - b.elapsed()))
            t_land = max(1.0, b.at_word("artifact") - b.elapsed())
            b.play(LaggedStart(*[FadeIn(a, shift=UP * 0.25) for a in arts], lag_ratio=0.45), run_time=t_land)
            b.wait(max(0.0, b.remaining() - 0.6))
            b.play(FadeOut(claim), FadeOut(arow), run_time=0.5)

        # ------------------------------------------------------------------ b02
        with self.beat("b02") as b:
            specs = [("One network can play both sides, if the mirror is exact.", INK, NORMAL, "c1"),
                     ("A win rate can hide a fighter that never moves.", INK, NORMAL, "c2"),
                     ("The greedy action is not the policy.", HILITE, ITALIC, "c3")]
            lines = VGroup()
            for txt, col, sl, _ in specs:
                m = T(txt, 40, col, slant=sl)
                if m.width > 12.4:
                    m.scale_to_fit_width(12.4)
                lines.add(m)
            for i_, m in enumerate(lines):
                m.move_to([0, 0.95 - 0.95 * i_, 0])
            for m, (_, _, _, mk) in zip(lines, specs):
                b.wait_until(mk)
                b.play(Write(m), run_time=1.6)
            b.wait(max(0.0, b.remaining() - 0.1))

        # ------------------------------------------------------------------ b03
        with self.beat("b03") as b:
            b.play(FadeOut(lines), run_time=0.6)
            gh = Mono("github.com/jasperan/arena-fighters", HEADING - 8, INK).move_to([0, 0.7, 0])
            if gh.width > 11.5:
                gh.scale_to_fit_width(11.5)
            cmd = Mono("python scripts/train.py --mode watch", SMALL, PROJ).next_to(gh, DOWN, buff=0.6)
            cred = T("Animation: Manim Community Edition · Narration: Kokoro-82M, open-weight TTS", SMALL, MUTED)
            cred.next_to(cmd, DOWN, buff=1.0)
            if cred.width > 12:
                cred.scale_to_fit_width(12)
            b.play(Write(gh), run_time=1.6)
            b.play(FadeIn(cmd, shift=UP * 0.15), run_time=0.6)
            b.wait_until("thanks")
            b.play(FadeIn(cred, shift=UP * 0.15), run_time=0.7)
        self.silence(2.6)
        self.play(FadeOut(*self.mobjects), run_time=1.0)
