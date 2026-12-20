import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *

# Illustrative: digests ('3f9a…' etc.) and the sibling file names in the manifest panel are made up for the picture.
MODES = ["train", "watch", "replay", "analyze", "eval", "compare", "gate", "suite", "rank", "rank_gate",
         "promotion_audit", "audit_summary", "artifact_index", "strategy_report", "long_run_manifest",
         "long_run_check", "long_run_status", "league_health", "checkpoint_trust_manifest"]


def at(b, t):
    b.wait(max(0.0, t - b.elapsed()))


def mono_chip(text, color=ROW, size=20, pad=0.4, h=None):
    lab = Mono(text, size, color)
    h = h or size / 20 * 0.52
    box = RoundedRectangle(corner_radius=h / 2, width=lab.width + pad, height=h, stroke_color=color,
                           stroke_width=2.5, fill_color=color, fill_opacity=0.1)
    lab.move_to(box)
    return VGroup(box, lab)


def stage_box(text, color, w, h=0.9, size=26):
    box = RoundedRectangle(corner_radius=0.2, width=w, height=h, stroke_color=color, stroke_width=3.5,
                           fill_color=color, fill_opacity=0.12)
    lab = Mono(text, size, color).move_to(box)
    return box, lab


def zip_card(name, color, w=3.6, h=1.4):
    box = RoundedRectangle(corner_radius=0.18, width=w, height=h, stroke_color=color, stroke_width=3.5,
                           fill_color=PANEL, fill_opacity=1)
    lab = Mono(name, 28, INK).move_to(box)
    return VGroup(box, lab)


class S13_Promotion(NarratedScene):
    def construct(self):
        # ------------------------------------------------------------ b01
        with self.beat("b01") as b:
            card = zip_card("ppo_500K.zip", GRAPH, 3.8, 1.4).move_to([-4.5, 1.6, 0])
            b.play(FadeIn(card, shift=RIGHT * 0.3), run_time=0.8)
            b.wait(b.until_word("code,"))
            caption = T("code, not data", 44, HILITE).move_to([0.0, 1.6, 0])
            b.play(Write(caption), run_time=1.0)
            at(b, 2.5)
            b.play(Indicate(card[1], color=HILITE), run_time=0.9)
            b.wait_until("pickle")
            tag = Chip("cloudpickle → code on load", HOT, font_size=26).move_to([-3.5, 0.45, 0])
            b.play(FadeOut(caption), FadeIn(tag, shift=UP * 0.2), run_time=0.7)
            b.wait_until("manifest")
            arrow = Arrow([-2.55, 1.6, 0], [-1.4, 1.6, 0], buff=0, color=ROW, stroke_width=5)
            digest = mono_chip("sha256: 3f9a…", ROW, 26).move_to([0.3, 1.6, 0])
            sha_lab = T("SHA-256", 24, MUTED).next_to(arrow, UP, buff=0.12)
            panel = RoundedRectangle(corner_radius=0.18, width=8.2, height=2.8, stroke_color=PROJ, stroke_width=3,
                                     fill_color=PANEL, fill_opacity=1).move_to([1.6, -1.4, 0])
            ptitle = Mono("checkpoint-trust-manifest.json", 24, PROJ).move_to(panel.get_top() + DOWN * 0.4)
            names = ["ppo_100K.zip", "ppo_500K.zip", "ppo_final.zip"]
            digs = ["sha256 c04e…", "sha256 3f9a…", "sha256 b72d…"]
            rows = VGroup()
            for i, (n, d) in enumerate(zip(names, digs)):
                y = panel.get_center()[1] + 0.15 - 0.6 * i
                rows.add(VGroup(Mono(n, 26, INK).move_to([0, y, 0]).align_to(panel, LEFT).shift(RIGHT * 0.4),
                                Mono(d, 26, MUTED).move_to([3.0, y, 0])))
            b.play(GrowArrow(arrow), FadeIn(sha_lab), FadeIn(digest, shift=RIGHT * 0.2), run_time=0.8)
            b.play(FadeIn(panel), Write(ptitle), run_time=0.7)
            b.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rows], lag_ratio=0.3), run_time=1.0)
            b.wait(b.until_word("digests,"))
            ck = check_mark(0.5).move_to([5.2, rows[1][0].get_center()[1], 0])
            b.play(Create(ck), Indicate(rows[1][1], color=PROJ), run_time=0.8)
            at(b, 11.0)
            bad = zip_card("tampered.zip", HOT, 3.4, 1.4).move_to([-4.7, -1.4, 0])
            b.play(FadeIn(bad, shift=RIGHT * 0.3), run_time=0.6)
            b.wait_until("refuse")
            b.play(bad.animate(rate_func=rush_into).shift(RIGHT * 0.5), run_time=0.3)
            stamp = Stamp("REFUSED", HOT, size=36).move_to([-4.2, -2.65, 0])
            b.play(bad.animate(rate_func=rate_functions.ease_out_back).shift(LEFT * 0.45),
                   FadeIn(stamp, scale=2.0), run_time=0.5)

        # ------------------------------------------------------------ b02
        with self.beat("b02") as b:
            b.play(FadeOut(*self.mobjects), run_time=0.6)
            ys = 0.3
            xs = [-4.4, -0.5, 3.4]
            names = ["suite", "rank", "rank_gate"]
            docs = [MiniDoc(ROW, width=0.7).move_to([x, ys, 0]) for x in xs]
            b.play(LaggedStart(*[FadeIn(d, shift=UP * 0.15) for d in docs], lag_ratio=0.4), run_time=1.2)
            at(b, 1.9)
            b.play(*[Indicate(d, color=HILITE) for d in docs], run_time=0.8)
            boxes, labs = [], []
            for x, n in zip(xs, names):
                bx, lb = stage_box(n, ROW, 2.8, h=1.1, size=30)
                bx.move_to([x, ys, 0]); lb.move_to(bx)
                boxes.append(bx); labs.append(lb)
            arrows = [Arrow(boxes[i].get_right() + RIGHT * 0.05, boxes[i + 1].get_left() + LEFT * 0.05, buff=0,
                            color=MUTED, stroke_width=4) for i in range(2)]
            b.wait_until("suite")
            b.play(ReplacementTransform(docs[0], boxes[0]), FadeIn(labs[0]), run_time=0.6)
            b.wait_until("rank")
            b.play(ReplacementTransform(docs[1], boxes[1]), FadeIn(labs[1]), GrowArrow(arrows[0]), run_time=0.5)
            b.wait_until("gate")
            b.play(ReplacementTransform(docs[2], boxes[2]), FadeIn(labs[2]), GrowArrow(arrows[1]), run_time=0.6)
            b.wait(b.until_word("thresholds") - 0.4)
            thr = T("checks thresholds", 26, MUTED).next_to(boxes[2], DOWN, buff=0.3)
            b.play(FadeIn(thr, shift=UP * 0.1), run_time=0.5)
            b.wait(b.until_word("non-zero"))
            ex = mono_chip("exit 1 on fail", HOT, 24)
            ex.move_to([4.0, -0.75, 0])
            b.play(FadeOut(thr), FadeIn(ex, shift=UP * 0.1), run_time=0.6)
            b.wait_until("audit")
            brace = Brace(VGroup(boxes[1], boxes[2]), UP, color=PROJ, buff=0.15)
            blab = Mono("promotion_audit", 30, PROJ).next_to(brace, UP, buff=0.12)
            b.play(GrowFromCenter(brace), FadeIn(blab, shift=DOWN * 0.15), run_time=0.9)
            self.pipeline = VGroup(*boxes, *labs, *arrows, brace, blab, ex)
            self.boxes, self.labs = boxes, labs

        # ------------------------------------------------------------ b03
        with self.beat("b03") as b:
            boxes = self.boxes
            b.play(self.pipeline.animate.shift(UP * 1.6), run_time=0.6)
            y2 = 0.0
            sr, sr_l = stage_box("strategy_report", HOT, 3.6, size=24)
            ai, ai_l = stage_box("artifact_index", ROW, 3.5, size=24)
            lh, lh_l = stage_box("league_health", GRAPH, 3.5, size=24)
            for bx, lb, x in ((sr, sr_l, -4.6), (ai, ai_l, -0.3), (lh, lh_l, 4.3)):
                bx.move_to([x, y2, 0]); lb.move_to(bx)
            b.wait_until("report")
            b.play(Create(sr), Write(sr_l), run_time=0.6)
            flags = ["all draws", "no damage", "idling", "button spam", "standing still"]
            words = ["all", "no", "idling", "button", "standing"]
            chips = []
            for i, (f, w) in enumerate(zip(flags, words)):
                c = Chip(f, HOT, font_size=22)
                c.move_to([sr.get_left()[0] + (2.6 if i % 2 else 0.0) + c.width / 2, -0.95 - 0.65 * (i // 2), 0])
                chips.append(c)
                b.wait(b.until_word(w))
                b.play(FadeIn(c, shift=RIGHT * 0.25), run_time=0.4)
            b.wait_until("index")
            tops = [boxes[0].get_bottom() + LEFT * 0.0, boxes[1].get_bottom(), boxes[2].get_bottom() + LEFT * 0.9]
            top0 = ai.get_top()
            conns = [Line(top0, p, color=GRAPH, stroke_width=2.5) for p in tops]
            b.play(Create(ai), Write(ai_l), run_time=0.5)
            b.play(*[Create(c) for c in conns], run_time=0.7)
            b.wait_until("health")
            conn_h = Arrow(ai.get_right() + RIGHT * 0.05, lh.get_left() + LEFT * 0.05, buff=0, color=MUTED,
                           stroke_width=4)
            b.play(Create(lh), Write(lh_l), GrowArrow(conn_h), run_time=0.6)
            ready = Chip("ready: false · blockers", HOT, font_size=22).move_to([4.15, -0.95, 0])
            b.play(FadeIn(ready, shift=UP * 0.15), run_time=0.6)
            b.play(Indicate(ready.label, color=HOT), run_time=0.8)

        # ------------------------------------------------------------ b04
        with self.beat("b04", tail=1.3) as b:
            b.play(FadeOut(*self.mobjects), run_time=0.8)
            lines = ["$ python scripts/train.py \\",
                     "    --mode long_run_manifest --run-id arena-001",
                     "# writes launcher.sh + preflight.sh",
                     "# records the git commit, branch and dirty flag"]
            term = Terminal(lines, title="bash", font_size=24, width=11.5).move_to([0, 0.2, 0])
            shell = VGroup(*term[:4])
            b.wait_until("manifest")
            self.add(shell)
            b.play(FadeIn(shell), run_time=0.4)
            b.play(Write(term.line(0)), run_time=0.8)
            b.play(Write(term.line(1)), run_time=1.0)
            b.wait(b.until_word("launcher"))
            b.play(FadeIn(term.line(2), shift=RIGHT * 0.2), run_time=0.6)
            b.wait(b.until_word("git") - 0.2)
            b.play(FadeIn(term.line(3), shift=RIGHT * 0.2), run_time=0.6)
            b.wait_until("modes")
            hdr = Mono("python scripts/train.py --mode …", 24, MUTED).move_to([0, 3.15, 0])
            old = list(self.mobjects)
            # flow-wrap the 19 mode chips
            chips = [mono_chip(m, ROW, 22) for m in MODES]
            rows, cur, w = [], [], 0.0
            for c in chips:
                if cur and w + c.width + 0.2 > 12.4:
                    rows.append(cur); cur, w = [], 0.0
                cur.append(c); w += c.width + 0.2
            rows.append(cur)
            for r, row in enumerate(rows):
                tot = sum(c.width for c in row) + 0.2 * (len(row) - 1)
                x = -tot / 2
                for c in row:
                    c.move_to([x + c.width / 2, 2.3 - 0.8 * r, 0])
                    x += c.width + 0.2
            grid = VGroup(*chips)
            b.play(AnimationGroup(FadeOut(*old, run_time=0.3), FadeIn(hdr),
                                  LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in chips], lag_ratio=0.04)),
                   run_time=1.2)
            b.wait_until("tests")
            tests = Chip("386 tests passing", PROJ, filled=False, font_size=36).move_to([0, -2.4, 0])
            b.play(FadeIn(tests, scale=0.9), run_time=0.4)
        self.play(FadeOut(*self.mobjects), run_time=0.7)
