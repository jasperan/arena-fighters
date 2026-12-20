import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *

JSON_LINES = ['{',
              '  "episodes": 100,',
              '  "win_rate_agent_0": 0.845,',
              '  "draw_rate": 0.05,',
              '  "avg_length": 212.4,',
              '  "behavior": {}',
              '}']
BEHAVIOR = ["avg_idle_rate", "avg_dominant_action_rate", "no_damage_episodes", "low_engagement_episodes",
            "avg_stand_still_rate", "avg_travel_distance"]


class S11_Diagnostics(NarratedScene):
    def timeline(self, b, items, t_end=None):
        """items: [(beat_time, animation)]. Plays them concurrently, each delayed to its beat time."""
        t0 = b.elapsed()
        group = []
        for t, a in items:
            d = t - t0
            group.append(Succession(Wait(d), a) if d > 0.03 else a)
        if t_end is not None and t_end - t0 > 0.03:
            group.append(Wait(t_end - t0))
        self.play(AnimationGroup(*group))

    def construct(self):
        # ============================================================ b01
        cb = CodeBlock(JSON_LINES, "json", font_size=24, title="eval summary")
        cb.move_to([0, 0.3, 0])
        lines = [cb.line(i) for i in range(len(JSON_LINES))]
        cb.remove(cb.text)
        jgrp = VGroup(cb.panel, cb.title_mob, *lines)
        hl_win = cb.highlight(2, color=HILITE)
        hl_draw = cb.highlight(3, color=HILITE)
        for h in (hl_win, hl_draw):
            h.set_z_index(0)
        chip_to = Chip("timeout = draw", MUTED, font_size=LABEL).move_to([-2.3, -2.6, 0])
        chip_ko = Chip("double KO = draw", MUTED, font_size=LABEL).move_to([2.3, -2.6, 0])
        chips_draw = VGroup(chip_to, chip_ko)

        with self.beat("b01") as b:
            items = [(0.05, FadeIn(VGroup(cb.panel, cb.title_mob), run_time=0.5)),
                     (0.3, FadeIn(lines[0], shift=RIGHT * 0.15, run_time=0.3)),
                     (0.3, FadeIn(lines[6], shift=RIGHT * 0.15, run_time=0.3)),
                     (0.3, FadeIn(lines[5], shift=RIGHT * 0.15, run_time=0.35)),
                     (1.0, FadeIn(lines[4], shift=RIGHT * 0.15, run_time=0.35)),
                     (1.8, FadeIn(lines[3], shift=RIGHT * 0.15, run_time=0.35)),
                     (2.7, FadeIn(lines[2], shift=RIGHT * 0.15, run_time=0.35)),
                     (3.4, FadeIn(lines[1], shift=RIGHT * 0.15, run_time=0.35)),
                     (b.at_word("wins"), FadeIn(hl_win, run_time=0.4)),
                     (b.at_word("Timeouts"), FadeIn(chip_to, shift=LEFT * 0.2, run_time=0.45)),
                     (b.at_word("double"), FadeIn(chip_ko, shift=LEFT * 0.2, run_time=0.45))]
            self.timeline(b, items, t_end=b.mark("draws"))
            self.play(FadeOut(hl_win), FadeIn(hl_draw), Indicate(chip_to, color=HILITE),
                      Indicate(chip_ko, color=HILITE), run_time=0.8)

        # ============================================================ b02
        PX, PY, PW, PH = 3.4, 0.2, 5.5, 3.3
        panel = RoundedRectangle(corner_radius=0.14, width=PW, height=PH, stroke_color=ROW, stroke_width=2.5) \
            .set_fill(PANEL, 1).move_to([PX, PY, 0])
        ptitle = T("behavior", LABEL, ROW, weight=BOLD).move_to([PX, PY + PH / 2 - 0.4, 0])
        keys = []
        for i, k in enumerate(BEHAVIOR):
            m = Mono(k, 20, HILITE if i >= 4 else INK)
            m.move_to([PX - PW / 2 + 0.3 + m.width / 2, PY + PH / 2 - 0.9 - 0.4 * i, 0])
            keys.append(m)
        cursor = Rectangle(width=PW - 0.3, height=0.36, stroke_color=HILITE, stroke_width=0,
                           fill_color=HILITE, fill_opacity=0.14)

        def cur(i):
            return np.array([PX, PY + PH / 2 - 0.9 - 0.4 * i, 0])

        gloss1 = T("catches a policy stuck on one button", 22, MUTED).move_to([PX, -1.7, 0])
        gloss2 = T("no damage for the full 500 ticks", 22, MUTED).move_to([PX, -1.7, 0])

        with self.beat("b02") as b:
            self.play(FadeOut(chips_draw), FadeOut(hl_draw),
                      jgrp.animate.scale(0.85).move_to([-3.6, 0.05, 0]), run_time=0.7)
            ly = lines[5].get_center()[1]
            link = Arrow([cb.panel.get_right()[0] + 0.05, ly, 0], [panel.get_left()[0] - 0.05, ly, 0], buff=0.0,
                         color=ROW, stroke_width=3, max_tip_length_to_length_ratio=0.2)
            self.play(FadeIn(panel), FadeIn(ptitle, shift=DOWN * 0.1), FadeIn(link), run_time=0.7)
            b.wait_until("idle")
            cursor.move_to(cur(0))
            self.play(FadeIn(keys[0], shift=RIGHT * 0.2), FadeIn(cursor), run_time=0.45)
            b.wait_until("dominant")
            self.play(FadeIn(keys[1], shift=RIGHT * 0.2), cursor.animate.move_to(cur(1)), run_time=0.45)
            b.wait(b.until_word("catches"))
            self.play(FadeIn(gloss1, shift=UP * 0.1), run_time=0.5)
            b.wait_until("nodmg")
            self.play(FadeOut(gloss1), FadeIn(keys[2], shift=RIGHT * 0.2), cursor.animate.move_to(cur(2)),
                      run_time=0.45)
            b.wait_until("low")
            self.play(FadeIn(keys[3], shift=RIGHT * 0.2), cursor.animate.move_to(cur(3)), run_time=0.45)
            b.wait(b.until_word("meaning"))
            self.play(FadeIn(gloss2, shift=UP * 0.1), run_time=0.5)

        # ============================================================ b03
        cell = 0.5
        strip_w = 5.6
        floor = Rectangle(width=strip_w, height=0.25, stroke_color=ROW, stroke_width=2).set_fill(TILE_FILL, 1)
        rim = Line(floor.get_corner(UL), floor.get_corner(UR), stroke_color=ROW, stroke_width=3.5)
        strip = VGroup(floor, rim)
        strip.move_to([-3.4, 0.5, 0])
        spawn_x = strip.get_left()[0] + 0.7
        shooter = fighter(A0, 1, cell)
        shooter.move_to([spawn_x, floor.get_top()[1], 0], aligned_edge=DOWN)
        shooter.shift(RIGHT * (spawn_x - shooter.submobjects[0].get_center()[0]))
        spawn_tag = VGroup(DashedLine([spawn_x, floor.get_top()[1] + 0.8, 0], [spawn_x, floor.get_top()[1], 0],
                                      color=MUTED, stroke_width=2, dash_length=0.08),
                           T("spawn", 22, MUTED).move_to([spawn_x, floor.get_top()[1] + 1.05, 0]))
        left_grp = VGroup(strip, shooter, spawn_tag)
        win_chip = Chip("win rate 0.845", PROJ, font_size=LABEL).move_to([-4.4, -0.75, 0])
        q_tag = T("?", HEADING, HOT, weight=BOLD).next_to(win_chip, RIGHT, buff=0.3)
        formula = Tx(r"\text{stand-still}=\frac{\text{ticks the column did not change}}{\text{all ticks}}",
                     size=34, color=INK).move_to([0, -0.55, 0])
        meter = still_meter(width=9.0, value=0.0, title="stand-still rate")
        meter.move_to([0, -1.9, 0])
        meter.title.next_to(meter.ticks, DOWN, buff=0.12).set_x(0)
        meter.fill_color_now = HILITE
        ghost = Triangle(color=MUTED).set_fill(MUTED, 1).set_stroke(width=0).scale(0.12).rotate(PI)
        cap1 = T("scripted vs scripted · 8 tiles", 22, INK)
        cap2 = T("cycle-4 checkpoint · 2 tiles", 22, HOT)
        trk_x = lambda v: meter.track.get_left()[0] + v * meter.w
        top_y = meter.track.get_top()[1]
        cap1.move_to([trk_x(0.22), top_y + 1.0, 0])
        cap2.move_to([trk_x(0.83), top_y + 1.0, 0])
        ghost.move_to([trk_x(0.22), top_y + 0.16, 0])

        def spawn_shot(t):
            bl = bullet(A0, cell * 0.9)
            bl.move_to([spawn_x + 0.5, shooter.get_bottom()[1] + 0.34, 0])
            return Succession(Wait(t), FadeIn(bl, run_time=0.1),
                              bl.animate(run_time=1.4, rate_func=linear).shift(RIGHT * 4.2),
                              FadeOut(bl, run_time=0.1))

        with self.beat("b03") as b:
            t0 = b.elapsed()
            self.play(AnimationGroup(
                FadeOut(jgrp, run_time=0.4), FadeOut(link, run_time=0.4),
                Succession(Wait(0.3), FadeIn(left_grp, run_time=0.6)),
                *[spawn_shot(t) for t in (1.2, 2.4, 3.6)],
                Succession(Wait(b.at_word("never") - t0), Indicate(shooter, color=HILITE, run_time=0.8)),
                Succession(Wait(b.mark("score") - t0), AnimationGroup(FadeIn(win_chip, shift=UP * 0.15),
                                                                      FadeIn(q_tag, shift=UP * 0.15), run_time=0.5)),
            ))
            b.wait(b.until_word("opinion") - 0.2)
            self.play(Indicate(q_tag, color=HOT, scale_factor=1.4), run_time=0.7)
            b.wait_until("still")
            # panel gains the movement lines; everything above the meter moves up
            self.play(panel.animate.shift(UP * 1.5), ptitle.animate.shift(UP * 1.5), cursor.animate.shift(UP * 1.5),
                      *[k.animate.shift(UP * 1.5) for k in keys[:4]],
                      FadeOut(gloss2), left_grp.animate.shift(UP * 1.4), win_chip.animate.shift(UP * 1.4 + LEFT * 0.0),
                      q_tag.animate.shift(UP * 1.4), run_time=0.6)
            for k in keys[4:]:
                k.shift(UP * 1.5)
            self.play(FadeIn(keys[4], shift=RIGHT * 0.2), cursor.animate.move_to(cur(4) + UP * 1.5), run_time=0.4)
            self.play(FadeIn(keys[5], shift=RIGHT * 0.2), cursor.animate.move_to(cur(5) + UP * 1.5), FadeIn(meter), run_time=0.5)
            b.wait(b.until_word("share") - 0.1)
            self.play(Write(formula), run_time=1.6)
            b.wait(b.until_word("Scripted") - 0.3)
            self.play(FadeOut(formula), run_time=0.35)
            b.wait_until("s22")
            self.add(ghost.set_opacity(0))
            self.play(meter.tracker.animate.set_value(0.22), FadeIn(cap1, shift=UP * 0.12), run_time=0.7)
            self.add(ghost)
            ghost.set_opacity(1)
            b.wait_until("s83")
            meter.fill_color_now = HOT
            self.play(meter.tracker.animate.set_value(0.83), FadeIn(cap2, shift=UP * 0.12), run_time=0.7)

        # ============================================================ b04
        score = Tx(r"\text{score}", "=", r"\text{win}", "+", r"0.5\,\text{draw}", "-",
                   r"0.25\,\text{no-dmg}", "-", r"0.25\,\text{low-eng}", size=40).move_to([0, 1.3, 0])
        score[2].set_color(PROJ)
        score[4].set_color(MUTED)
        score[6].set_color(HOT)
        score[8].set_color(HOT)
        head1 = T("checkpoint rank score", LABEL, MUTED).move_to([0, 2.7, 0])
        head2 = T("head-to-head", LABEL, MUTED).move_to([0, 0.15, 0])
        elo = Tx(r"E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}", size=44).move_to([0, -0.9, 0])
        chip_init = Chip("initial 1000", GRAPH, font_size=LABEL).move_to([-1.9, -2.3, 0])
        chip_k = Chip("K = 32", GRAPH, font_size=LABEL).move_to([1.7, -2.3, 0])

        with self.beat("b04") as b:
            for part in (meter.fill, meter.marker, meter.value):
                part.clear_updaters()
            self.play(FadeOut(meter), FadeOut(cap1), FadeOut(cap2), FadeOut(ghost), FadeOut(left_grp),
                      FadeOut(win_chip), FadeOut(q_tag), FadeOut(panel), FadeOut(ptitle), FadeOut(cursor),
                      *[FadeOut(k) for k in keys], run_time=0.4)
            items = [(0.4, FadeIn(head1, shift=DOWN * 0.1, run_time=0.5)),
                     (b.at_word("score"), FadeIn(VGroup(score[0], score[1]), shift=UP * 0.15, run_time=0.4)),
                     (b.mark("formula"), FadeIn(score[2], shift=UP * 0.15, run_time=0.45)),
                     (b.at_word("plus"), FadeIn(VGroup(score[3], score[4]), shift=UP * 0.15, run_time=0.45)),
                     (b.at_word("minus", 1), FadeIn(VGroup(score[5], score[6]), shift=UP * 0.15, run_time=0.45)),
                     (b.at_word("minus", 2), FadeIn(VGroup(score[7], score[8]), shift=UP * 0.15, run_time=0.45)),
                     (b.at_word("Head-to-head"), FadeIn(head2, shift=DOWN * 0.1, run_time=0.45)),
                     (b.mark("elo"), Write(elo, run_time=1.2)),
                     (b.at_word("thousand") - 0.2, FadeIn(chip_init, shift=UP * 0.15, run_time=0.45)),
                     (b.at_word("K") - 0.1, FadeIn(chip_k, shift=UP * 0.15, run_time=0.45))]
            self.timeline(b, items, t_end=b.duration - 0.3)
            self.play(FadeOut(*self.mobjects), run_time=max(0.3, b.remaining() + 0.25))
