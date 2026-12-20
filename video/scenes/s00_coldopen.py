import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *

FIGHTER_PX = (198, 366)      # ducked orange fighter in duck-collapse frame 19 (996x414 px), measured from the PNG
FRAME_W_PX = 996
DUCK_FRAME = 19


def drive(tracker, target, fps):
    """Advance a frame-index tracker toward `target` at `fps` frames/s (runs while the scene advances)."""
    def up(m, dt):
        v = m.get_value()
        d = fps * dt
        if abs(target - v) <= d:
            m.set_value(target)
            m.remove_updater(up)
        else:
            m.set_value(v + np.sign(target - v) * d)
    tracker.add_updater(up)


def fighter_point(player):
    img = player.image
    k = img.width / FRAME_W_PX
    return np.array([img.get_left()[0] + FIGHTER_PX[0] * k, img.get_top()[1] - FIGHTER_PX[1] * k, 0])


def duck_meter():
    tracker = ValueTracker(0.0)
    label = T("duck rate", LABEL + 2, INK)
    track = RoundedRectangle(corner_radius=0.12, width=6.0, height=0.4, stroke_color=MUTED, stroke_width=2,
                             fill_color=PANEL, fill_opacity=1)
    label.move_to([-6.0 + label.width / 2, -2.75, 0])
    track.next_to(label, RIGHT, buff=0.35)

    def _fill():
        v = max(0.0, min(1.0, tracker.get_value()))
        wd = max(0.001, v * (track.width - 0.08))
        r = Rectangle(width=wd, height=0.3, stroke_width=0, fill_color=HOT, fill_opacity=0.9)
        r.move_to(track.get_left() + RIGHT * (0.04 + wd / 2))
        if v <= 0.0005:
            r.set_fill(opacity=0)
        return r

    fill = always_redraw(_fill)
    num = DecimalNumber(0, num_decimal_places=0, font_size=HEADING, color=HOT)
    pct = Tx(r"\%", size=HEADING, color=HOT)
    pct.scale_to_fit_height(0.4)

    def _num(m):
        m.set_value(tracker.get_value() * 100)
        m.move_to(track.get_right() + RIGHT * 1.15, aligned_edge=RIGHT)

    num.add_updater(_num)
    pct.add_updater(lambda m: m.next_to(num, RIGHT, buff=0.05).align_to(num, DOWN))
    num.set_value(0)
    group = Group(track, label, fill, num, pct)
    group.tracker = tracker
    return group


def stat_card(value_text, caption, color, x):
    box = RoundedRectangle(corner_radius=0.15, width=3.6, height=1.6, stroke_color=color, stroke_width=3,
                           fill_color=PANEL, fill_opacity=1)
    val = T(value_text, 54, color, weight=BOLD)
    cap = T(caption, LABEL, INK)
    inner = VGroup(val, cap).arrange(DOWN, buff=0.15).move_to(box)
    val.set_z_index(3)
    cap.set_z_index(3)
    g = VGroup(box, inner)
    g.val, g.cap, g.box = val, cap, box
    return g.move_to([x, -1.5, 0])


class S00_ColdOpen(NarratedScene):
    def construct(self):
        player = match_player("duck-collapse", width=12).move_to([0, 0.8, 0])
        self.add(player.tracker)

        # ------------------------------------------------------------------ b01
        with self.beat("b01") as b:
            player.image.orig_alpha_pixel_array = player.image.pixel_array[:, :, 3].copy()   # load() swaps pixels
            drive(player.tracker, DUCK_FRAME, 5.2)
            b.play(FadeIn(player), run_time=0.4)
            b.wait_until("duck")
            fp = fighter_point(player)
            ring = Circle(radius=0.3, stroke_color=HILITE, stroke_width=4).move_to(fp)
            tag_t = T("duck", LABEL + 2, HILITE)
            tag_box = RoundedRectangle(corner_radius=0.1, width=tag_t.width + 0.4, height=tag_t.height + 0.3,
                                       stroke_color=HILITE, stroke_width=2, fill_color=PANEL, fill_opacity=0.95)
            tag = VGroup(tag_box, tag_t.move_to(tag_box)).move_to(fp + UP * 1.1)
            stem = Line(tag_box.get_bottom(), fp + UP * 0.3, stroke_color=HILITE, stroke_width=2)
            b.play(Create(ring), FadeIn(tag, shift=DOWN * 0.2), Create(stem), run_time=0.6)
            b.play(Indicate(tag_t, color=HILITE), run_time=0.6)
            b.wait(max(0, b.until_word("ducks") - 0.4))
            meter = duck_meter()
            meter.set_z_index(5)
            b.play(FadeIn(meter, shift=UP * 0.2), run_time=0.6)
            b.wait_until("every")
            b.play(meter.tracker.animate.set_value(1.0), run_time=max(0.4, min(1.7, b.remaining() - 0.15)),
                   rate_func=smooth)

        # ------------------------------------------------------------------ b02
        with self.beat("b02") as b:
            drive(player.tracker, 31, 5.0)
            b.play(FadeOut(ring), FadeOut(tag), FadeOut(stem), FadeOut(meter),
                   player.animate.scale(0.6).move_to([0, 1.45, 0]), run_time=1.0)
            cards = [stat_card("0 / 84", "wins", HOT, -3.9),
                     stat_card("0", "damage dealt", HOT, 0.0),
                     stat_card("−1", "no-damage draw", MUTED, 3.9)]
            b.wait_until("zero")
            b.play(FadeIn(cards[0], shift=UP * 0.3), run_time=0.5)
            b.play(Indicate(cards[0].val, color=HOT, scale_factor=1.15), run_time=0.6)
            b.wait_until("damage")
            b.play(FadeIn(cards[1], shift=UP * 0.3), run_time=0.5)
            b.play(Indicate(cards[1].val, color=HOT, scale_factor=1.15), run_time=0.6)
            # slow-motion replay of the ducking stretch while the reward is explained
            replay = T("slow-motion replay", SMALL, MUTED).move_to([0, 3.3, 0])
            b.wait(max(0, 4.7 - b.elapsed()))
            player.tracker.set_value(6)
            drive(player.tracker, 24, 18 / max(1.0, b.mark("optimum") - b.elapsed()))
            b.play(FadeIn(replay), run_time=0.4)
            b.wait_until("cost")
            b.play(FadeIn(cards[2], shift=UP * 0.3), run_time=0.5)
            b.play(Indicate(cards[2].val, color=HILITE, scale_factor=1.15), run_time=0.6)
            b.wait_until("optimum")
            stamp = Stamp("LOCAL OPTIMUM", HOT, size=46).move_to([0, -1.5, 0])
            stamp.set_z_index(10)
            b.play(FadeIn(stamp, scale=2.2), *[c.animate.set_opacity(0.3) for c in cards], run_time=0.35,
                   rate_func=rush_into)
            b.play(Flash(stamp, color=HOT, flash_radius=1.6, line_length=0.3, num_lines=14), run_time=0.6)

        # ------------------------------------------------------------------ b03
        with self.beat("b03") as b:
            self.remove(player.tracker)
            b.play(FadeOut(player), FadeOut(replay), *[FadeOut(c) for c in cards], FadeOut(stamp), run_time=0.6)
            title = T("Arena Fighters", TITLE + 10, INK, weight=BOLD).move_to([0, 2.0, 0])
            sub = T("The agent that would not move", HEADING, MUTED, slant=ITALIC).next_to(title, DOWN, buff=0.3)
            b.play(Write(title), run_time=1.3)
            b.play(FadeIn(sub, shift=UP * 0.15), run_time=0.8)
            b.wait_until("self")
            left = fighter(A0, 1, 0.9).move_to([-2.4, -1.7, 0])
            right = fighter(A1, -1, 0.9).move_to([2.4, -1.7, 0])
            arc = ArcBetweenPoints(left.get_top() + UP * 0.1, right.get_top() + UP * 0.1, angle=-PI / 3,
                                   stroke_color=GRAPH, stroke_width=5)
            arc_label = T("one network", LABEL, GRAPH).next_to(arc, UP, buff=0.12)
            b.play(FadeIn(left, shift=UP * 0.3), FadeIn(right, shift=UP * 0.3), run_time=0.6)
            b.play(Create(arc), FadeIn(arc_label, shift=DOWN * 0.15), run_time=0.9)
            b.wait_until("move")
            sweep = Arrow(left.get_right() + RIGHT * 0.15, [0.9, -1.7, 0], buff=0, color=HILITE, stroke_width=8,
                          max_tip_length_to_length_ratio=0.25)
            b.play(GrowArrow(sweep), run_time=0.7)
            b.wait(b.remaining())
        stage = [title, sub, left, right, arc, arc_label, sweep]
        self.play(*[FadeOut(m) for m in stage], run_time=1.0)
