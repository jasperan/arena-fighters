import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *

PLAYER_Y = -0.2
CAPTION_Y = 3.1
ASCII = [
    "Tick 0/500  HP: @=1  X=1",
    "........................................",
    "........................................",
    "........................................",
    "........................................",
    "........................................",
    "........................................",
    "........................................",
    "........................................",
    "........................................",
    "....==========............==========....",
    "........................................",
    "........................................",
    "................========................",
    "........................................",
    "........................................",
    ".====..............................====.",
    "........................................",
    "........................................",
    ".....@............................X.....",
    "========================================",
]


def caption(text):
    return T(text, LABEL, MUTED).move_to([0, CAPTION_Y, 0])


class S16_Showcase(NarratedScene):
    def px(self, player, x, y):
        """Scene point of pixel (x, y) in the current match frame."""
        h = player.arrays[0].shape[0]
        k = player.image.width / 996
        return player.image.get_center() + np.array([(x - 498) * k, -(y - h / 2) * k, 0])

    def fit_cover(self, cover, player):
        cover.stretch_to_fit_width(player.image.width + 0.04).stretch_to_fit_height(player.image.height + 0.04)
        cover.move_to(player.image.get_center())

    def construct(self):
        play_chapter_card(self, "Showcase", "See it fight", color=HILITE)

        player = match_player("best-vs-camper", width=12).move_to([0, PLAYER_Y, 0])
        cover = Rectangle(stroke_width=0, fill_color=BLACK, fill_opacity=1.0)
        cover.set_z_index(2)
        self.fit_cover(cover, player)

        # ------------------------------------------------------------------ b01
        with self.beat("b01") as b:
            term = Terminal(["$ python scripts/render_episode.py",
                             "--checkpoint …/ppo_500K --opponent camper"], title="terminal")
            term.line(1).set_color(INK)
            lines = term.text
            term.remove(lines)
            term.move_to([0, 1.2, 0])
            lines.move_to(term.panel).align_to(term.panel, LEFT).shift(RIGHT * 0.28)
            lines.set_y(term.panel.get_center()[1] - 0.21)
            b.play(FadeIn(term, shift=UP * 0.2), run_time=0.7)
            b.wait_until("cmd")
            self.add(lines)
            b.play(Write(lines), run_time=1.6)

            chips = []
            for txt, col, word in (("PNG frames", ROW, "frames,"), ("GIF", GRAPH, "gif,"),
                                   ("contact sheet", PROJ, "contact")):
                c = Chip(txt, col, font_size=LABEL)
                chips.append((c, word))
            row = VGroup(*[c for c, _ in chips]).arrange(RIGHT, buff=0.6).move_to([0, -1.3, 0])
            for c, word in chips:
                b.wait(max(0.0, b.at_word(word) - b.elapsed()))
                b.play(FadeIn(c, shift=UP * 0.2), run_time=0.5)
            b.wait(max(0.0, b.at_word("Here") - b.elapsed()))
            cap = caption("cycle 20 · ppo_500K  vs  camper  @ classic")
            self.add(player, cover)
            b.play(FadeOut(term), FadeOut(lines), *[FadeOut(c) for c, _ in chips],
                   cover.animate.set_fill(opacity=0), run_time=0.45)
            # frames play linearly; last (KO) frame lands ~0.8 s before beat end
            t_play = b.remaining() - 0.8
            t1 = max(0.2, b.until("camper"))
            t2 = max(0.2, t_play - t1)
            last = player.n - 1
            v1 = last * t1 / (t1 + t2)
            b.play(player.tracker.animate.set_value(v1), run_time=t1, rate_func=linear)
            b.play(player.tracker.animate.set_value(last), FadeIn(cap, shift=DOWN * 0.15),
                   run_time=t2, rate_func=linear)

        # ------------------------------------------------------------------ b02
        with self.beat("b02") as b:
            b.play(cover.animate.set_fill(opacity=1), FadeOut(cap), run_time=0.3)
            player.load("trench-vs-rusher")
            self.fit_cover(cover, player)
            cap = caption("cycle 4 trench gunner  vs  rusher  @ flat")
            b.play(cover.animate.set_fill(opacity=0), FadeIn(cap, shift=DOWN * 0.15), run_time=0.4)
            b.wait_until("rusher")
            b.play(player.tracker.animate.set_value(player.n - 1), until="ko", rate_func=linear)
            hit = self.px(player, 280, 365)
            b.play(Flash(hit, color=HOT, flash_radius=0.5, line_length=0.25, num_lines=12, run_time=0.8))

        # ------------------------------------------------------------------ b03
        with self.beat("b03") as b:
            b.play(cover.animate.set_fill(opacity=1), FadeOut(cap), run_time=0.25)
            player.load("camper-vs-scripted", step=10)
            self.fit_cover(cover, player)
            cap = caption("scripted camper  vs  scripted  @ tower  ·  every 10th tick")
            b.play(cover.animate.set_fill(opacity=0), FadeIn(cap, shift=DOWN * 0.15), run_time=0.3)
            b.wait_until("camper")
            b.play(player.tracker.animate.set_value(player.n - 1), until="holds", rate_func=linear)
            c = self.px(player, 366, 266)
            box = RoundedRectangle(corner_radius=0.08, width=0.6, height=0.7, stroke_color=HILITE,
                                   stroke_width=4).move_to(c)
            box.set_z_index(10)
            lab = T("elevated", LABEL, HILITE).next_to(box, LEFT, buff=0.25).set_z_index(10)
            b.play(Create(box), FadeIn(lab, shift=RIGHT * 0.2), run_time=0.7)
            b.play(Indicate(lab, color=HILITE), run_time=0.8)

        # ------------------------------------------------------------------ b04
        with self.beat("b04") as b:
            term = Terminal(["$ python scripts/train.py", "--mode watch --map classic"], title="terminal")
            term.line(1).set_color(INK)
            term.move_to([3.3, 1.2, 0])
            lines = term.text
            term.remove(lines)
            static = [ASCII[0]] + [ln.replace("@", ".").replace("X", ".") for ln in ASCII[1:]]
            text, cells = mono_block(static, 20, INK, line_spacing=0.8)
            ref_text, rc = mono_block(ASCII, 20, INK, line_spacing=0.8)
            for t_ in (text, ref_text):
                t_.scale_to_fit_height(6.3)
                t_.move_to([-2.9, 0.1, 0])
            for r, ln in enumerate(static[1:], start=1):
                for ch_i, ch in enumerate(ln):
                    g = cells[r][ch_i]
                    if g is not None:
                        g.set_color({".": "#777777", "=": ROW}[ch])
            for g in cells[0]:
                if g is not None:
                    g.set_color(MUTED)
            # movable overlays: fighters (glyphs of the reference block), bullet, tick header
            a_g, x_g = rc[19][5].set_color(A0), rc[19][34].set_color(A1)
            pa, px_ = a_g.get_center(), x_g.get_center()
            dx = np.array([rc[19][6].get_x() - rc[19][5].get_x(), 0, 0])
            ref = Mono("@", 20)
            k = a_g.width / ref.width
            pb = pa + DOWN * 0.18 * a_g.height
            bul = Mono("*", 20, HILITE).scale(k * 1.7).move_to(pb + dx * 2)
            bul.set_opacity(0)
            orig_head = VGroup(*[g for g in cells[0] if g is not None])
            h_ref = Mono(ASCII[0], 20, MUTED)
            hk = orig_head.width / h_ref.width
            heads = VGroup()
            for n in range(13):
                h = Mono(ASCII[0].replace("Tick 0/", f"Tick {n}/"), 20, MUTED).scale(hk)
                h.align_to(orig_head, LEFT).set_y(orig_head.get_center()[1])
                heads.add(h)
            orig_head.set_opacity(0)
            ov = VGroup(a_g, x_g, bul, heads)
            tick = ValueTracker(0)

            def drive():
                n = int(round(tick.get_value()))
                a_off = (n >= 2) + (n >= 5)
                a_g.move_to(pa + dx * a_off)
                x_g.move_to(px_ - dx * (n >= 6))
                if n >= 1:
                    bul.set_opacity(1)
                    bul.move_to(pb + dx * (2 + 2 * (n - 1)))
                for i_, h_ in enumerate(heads):
                    h_.set_opacity(1 if i_ == n else 0)
            drive()
            b.play(cover.animate.set_fill(opacity=1), FadeOut(cap), FadeOut(box), FadeOut(lab),
                   FadeIn(term, shift=UP * 0.2), run_time=0.8)
            self.remove(player, cover)
            b.wait_until("watch")
            lines.move_to(term.panel).align_to(term.panel, LEFT).shift(RIGHT * 0.28)
            lines.set_y(term.panel.get_center()[1] - 0.21)
            self.add(lines)
            b.play(Write(lines), run_time=0.8)
            b.play(FadeIn(text, shift=UP * 0.2), FadeIn(ov), run_time=0.6)
            self.add(tick)
            ov.add_updater(lambda m: drive())
            run = max(0.5, b.remaining() - 0.8 - 0.1)
            b.play(tick.animate.set_value(12), run_time=run, rate_func=linear)
            ov.clear_updaters()
            b.play(FadeOut(term), FadeOut(lines), FadeOut(text), FadeOut(ov), run_time=0.8)
