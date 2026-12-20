import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *
from scenes._shared import *


def at(b, t):
    """Hold until absolute beat offset t (seconds from beat start)."""
    d = t - b.elapsed()
    if d > 0.03:
        b.wait(d)


def stepper(n):
    """Rate function that moves in n discrete jumps (one per tick)."""
    return lambda t: min(int(t * n), n) / n


class TileGrid(VGroup):
    """Local zoomed tile grid in the same style as arena_grid (FAINT lines, ROW platforms with rim)."""

    def __init__(self, cols, rows, cell=0.5, center=ORIGIN):
        super().__init__()
        self.cell, self.cols, self.rows = cell, cols, rows
        w, h = cols * cell, rows * cell
        self.frame = Rectangle(width=w, height=h, stroke_color=FAINT, stroke_width=2)
        self.lines = VGroup()
        for i in range(1, cols):
            x = -w / 2 + i * cell
            self.lines.add(Line([x, -h / 2, 0], [x, h / 2, 0], stroke_color=FAINT, stroke_width=0.8,
                                stroke_opacity=0.55))
        for j in range(1, rows):
            y = h / 2 - j * cell
            self.lines.add(Line([-w / 2, y, 0], [w / 2, y, 0], stroke_color=FAINT, stroke_width=0.8,
                                stroke_opacity=0.55))
        self.solids = VGroup()
        self.add(self.lines, self.frame, self.solids)
        self.move_to(center)

    def c(self, x, y):
        tl = self.frame.get_corner(UL)
        return tl + np.array([(x + 0.5) * self.cell, -(y + 0.5) * self.cell, 0.0])

    def tile_size(self):
        return self.cell

    def solid(self, x0, x1, y, add=True):
        left, right = self.c(x0, y), self.c(x1, y)
        run = Rectangle(width=(x1 - x0 + 1) * self.cell, height=self.cell, stroke_color=ROW, stroke_width=2,
                        fill_color=TILE_FILL, fill_opacity=1.0).move_to((left + right) / 2)
        rim = Line(run.get_corner(UL), run.get_corner(UR), stroke_color=ROW, stroke_width=3.5)
        g = VGroup(run, rim)
        if add:
            self.solids.add(g)
        return g


def tick_counter(tr, anchor):
    a = T("tick", 34, MUTED)
    c = T("/ 500", 34, MUTED)
    n = DecimalNumber(0, num_decimal_places=0, font_size=44, color=HILITE)
    a.move_to(anchor, aligned_edge=LEFT)
    slot = a.get_right() + RIGHT * 0.85
    c.next_to(slot, RIGHT, buff=0.12)

    def upd(m):
        m.set_value(tr.get_value())
        m.move_to(slot, aligned_edge=RIGHT)

    n.add_updater(upd)
    upd(n)
    return VGroup(a, n, c)


class S03_Physics(NarratedScene):
    def construct(self):
        # ------------------------------------------------------------------ b01: ticks and the jump staircase
        with self.beat("b01") as b:
            cell = 0.6
            grid = TileGrid(12, 9, cell, [-2.4, -0.25, 0])
            grid.solid(0, 11, 8)
            f = fighter(A0, 1, cell).place(grid, 2, 7)
            tr = ValueTracker(0)
            ctr = tick_counter(tr, [3.0, 2.95, 0])
            b.play(FadeIn(grid), FadeIn(f, shift=DOWN * 0.2), run_time=0.8)
            b.wait_until("ticks")
            b.play(FadeIn(ctr, shift=LEFT * 0.2), run_time=0.6)
            b.play(Indicate(ctr[2], color=HILITE), run_time=0.7)
            at(b, 3.5)
            for _ in range(3):
                b.play(f.animate(run_time=0.4).shift(RIGHT * cell), tr.animate(run_time=0.4).set_value(tr.get_value() + 1))
                b.wait(0.2)

            colx = f.get_center()[0]

            def seg_brace(r_from, r_to, text):
                p0 = grid.c(5, r_from) + DOWN * cell / 2 + RIGHT * 0.1
                p1 = grid.c(5, r_to) + DOWN * cell / 2 + RIGHT * 0.1
                br = Brace(Line(p0, p1), RIGHT, buff=0.3, color=MUTED)
                lab = T(text, 30, HILITE).next_to(br, RIGHT, buff=0.1)
                return br, lab

            def vy_label(v):
                return Tx(r"v_y = " + str(v), size=LABEL + 6, color=HILITE).move_to(grid.c(2.2, 4.2))

            at(b, 7.0)
            vy = vy_label(-3)
            b.play(FadeIn(vy, shift=UP * 0.15), run_time=0.5)
            b.wait_until("three")
            br3, l3 = seg_brace(7, 4, "3")
            b.play(f.animate(run_time=0.55).shift(UP * 3 * cell), tr.animate(run_time=0.55).set_value(4),
                   GrowFromCenter(br3), FadeIn(l3, shift=LEFT * 0.1), run_time=0.55)
            vy2 = vy_label(-2)
            b.play(FadeOut(vy), run_time=0.12)
            b.play(FadeIn(vy2), run_time=0.12)
            b.wait_until("two")
            br2, l2 = seg_brace(4, 2, "2")
            b.play(f.animate(run_time=0.4).shift(UP * 2 * cell), tr.animate(run_time=0.4).set_value(5),
                   GrowFromCenter(br2), FadeIn(l2, shift=LEFT * 0.1), run_time=0.4)
            vy1 = vy_label(-1)
            b.play(FadeOut(vy2), run_time=0.12)
            b.play(FadeIn(vy1), run_time=0.12)
            b.wait_until("one")
            br1, l1 = seg_brace(2, 1, "1")
            b.play(f.animate(run_time=0.35).shift(UP * cell), tr.animate(run_time=0.35).set_value(6),
                   GrowFromCenter(br1), FadeIn(l1, shift=LEFT * 0.1), run_time=0.35)
            at(b, 11.3)
            xr = grid.frame.get_right()[0]
            p0 = np.array([xr, (grid.c(5, 7) + DOWN * cell / 2)[1], 0])
            p1 = np.array([xr, (grid.c(5, 1) + DOWN * cell / 2)[1], 0])
            brT = Brace(Line(p0, p1), RIGHT, buff=0.12, color=HILITE)
            tot = Tx(r"6 = 3 + 2 + 1", size=LABEL + 6, color=HILITE).next_to(brT, RIGHT, buff=0.15)
            b.play(FadeOut(vy1), GrowFromCenter(brT), FadeIn(tot, shift=LEFT * 0.15), run_time=0.8)
            b.wait_until("fall")
            b.play(f.animate(run_time=1.45, rate_func=stepper(6)).shift(DOWN * 6 * cell),
                   tr.animate(run_time=1.45, rate_func=stepper(6)).set_value(12))

        # ------------------------------------------------------------------ b02: ceilings, jump-through bug
        with self.beat("b02") as b:
            cell = 0.6
            g2 = TileGrid(14, 8, cell, [0, -0.35, 0])
            g2.solid(0, 13, 7)
            low = g2.solid(5, 13, 4)
            f2 = fighter(A0, 1, cell).place(g2, 3, 6)
            b.play(FadeOut(*self.mobjects), FadeIn(g2), FadeIn(f2, shift=DOWN * 0.2), run_time=0.7)
            b.wait_until("ceiling")
            ceil_lab = T("solid tiles are ceilings", LABEL, MUTED).move_to([0, 2.45, 0])
            b.play(Circumscribe(low, color=HILITE), FadeIn(ceil_lab, shift=UP * 0.1), run_time=0.9)
            at(b, 1.95)
            for col in (4, 5, 6, 7):
                b.play(f2.animate(run_time=0.22, rate_func=linear).move_to(g2.c(col, 6) + DOWN * 0.005), )
            at(b, 3.3)
            b.play(f2.animate(run_time=0.3, rate_func=smooth).shift(UP * cell))
            head = f2.get_top()
            at(b, 3.95)
            b.play(Flash(head, color=HOT, flash_radius=0.4, line_length=0.18), Wiggle(f2, scale_value=1.05, rotation_angle=0.03 * TAU), run_time=0.5)
            b.play(f2.animate(run_time=0.3).shift(DOWN * cell))

            at(b, 5.5)
            b.play(FadeOut(ceil_lab), run_time=0.3)
            for col in (6, 5, 4):
                b.play(f2.animate(run_time=0.25, rate_func=linear).move_to(g2.c(col, 6) + DOWN * 0.005))
            b.wait_until("beside")
            pts = [(4, 6), (5, 3), (6, 1), (7, 0), (8, 1), (9, 2), (10, 3)]
            path = VMobject().set_points_smoothly([g2.c(x, y) for x, y in pts])
            dashed = DashedVMobject(path, num_dashes=36, dashed_ratio=0.55).set_color(HILITE).set_stroke(width=4)
            b.play(Create(dashed, rate_func=linear), MoveAlongPath(f2, path, rate_func=linear), run_time=1.7)
            b.play(FadeOut(dashed), run_time=0.3)

            # tower: upper platform exactly jump_height above
            up = g2.solid(11, 13, 1, add=False)
            tower_lab = T("tower map", LABEL, MUTED).move_to([5.3, 0.9, 0])
            at(b, 8.6)
            b.play(f2.animate(run_time=0.4, rate_func=linear).move_to(g2.c(11, 3) + DOWN * 0.005),
                   FadeIn(up, shift=DOWN * 0.3), FadeIn(tower_lab, shift=LEFT * 0.1), run_time=0.5)
            b.play(f2.animate(run_time=0.4, rate_func=linear).move_to(g2.c(12, 3) + DOWN * 0.005), run_time=0.4)
            bug = T("bug D5 · tower jump-through", LABEL + 2, HOT).move_to([0, 2.45, 0])
            at(b, 10.0)
            b.play(Write(bug), run_time=1.1)
            ghost = f2.copy().set_color(HOT).set_opacity(0.9)
            b.wait_until("tunnel")
            self.add(ghost)
            b.play(ghost.animate(run_time=0.65).shift(UP * 3 * cell))
            at(b, 12.15)
            fixed = VGroup(check_mark(0.3), T("fixed: rise one tile at a time", LABEL, PROJ)).arrange(RIGHT, buff=0.2)
            fixed.move_to([0, 2.45, 0])
            b.play(FadeOut(ghost), FadeOut(bug), run_time=0.25)
            b.play(FadeIn(fixed, shift=DOWN * 0.1), f2.animate(run_time=0.25).shift(UP * cell), run_time=0.4)
            b.play(Flash(f2.get_top(), color=PROJ, flash_radius=0.35, line_length=0.15), f2.animate(run_time=0.25).shift(DOWN * cell), run_time=0.3)

        # ------------------------------------------------------------------ b03: bullets
        with self.beat("b03") as b:
            cell = 0.6
            g3 = TileGrid(16, 7, cell, [0, 0.2, 0])
            shooter = fighter(A0, 1, cell).place(g3, 1, 3)
            g3.solid(1, 1, 4)
            blt = bullet(A0, cell * 1.3).move_to(g3.c(2, 3))
            b.play(FadeOut(*self.mobjects), FadeIn(g3), FadeIn(shooter, shift=DOWN * 0.15), run_time=0.6)
            speed_lab = T("+2 columns per tick", LABEL + 2, HILITE).move_to([0, 2.75, 0])
            b.wait_until("speed")
            b.play(FadeIn(blt), Write(speed_lab), run_time=0.4)
            dots, nums = VGroup(), VGroup()
            for t in range(1, 5):
                d = Dot(g3.c(2 + 2 * (t - 1), 3), radius=0.05, color=A0)
                n = T(str(t), 20, MUTED).move_to(g3.c(2 + 2 * (t - 1), 4) + DOWN * 0.0)
                dots.add(d)
                nums.add(n)
                self.add(d)
                b.play(blt.animate(run_time=0.26, rate_func=linear).move_to(g3.c(2 + 2 * t, 3)), FadeIn(n, run_time=0.2))
            blt_final = g3.c(10, 3)
            b.wait_until("fwd")
            line_f = Line(g3.c(2, 3), g3.c(14, 3), color=A0, stroke_width=3)
            dots_f = VGroup(*[Dot(g3.c(2 + 2 * i, 3), radius=0.06, color=A0) for i in range(7)])
            lab_f = T("forward", SMALL + 2, A0).next_to(g3.frame, RIGHT, buff=0.15).set_y(g3.c(0, 3)[1])
            b.play(FadeOut(nums), FadeOut(speed_lab), FadeOut(blt), FadeOut(dots), Create(line_f), FadeIn(dots_f),
                   FadeIn(lab_f, shift=LEFT * 0.1), run_time=0.55)

            def diag(dy, name, endlabel):
                ps = [g3.c(2 + 2 * i, 3 + dy * i) for i in range(4)]
                ln = Line(ps[0], ps[-1], color=A0, stroke_width=3)
                dt = VGroup(*[Dot(p, radius=0.06, color=A0) for p in ps])
                lb = T(name, SMALL + 2, A0).next_to(ps[-1], RIGHT, buff=0.2)
                return ln, dt, lb

            ln_u, dt_u, lb_u = diag(-1, "diag up", None)
            b.wait_until("up")
            b.play(Create(ln_u), FadeIn(dt_u), FadeIn(lb_u, shift=LEFT * 0.1), run_time=0.55)
            ln_d, dt_d, lb_d = diag(1, "diag down", None)
            b.wait_until("down")
            b.play(Create(ln_d), FadeIn(dt_d), FadeIn(lb_d, shift=LEFT * 0.1), run_time=0.55)

            # the old two-tile hop
            at(b, 5.05)
            before = T("before the fix", LABEL + 2, HOT).move_to([0, 2.75, 0])
            b.play(FadeOut(VGroup(line_f, dots_f, lab_f, ln_u, dt_u, lb_u, ln_d, dt_d, lb_d)), FadeIn(before), run_time=0.45)
            slots = VGroup()
            for d in range(1, 10):
                sq = Square(side_length=cell * 0.85, stroke_color=ROW, stroke_width=2).move_to(g3.c(1 + d, 6))
                nl = T(str(d), 20, MUTED).move_to(sq)
                slots.add(VGroup(sq, nl))
            dist_lab = T("target distance", SMALL, MUTED).next_to(slots, UP, buff=0.12)
            ghost_hop = Dot(g3.c(3, 3), radius=0.0)
            blt2 = bullet(A0, cell * 1.3).move_to(g3.c(2, 3))
            skip_mark = VGroup(Square(side_length=cell, stroke_color=HOT, stroke_width=3), cross_mark(0.25))
            skip_mark.move_to(g3.c(3, 3))
            b.play(LaggedStart(*[FadeIn(s) for s in slots], lag_ratio=0.1), FadeIn(dist_lab), FadeIn(blt2), run_time=0.9)
            at(b, 5.7)
            b.play(blt2.animate(run_time=0.3).move_to(g3.c(4, 3)), FadeIn(skip_mark, run_time=0.3))
            b.wait(0.2)
            blt2.move_to(g3.c(2, 3))
            b.play(FadeOut(skip_mark), run_time=0.25)
            target = fighter(A1, -1, cell).place(g3, 5, 3)
            ped = g3.solid(5, 5, 4, add=False)
            at(b, 7.04)
            b.play(FadeIn(target, shift=DOWN * 0.15), FadeIn(ped), run_time=0.5)
            b.play(blt2.animate(run_time=0.3).move_to(g3.c(4, 3)))
            hop_arc = ArcBetweenPoints(g3.c(4, 3), g3.c(6, 3), angle=-PI / 2.6)
            b.play(MoveAlongPath(blt2, hop_arc), run_time=0.45)
            box = SurroundingRectangle(target, color=HOT, buff=0.06, stroke_width=4)
            b.play(Create(box), run_time=0.4)
            b.wait_until("unhittable")
            lab5 = T("5 of 9 offsets hit", LABEL + 4, HOT).move_to([0, -2.55, 0])
            anims = []
            for i, s in enumerate(slots):
                d = i + 1
                if d % 2 == 1:
                    anims.append(s[0].animate.set_fill(ROW, 0.45))
                else:
                    anims.append(s[0].animate.set_stroke(HOT))
                    anims.append(s[1].animate.set_color(HOT))
            b.play(*anims, Write(lab5), run_time=0.8)
            crosses = VGroup(*[cross_mark(0.22).move_to(slots[i][0]) for i in range(1, 9, 2)])
            b.play(FadeIn(crosses), run_time=0.3)

            # the fix: sweep every tile
            at(b, 10.9)
            after = T("after the fix", LABEL + 2, PROJ).move_to([0, 2.75, 0])
            b.play(FadeOut(before), FadeOut(blt2), FadeOut(crosses), FadeOut(lab5), FadeOut(box), FadeIn(after), run_time=0.4)
            blt3 = bullet(A0, cell * 1.3).move_to(g3.c(2, 3))
            self.add(blt3)
            b.wait_until("sweep")
            trail = VGroup()
            for col in (3, 4, 5):
                tile = Rectangle(width=cell, height=cell, stroke_color=PROJ, stroke_width=2, fill_color=PROJ,
                                 fill_opacity=0.3).move_to(g3.c(col, 3))
                trail.add(tile)
                b.play(blt3.animate(run_time=0.2, rate_func=linear).move_to(g3.c(col, 3)), FadeIn(tile, run_time=0.2))
            all9 = T("9 of 9", LABEL + 4, PROJ).move_to([0, -2.55, 0])
            b.play(Flash(target, color=PROJ, flash_radius=0.45), FadeOut(blt3),
                   *[s[0].animate.set_stroke(PROJ).set_fill(PROJ, 0.45) for s in slots],
                   *[s[1].animate.set_color(PROJ) for s in slots], Write(all9), run_time=0.6)

        # ------------------------------------------------------------------ b04: one HP, the duck
        with self.beat("b04") as b:
            cell = 0.6
            g4 = TileGrid(12, 7, cell, [-2.1, -0.05, 0])
            g4.solid(0, 11, 6)
            a0 = fighter(A0, 1, cell).place(g4, 2, 5)
            a1 = fighter(A1, -1, cell).place(g4, 7, 5)
            chip0 = Chip("HP 1 / 1", A0).move_to(g4.c(2, 0) + UP * 0.95)
            chip1 = Chip("HP 1 / 1", A1).move_to(g4.c(7, 0) + UP * 0.95)
            b.play(FadeOut(*self.mobjects), FadeIn(g4), FadeIn(a0, shift=DOWN * 0.2), FadeIn(a1, shift=DOWN * 0.2),
                   FadeIn(chip0, shift=DOWN * 0.1), FadeIn(chip1, shift=DOWN * 0.1), run_time=0.8)
            b.wait_until("hp")
            b.play(Indicate(chip0.label, color=HILITE), Indicate(chip1.label, color=HILITE), run_time=0.8)

            at(b, 1.95)
            shot = bullet(A1, cell * 1.3).move_to(g4.c(6, 5))
            b.play(FadeIn(shot, run_time=0.15), shot.animate(run_time=0.8, rate_func=linear).move_to(g4.c(3, 5)))
            b.play(shot.animate(run_time=0.15, rate_func=linear).move_to(g4.c(2, 5)))
            dead0 = Chip("HP 0 / 1", HOT).move_to(chip0)
            b.play(FadeOut(shot, run_time=0.15), Flash(a0, color=HOT, flash_radius=0.5),
                   FadeOut(chip0, run_time=0.15), FadeIn(dead0, run_time=0.15), run_time=0.3)
            at(b, 3.3)
            b.play(FadeOut(dead0), FadeIn(chip0), run_time=0.25)

            front = Square(side_length=cell, stroke_color=HILITE, stroke_width=4).move_to(g4.c(6, 5))
            front_lab = T("tile in front", SMALL + 2, HILITE).move_to(g4.c(6, 3.2))
            at(b, 3.8)
            b.play(Create(front), FadeIn(front_lab, shift=UP * 0.1), run_time=0.7)
            at(b, 5.5)
            b.play(FadeOut(front), FadeOut(front_lab), run_time=0.3)

            # result panel (rows appear as each outcome lands)
            def row(y, label, word, colour, mark):
                lab = T(label, LABEL, MUTED)
                w = T(word, HEADING + 4, colour, weight=BOLD)
                mk = mark
                lab.move_to([4.15, y + 0.5, 0])
                w.next_to(lab, DOWN, buff=0.1, aligned_edge=LEFT)
                mk.next_to(w, RIGHT, buff=0.3)
                return lab, w, mk

            r1 = row(1.15, "duck vs horizontal shot", "blocked", PROJ, check_mark(0.45, PROJ, 7))
            r2 = row(-0.1, "duck vs diagonal shot", "hit", HOT, cross_mark(0.4, HOT, 7))
            r3 = row(-1.35, "duck vs melee", "hit", HOT, cross_mark(0.4, HOT, 7))
            for r in (r1, r2, r3):
                r[0].align_to(r1[0], LEFT)
                r[1].align_to(r1[0], LEFT)
                r[2].next_to(r[1], RIGHT, buff=0.3)

            def pop(text, colour, pos):
                t = T(text, 44, colour, weight=BOLD).move_to(pos)
                return t

            b.wait_until("duck")
            b.play(a0.duck_anim(0.2), FadeIn(r1[0], shift=LEFT * 0.1), run_time=0.2)
            shot = bullet(A1, cell * 1.3).move_to(g4.c(6, 5) + UP * 0.12)
            self.add(shot)
            b.play(shot.animate(run_time=0.8, rate_func=linear).move_to(g4.c(3, 5) + UP * 0.12))
            pb = pop("blocked", PROJ, g4.c(2, 1.8))
            b.play(shot.animate(run_time=0.3, rate_func=linear).move_to(g4.c(1, 5) + UP * 0.12),
                   FadeIn(pb, scale=1.3), FadeIn(r1[1], shift=LEFT * 0.1), Create(r1[2]), run_time=0.3)
            b.play(FadeOut(shot, run_time=0.3))
            # duck lasts two ticks
            at(b, 7.9)
            tk = VGroup(*[Square(side_length=0.2, stroke_color=HILITE, stroke_width=3) for _ in range(2)])
            tk.arrange(RIGHT, buff=0.12).move_to(g4.c(2, 3.7))
            tk_lab = T("2 ticks", SMALL, HILITE).next_to(tk, UP, buff=0.1)
            b.play(FadeOut(pb), FadeIn(tk), FadeIn(tk_lab), run_time=0.25)
            b.play(tk[0].animate.set_fill(HILITE, 0.9), run_time=0.15)
            b.play(tk[1].animate.set_fill(HILITE, 0.9), run_time=0.15)
            at(b, 8.55)
            b.play(FadeOut(tk), FadeOut(tk_lab), a0.stand_anim(0.2), run_time=0.25)
            at(b, 9.0)
            b.play(a1.animate(run_time=0.35).shift(UP * 2 * cell), FadeIn(r2[0], shift=LEFT * 0.1), run_time=0.35)
            b.play(a0.duck_anim(0.2), run_time=0.2)
            b.wait_until("diag")
            shot = bullet(A1, cell * 1.3).move_to(g4.c(6, 3))
            self.add(shot)
            b.play(shot.animate(run_time=0.35, rate_func=linear).move_to(g4.c(4, 4)),
                   a1.animate(run_time=0.35).shift(DOWN * cell))
            b.play(shot.animate(run_time=0.35, rate_func=linear).move_to(g4.c(2, 5)), a1.animate(run_time=0.35).shift(DOWN * cell))
            ph = pop("hit", HOT, g4.c(2, 1.8))
            b.play(FadeOut(shot, run_time=0.1), Flash(a0, color=HOT, flash_radius=0.5), FadeIn(ph, scale=1.3),
                   FadeIn(r2[1], shift=LEFT * 0.1), Create(r2[2]), run_time=0.35)
            first = True
            for col in (6, 5, 4, 3):
                extra = [FadeOut(ph), FadeIn(r3[0], shift=LEFT * 0.1)] if first else []
                first = False
                b.play(a1.animate(run_time=0.13, rate_func=linear).move_to(g4.c(col, 5) + DOWN * 0.005), *extra, run_time=0.13)
            b.wait_until("melee")
            slash = Arc(radius=cell * 0.55, start_angle=PI * 0.75, angle=-PI * 0.9, color=A1, stroke_width=7)
            slash.move_to(g4.c(2.4, 5))
            pm = pop("hit", HOT, g4.c(2, 1.8))
            b.play(ShowPassingFlash(slash, time_width=0.9), Flash(a0, color=HOT, flash_radius=0.5), FadeIn(pm, scale=1.3),
                   FadeIn(r3[1], shift=LEFT * 0.1), Create(r3[2]), run_time=0.45)
            at(b, 12.4)
            others = [m for m in self.mobjects if m is not a0]
            b.play(*[FadeOut(m) for m in others], run_time=0.35)
            b.play(Circumscribe(a0, color=HILITE, buff=0.08), run_time=0.5)
            b.play(FadeOut(a0), run_time=0.3)
