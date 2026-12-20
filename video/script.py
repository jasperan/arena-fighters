"""Narration script and visual direction for "Arena Fighters: The Agent That Would Not Move".

Conventions: one SCENES entry per Manim scene; `id` == Scene class name == scenes/<id.lower()>.py.
[[name]] = zero-width sync mark (time of the next spoken word). `visual` is direction only.

Colour roles (semantic, see scenes/_shared.py):
  A0  = DOC  #F0AC5F  agent_0 / the learner (orange, matches the repo renderer's agent 0)
  A1  = PINK #F27BB0  agent_1 / the opponent (pink, matches the repo renderer's agent 1)
  ROW  #58C4DD  arena tiles, platforms, observations, canonical data
  GRAPH #9A72AC the network / policy / snapshots
  PROJ #5CD0B3  fixes, gains, passing checks
  HOT  #FC6255  bugs, failures, degenerate behaviour, no-gain cycles
  HILITE #FFFF00 emphasis

Every number comes from the arena-fighters repo; the cited fact sheet is video/facts.md
(source paths: src/arena_fighters/*.py, scripts/train.py, docs/improvement-log.md,
docs/verification-2026-09-11.md, evals/*.json, checkpoints/*/ppo_final.meta.json).
Match footage = real PNG frames rendered by scripts/render_episode.py into video/assets/matches/.
"""

TITLE = "Arena Fighters: The Agent That Would Not Move"
SLUG = "arena-fighters-explained"
VOICE = "af_heart"
SPEED = 1.1
PRONUNCIATIONS = [
    (r"\bPPO\b", "P P O"),
    (r"\bPettingZoo\b", "Petting Zoo"),
    (r"\bSHA-256\b", "shah two fifty-six"),
    (r"\bPNG\b", "P N G"),
    (r"\bGIF\b", "gif"),
    (r"\bJSON\b", "jay son"),
    (r"\bASCII\b", "ask ee"),
    (r"\btrain\.py\b", "train dot pie"),
    (r"\bElo\b", "[Elo](/ˈilO/)"),
    (r"\bfalsy\b", "[falsy](/fˈɔlsi/)"),
]

# ---------------------------------------------------------------------------
# Data blocks (scenes import these: `from script import MAPS, CYCLES, ...`)
# ---------------------------------------------------------------------------
GRID_W, GRID_H = 40, 20                       # src/arena_fighters/config.py:6-7
SPAWNS = (5, 34)                              # src/arena_fighters/env.py:242-243 (row 18)
SPAWN_ROW = 18

# platform tuples (x_start, x_end, y) inclusive; y=0 is the top row. config.py:155-189
MAPS = {
    "classic": [(0, 39, 19), (1, 4, 15), (35, 38, 15), (16, 23, 12), (4, 13, 9), (26, 35, 9)],
    "flat":    [(0, 39, 19)],
    "split":   [(0, 39, 19), (2, 10, 15), (29, 37, 15), (13, 26, 12), (5, 15, 8), (24, 34, 8)],
    "tower":   [(0, 39, 19), (17, 22, 16), (14, 25, 13), (11, 28, 10), (8, 31, 7)],
}
# pre-fix asymmetric classic: low platform (31,34), mid (14,21)  docs/improvement-log.md:23-25
CLASSIC_OLD = [(0, 39, 19), (1, 4, 15), (31, 34, 15), (14, 21, 12), (4, 13, 9), (26, 35, 9)]

ACTIONS = ["idle", "left", "right", "jump", "duck",
           "shoot", "shoot ↗", "shoot ↘", "melee"]          # config.py:263-272
GRID_CHANNELS = ["platforms", "own position", "opponent position",
                 "own bullets", "opponent bullets", "facing"]  # config.py:275-281
VECTOR_FIELDS = ["own HP", "opponent HP", "shoot cooldown",
                 "melee cooldown", "vertical speed", "ducking"]  # config.py:284-290

# reward presets  config.py:37-51, 120-128
REWARDS = {
    "default":    {"win": "+10", "lose": "−10", "draw": "−1", "no-damage draw": "0", "idle / tick": "−0.001"},
    "anti_stall": {"win": "+12", "lose": "−12", "draw": "−5", "no-damage draw": "−5", "idle / tick": "−0.01"},
}

# cycle verdicts  docs/improvement-log.md:623-625 (+ cycles 20-22: :706, :773, :798)
CYCLES = {i: "gain" for i in range(1, 23)}
for _i in (6, 11, 15, 18, 19, 21):
    CYCLES[_i] = "nogain"
CYCLES[22] = "planned"

# greedy vs stochastic mean win rates  docs/improvement-log.md:413-418
GREEDY_VS_STOCH = [
    ("cycle 4",  "2 maps, anti-stall",            0.845, 0.729),
    ("cycle 6",  "4 maps, anti-stall",            0.000, 0.609),
    ("cycle 9",  "2 maps, mixed league",          0.798, 0.844),
    ("cycle 11", "mixed league + rusher",         0.000, 0.719),
]

# replay spatial analysis, agent_0, docs/improvement-log.md:367-372
SPATIAL = [
    ("cycle 4", "0.901", "4.0", "0.696"),
    ("cycle 6", "0.968", "2.4", "0.904"),
    ("cycle 9", "0.873", "3.5", "0.746"),
    ("cycle 11", "0.750", "9.6", "0.369"),
]

# duck-cooldown schedule results  docs/improvement-log.md:551-558, 709-715, 776-780
SCHEDULE = {
    "c18_100k": {"stand_still": 0.699, "travel": 6.41, "win": 0.829},
    "c18_1m":   {"stand_still": 1.000, "travel": 0.01, "stoch": 0.781},
    "c20":      {"stand_still": 0.691, "travel": 7.73, "stoch": 0.792, "rank_final": 0.979, "rank_500k": 1.000},
    "c9_rank":  0.938,
    "c21":      {"stand_still": 0.994, "travel": 0.32, "stoch": 0.844, "rank_final": 0.833},
}

MATCH_DIR = "assets/matches"   # PNG frames from scripts/render_episode.py (see facts.md section 12)

SCENES = [
    # ------------------------------------------------------------------ cold open
    {"id": "S00_ColdOpen", "title": "Cold open",
     "design": "Hero: real match footage (assets/matches/duck-collapse/frames, 32 frames, the 150k-step "
               "default-reward checkpoint vs scripted on classic) shown as a large ImageMobject player "
               "(match_player from _shared) centred, ~12 units wide. Then the three stats, then the title. "
               "Palette: A0 orange for the ducker, HOT for 'zero' stats and the LOCAL OPTIMUM stamp. "
               "Ends on black after the title fades.",
     "beats": [
        {"id": "b01",
         "text": "This little fighter has trained for a hundred and fifty thousand steps. "
                 "[[duck]]And this is everything it learned. It ducks. "
                 "[[every]]On every tick, in every matchup.",
         "visual": "At start: the match player fades in on frame 0 (both fighters standing at spawn) and starts "
                   "playing slowly (~4 fps). At [[duck]]: freeze on a frame where the orange fighter is squashed "
                   "(ducking, e.g. frame 19) and draw a HILITE circle around it with label 'duck'. "
                   "At [[every]]: a meter below the player, 'duck rate', animates 0% to 100% "
                   "(ValueTracker, HOT fill)."},
        {"id": "b02",
         "text": "Across 84 evaluation episodes, it won [[zero]]zero. It dealt [[damage]]zero damage. "
                 "Under the default rewards, a draw with no damage cost [[cost]]just one point, "
                 "and a duck blocks every horizontal bullet. "
                 "[[optimum]]Hiding was the cheapest way not to lose.",
         "visual": "Player shrinks to the upper half (scale ~0.6, y≈1.4). Three stat cards in a row below: "
                   "at [[zero]] 'wins  0 / 84' (HOT), at [[damage]] 'damage dealt  0' (HOT), at [[cost]] "
                   "'no-damage draw  −1' (MUTED). At [[optimum]] a Stamp 'LOCAL OPTIMUM' (HOT) slams over the stats."},
        {"id": "b03",
         "text": "This is Arena Fighters: how two agents learn to fight by playing [[self]]themselves, "
                 "how you measure whether a fighter is any good, and the long hunt for a policy that would "
                 "[[move]]actually leave its spawn.",
         "visual": "Clear stage. Title 'Arena Fighters' (TITLE size, Write) at y≈1.2 with subtitle "
                   "'The agent that would not move' (SERIF italic, MUTED). At [[self]]: two small fighter glyphs "
                   "(A0 left, A1 right) appear below the title joined by a GRAPH arc labelled 'one network'. "
                   "At [[move]]: a HILITE arrow sweeps from the left fighter toward the centre. Hold the title ≥ 2 s, "
                   "then fade everything to black."},
     ]},
    # ------------------------------------------------------------------ map
    {"id": "S01_TheMap", "title": "What it is, and the plan",
     "design": "Three chips, then a numbered four-part list, then the hero: the cycle strip "
               "(cycle_strip() from _shared: 22 square cells in a row, PROJ = gain, HOT = no-gain, "
               "FAINT outline = planned). The cycle strip reappears in S14/S15; build it with the helper only.",
     "beats": [
        {"id": "b01",
         "text": "Arena Fighters is a two-dimensional platform fighter built as a [[env]]PettingZoo environment. "
                 "One neural network, trained with [[ppo]]PPO in Stable Baselines 3, "
                 "plays [[both]]both sides of every match.",
         "visual": "SectionHeader 'Arena Fighters', 'github.com/jasperan/arena-fighters' fades in at start. "
                   "At [[env]] Chip 'PettingZoo ParallelEnv' (ROW). At [[ppo]] Chip 'PPO · Stable-Baselines3' (GRAPH). "
                   "At [[both]] Chip 'one network, both sides' (A0/A1 split or PROJ). Chips stacked vertically, centred."},
        {"id": "b02",
         "text": "Four parts. [[p1]]The arena: tiles, physics, what a fighter sees, and what it is paid. "
                 "[[p2]]One brain: the network, the mirror trick, PPO, and the opponent league. "
                 "[[p3]]Measuring: scripted rivals, diagnostics, and promotion gates. "
                 "[[p4]]And the trench gunner: the failure that took twenty cycles to crack.",
         "visual": "Chips fade. A numbered list, left-aligned at x≈-4.5, LABEL-to-BODY size, one line per mark: "
                   "'1  The arena', '2  One brain, two fighters', '3  Measuring a fighter', '4  The trench gunner' "
                   "(item 4 in HOT). Each lands on its mark with FadeIn(shift=RIGHT). Marks: item 1 at [[p1]], item 2 at [[p2]], item 3 at [[p3]], item 4 at [[p4]]."},
        {"id": "b03",
         "text": "The project improves itself in [[loop]]cycles. Each cycle makes one change, measures it, and "
                 "counts as a [[gain]]gain only if a saved artifact shows a real improvement or a new strategy. "
                 "[[stop]]Three no-gain cycles in a row, and the loop stops.",
         "visual": "List fades. At [[loop]] the cycle strip builds left to right (LaggedStart), numbered 1..22 "
                   "beneath, all cells initially FAINT outline. At [[gain]] cells colour by verdict (CYCLES data): "
                   "PROJ fill for gain, HOT for no-gain, 22 stays FAINT outline with a 'planned' label. "
                   "At [[stop]] a caption appears under the strip: '3 no-gain in a row → stop' (MUTED)."},
        {"id": "b04",
         "text": "Twenty-two cycles are logged. [[most]]Most were gains. "
                 "The [[misses]]misses cluster around one stubborn problem. First, the arena.",
         "visual": "At [[most]] Indicate the PROJ cells (a quick wave). At [[misses]] HOT cells 6, 11, 15, 18, 19, 21 "
                   "get small HOT ticks above them. Then everything fades to black."},
     ]},
    # ------------------------------------------------------------------ part 1
    {"id": "S02_Arena", "title": "The grid and the maps",
     "design": "Open with play_chapter_card(self, 'Part 1', 'The arena'). Hero: arena_grid() from _shared "
               "(40×20 tiles, cell 0.3, ROW platforms, FAINT grid lines) centred. The same arena drawing is used "
               "in S03, S07, S14. Fighters via fighter() from _shared at spawn columns 5 and 34 on row 18.",
     "beats": [
        {"id": "b01",
         "text": "The arena is a grid, [[w]]forty columns wide and [[h]]twenty rows tall. "
                 "Every tile is either [[empty]]empty or [[solid]]solid platform. "
                 "Row zero is the top. The floor is row nineteen.",
         "visual": "At start the FAINT grid lines draw in (Create, quick). At [[w]] a brace/arrow along the top "
                   "labelled '40'. At [[h]] a brace on the left labelled '20'. At [[empty]] Indicate a single empty cell "
                   "(HILITE outline). At [[solid]] the classic platforms fill in (ROW). Row labels 'y = 0' (top) and "
                   "'y = 19' (floor) appear at the right edge on the last sentence."},
        {"id": "b02",
         "text": "There are four named maps: [[classic]]classic, [[flat]]flat, [[split]]split, and [[tower]]tower. "
                 "Training can sample a [[random]]new one on every reset.",
         "visual": "Map name label top-centre (HEADING). At each map mark, crossfade the platform layer to that map "
                   "(FadeOut old platforms / FadeIn new; floor stays). At [[random]] cycle quickly through two maps and "
                   "end on classic; a Chip '--randomize-maps' appears top-right. Marks: [[classic]], [[flat]], [[split]], [[tower]] each swap in that map."},
        {"id": "b03",
         "text": "Every map is a [[mirror]]mirror image of itself, and a test enforces it. "
                 "The second fighter sees the world through a mirror, so the world must look the same in one. "
                 "Classic once [[broke]]broke that rule, and mirrored play diverged at [[tick]]tick twelve.",
         "visual": "At [[mirror]] a vertical dashed HILITE axis at the centre; the left half of the platforms "
                   "flashes and a reflected ghost copy (ShowPassingFlash or a brief flip) lands exactly on the right half. "
                   "At [[broke]] swap in CLASSIC_OLD (low right platform 31-34 and mid 14-21) drawn in HOT, so the "
                   "reflection visibly misses. At [[tick]] label 'mirrored actions diverge at tick 12' (HOT, SMALL); "
                   "then the HOT platforms slide to their fixed positions and turn ROW, with a PROJ 'fixed' chip."},
        {"id": "b04",
         "text": "Fighters spawn on row eighteen, at columns [[spawn]]five and thirty-four. "
                 "Each seeded episode shifts both spawns by a shared [[jitter]]offset from minus two to plus two. "
                 "The opening stays symmetric, but a deterministic matchup no longer [[replay]]replays one identical episode.",
         "visual": "At [[spawn]] A0 fighter appears at col 5, A1 at col 34 (row 18), with small column labels '5' and '34'. "
                   "At [[jitter]] both fighters slide in opposite mirrored directions (e.g. +2 / −2, then −1 / +1, then back) "
                   "with a caption 'offset ∈ [−2, 2]' (use Tx for the interval). At [[replay]] caption "
                   "'before: N rounds = 1 episode replayed' in HOT, then 'after: real variation' PROJ. Fade to black."},
     ]},
    {"id": "S03_Physics", "title": "Ticks, jumps, bullets and the duck",
     "design": "Zoomed physics vignettes on a local tile grid (cell ~0.45) built with the same tile style as "
               "arena_grid (ROW platforms, FAINT lines). Four vignettes, one per beat; clear between them. "
               "Fighters via fighter(); bullets via bullet() from _shared. HOT for the two historical bugs, PROJ for fixes.",
     "beats": [
        {"id": "b01",
         "text": "Physics runs in ticks, up to [[ticks]]five hundred per episode. A fighter moves one tile per tick. "
                 "A jump sets vertical speed to minus three, so it rises [[three]]three tiles, "
                 "[[two]]then two, [[one]]then one. Six in total. Then it [[fall]]falls, one tile per tick.",
         "visual": "At start a local grid (~12×9 tiles) and floor fade in, A0 fighter standing. At [[ticks]] a tick counter "
                   "'tick 0 / 500' top-right (DecimalNumber driven by ValueTracker, advancing as the fighter moves). "
                   "The fighter steps one tile right. At [[three]] it jumps up 3 tiles with a bracket labelled '3', at "
                   "[[two]] +2 ('2'), at [[one]] +1 ('1'); a total label '6' to the side. At [[fall]] it falls back one tile "
                   "per step to the floor."},
        {"id": "b02",
         "text": "Solid tiles are [[ceiling]]ceilings. Jump from directly under a platform and you bump your head. "
                 "To get on top, you walk [[beside]]beside it, jump, and steer in mid-air. "
                 "On the tower map this once failed: fighters could [[tunnel]]tunnel up through platforms from below.",
         "visual": "A platform 3 tiles above the floor. At [[ceiling]] the fighter under it jumps, stops under the platform "
                   "(small HOT flash at the head contact). At [[beside]] the fighter walks to the platform's side, jumps, and "
                   "an arc path (dashed HILITE) carries it onto the top. At [[tunnel]] a ghost fighter in HOT passes straight "
                   "through the platform with a label 'bug D5 · tower jump-through', then a PROJ label 'fixed: rise one tile at a time'."},
        {"id": "b03",
         "text": "Bullets fly [[speed]]two columns per tick: [[fwd]]straight, [[up]]diagonally up, or [[down]]diagonally down. "
                 "They used to hop two tiles at once, so a fighter standing an even distance away was "
                 "[[unhittable]]literally unhittable. Now they [[sweep]]sweep every tile they cross.",
         "visual": "Shooter on the left of a one-row strip. At [[speed]] a bullet moves +2 columns per step with "
                   "tick ticks under it. At [[fwd]], [[up]], [[down]] three trajectories draw (Create) from the muzzle "
                   "(slope 0, −1/2, +1/2 in tiles), labelled 'forward', 'diag up', 'diag down'. At [[unhittable]] the old hop: "
                   "the bullet hops two tiles per tick and jumps straight over a target standing on the skipped tile, "
                   "target HOT outline, label '5 of 9 offsets hit'. At [[sweep]] the bullet replays stepping through every tile, "
                   "hits; label '9 of 9' in PROJ."},
        {"id": "b04",
         "text": "Every fighter has [[hp]]one hit point, so any hit is a knockout. Melee strikes the tile in front. "
                 "And a [[duck]]duck dodges horizontal bullets for two ticks. It does not stop "
                 "[[diag]]diagonal shots, and it does not stop [[melee]]melee. Remember that duck.",
         "visual": "Two fighters facing each other on a strip; HP chips '1 / 1' above each. At [[hp]] Indicate the HP chips. "
                   "At [[duck]] A0 ducks (squash) and a horizontal A1 bullet passes over it (PROJ 'blocked'). "
                   "At [[diag]] a diagonal bullet hits the ducked fighter (HOT flash, 'hit'). At [[melee]] A1 steps adjacent "
                   "and melees the ducked fighter (HOT flash, 'hit'). On 'Remember that duck' the ducked fighter alone stays "
                   "lit (others dim), then fade to black."},
     ]},
    {"id": "S04_Senses", "title": "Actions and observations",
     "design": "Hero: the observation stack: six translucent 20×40 planes (ROW outlines, ~4.2 wide) offset diagonally "
               "like a deck, each with a coloured mark for its content, labels to the right. Then the 6-cell vector column. "
               "A0 orange for 'own', A1 pink for 'opponent'.",
     "beats": [
        {"id": "b01",
         "text": "Each tick, a fighter picks one of [[nine]]nine actions: idle, move left, move right, jump, duck, "
                 "three kinds of shot, and melee.",
         "visual": "At start a heading 'action space' (MUTED). At [[nine]] nine Chips in a 3×3 grid with indices "
                   "'0 idle', '1 left', '2 right', '3 jump', '4 duck', '5 shoot', '6 shoot ↗', '7 shoot ↘', '8 melee' "
                   "(LaggedStart, each chip lighting as the word is spoken via at_word where possible). "
                   "Then the grid shrinks to the left edge (or fades)."},
        {"id": "b02",
         "text": "What it sees is a stack of [[grid]]six grids, each twenty by forty: [[plat]]platforms, "
                 "its [[own]]own position, the [[opp]]opponent, its own bullets, the opponent's bullets, "
                 "and the tile it is facing.",
         "visual": "At [[grid]] six planes slide in to form a stack, label 'grid  6 × 20 × 40'. Each channel label lands "
                   "on its word: [[plat]] 'platforms' (ROW tiles drawn on plane 0), [[own]] 'own position' (A0 dot), "
                   "[[opp]] 'opponent position' (A1 dot), then 'own bullets' (A0 dots), 'opponent bullets' (A1 dots), "
                   "'facing' (HILITE tile) via at_word."},
        {"id": "b03",
         "text": "Plus a short [[vector]]vector of six numbers: its hit points, the opponent's hit points, "
                 "two cooldowns, vertical speed, and whether it is ducking. A shot recharges in "
                 "[[cooldown]]five ticks, a melee in three.",
         "visual": "At [[vector]] a 6-cell column to the right of the stack, label 'vector  6', cells labelled per VECTOR_FIELDS "
                   "(at_word timing). At [[cooldown]] the 'shoot cooldown' cell shows a small bar draining over 5 steps "
                   "with '5' and the melee cell '3'."},
        {"id": "b04",
         "text": "Every channel is labelled from the acting fighter's point of view: [[me]]me and [[them]]them, "
                 "never left and right. That one choice lets a [[single]]single network play both sides.",
         "visual": "At [[me]] Indicate all 'own' labels (A0). At [[them]] Indicate all 'opponent' labels (A1). "
                   "At [[single]] a GRAPH chip 'one network' appears under the stack with two arrows to small A0 / A1 glyphs. "
                   "Fade to black."},
     ]},
    {"id": "S05_Rewards", "title": "What a fighter is paid",
     "design": "Hero: a RowTable with columns 'term', 'default', 'anti_stall' (REWARDS data); anti_stall column hidden "
               "until b03. A horizontal 'cost of a silent timeout' bar (HOT) that grows from 1 to 10 in b03. "
               "Then the double-KO gap bar in b04.",
     "beats": [
        {"id": "b01",
         "text": "Rewards come mostly at the end. Under the [[default]]default preset, a win pays [[win]]plus ten, "
                 "a loss minus ten, and a draw [[draw]]minus one. Each hit adds a small bonus for the attacker "
                 "and a penalty for the victim.",
         "visual": "At start the table frame and 'term' column fade in. At [[default]] the 'default' header lights. "
                   "At [[win]] rows win/lose fill ('+10', '−10'). At [[draw]] 'draw −1' fills and is Indicated. "
                   "On the last sentence a small caption 'hit: attacker +, victim −' (MUTED) appears under the table."},
        {"id": "b02",
         "text": "Since a hit is also a knockout, nearly all of the signal is [[terminal]]win or lose. "
                 "Idling costs [[idle]]one thousandth of a point per tick. "
                 "So a five-hundred-tick standoff with no damage costs about [[one]]one point.",
         "visual": "At [[terminal]] Indicate the win/lose rows. At [[idle]] the 'idle / tick −0.001' row fills. "
                   "At [[one]] the cost bar appears below: label 'silent 500-tick timeout', bar length for 1 point, "
                   "value '−1' (MUTED)."},
        {"id": "b03",
         "text": "The [[anti]]anti-stall preset raises the stakes: plus or minus twelve for a decision, "
                 "minus five for a draw, and [[extra]]another minus five if nobody dealt damage. "
                 "A silent timeout now costs [[ten]]ten points, not one.",
         "visual": "At [[anti]] the 'anti_stall' column slides in (PROJ header). Values fill row by row. At [[extra]] the "
                   "'no-damage draw −5' cell is Indicated. At [[ten]] the cost bar grows (ValueTracker) from 1 to 10, the value "
                   "counts to '−10' (HOT)."},
        {"id": "b04",
         "text": "One early bug lived here. When both fighters died on the same tick, one side was paid "
                 "[[winner]]as the winner: a twenty-point gap in mean reward. "
                 "Double knockouts now pay a [[symmetric]]symmetric draw.",
         "visual": "Table fades. Two A0/A1 fighters both flash HOT ('double KO'). At [[winner]] two reward bars: "
                   "agent_0 '−9.5' and agent_1 '+10.5', a brace 'gap +20.0' (HOT). At [[symmetric]] the bars animate to equal "
                   "length, label 'gap 0.000' (PROJ). Fade to black."},
     ]},
    # ------------------------------------------------------------------ part 2
    {"id": "S06_Network", "title": "The network",
     "design": "Open with play_chapter_card(self, 'Part 2', 'One brain, two fighters'). Hero: a left-to-right network "
               "diagram: tensor blocks drawn as 3D-ish stacked rectangles (ROW for input, GRAPH for learned layers), "
               "with shape labels under each. Vector branch below. Concat bar, then two heads. Built progressively.",
     "beats": [
        {"id": "b01",
         "text": "The policy reads the grid with a small [[cnn]]convolutional network: six channels become "
                 "[[c16]]sixteen, then [[c32]]thirty-two, then thirty-two, and the last two layers "
                 "[[stride]]halve the resolution.",
         "visual": "At start the input block '6 × 20 × 40' (ROW) at left. At [[cnn]] a label 'conv 3×3' arrow. "
                   "At [[c16]] block '16 × 20 × 40'. At [[c32]] block '32 × 9 × 19', then '32 × 4 × 9' (GRAPH). "
                   "At [[stride]] the two shrinking blocks Indicate with a caption 'stride 2'."},
        {"id": "b02",
         "text": "That flattens to [[flat]]eleven hundred fifty-two numbers, compressed to [[c128]]one twenty-eight. "
                 "The six-number vector goes through its own [[mlp]]small layer of thirty-two.",
         "visual": "At [[flat]] the last block unrolls into a thin tall bar labelled '1152'. At [[c128]] a shorter bar '128'. "
                   "At [[mlp]] below, a 6-cell vector (ROW) → arrow → bar '32'."},
        {"id": "b03",
         "text": "The two streams are [[concat]]joined, one sixty wide, and squeezed to [[feat]]one twenty-eight features. "
                 "On top, Stable Baselines adds two heads: a [[policy]]policy over the nine actions, "
                 "and a [[value]]value estimate.",
         "visual": "At [[concat]] the 128 and 32 bars slide together into '160'. At [[feat]] a bar '128 features' (GRAPH). "
                   "At [[policy]] a head: 9 vertical probability bars labelled with action names (illustrative heights), "
                   "title 'π(a | s)' via Tx. At [[value]] a second head: a single number box 'V(s)' via Tx."},
        {"id": "b04",
         "text": "It is a small model. Each saved checkpoint is about [[size]]two point six megabytes, "
                 "and the same weights will drive [[both]]both fighters.",
         "visual": "At [[size]] the whole diagram scales down into a GRAPH-bordered box labelled 'ppo_final.zip · 2.6 MB'. "
                   "At [[both]] two arrows from the box to an A0 glyph (left) and an A1 glyph (right). Hold; this is the "
                   "hand-off to S07, which opens on the same box and fighters. Fade to black at end."},
     ]},
    {"id": "S07_Mirror", "title": "The mirror trick",
     "design": "Hero: arena_grid('classic') at reduced scale on the left half or full width, with fighters. "
               "A GRAPH 'one network' box (same as S06 end) top-centre. Mirror axis HILITE dashed. "
               "b03 hero: a big counter enumerating 53,428 geometries with a HOT 9,398 share (bar or dot grid).",
     "beats": [
        {"id": "b01",
         "text": "Here is the trick. The network only ever plays as [[left]]the fighter on the left, facing right. "
                 "When it controls the right-hand fighter, its view is [[flip]]flipped horizontally first.",
         "visual": "At start the 'one network' box (GRAPH) top-centre and the arena below with A0 at left, A1 at right. "
                   "At [[left]] A0 highlighted with an arrow from the box, label 'canonical view'. At [[flip]] a copy of the "
                   "arena (as seen by A1) flips about its vertical axis (Rotate around UP by PI or a scale x=-1 animation), "
                   "showing A1 now on the left facing right; label 'mirror_obs'."},
        {"id": "b02",
         "text": "Because the channels already say own and opponent, a flip is all it takes. "
                 "The chosen action comes back through the mirror: [[swap]]move left and move right trade places. "
                 "Jump, duck, the shots and melee are [[sym]]already symmetric.",
         "visual": "At [[swap]] two chips 'left' ⇄ 'right' (use an arrow pair shape, not the ⇄ glyph) swap positions "
                   "with an arc. At [[sym]] the other seven action chips appear in a row in PROJ with a caption "
                   "'unchanged'. Label 'mirror_action'."},
        {"id": "b03",
         "text": "The first version also [[double]]swapped the own and opponent channels. With the flip, that cancelled "
                 "the reflection for positions and bent the bullets. Of [[geos]]fifty-three thousand four hundred "
                 "twenty-eight bullet geometries, [[blind]]nine thousand three hundred ninety-eight left the opponent "
                 "blind to a bullet within three tiles.",
         "visual": "At [[double]] a HOT CodeBlock (python) appears: 'obs = flip(grid)' / 'obs = swap_own_opp(obs)' with "
                   "the second line struck/HOT. At [[geos]] a large grid of small squares (e.g. 60×30 dots representing "
                   "the enumeration; doc_crowd-style or Rectangles, colours from ONE ValueTracker) fills with a counter "
                   "counting to '53,428' (ValueTracker). At [[blind]] 17.6% of the squares turn HOT and a second counter "
                   "counts to '9,398' (HOT) with '17.6 %' beside it."},
        {"id": "b04",
         "text": "The fix removed the swap. Mirror invariance is now tested: mirrored action streams stay identical "
                 "[[all]]on all four maps.",
         "visual": "HOT squares turn PROJ (same tracker), counter fades. At [[all]] four small chips "
                   "'classic', 'flat', 'split', 'tower' each get a PROJ check drawn as a shape (not a ✓ glyph). Fade to black."},
     ]},
    {"id": "S08_PPO", "title": "PPO",
     "design": "Hero: a rollout timeline bar (2048 cells) that is cut into minibatches, then the PPO clipped-objective "
               "plot (axes: ratio r on x from 0 to 2, objective on y; clipped band 0.8-1.2 shaded). GRAPH for the "
               "policy, ROW for data, HILITE for the clip.",
     "beats": [
        {"id": "b01",
         "text": "Training uses [[ppo]]proximal policy optimization. The agent plays [[roll]]2048 steps, "
                 "then learns from that rollout in [[mini]]minibatches of 256, with [[four]]four passes over the data.",
         "visual": "At [[ppo]] heading 'PPO' + Mono 'proximal policy optimization'. At [[roll]] a long thin bar of "
                   "steps fills left to right (ValueTracker counter to 2048). At [[mini]] the bar splits into 8 segments "
                   "(2048 / 256) that separate slightly, label 'minibatch 256'. At [[four]] a loop arrow with '×4 epochs'."},
        {"id": "b02",
         "text": "For each step it estimates an [[adv]]advantage: did things go better than the value head expected? "
                 "Future rewards are discounted by [[gamma]]zero point nine nine, and the estimate is smoothed with "
                 "[[lambda]]lambda zero point nine five.",
         "visual": "At [[adv]] Tx 'A_t = r_t + \\gamma V(s_{t+1}) - V(s_t) + \\dots' (or the GAE sum "
                   "'\\hat A_t = \\sum_l (\\gamma\\lambda)^l \\delta_{t+l}'). At [[gamma]] Tx '\\gamma = 0.99' highlights. "
                   "At [[lambda]] Tx '\\lambda = 0.95' highlights."},
        {"id": "b03",
         "text": "Then it nudges the policy toward the better actions, but [[clip]]clips the probability ratio to "
                 "twenty percent either side, so no single update moves too far. The learning rate is "
                 "[[lr]]three times ten to the minus four.",
         "visual": "At start Axes appear (x 'r = π_new / π_old' via Tx, y 'objective'). The unclipped line r·A draws. "
                   "At [[clip]] the HILITE band [0.8, 1.2] shades and the line flattens outside it (clipped objective for A>0). "
                   "At [[lr]] Tx '\\text{lr} = 3\\times10^{-4}' appears top-right."},
        {"id": "b04",
         "text": "An optional [[ent]]entropy bonus pays the policy to stay uncertain. It defaults to zero. "
                 "Later, the log shows why it became a [[knob]]knob.",
         "visual": "Axes fade. At [[ent]] a 9-bar distribution that flattens slightly when a slider 'ent_coef' moves "
                   "right (illustrative). At [[knob]] Mono chip '--ent-coef 0.01' (GRAPH) and 'default 0.0' MUTED. Fade to black."},
     ]},
    {"id": "S09_League", "title": "Self-play and the opponent pool",
     "design": "Hero: the opponent pool as a GRAPH-bordered box holding snapshot cards (small GRAPH rectangles labelled "
               "'snap 50', 'snap 100', ...), the learner (A0 + GRAPH brain) on the left. Sampling shown as an 80/20 "
               "split bar. b03: CodeBlock with the falsy-pool bug. b04: league share bar.",
     "beats": [
        {"id": "b01",
         "text": "If the agent only fights its latest self, it can chase its own tail. So every [[snap]]fifty rollouts, "
                 "about a hundred thousand steps, a frozen snapshot joins an [[pool]]opponent pool that holds up to twenty.",
         "visual": "At start the learner on the left. At [[snap]] a snapshot card peels off the learner and flies right. "
                   "At [[pool]] the pool box appears; several cards stack in it (5-6 cards), label 'opponent pool · max 20'."},
        {"id": "b02",
         "text": "Each episode samples an opponent: [[latest]]eighty percent of the time the latest snapshot, "
                 "[[older]]twenty percent a random older one. Snapshots load into a separate copy, so the live learner "
                 "is never [[touched]]touched.",
         "visual": "At [[latest]] the newest card highlights and an 80% segment of a split bar fills (GRAPH). "
                   "At [[older]] a random older card highlights, 20% segment fills (MUTED). At [[touched]] a lock-like "
                   "outline or a 'frozen copy' label appears between pool and arena."},
        {"id": "b03",
         "text": "In the first runs, the pool [[never]]never worked. It defines a length, so an empty pool is falsy, "
                 "and the line pool or new pool quietly [[replaced]]replaced it with a private empty one. "
                 "Opponent samples in a real run: [[zero]]zero. After the fix: [[fiftythree]]fifty-three.",
         "visual": "Pool shrinks aside. At [[never]] a CodeBlock (python) with two lines: "
                   "'self.opponent_pool = opponent_pool or OpponentPool()'. At [[replaced]] that line highlights HOT and "
                   "a caption 'empty pool is falsy' appears. Below, a counter 'opponent samples' at [[zero]] shows 0 (HOT); "
                   "at [[fiftythree]] the fixed line appears ('opponent_pool if opponent_pool is not None else OpponentPool()', "
                   "PROJ) and the counter animates 0 → 53 (PROJ)."},
        {"id": "b04",
         "text": "Later, a [[mixed]]mixed league puts built-in archetypes on the other side for a fixed share of "
                 "episodes. At thirty-five percent, one run logged [[count]]3115 scripted episodes, which is "
                 "thirty-five point two percent.",
         "visual": "At [[mixed]] the split bar becomes three segments: snapshots, plus a 35% segment with chips "
                   "'zoner', 'camper', 'evasive'. At [[count]] a counter animates to 3,115 with '35.2 %' beside it "
                   "(source: mixed-league-1m metadata). Fade to black."},
     ]},
    # ------------------------------------------------------------------ part 3
    {"id": "S10_Archetypes", "title": "Eight scripted rivals",
     "design": "Open with play_chapter_card(self, 'Part 3', 'Measuring a fighter'). Hero: a roster of 8 cards in a "
               "2×4 grid (PANEL fill, A1 pink border, name + one-line behaviour). b04 replaces the roster with a "
               "duck-march strip animation (A1 rusher approaching an A0 shooter on one row).",
     "beats": [
        {"id": "b01",
         "text": "To grade a policy you need opponents that do not learn, and the repo ships eight. "
                 "[[random]]Random and [[idle]]idle are the floor. [[scripted]]Scripted walks in and shoots straight. "
                 "[[aggressive]]Aggressive adds diagonal shots.",
         "visual": "At start a heading 'built-in opponents' and 8 empty card outlines (FAINT). Each card fills on its mark: "
                   "'random · uniform actions', 'idle · never acts', 'scripted · chase, shoot level', "
                   "'aggressive · + diagonal shots'. Marks: [[random]], [[idle]], [[scripted]], [[aggressive]] fill those cards."},
        {"id": "b02",
         "text": "[[evasive]]Evasive never attacks. It ducks, jumps, and backs away, and every policy tried so far "
                 "draws against it. [[zoner]]Zoner holds a firing lane three to nine tiles out and retreats from melee.",
         "visual": "At [[evasive]] card 'evasive · never attacks'. At [[zoner]] card 'zoner · lane 3 to 9 tiles'."},
        {"id": "b03",
         "text": "[[camper]]Camper takes the highest platform it can reach, walking beside it and steering in mid-air, "
                 "then shoots down. It held elevation for up to [[held]]196 of 200 ticks.",
         "visual": "At [[camper]] card 'camper · holds high ground'. At [[held]] a small inset of the tower camper frame "
                   "(assets/matches/camper-vs-scripted/frames/frame_0200.png, ImageMobject ~4 wide) appears beside the "
                   "roster with caption '196 / 200 ticks elevated'."},
        {"id": "b04",
         "text": "And the [[rusher]]rusher. A duck lasts two ticks, so it [[march]]alternates duck and step: "
                 "always covered, gaining a tile every two ticks. Then it [[strike]]melees, which no duck can block. "
                 "Only a [[diag]]diagonal shot stops it.",
         "visual": "At [[rusher]] the last card fills 'rusher · duck-march + melee', then the roster fades and a one-row "
                   "strip (cell ~0.5) appears: A0 shooter at left, A1 rusher at right. At [[march]] the rusher alternates "
                   "squash / step left while A0's horizontal bullets pass over it (each blocked); a tick counter runs. "
                   "At [[strike]] it reaches adjacency and melees (HOT flash on A0). At [[diag]] reset briefly: a diagonal "
                   "bullet from a raised shooter hits the ducking rusher (PROJ label 'counter: diagonal'). Fade to black."},
     ]},
    {"id": "S11_Diagnostics", "title": "Diagnostics and the rank score",
     "design": "Hero: a vertical 'behaviour block' panel listing diagnostics as they are introduced; then the "
               "still_meter() from _shared (a horizontal 0-1 gauge with a moving HILITE marker and value) which "
               "reappears in S14 and S15; then the rank formula with Tx.",
     "beats": [
        {"id": "b01",
         "text": "An evaluation pits a policy against these opponents across maps and records far more than wins. "
                 "Timeouts and double knockouts count as [[draws]]draws, never wins, whatever the shaped rewards say.",
         "visual": "At start a CodeBlock-style JSON skeleton title 'eval summary' with keys win_rate_agent_0, draw_rate, "
                   "avg_length fading in line by line. At [[draws]] a chip 'timeout = draw' (MUTED) and 'double KO = draw'."},
        {"id": "b02",
         "text": "Then the behaviour block: [[idle]]idle rate; [[dominant]]dominant action rate, which catches a policy "
                 "stuck on one button; [[nodmg]]no-damage episodes; and [[low]]low engagement, meaning no damage for "
                 "the full five hundred ticks.",
         "visual": "A panel 'behavior' (right half). Each key lands on its mark as a Mono line: 'avg_idle_rate', "
                   "'avg_dominant_action_rate', 'no_damage_episodes', 'low_engagement_episodes'. Marks: [[idle]] idle line, [[dominant]] dominant line, [[nodmg]] no-damage line, [[low]] low-engagement line."},
        {"id": "b03",
         "text": "One diagnostic came late. A policy that never left its spawn scored [[score]]eighty-four percent, and "
                 "the tooling had no opinion. So, [[still]]stand-still rate: the share of ticks where the column did not "
                 "change. Scripted fighters stand still [[s22]]twenty-two percent of the time. "
                 "That trained policy, [[s83]]eighty-three.",
         "visual": "At [[score]] a chip 'win rate 0.845' (PROJ) with a HOT '?' tag (stand-still unknown). At [[still]] the "
                   "panel gains 'avg_stand_still_rate' + 'avg_travel_distance' lines (HILITE) and the still_meter appears "
                   "below. At [[s22]] marker animates to 0.22 with label 'scripted vs scripted · 8 tiles'. At [[s83]] marker "
                   "animates to 0.83 with label 'cycle-4 checkpoint · 2 tiles' (HOT)."},
        {"id": "b04",
         "text": "Checkpoints are ranked by one score: [[formula]]win rate, plus half the draw rate, minus a quarter of "
                 "the no-damage rate, minus a quarter of the low-engagement rate. Head-to-head play adds "
                 "[[elo]]Elo ratings, starting at a thousand with a K of thirty-two.",
         "visual": "Clear. At [[formula]] Tx: 'score = \\text{win} + 0.5\\,\\text{draw} - 0.25\\,\\text{no-dmg} - 0.25\\,\\text{low-eng}' "
                   "terms appearing at word timing. At [[elo]] Tx 'E_A = 1 / (1 + 10^{(R_B - R_A)/400})' and chips "
                   "'initial 1000', 'K = 32'. Fade to black."},
     ]},
    {"id": "S12_GreedyVsSampled", "title": "Greedy is not the policy",
     "design": "Hero: a 9-bar action distribution (GRAPH bars, illustrative heights) with the argmax bar marked HILITE; "
               "then a grouped bar chart of GREEDY_VS_STOCH (4 runs × 2 bars: greedy MUTED, stochastic PROJ) built "
               "with ValueTrackers. Bar chart y axis 0 to 1.",
     "beats": [
        {"id": "b01",
         "text": "A PPO policy is a [[dist]]probability distribution over actions. By default, evaluation took the "
                 "[[greedy]]greedy action, the single most likely one. But the agent trained by [[sample]]sampling "
                 "from the whole distribution.",
         "visual": "At [[dist]] 9 bars grow (labels from ACTIONS). At [[greedy]] the tallest bar gets a HILITE outline and "
                   "label 'argmax  (deterministic=True)'. At [[sample]] small dots drop from several bars in proportion "
                   "(sampling), label 'sample  (--stochastic)'."},
        {"id": "b02",
         "text": "The four-map run looked [[healthy]]healthy during training: sampled entropy zero point eight three seven, "
                 "top action shoot. Its greedy policy [[ducked]]ducked one hundred percent of the time, "
                 "and won [[nothing]]nothing.",
         "visual": "At [[healthy]] two chips 'entropy 0.837' and 'top action: shoot 0.383' (PROJ). At [[ducked]] a panel "
                   "'greedy: duck 1.00' (HOT). At [[nothing]] 'win rate 0.000' (HOT)."},
        {"id": "b03",
         "text": "Re-run with sampling, the verdicts [[flip]]flipped. The four-map run: [[c6]]zero to zero point six one. "
                 "Cycle eleven: [[c11]]zero to zero point seven two. Cycle nine rose to [[c9]]zero point eight four four "
                 "and was regraded as a gain.",
         "visual": "At [[flip]] axes + 4 groups (labels 'cycle 4', 'cycle 6', 'cycle 9', 'cycle 11') with greedy bars "
                   "already at their values (MUTED). At [[c6]] the cycle-6 stochastic bar grows 0 → 0.609 (PROJ, value label). "
                   "At [[c11]] cycle-11 grows to 0.719. At [[c9]] cycle-9 grows to 0.844 and cycle-4 to 0.729 (smaller, "
                   "the one that went DOWN, value label in MUTED). Legend: 'greedy' / 'stochastic'."},
        {"id": "b04",
         "text": "The lesson: the mode of a distribution can be [[worst]]its worst action. Every suite artifact now "
                 "records its [[mode]]sampling mode, and promotion should look at both.",
         "visual": "At [[worst]] a motto-style line 'the greedy action is not the policy' (SERIF italic HILITE). "
                   "At [[mode]] Mono chip 'suite_config.policy_sampling: \"stochastic\"' below. Fade to black (tail ≤ 2.5 s)."},
     ]},
    {"id": "S13_Promotion", "title": "Trust and promotion",
     "design": "Hero b01: a checkpoint zip card → SHA-256 → manifest list with a check; tampered path HOT. "
               "Hero b02-b03: a left-to-right pipeline of rounded boxes (suite → rank → rank gate → promotion audit), "
               "with strategy report / artifact index / league health hanging below. b04: grid of 19 mode chips.",
     "beats": [
        {"id": "b01",
         "text": "Checkpoints are code, not data. A Stable Baselines zip can carry a [[pickle]]pickled payload that runs "
                 "when loaded. So each training run writes a [[manifest]]trust manifest of SHA-256 digests, and loading "
                 "[[refuse]]refuses any file that is not on it.",
         "visual": "At start a card 'ppo_500K.zip'. At [[pickle]] a HOT tag 'cloudpickle → code on load'. At [[manifest]] "
                   "an arrow to a Mono 'sha256: 3f9a…' (illustrative digest, shorten) and a panel "
                   "'checkpoint-trust-manifest.json' listing 3 file names; a PROJ check shape. At [[refuse]] a second card "
                   "'tampered.zip' bounces off with Stamp 'REFUSED' (HOT)."},
        {"id": "b02",
         "text": "Promotion is a pipeline of saved artifacts: [[suite]]suite, then [[rank]]rank, then [[gate]]rank gate, "
                 "which checks the top checkpoint against thresholds and exits non-zero on failure. "
                 "[[audit]]Promotion audit runs both in one command.",
         "visual": "Boxes appear on their marks with arrows: 'suite', 'rank', 'rank gate', and at [[audit]] a bracket over "
                   "rank + rank gate labelled 'promotion_audit'. Under 'rank gate' a small Mono 'exit 1 on fail' (HOT). Marks: [[suite]] suite box, [[rank]] rank box, [[gate]] rank gate box."},
        {"id": "b03",
         "text": "Around it, a [[report]]strategy report flags bad strategies in every artifact: all draws, no damage, "
                 "idling, button spam, standing still. An [[index]]artifact index links them, and "
                 "[[health]]league health folds it all into one ready or blocked verdict.",
         "visual": "Second row: at [[report]] box 'strategy_report' with 5 small HOT flag chips appearing at word timing. "
                   "At [[index]] box 'artifact_index' with thin connector lines to the upper boxes. At [[health]] a box "
                   "'league_health' with chip 'ready: false · blockers' (MUTED/HOT)."},
        {"id": "b04",
         "text": "For real compute, a [[manifest]]long-run manifest writes the launcher and a cheap preflight, and records "
                 "the git commit. Nineteen [[modes]]modes live in one command line, backed by [[tests]]386 passing tests.",
         "visual": "Pipeline fades. At [[manifest]] a Terminal: '$ python scripts/train.py --mode long_run_manifest --run-id arena-001' "
                   "and '# writes launcher.sh + preflight.sh'. At [[modes]] a grid of 19 small Mono chips with mode names "
                   "(train, watch, replay, analyze, eval, compare, gate, suite, rank, rank_gate, promotion_audit, audit_summary, "
                   "artifact_index, strategy_report, long_run_manifest, long_run_check, long_run_status, league_health, "
                   "checkpoint_trust_manifest). At [[tests]] a PROJ chip '386 tests passing'. Fade to black."},
     ]},
    # ------------------------------------------------------------------ part 4
    {"id": "S14_Trench", "title": "The trench gunner",
     "design": "Open with play_chapter_card(self, 'Part 4', 'The trench gunner', color=HOT). Hero: a big win-rate bar, "
               "then arena_grid('flat') with two A0-coloured trench fighters, the still_meter (same helper as S11), "
               "a RowTable for the replay table, and lever chips. cycle_strip() in the top band in b04 (same as S01).",
     "beats": [
        {"id": "b01",
         "text": "Back to the ducker. Cycle four retrained it for [[million]]a million steps under anti-stall rewards, "
                 "on classic and flat. Mean win rate went from [[zero]]zero to [[win]]zero point eight four five, "
                 "and it killed every scripted archetype within ten to thirty-three ticks.",
         "visual": "At [[million]] chips '1M steps', 'anti_stall', 'classic + flat'. At [[zero]] a big horizontal bar with "
                   "value 0.000 (HOT). At [[win]] it grows to 0.845 (PROJ, ValueTracker + DecimalNumber)."},
        {"id": "b02",
         "text": "Then its own checkpoints played each other: [[draws]]one hundred percent draws, zero damage, almost no "
                 "left or right movement. A [[trench]]stationary trench gunner: duck the fire, fire back, never leave "
                 "spawn. And the [[rusher]]rusher beat it six to nothing, on both maps.",
         "visual": "Bar fades. Arena (flat) with two trench fighters at spawns. At [[draws]] they exchange horizontal fire "
                   "that is always ducked; caption '100K vs 500K vs 1M: 100% draws, 0 damage'. At [[trench]] still_meter "
                   "appears and marker sits at 1.0 (HOT), label 'stand-still'. At [[rusher]] a score chip 'rusher 6 – 0' on "
                   "classic and on flat (HOT)."},
        {"id": "b03",
         "text": "Replays put numbers on it. The collapsed four-map run spent [[camp]]ninety percent of frames within two "
                 "columns of its spawn. The run that faced the rusher [[less]]camped thirty-seven percent of frames, "
                 "and travelled about [[far]]two and a half times as far.",
         "visual": "RowTable columns 'run', 'stand-still', 'travel / ep', 'spawn camp' with SPATIAL rows. At [[camp]] row "
                   "'cycle 6' highlighted HOT (0.904 spawn camp). At [[less]] row 'cycle 11' highlighted PROJ (0.369). "
                   "At [[far]] the travel cells 9.6 vs 4.0 Indicate (illustrative note: the log says 2.4×)."},
        {"id": "b04",
         "text": "Lever after lever was pulled: the [[league]]mixed league, [[jitter]]spawn jitter, an [[entropy]]entropy "
                 "bonus, [[distance]]distance penalties, a [[cooldown]]duck cooldown. After a million steps, "
                 "stand-still rate sat at [[one]]about one, every time.",
         "visual": "Table fades. cycle_strip at the top (small). Five lever chips land on their marks, each linked to its "
                   "cycle cells (7/9/11, 7, 15, 16/19, 17/18), each getting a HOT cross shape. At [[one]] still_meter at centre "
                   "with marker pinned at 0.998-1.000 (HOT), label '0.998 to 1.000'. Fade to black. Marks: [[league]] mixed league (7/9/11), [[jitter]] spawn jitter (7), [[entropy]] entropy bonus (15), [[distance]] distance penalty (16/19), [[cooldown]] duck cooldown (17/18)."},
     ]},
    {"id": "S15_Schedule", "title": "Pressure early, released later",
     "design": "Hero: a training-step axis (0 to 1M, ticks at 100K, 300K, 500K, 1M) with a duck-cooldown step function "
               "drawn above it (HILITE), and the still_meter beneath, linked to a moving step cursor. Recurring "
               "still_meter must match S11/S14. Final beat adds a staged staircase in FAINT/MUTED.",
     "beats": [
        {"id": "b01",
         "text": "The duck cooldown did one interesting thing. It refuses a new duck for a few ticks, so a turtle "
                 "blocked [[half]]six of twelve shots instead of all twelve. And at a hundred thousand steps, the policy "
                 "[[moved]]moved: stand-still zero point seven, six tiles per episode. By a million, it was [[gone]]gone.",
         "visual": "At start the step axis draws. At [[half]] a chip 'blocked shots 12/12 → 6/12' (shapes for arrows ok: '→' "
                   "glyph is fine). At [[moved]] a cursor at 100K; still_meter marker animates to 0.699 (PROJ), travel "
                   "label '6.41 tiles'. At [[gone]] cursor moves to 1M and the marker returns to 1.000 (HOT), travel '0.01'."},
        {"id": "b02",
         "text": "So cycle twenty turned the mechanic into a [[schedule]]schedule: a cooldown of three until "
                 "[[release]]three hundred thousand steps, then released. Pressure while the policy forms, "
                 "[[freedom]]freedom after.",
         "visual": "At [[schedule]] the step function draws: height 3 from 0 to 300K. At [[release]] it drops to 0 at 300K "
                   "(HILITE flash at the drop), Mono '--duck-cooldown 3 --duck-cooldown-until 300000'. At [[freedom]] "
                   "the segment 300K-1M glows PROJ faintly."},
        {"id": "b03",
         "text": "It was the first policy that [[repo]]repositions. Stand-still fell to [[s691]]zero point six nine one, "
                 "with almost eight tiles of travel per episode. Its rank score rose from zero point nine three eight to "
                 "[[rank]]zero point nine seven nine, and the rank gate passed. It still loses to the [[rusher]]rusher.",
         "visual": "At [[repo]] the cursor runs 0 → 1M. At [[s691]] the still_meter marker settles at 0.691 (PROJ) with "
                   "'7.73 tiles'. At [[rank]] two bars 'cycle 9  0.938' (MUTED) and 'cycle 20  0.979' (PROJ) plus chip "
                   "'rank_gate: passed'. At [[rusher]] a small HOT chip 'vs rusher: loses'."},
        {"id": "b04",
         "text": "Holding the pressure until [[five]]five hundred thousand did the opposite: the score came back, the "
                 "movement [[lost]]vanished, and the report raised fifty-three stand-still flags. So cycle twenty-two "
                 "[[staged]]releases it in stages: three, two, one, zero. That run is trained. Its result is "
                 "[[open]]not logged yet.",
         "visual": "At [[five]] a second step function (MUTED) holding to 500K. At [[lost]] still_meter marker → 0.994 (HOT), "
                   "chip '53 stand-still flags'. At [[staged]] a staircase (3 until 200K, 2 until 350K, 1 until 500K, then 0) "
                   "draws in HILITE. At [[open]] a FAINT-outlined box '?' with caption 'cycle 22 · result not logged'. "
                   "Fade to black."},
     ]},
    # ------------------------------------------------------------------ showcase
    {"id": "S16_Showcase", "title": "See it fight",
     "design": "Open with play_chapter_card(self, 'Showcase', 'See it fight', color=HILITE). Hero: match_player() from "
               "_shared playing real frames from assets/matches/ (996×414 PNGs), ~12 units wide, centred, with a "
               "MUTED caption above naming the matchup. Terminal for commands. Mono block for the ASCII frame.",
     "beats": [
        {"id": "b01",
         "text": "Every match can be rendered from the repo. [[cmd]]Render episode writes PNG frames, a GIF, and a contact "
                 "sheet. Here is cycle twenty's five-hundred-thousand-step checkpoint against the [[camper]]camper, on classic.",
         "visual": "At [[cmd]] a Terminal with two lines: '$ python scripts/render_episode.py' and "
                   "'--checkpoint …/ppo_500K --opponent camper' (recolour the continuation line INK; Terminal dims '--' lines). "
                   "At [[camper]] Terminal fades; player plays assets/matches/best-vs-camper/frames "
                   "(9 frames, ~3 fps, then hold the last frame where the camper is at 0/1)."},
        {"id": "b02",
         "text": "Here is the cycle-four trench gunner [[rusher]]against the rusher, on flat. It holds its spawn and fires. "
                 "The rusher ducks under every shot, closes the gap, and [[ko]]finishes with melee.",
         "visual": "At [[rusher]] player switches to assets/matches/trench-vs-rusher/frames (45 frames) and plays at a rate "
                   "that reaches the last frame exactly at [[ko]]; at [[ko]] HOT Flash on the contact point and hold."},
        {"id": "b03",
         "text": "And a scripted [[camper]]camper on tower. It walks beside a platform, jumps, steers onto it, and "
                 "[[holds]]holds the high ground for the full five hundred ticks.",
         "visual": "At [[camper]] player switches to assets/matches/camper-vs-scripted/frames, playing every 10th frame "
                   "(frames 0..500 step 10). At [[holds]] a HILITE outline around the elevated orange fighter, label 'elevated'."},
        {"id": "b04",
         "text": "Or watch live in a terminal: [[watch]]train.py in watch mode draws the arena in ASCII while the "
                 "network plays itself.",
         "visual": "Player fades. At [[watch]] a Terminal with '$ python scripts/train.py --mode watch --map classic' and below it "
                   "a mono_block ASCII frame of classic (20 rows × 40 cols using '.', '=', '@', 'X'; from facts.md 12.2; "
                   "font 20, may need scale to fit inside safe area; '@' in A0, 'X' in A1, '=' in ROW). Fade to black."},
     ]},
    {"id": "S17_Close", "title": "Close",
     "design": "Creed: three lines revealed one per mark, SERIF, centred, line 3 in HILITE italic. Then the end card: "
               "repo name in Mono, run command, MUTED credits. Hold ~3 s then fade to black.",
     "beats": [
        {"id": "b01",
         "text": "Arena Fighters is small: forty by twenty tiles, nine actions, one hit point. "
                 "[[honest]]That is what keeps it honest. Every failure is visible, and every claim lands in a saved artifact.",
         "visual": "At start three chips fade in: '40 × 20', '9 actions', '1 HP'. At [[honest]] they fade and a line "
                   "'every claim → a saved artifact' (SERIF, MUTED) appears."},
        {"id": "b02",
         "text": "[[c1]]One network can play both sides, if the mirror is exact. "
                 "[[c2]]A win rate can hide a fighter that never moves. "
                 "[[c3]]And the greedy action is not the policy.",
         "visual": "Clear. Three creed lines stacked, centred, each on its mark: 'One network can play both sides, if the "
                   "mirror is exact.', 'A win rate can hide a fighter that never moves.', 'The greedy action is not the policy.' "
                   "(line 3 HILITE italic). Marks: line 1 at [[c1]], line 2 at [[c2]], line 3 at [[c3]]."},
        {"id": "b03",
         "text": "The code, the checkpoints, and the improvement log are on GitHub, at jasperan slash arena fighters. "
                 "[[thanks]]Thanks for watching.",
         "visual": "Creed fades. End card: Mono 'github.com/jasperan/arena-fighters' (HEADING-ish), below Mono "
                   "'python scripts/train.py --mode watch' (SMALL), at [[thanks]] MUTED credits "
                   "'Animation: Manim Community Edition · Narration: Kokoro-82M, open-weight TTS'. Hold ~3 s, fade to black."},
     ]},
]
