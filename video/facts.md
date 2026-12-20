# Arena Fighters - fact sheet for the explainer video

Citation conventions: `path:line` is relative to the repo root. Eval artifacts are cited as `evals/<file>.json:<json.key.path>`. Items tagged **[DERIVED]** are arithmetic on cited values (the derivation is shown); **[INFERENCE]** is not directly observed in code; **[MEASURED]** was read from a file on disk (image header, directory listing, JSON) rather than a source line. Nothing here was produced by running training or tests.

---

## 1. Arena & physics

### 1.1 Grid, ticks, HP, damage, cooldowns
- Grid is 40 columns wide x 20 rows high (`width: int = 40`, `height: int = 20`) -> `src/arena_fighters/config.py:6-7`. Row y=0 is the TOP, y=19 the bottom: `src/arena_fighters/config.py:153-154`.
- Tile types: only two - empty (0) and solid platform (1) in an int8 grid -> `src/arena_fighters/env.py:82-84`, filled by `src/arena_fighters/env.py:514-515`. Out-of-bounds counts as NOT solid for collision (`_is_solid`) -> `src/arena_fighters/env.py:540-543`.
- Max ticks per episode: `max_ticks: int = 500` -> `src/arena_fighters/config.py:8`.
- **Start HP is 1** (`start_hp: int = 1`) -> `src/arena_fighters/config.py:21`; pinned by test `tests/test_config.py:35` (`assert cfg.agent.start_hp == 1`); rendered HUD shows `1/1` (see section 12). Bullet damage 10 and melee damage 15 are therefore overkill: any hit is a knockout (`hp <= 0` ends the episode) -> `src/arena_fighters/env.py:194-199`. [DERIVED from 1 HP vs 10/15 damage]. The code comment at `tests/test_env.py:791-793` confirms: `start_hp is 1`.
- `bullet_damage: int = 10` -> `src/arena_fighters/config.py:22`; `melee_damage: int = 15` -> `src/arena_fighters/config.py:23`.
- `shoot_cooldown: int = 5` -> `src/arena_fighters/config.py:24`; `melee_cooldown: int = 3` -> `src/arena_fighters/config.py:25`.
- Cooldown is set on use (`st.shoot_cd = shoot_cooldown`, `st.melee_cd = melee_cooldown`) -> `src/arena_fighters/env.py:300`, `src/arena_fighters/env.py:318`; decremented at the end of every tick -> `src/arena_fighters/env.py:162-168`. [DERIVED] Because the decay runs the same tick the cooldown is set, a fighter can shoot once every 5 ticks and melee once every 3 ticks.
- Melee only lands if the opponent is on the tile directly in front (`target_x = st.x + st.facing`, same row) -> `src/arena_fighters/env.py:305-309`; every melee attempt (hit or miss) starts the cooldown -> `src/arena_fighters/env.py:318`. There is no duck check anywhere in the melee branch -> `src/arena_fighters/env.py:302-318` (melee is NOT blocked by ducking).

### 1.2 Spawns
- Fighters spawn on row y=18 (standing on the floor at y=19): agent_0 faces right (`facing=1`), agent_1 faces left (`facing=-1`) -> `src/arena_fighters/env.py:129-132`.
- Base spawn columns are 5 and 34 (`base_left = 5`, `base_right = width - 1 - base_left`) -> `src/arena_fighters/env.py:242-243`; CLAUDE.md-level text: `0 pins the classic 5/34 spawns` -> `src/arena_fighters/config.py:12-15`.
- Symmetric spawn jitter: `spawn_jitter: int = 2` -> `src/arena_fighters/config.py:16`; offset drawn uniformly from [-2, 2] from the episode seed and applied oppositely to both fighters so `x0 + x1 == width - 1` -> `src/arena_fighters/env.py:244-255`. Falls back to 5/34 if a jittered tile is solid -> `src/arena_fighters/env.py:251-254`. Why: without jitter, deterministic policies replay one episode for every seed -> `src/arena_fighters/env.py:235-240`.

### 1.3 Gravity, jump, ceilings
- Jump only when standing on ground; sets `vy = -jump_height` -> `src/arena_fighters/env.py:272-275`. `jump_height: int = 3` -> `src/arena_fighters/config.py:32`.
- Rising branch: moves up one tile at a time, up to |vy| tiles, stopping at the first solid tile (so platforms act as CEILINGS; no tunnelling) -> `src/arena_fighters/env.py:323-337`; then `st.vy += 1` (gravity pulls velocity toward 0) -> `src/arena_fighters/env.py:338`.
- [DERIVED] Jump velocity sequence: vy = -3, -2, -1 -> rises 3 + 2 + 1 = 6 tiles over three ticks, then vy = 0 and the fighter falls. Same sum stated in the code docstring `h + (h-1) + ... + 1` -> `src/arena_fighters/evaluation.py:349-351`.
- Falling: exactly 1 tile per tick until the tile below is solid -> `src/arena_fighters/env.py:339-346`. Standing on ground = floor of grid or solid tile below -> `src/arena_fighters/env.py:545-549`.
- If the head bumps a ceiling without gaining height, the rise is killed (`vy = 0`) -> `src/arena_fighters/env.py:333-335`. Consequence: platforms cannot be mounted from directly underneath; you walk beside them, jump, and steer in mid-air -> `src/arena_fighters/evaluation.py:252-256`; CLAUDE.md Key Design Decisions.
- Horizontal move: 1 tile/tick, blocked by solid tiles and arena edges; sets facing -> `src/arena_fighters/env.py:260-270`.
- Bug history: tower platforms (rows exactly `jump_height` apart) could be tunnelled from below until the stepwise rise was added -> `docs/verification-2026-09-11.md:132-147` (evidence `y_after_jump=9` on tower vs 18 on classic, line 142-143).

### 1.4 Bullets
- Fire: forward / diag-up / diag-down. Spawns at `x + facing`, same row -> `src/arena_fighters/env.py:294-298`.
- Speed: `bullet_speed: int = 2` -> `src/arena_fighters/config.py:33`; `dx = facing * bullet_speed` (so +-2 columns per tick) -> `src/arena_fighters/env.py:288`.
- Trajectories: forward `dy = 0`; DIAG_UP `dy = -1`; DIAG_DOWN `dy = 1` (y grows downward) -> `src/arena_fighters/env.py:289-293`. [DERIVED] A diagonal bullet moves 2 columns and 1 row per tick (slope 1/2).
- Bullets advance in substeps (`max(|dx|,|dy|,1)`) so they cannot skip a tile; first solid tile or out-of-bounds removes them -> `src/arena_fighters/env.py:353-379`. Hits an opponent on the tile it enters -> `src/arena_fighters/env.py:381-400`. Bullets pass the owner (`continue`) -> `src/arena_fighters/env.py:382-383`.
- Bug history (D4): before substepping, a stationary opponent at an even offset was never hit (5 of 9 offsets hit) -> `docs/verification-2026-09-11.md:111-122`; after: 9/9 -> `docs/improvement-log.md:164-166`.

### 1.5 Duck mechanics
- `duck_duration: int = 2` -> `src/arena_fighters/config.py:26`; `duck_cooldown: int = 0` (default off) -> `src/arena_fighters/config.py:31` with rationale comment at `src/arena_fighters/config.py:27-30`.
- DUCK sets `duck_ticks = duck_duration` and `duck_cooldown_ticks = duck_duration + duck_cooldown`; refused while `duck_cooldown_ticks > 0` -> `src/arena_fighters/env.py:277-284`.
- A ducking fighter dodges only horizontal bullets: `if st.duck_ticks > 0 and b.dy == 0: continue` (comment: Ducking avoids horizontal bullets only) -> `src/arena_fighters/env.py:386-388`. Diagonal bullets (dy != 0) still hit.
- [DERIVED] With duck_cooldown 0: ducking on alternate ticks (t, t+2, ...) gives continuous cover. Stated in `src/arena_fighters/config.py:27-30`, `docs/improvement-log.md:510-514`. Functional measurement: a turtle blocks 12/12 shots at cooldown 0 and 6/12 at cooldown 2 -> `docs/improvement-log.md:520-522`.

### 1.6 Knockouts, double KO, timeouts
- Any `hp <= 0` ends the episode for BOTH agents (terminations true) -> `src/arena_fighters/env.py:194-202`.
- Double KO (both dead the same tick): both receive the `draw` reward; no no-damage penalty -> `src/arena_fighters/env.py:203-207`. Single KO: dead agent gets `lose`, survivor gets `win` -> `src/arena_fighters/env.py:208-213`.
- Timeout: at `tick >= max_ticks` with no termination, both are truncated and receive `draw` (+ `no_damage_draw_penalty` if total episode damage is 0) -> `src/arena_fighters/env.py:215-221`.
- Winner inference: truncation = draw; double KO = draw; otherwise terminal HP decides -> `src/arena_fighters/evaluation.py:488-512`. Timeouts are never wins even if shaped rewards differ -> `docs/experiments.md:521-523`.
- Bug history (D2): before the fix a double KO paid agent_1 +10.5 vs agent_0 -9.5 (+20.0 gap) -> `docs/verification-2026-09-11.md:49-60`; log: `docs/improvement-log.md:20-22`.

### 1.7 Step order (per tick)
1) process actions (agent_0 first), 2) physics, 3) move bullets + collisions, 4) decay cooldowns, 5) idle penalty, 5b) far-distance shaping, 6) terminations, 7) build observations -> `src/arena_fighters/env.py:151-225`.

### 1.8 The four maps (platform tuples are `(x_start, x_end, y)`, inclusive; `src/arena_fighters/config.py:153-154`)
- Names: `classic`, `flat`, `split`, `tower` -> `src/arena_fighters/config.py:155-189`; default map `classic` -> `src/arena_fighters/config.py:9`.
- Every layout must be mirror-symmetric about the vertical axis because agent_1 plays through a mirrored view -> `src/arena_fighters/config.py:156-158`; enforced by test `test_all_map_layouts_are_mirror_symmetric` -> `docs/verification-2026-09-11.md:74-75`.
- `classic` -> `src/arena_fighters/config.py:159-170`: `(0,39,19)`, `(1,4,15)`, `(35,38,15)`, `(16,23,12)`, `(4,13,9)`, `(26,35,9)`.
- `flat` -> `src/arena_fighters/config.py:171-173`: `(0,39,19)`.
- `split` -> `src/arena_fighters/config.py:174-181`: `(0,39,19)`, `(2,10,15)`, `(29,37,15)`, `(13,26,12)`, `(5,15,8)`, `(24,34,8)`.
- `tower` -> `src/arena_fighters/config.py:182-188`: `(0,39,19)`, `(17,22,16)`, `(14,25,13)`, `(11,28,10)`, `(8,31,7)` (rows 3 apart = `jump_height`).
- `classic` was NOT symmetric originally (low platform `(31,34)`, mid `(14,21)`); fixed in cycle 1 -> `docs/improvement-log.md:23-25`, `docs/verification-2026-09-11.md:63-69`.

### 1.9 ASCII copies of each layout (generated directly from `PLATFORM_LAYOUTS`, `src/arena_fighters/config.py:155-189`; `#` = solid, `.` = empty; row number = y, columns 0..39; spawns are on row 18 at columns 5 and 34, jitter +-2)
**classic** (`src/arena_fighters/config.py:159-170`)

```text
     0         1         2         3
     0123456789012345678901234567890123456789
00   ........................................
01   ........................................
02   ........................................
03   ........................................
04   ........................................
05   ........................................
06   ........................................
07   ........................................
08   ........................................
09   ....##########............##########....
10   ........................................
11   ........................................
12   ................########................
13   ........................................
14   ........................................
15   .####..............................####.
16   ........................................
17   ........................................
18   .....a............................b.....
19   ########################################
```
(a = agent_0 base spawn col 5 facing right, b = agent_1 base spawn col 34 facing left; both on row 18, env.py:129-132, 242-243)

**flat** (`src/arena_fighters/config.py:171-173`)

```text
     0         1         2         3
     0123456789012345678901234567890123456789
00   ........................................
01   ........................................
02   ........................................
03   ........................................
04   ........................................
05   ........................................
06   ........................................
07   ........................................
08   ........................................
09   ........................................
10   ........................................
11   ........................................
12   ........................................
13   ........................................
14   ........................................
15   ........................................
16   ........................................
17   ........................................
18   .....a............................b.....
19   ########################################
```
(a = agent_0 base spawn col 5 facing right, b = agent_1 base spawn col 34 facing left; both on row 18, env.py:129-132, 242-243)

**split** (`src/arena_fighters/config.py:174-181`)

```text
     0         1         2         3
     0123456789012345678901234567890123456789
00   ........................................
01   ........................................
02   ........................................
03   ........................................
04   ........................................
05   ........................................
06   ........................................
07   ........................................
08   .....###########........###########.....
09   ........................................
10   ........................................
11   ........................................
12   .............##############.............
13   ........................................
14   ........................................
15   ..#########..................#########..
16   ........................................
17   ........................................
18   .....a............................b.....
19   ########################################
```
(a = agent_0 base spawn col 5 facing right, b = agent_1 base spawn col 34 facing left; both on row 18, env.py:129-132, 242-243)

**tower** (`src/arena_fighters/config.py:182-188`)

```text
     0         1         2         3
     0123456789012345678901234567890123456789
00   ........................................
01   ........................................
02   ........................................
03   ........................................
04   ........................................
05   ........................................
06   ........................................
07   ........########################........
08   ........................................
09   ........................................
10   ...........##################...........
11   ........................................
12   ........................................
13   ..............############..............
14   ........................................
15   ........................................
16   .................######.................
17   ........................................
18   .....a............................b.....
19   ########################################
```
(a = agent_0 base spawn col 5 facing right, b = agent_1 base spawn col 34 facing left; both on row 18, env.py:129-132, 242-243)

---

## 2. Actions & observations

### 2.1 The 9 actions (indices)
`IDLE=0, MOVE_LEFT=1, MOVE_RIGHT=2, JUMP=3, DUCK=4, SHOOT_FORWARD=5, SHOOT_DIAG_UP=6, SHOOT_DIAG_DOWN=7, MELEE=8, NUM_ACTIONS=9` -> `src/arena_fighters/config.py:263-272`. Action space is `Discrete(9)` -> `src/arena_fighters/env.py:110-112`.

### 2.2 Observation space (Dict)
- `observation_space` = Dict{ `grid`: Box(0..1, shape (6, 20, 40), float32), `vector`: Box(-1..1, shape (6,), float32) } -> `src/arena_fighters/env.py:94-108`; SB3 uses `MultiInputPolicy` -> `scripts/train.py:843`.
- Grid channels in order: 0 platforms, 1 own position, 2 opponent position, 3 own bullets, 4 opponent bullets, 5 own facing direction (`NUM_CHANNELS = 6`) -> `src/arena_fighters/config.py:275-281`. Built at `src/arena_fighters/env.py:413-438` (facing channel marks the tile in front of the fighter, line 436-438).
- Vector (6) in order: 0 own HP, 1 opponent HP, 2 shoot cooldown, 3 melee cooldown, 4 vertical velocity, 5 ducking -> `src/arena_fighters/config.py:284-290`. Normalisation: HP / start_hp, cooldowns / their max, vy / jump_height, ducking 0/1 -> `src/arena_fighters/env.py:441-447`.
- Channels are labelled from the ACTING agent's point of view (own vs opponent) -> `src/arena_fighters/observations.py:31-34`.

### 2.3 Mirroring for shared-weight self-play
- One network plays both sides: every observation is handed over in the canonical frame (agent 0: fighter on the left, facing right) -> `src/arena_fighters/observations.py:1-9`.
- `mirror_obs`: horizontal flip of the whole grid (`np.flip(obs['grid'], axis=2)`) and the vector copied unchanged; channel labels are NOT swapped -> `src/arena_fighters/observations.py:24-41`.
- `mirror_action`: only MOVE_LEFT <-> MOVE_RIGHT are swapped; jump/duck/shoot/melee are mirror-symmetric -> `src/arena_fighters/observations.py:44-50` (rationale `src/arena_fighters/observations.py:11-14`).
- Where applied (training): the learner is always agent_0 and gets raw obs (`src/arena_fighters/self_play.py:190,201`); the frozen opponent (agent_1) is fed `mirror_obs(agent1_obs)` (`src/arena_fighters/self_play.py:192`, `src/arena_fighters/self_play.py:236`) and its predicted action is converted back with `mirror_action` (`src/arena_fighters/self_play.py:253-257`). Scripted opponents bypass mirroring and read the raw env -> `src/arena_fighters/self_play.py:245-252`.
- Where applied (eval/watch/render of checkpoints): `predict_for_agent` mirrors obs for agent_1 and un-mirrors the action -> `src/arena_fighters/evaluation.py:373-389`; used by `ModelPolicy` (`src/arena_fighters/evaluation.py:441-453`) and watch mode (`scripts/train.py:958-963`).
- Bug history (D6): the old transform flipped AND swapped own/opponent channels, which cancelled the reflection for positions and double-transformed bullets; 9,398 of 53,428 enumerated geometries (17.6%) blinded the opponent to a bullet within three tiles -> `docs/verification-2026-09-11.md:149-172`; summary `docs/improvement-log.md:170-174`. Related: classic map asymmetry made mirrored action streams diverge at tick 12 -> `docs/improvement-log.md:23-25`.

---

## 3. Rewards

### 3.1 Presets (all in `REWARD_PRESETS`, `src/arena_fighters/config.py:118-140`; `anti-stall` alias -> `src/arena_fighters/config.py:141-143`)
| field | `default` (`RewardConfig` defaults, config.py:37-51) | `anti_stall` (config.py:120-128) | `engagement` (config.py:129-139) |
|---|---|---|---|
| win | 10.0 (l.38) | 12.0 (l.121) | 12.0 (l.130) |
| lose | -10.0 (l.39) | -12.0 (l.122) | -12.0 (l.131) |
| draw | -1.0 (l.40) | -5.0 (l.123) | -5.0 (l.132) |
| no_damage_draw_penalty | 0.0 (l.41) | -5.0 (l.124) | -5.0 (l.133) |
| deal_damage_per_hp | 0.1 (l.42) | 0.2 (l.125) | 0.2 (l.134) |
| take_damage_per_hp | -0.05 (l.43) | -0.1 (l.126) | -0.1 (l.135) |
| idle_penalty (per IDLE action per tick) | -0.001 (l.44) | -0.01 (l.127) | -0.01 (l.136) |
| far_distance | 0 (l.50) | 0 | 6 (l.137) |
| far_penalty_per_tile | 0.0 (l.51) | 0.0 | 0.005 (l.138) |

### 3.2 How each term is paid
- Damage shaping: attacker gets `deal_damage_per_hp * dmg`, victim gets `take_damage_per_hp * dmg`; for bullets at `src/arena_fighters/env.py:393-398`, for melee at `src/arena_fighters/env.py:314-317`.
- [DERIVED] Per-hit shaping (bullet dmg 10 / melee dmg 15): default bullet +1.0 / -0.5, default melee +1.5 / -0.75; anti_stall bullet +2.0 / -1.0, anti_stall melee +3.0 / -1.5. Since start_hp = 1 a hit is also a KO, so a bullet win under anti_stall pays 12 + 2.0 = 14.0 to the winner and -12 + -1.0 = -13.0 to the loser.
- Idle penalty: paid only when the chosen action == IDLE -> `src/arena_fighters/env.py:170-173`. This is the ONLY always-on per-step term besides the far-distance shaping.
- Far-distance shaping (off unless `far_penalty_per_tile > 0`): each tick, each agent pays `far_penalty_per_tile * max(0, |dx| - far_distance)` -> `src/arena_fighters/env.py:175-188`; both agents symmetric (comment line 177). [DERIVED] `engagement` at 20 tiles: (20-6) * 0.005 = 0.07 per tick (matches log: `docs/improvement-log.md:481-483`). Cycle 19 used `--far-distance 4 --far-penalty-per-tile 0.02` -> (20-4)*0.02 = 0.32 per tick (`docs/improvement-log.md:590-594`).
- Terminal: win/lose on single KO `src/arena_fighters/env.py:208-213`; double-KO draw `src/arena_fighters/env.py:203-207`; timeout draw (+ no-damage penalty) `src/arena_fighters/env.py:215-221`. [DERIVED] A 500-tick no-damage timeout costs -1 (default) vs -5 + -5 = -10 (anti_stall) per agent, plus idle ticks.
- Why anti_stall exists: the default 150k-step policy ducked on 100% of ticks because a no-damage draw cost only -1 -> `docs/improvement-log.md:122-127`.
- Reward symmetry fix: gap +20.0 -> 0.000 after double-KO fix -> `docs/improvement-log.md:20-22`, `docs/improvement-log.md:34-35`.

---

## 4. Network & PPO

### 4.1 Feature extractor (`ArenaFeaturesExtractor`, `src/arena_fighters/network.py:7-53`)
- CNN on the 6x20x40 grid -> `src/arena_fighters/network.py:17-25`: `Conv2d(6->16, kernel 3, stride 1, padding 1)` + ReLU, `Conv2d(16->32, kernel 3, stride 2)` + ReLU, `Conv2d(32->32, kernel 3, stride 2)` + ReLU, Flatten.
- [DERIVED] spatial sizes: 20x40 -> 20x40 (pad 1) -> floor((20-3)/2)+1 = 9 by floor((40-3)/2)+1 = 19 -> floor((9-3)/2)+1 = 4 by floor((19-3)/2)+1 = 9; flatten = 32*4*9 = 1152 values (the code computes this by a dummy forward pass, `src/arena_fighters/network.py:27-30`).
- Grid head: `Linear(cnn_out, 128)` + ReLU -> `src/arena_fighters/network.py:32-35`. Vector MLP: `Linear(6, 32)` + ReLU -> `src/arena_fighters/network.py:37-41`. Merge: concat 128 + 32 = 160 -> `Linear(160, features_dim)` + ReLU -> `src/arena_fighters/network.py:43-47`; forward at `src/arena_fighters/network.py:49-53`.
- `features_dim = 128` -> `scripts/train.py:837-840` (default arg also 128, `src/arena_fighters/network.py:10`).
- Policy/value heads on top of the 128-d features use SB3 `MultiInputPolicy` defaults (net_arch not overridden anywhere in `scripts/train.py:837-856`) [INFERENCE: SB3 default].

### 4.2 PPO hyperparameters (`TrainingConfig`, `src/arena_fighters/config.py:55-99`; wired in `scripts/train.py:842-856`)
- learning_rate 3e-4 -> `src/arena_fighters/config.py:56`; passed `scripts/train.py:845`.
- `batch_size: int = 2048` is passed to SB3 as **`n_steps`** (rollout length) -> `src/arena_fighters/config.py:57`, `scripts/train.py:846` (naming quirk).
- `mini_batch_size: int = 256` is passed as SB3 `batch_size` -> `src/arena_fighters/config.py:58`, `scripts/train.py:847`.
- n_epochs 4 (`src/arena_fighters/config.py:59`), gamma 0.99 (`:60`), gae_lambda 0.95 (`:61`), clip_range 0.2 (`:62`), ent_coef 0.0 default (`:67`).
- total_timesteps default 10_000_000 -> `src/arena_fighters/config.py:68` (test pins it: `tests/test_config.py:36`). The recorded 1M experiments ended at num_timesteps 1001472 = 489 x 2048 -> `checkpoints/*/ppo_final.meta.json:num_timesteps` [MEASURED; 1001472/2048 = 489].
- n_envs: PPO is constructed directly on ONE `SelfPlayWrapper` (no vec-env helper, no n_envs argument) -> `scripts/train.py:835,842-844` (SB3 wraps it as a single-env vec env) [INFERENCE for the wrapping].
- Optional: `--ent-coef` (`scripts/train.py:6553-6560`), plumbed into PPO at `scripts/train.py:852`.
- Milestone checkpoint steps: 100_000, 500_000, 1_000_000, 5_000_000, 10_000_000, 50_000_000, 100_000_000 -> `src/arena_fighters/config.py:91-99`; file names like `ppo_100K`, `ppo_1M` -> `scripts/train.py:589-594`. (CLAUDE.md lists only up to 10M; README lists 50M/100M too, `README.md:35`.)
- Also saved: a snapshot checkpoint `ppo_snap_<rollout>` every `snapshot_interval` rollouts -> `scripts/train.py:609-619`.
- Training device note: verification ran on GPU via the `pytorch-cu124` uv index -> `pyproject.toml:29-35`, `docs/verification-2026-09-11.md:15`; throughput `254-330 fps` for the 1M anti-stall run -> `docs/improvement-log.md:128-130`.

---

## 5. Self-play & league

### 5.1 OpponentPool (`src/arena_fighters/self_play.py:26-114`)
- Max size 20 (`max_size: int = 20`) -> `src/arena_fighters/self_play.py:29-31`; config `opponent_pool_size: int = 20` -> `src/arena_fighters/config.py:70`. FIFO eviction of the oldest when over capacity -> `src/arena_fighters/self_play.py:57-60` (verified: 25 adds into size-20 pool leaves oldest id 5, latest 24 -> `docs/verification-2026-09-11.md:23`).
- Sampling: with prob `latest_prob` (default 0.8, `src/arena_fighters/config.py:71`, `src/arena_fighters/self_play.py:62`) take the latest snapshot, else a UNIFORM pick among all older snapshots (`randint(0, len-2)`) -> `src/arena_fighters/self_play.py:66-72`. If only one snapshot, always latest -> `src/arena_fighters/self_play.py:66`. Measured: 6000 samples, 8 snapshots -> historical rate 0.1973 -> `docs/verification-2026-09-11.md:22`.
- Snapshot interval: `snapshot_interval: int = 50` ROLLOUTS -> `src/arena_fighters/config.py:69`, applied `scripts/train.py:609-614`. [DERIVED] 50 rollouts x 2048 steps = 102,400 env steps between snapshots; matches saved `ppo_snap_50 ... ppo_snap_450` (450 x 2048 = 921,600 = `ppo_snap_450.meta.json:num_timesteps`) [MEASURED]. The pool is seeded with the initial random weights -> `scripts/train.py:858-859`.
- Telemetry (`stats()`): size, latest_samples, historical_samples, historical_sample_rate, snapshot_ids, oldest/latest_snapshot_id, per-snapshot `sample_count`, last_sample_index/id/kind -> `src/arena_fighters/self_play.py:84-111`. TensorBoard keys `self_play/opponent_pool_size`, `latest_opponent_samples`, `historical_opponent_samples`, `historical_sample_rate`, `latest_opponent_snapshot_id`, `last_opponent_snapshot_id`, `last_sample_was_historical` -> `docs/experiments.md:270-274`; scripted keys `self_play/scripted_opponent_samples` and `self_play/scripted_opponent_<name>` -> `scripts/train.py:782-787`.
- Real-run evidence: `checkpoints/antistall-1m/ppo_snap_450.meta.json` -> opponent_pool.latest_samples 24515, historical_samples 5429, historical_sample_rate 0.181 [MEASURED]; the log quotes that as `pool 10, 24515 latest / 5429 historical samples, historical rate 18.1%` -> `docs/improvement-log.md:141-143`.
- Bug D1 (the big one): `opponent_pool or OpponentPool()` discards an EMPTY pool because `__len__` makes it falsy; for a whole run the opponent never swapped (0 samples before, 53 after over a 6144-step run) -> `docs/verification-2026-09-11.md:31-47`, `docs/improvement-log.md:15-19`; code comment `src/arena_fighters/self_play.py:137-143`.

### 5.2 SB3 single-agent wrapper (`SelfPlayWrapper`, `src/arena_fighters/self_play.py:117-351`)
- Gymnasium env wrapping the PettingZoo env; agent_0 is the learner, agent_1 is a frozen opponent (or random if the pool is empty) -> `src/arena_fighters/self_play.py:117-122`, `src/arena_fighters/self_play.py:258`.
- `reset` chooses the opponent for the episode (`_select_opponent`), resets the env, stores the mirrored opponent obs -> `src/arena_fighters/self_play.py:178-201`; `step` builds `{agent_0: action, agent_1: opponent_action}` and returns agent_0's obs/reward/term/trunc -> `src/arena_fighters/self_play.py:203-242`.
- Frozen snapshots are loaded into a SEPARATE policy copy (`state_dict` load, eval mode) so the live learner is never mutated -> `src/arena_fighters/self_play.py:308-331`; the copy is created by `clone_policy_for_opponent` -> `scripts/train.py:860`. The opponent acts with `deterministic=False` -> `src/arena_fighters/self_play.py:254`.
- Replays: when a `ReplayLogger` is attached, each step's `get_state()` plus the actions are stored, saved on episode end -> `src/arena_fighters/self_play.py:217-231`.

### 5.3 Scripted opponent mixing (mixed league)
- Config: `scripted_opponent_names: tuple[str, ...] = ()`, `scripted_opponent_prob: float = 0.0` -> `src/arena_fighters/config.py:78-79` (rationale comment `:75-77`). CLI `--scripted-opponents` (`scripts/train.py:6562-6570`) and `--scripted-opponent-prob` (`scripts/train.py:6571-6579`).
- Each reset: with probability `prob` pick uniformly among the named archetypes, build it via `scripted_policy_factory`, count it; otherwise sample the pool -> `src/arena_fighters/self_play.py:260-279`. Scripted policies read the env directly and act in the true frame (no mirror) -> `src/arena_fighters/self_play.py:245-252`.
- Real runs: `mixed-league-1m` (zoner, camper, evasive @ 0.35): scripted_opponent_samples 3115 (camper 1068, evasive 990, zoner 1057), latest 4984, historical 746 -> `checkpoints/mixed-league-1m/ppo_final.meta.json:opponent_pool` [MEASURED]. [DERIVED] 3115/(4984+746+3115) = 35.2%. `mixed-league-rusher-1m` (rusher, zoner, camper, evasive @ 0.4): 3292 scripted (rusher 847), [DERIVED] 3292/(4329+693+3292) = 39.6% -> `checkpoints/mixed-league-rusher-1m/ppo_final.meta.json:opponent_pool` [MEASURED]. Early verification: 40k-step run, 308 scripted episodes over 20 rollouts (~35%), camper 103 / evasive 108 / zoner 97 -> `docs/improvement-log.md:232-235`.

### 5.4 Checkpoint metadata and trust
- Sidecar `<ckpt>.meta.json`: num_timesteps, map_name, randomize_maps, map_choices, effective reward, curriculum, ent_coef, duck_cooldown, duck_cooldown_until, opponent_pool_config{max_size, latest_opponent_prob, seed, scripted_opponent_names, scripted_opponent_prob}, opponent_pool stats -> `scripts/train.py:178-203`; plus `checkpoint_file{file_name,size_bytes,sha256}` -> `scripts/train.py:155-164,206-220`; SHA-256 computed in 1 MiB chunks -> `scripts/train.py:147-152`.
- Trust manifest: `checkpoint-trust-manifest.json` is a SHA-256 allowlist (`artifact_type: checkpoint_trust_manifest`) written after training -> `scripts/train.py:370-416,893-898`.
- WHY: SB3 `.zip` checkpoints may deserialize cloudpickle payloads (= arbitrary code on load), so callers must verify provenance first -> `scripts/train.py:473-477`; CLAUDE.md: Treat Stable-Baselines3 checkpoints as trusted executable artifacts.
- Load gate `verify_checkpoint_trust`: manifest digest compared with `hmac.compare_digest`, mismatch raises; if a manifest is given but the file is not listed -> error; without a manifest it REFUSES unless `--allow-unverified-checkpoints`; sidecar metadata is integrity evidence only, not a trust source -> `scripts/train.py:419-464`, flag at `scripts/train.py:6700-6705`, doc `docs/experiments.md:24-29`.
- Verified probe (4 cases: refuse, valid, tampered SHA, override) -> `docs/verification-2026-09-11.md:17`.

---

## 6. Curriculum & schedules

### 6.1 `map_progression` (`src/arena_fighters/config.py:194-219`; stage record `CurriculumStage(name, start_step, map_choices, reward_preset='default')` -> `:102-107`)
| stage | start_step | maps | reward preset | lines |
|---|---|---|---|---|
| `flat_intro` | 0 | flat | default | config.py:196-200 |
| `classic_duel` | 250_000 | flat, classic | default | config.py:201-205 |
| `mixed_routes` | 1_000_000 | classic, split | anti_stall | config.py:206-211 |
| `full_map_pool` | 2_500_000 | classic, flat, split, tower | anti_stall | config.py:212-217 |
- Stage lookup by step -> `src/arena_fighters/config.py:229-240`; validation (starts at 0, ordered, maps exist, preset exists) -> `src/arena_fighters/config.py:243-260`. Applied each step by the callback (sets env map pool + reward config, logs `[Curriculum]`) -> `scripts/train.py:789-805`; initial stage at step 0 -> `scripts/train.py:861-864`. Same table in docs: `docs/experiments.md:284-289`.
- Note: none of the 11 recorded 1M-step experiments used the curriculum (`curriculum: null` in every `ppo_final.meta.json`) [MEASURED]; it is the recipe in the long-run protocol -> `docs/long_run_protocol.md:116-130`.

### 6.2 Duck-cooldown schedules (the movement experiments)
- `duck_cooldown_until: int | None` - keep the cooldown until this step then relax to 0 -> `src/arena_fighters/config.py:80-84`; callback -> `scripts/train.py:671-682`.
- `duck_cooldown_stages: ((step, cooldown), ...)` applied in order, once each -> `src/arena_fighters/config.py:85-90`, `scripts/train.py:650-669`; CLI `--duck-cooldown-stages` `scripts/train.py:6526-6534`, e.g. `200000:2,350000:1,500000:0` -> `docs/improvement-log.md:802-810`.

---

## 7. Built-in opponents (all in `src/arena_fighters/evaluation.py`; registry `make_builtin_policy` :456-473, names tuple :476-485)
All scripted archetypes read the env state directly (`env._agent_states`) and act in the true arena frame.
- **random** (`RandomPolicy`, :84-93): uniform over the 9 actions.
- **idle** (`IdlePolicy`, :97-104): always `IDLE`.
- **scripted** (`ScriptedPolicy`, :108-134): walks toward the opponent; melee when adjacent and facing, `SHOOT_FORWARD` when same row and facing, jumps if the opponent is above and it is grounded. Only horizontal shots, no ducking.
- **aggressive** (`AggressivePolicy`, :138-170): pressure baseline - same chase, but fires DIAG_UP / DIAG_DOWN when the opponent is on another row, forward when level, melee when adjacent.
- **evasive** (`EvasivePolicy`, :174-196): ducks when level and more than 2 tiles away, jumps when within 2 tiles and grounded, otherwise backs away from the opponent. Never attacks - it denies every firing lane (all-draw matchups, see section 10).
- **zoner** (`ZonerPolicy`, :200-245): `preferred_min=3`, `preferred_max=9`; shoots when within 9 tiles and facing; retreats when closer than 3 (jumps if pinned against a wall, melee only when adjacent/pinned); advances if farther than 9; otherwise ducks if level.
- **camper** (`CamperPolicy`, :249-371; docstring :249-257): finds the highest platform reachable by the 6-tile jump (`_station`, :346-362), walks beside it, jumps, steers onto it in mid-air, latches the climb target, then holds and shoots down. Needed because platforms are ceilings from below.
- **rusher** (`RusherPolicy`, :393-438; docstring :393-404): the anti-turtle archetype - melee when adjacent; when on the same row, `DUCK` whenever `duck_ticks == 0` else step toward the opponent (duck-march: a duck covers 2 ticks, so alternate duck/move advances 1 tile per 2 ticks while under cover :422-433), then melee, which ducking does not block. Only a diagonal shot (ducking blocks `dy == 0` only) can interrupt it. Comment at :428-430: assumes duck cover renewable every other tick, weak with a duck cooldown.
- Evidence of archetype strengths: zoner win rate (as agent_0) vs scripted 1.00, vs aggressive 1.00, vs idle 1.00, vs random 0.72, vs camper 0.52, vs evasive 0.00 (100% draws) -> `docs/improvement-log.md:101-108`; rusher in 8-way round robin: win 0.33 / loss 0.01 / draw 0.66, beats idle 1.00, splits 0.50/0.50 with zoner -> `docs/improvement-log.md:324-328`; first 7-built-in tournament: zoner 0.70 win / 0.07 loss, random 0.43/0.52, scripted 0.36/0.22, aggressive 0.33/0.23, camper 0.30/0.14, idle 0.00/0.73, evasive 0.00/0.21 -> `docs/verification-2026-09-11.md:182-185`.

---

## 8. Evaluation stack

### 8.1 One episode (`run_episode`, `src/arena_fighters/evaluation.py:515-625`) and per-matchup metrics
- Per episode it returns winner, length, map_name, cumulative `rewards`, `final_rewards`, `action_counts`, `damage_dealt`, `event_totals`, and a `behavior` block -> `:607-624`.
- `evaluate_matchup` aggregates win/draw rates, avg_length, avg_rewards, action_counts + `action_distribution`, damage_dealt, event_totals, `behavior`, and a `per_map` breakdown -> `src/arena_fighters/evaluation.py:641-859` (return dict `:817-858`). Seeds are `seed + episode_idx` -> `:667`.
- Checkpoint policies are evaluated GREEDY by default (`ModelPolicy.deterministic: bool = True`, `src/arena_fighters/evaluation.py:441-443`); `--stochastic` switches to sampling -> `scripts/train.py:6604-6607`; suite artifacts record `suite_config.policy_sampling` = greedy|stochastic -> `docs/improvement-log.md:434-436`. Watch mode samples (`deterministic=False`) -> `scripts/train.py:958-963`.

### 8.2 Behavior diagnostics - exact definitions
- `idle_rate` = IDLE actions / total actions -> `src/arena_fighters/evaluation.py:581-586`.
- `dominant_action_rate` (the action-spam / collapse measure) = max action count / total -> `src/arena_fighters/evaluation.py:587-592`; description `docs/experiments.md:514`.
- `no_damage` = total damage dealt by both agents == 0 -> `src/arena_fighters/evaluation.py:593-594`.
- `low_engagement` = no_damage AND episode length >= max_ticks -> `src/arena_fighters/evaluation.py:623`; description `docs/experiments.md:516`.
- `damage_events` = projectile_hits + melee_hits -> `src/arena_fighters/evaluation.py:564-566`.
- `stand_still_rate` = 1 - (ticks on which the fighter changed column) / total actions -> `src/arena_fighters/evaluation.py:561-572,598-605`.
- `travel_distance` = summed |delta x| over the episode -> `src/arena_fighters/evaluation.py:567-572`. Added in cycle 8 because the tooling could not see a policy that never left its spawn -> `docs/improvement-log.md:258-272`.
- Aggregates are `avg_idle_rate`, `avg_dominant_action_rate`, `avg_stand_still_rate`, `avg_travel_distance`, `damage_events`, `no_damage_episodes`, `low_engagement_episodes` -> `src/arena_fighters/evaluation.py:832-857`.

### 8.3 Rank score, Elo, gates
- **Rank score** per matchup = `win_rate_agent_0 + draw_weight*draw_rate - no_damage_penalty*no_damage_rate - low_engagement_penalty*low_engagement_rate`, suite score = mean over matchups -> `src/arena_fighters/evaluation.py:1168-1173,1195-1198`. Defaults `draw_weight=0.5`, `no_damage_penalty=0.25`, `low_engagement_penalty=0.25` -> `src/arena_fighters/evaluation.py:1087-1091`; CLI `--rank-draw-weight 0.5`, `--rank-no-damage-penalty 0.25`, `--rank-low-engagement-penalty 0.25` -> `scripts/train.py:6707-6723`; docs formula `docs/experiments.md:133-134`.
- Sort order: higher score, then higher mean win rate, then lower mean draw rate, then label -> `src/arena_fighters/evaluation.py:1250-1257`. Per-map mean scores and worst map -> `:1188-1193,1219-1221`.
- **Elo**: `expected = 1/(1+10^((Rb-Ra)/400))`, `new = old + K*(score - expected)` -> `src/arena_fighters/evaluation.py:932-943`; `initial_elo=1000.0`, `elo_k_factor=32.0` -> `src/arena_fighters/evaluation.py:952-953`; win=1.0, draw=0.5, loss=0.0 -> `:973-996`; standings sorted by Elo -> `:1059-1061`. CLI `--rank-initial-elo` 1000.0, `--rank-elo-k` 32.0 -> `scripts/train.py:6730-6740`.
- **Rank gate** defaults (`gate_rank_summary`, checks the TOP-ranked checkpoint): `min_score=0.1`, `min_win_rate=0.0`, `max_draw_rate=0.9`, `max_no_damage_rate=0.75`, `max_low_engagement_rate=0.5`, optional `min_map_score`, `min_head_to_head_elo`, `min_head_to_head_score` -> `src/arena_fighters/evaluation.py:1364-1385,1394`; docs `docs/experiments.md:156-162`.
- **Eval gate** (before/after comparison) `DEFAULT_GATE_RULES` -> `src/arena_fighters/evaluation.py:32-38`: `win_rate_agent_0` min_delta -0.05; `draw_rate` max_delta 0.05; `behavior.avg_idle_rate.agent_0` max_delta 0.05; `behavior.no_damage_episodes` max_delta 0.0; `behavior.low_engagement_episodes` max_delta 0.0; also applied per map -> `docs/experiments.md:80-90`.
- **Promotion audit** = rank + rank gate in one command, saves rank/gate/audit artifacts, exits non-zero on failure -> `docs/experiments.md:174-196`. **Audit summary** prints candidate/pass-fail/failures -> `docs/experiments.md:198-211`.
- **Suite** = one policy x opponents x maps -> `src/arena_fighters/evaluation.py:862`; default CLI opponents idle,scripted,aggressive,evasive -> `scripts/train.py:7375-7377`; **pairwise/head-to-head** suite -> `src/arena_fighters/evaluation.py:946-1085`.

### 8.4 Strategy report (bad-strategy detector) - `scripts/train.py:3351` (`build_strategy_report`)
- Default thresholds: `--strategy-max-draw-rate 0.9` (`scripts/train.py:6790-6794`), `--strategy-max-no-damage-rate 0.75` (`:6796-6800`), `--strategy-max-low-engagement-rate 0.5` (`:6802-6806`), `--strategy-max-idle-rate 0.75` (`:6808-6812`), `--strategy-max-stand-still-rate 0.95` (`:6814-6821`), `--strategy-max-dominant-action-rate 0.95` (`:6823-6830`), `--strategy-max-weaknesses 10` (`:6832-6836`).
- Issue reasons: `draw_rate_above_threshold` (`:2466`), `no_damage_rate_above_threshold` (`:2477`), `low_engagement_rate_above_threshold` (`:2488`), `agent_0_idle_rate_above_threshold` (`:2499`), `agent_0_dominant_action_rate_above_threshold` (`:2510`), `agent_0_stand_still_rate_above_threshold` (`:2523`); mean_* variants for rank artifacts (`:2549-2571`); `candidate_*` variants (`:2643-2665`); replay-level idle/dominant (`:2733,2744`); smoke-health failures (`:2845-2925`); missing historical-opponent evidence from long-run status (`:2749`). Also ranks the weakest map-opponent matchups (`--strategy-max-weaknesses`) -> `docs/experiments.md:257-258`.

### 8.5 Artifact index, long-run manifest / check / status, league health
- **Artifact index** (`build_artifact_index`, `scripts/train.py:2351`): scans `**/*.json`, `**/*.exitcode`, `**/*.sh`, `**/*.out` (`:2353-2354`); emits type counts, schema metadata, compact per-file summaries, links between artifacts, command-log tails -> `docs/experiments.md:226-233`.
- **Artifact schema marker**: `artifact_type` + `schema_version` (`ARTIFACT_SCHEMA_VERSION = 1`) -> `src/arena_fighters/evaluation.py:40,44-49`.
- **Long-run manifest** (`build_long_run_manifest`, `scripts/train.py:5617`): writes a manifest JSON, full launcher shell script, and a `.preflight.sh`; records a git source snapshot (commit, branch, dirty flag, status sample); does NOT train -> `docs/long_run_protocol.md:44-67`. Launcher persists `preflight.exitcode`, `train.exitcode`, `promotion-audit.exitcode`, `long-run-check.exitcode` -> `docs/long_run_protocol.md:237-239`.
- **Long-run check** (`build_long_run_check`, `scripts/train.py:3779`): validates promotion-audit + strategy-report + artifact-index against promotion criteria; the documented real-run command requires 4 maps (classic,flat,split,tower), `--long-run-min-eval-episodes 320` (= 20 rounds x 4 maps x 4 opponents), `--long-run-min-map-episodes 80`, head-to-head >= 160 episodes / 40 per map, replay combat on 4 maps, historical opponent samples >= 1, candidate checkpoint + metadata + SHA integrity, curriculum stage `full_map_pool`, reward preset `anti_stall` -> `docs/long_run_protocol.md:206-227,246-292`.
- **Long-run status** (`build_long_run_status`, `scripts/train.py:4903`): inspects manifests/run dirs without training, reports `missing_evidence`, `source_safe_to_launch`, `source_stale_reasons` -> `docs/long_run_protocol.md:294-323`.
- **League health** (`build_league_health_report`, `scripts/train.py:5258`): merges strategy report, status, rank/head-to-head, promotion audit, long-run check into `health.blockers` / `health.warnings` -> `docs/long_run_protocol.md:325-334`. Example artifact: `evals/20260913T092238Z_verify-league-health.json:health` -> blockers [candidate_strategy_issues], ready false, warnings [missing_promotion_audit, missing_long_run_status, missing_long_run_check] [MEASURED].
- Promotion criteria (rank gate passes, no candidate strategy issues, per-map floors, head-to-head not worse, replay combat, historical samples, checkpoint integrity) -> `docs/long_run_protocol.md:336-351`.
- Smoke bundle: `scripts/smoke_suite.py` (reward-shaping, self-play-sampling, long-run-artifact; `--include-train-eval` adds a tiny train/eval) -> `docs/experiments.md:406-421`.

---

## 9. Replay & rendering

### 9.1 Replay JSON
- File written every `replay_save_interval` completed episodes (default 100) as `episode_{id:04d}.json` -> `src/arena_fighters/config.py:74`, `src/arena_fighters/replay.py:19-44`. Top-level keys: `episode_id`, `winner`, `length`, `map_name`, `event_totals`, `action_counts`, `action_distribution`, `behavior`, `frames` -> `src/arena_fighters/replay.py:36-44,65-71`. Loader caps files at 64 MiB -> `src/arena_fighters/replay.py:13,276-289`.
- Each frame is `env.get_state()`: tick, map_name, map_pool, per-step `events`, cumulative `episode_events`, `agents{x,y,hp,facing,vy,shoot_cd,melee_cd,duck_ticks,duck_cooldown_ticks}`, `bullets[{x,y,dx,dy,owner}]` -> `src/arena_fighters/env.py:643-675`; the wrapper adds `actions{agent_0,agent_1}` -> `src/arena_fighters/self_play.py:217-221`. Event counters: shots_fired, melee_attempts, melee_hits, projectile_hits, damage_dealt, damage_taken -> `src/arena_fighters/env.py:454-465`.
- On disk: 1924 replay JSON files under `replays/` (top-level `episode_0100..2800.json` plus one subdir per experiment) [MEASURED].
- `analyze_replay` -> metadata, `terminal_hp`, `event_totals`, `totals`, `action_counts`, `action_distribution`, `behavior` (avg_idle_rate, avg_dominant_action_rate), `spatial_behavior`, and `flags` {no_damage, no_projectile_hits, no_melee_hits, no_shots_fired, no_melee_attempts, no_recorded_actions, no_attacks} -> `src/arena_fighters/replay.py:155-206`.
- `spatial_behavior` per agent: `frames`, `start_x`, `end_x`, `x_min`, `x_max`, `lateral_range` (= x_max - x_min), `travel_distance`, `stand_still_rate` (same definition as eval), `spawn_camp_rate` (fraction of frames within 2 columns of start_x), `elevated_rate` (fraction with y < 18), `y_min`, `y_max`, `occupancy_by_column` -> `src/arena_fighters/replay.py:209-257` (spawn camp `:248`, elevated `:249-250`).
- Directory analysis samples buckets (no_damage, combat, no_attacks, idle_agent_0, dominant_action_agent_0, ...) -> `scripts/train.py:1116-1142`; `docs/experiments.md:506-509`.

### 9.2 ASCII (terminal) renderers
- **Live watch** (`--mode watch`): `env._render_ansi(score)` at 0.08 s/frame, stochastic actions, 2 s splash, 3 s between rounds, `--rounds 0` = infinite -> `scripts/train.py:901-1006`, `scripts/train.py:6580-6585`. Layout: title `ARENA FIGHTERS` (`src/arena_fighters/env.py:562`), `Score: @ n - m X` (`:567`), HP line with 15-cell bars (`:573-581`, bar length `:573`), tick + DUCK / CD status (`:585-594`), box border `+----+` (`:597`), rows (`:627-628`), legend (`:634`).
- Glyphs (live): agent_0 = yellow `@`, agent_1 = magenta `X`; a ducking agent is drawn as `_` (`src/arena_fighters/env.py:622-623`); platforms = grey full block (`src/arena_fighters/env.py:606`); bullets: `-` horizontal, `/` for dy < 0 (up), a backslash for dy > 0 (down), yellow if agent_0's, magenta if agent_1's (`src/arena_fighters/env.py:608-619`); legend line: `@ Agent 0  X Agent 1  - bullet  [block] platform` (`:634`).
- **Replay playback** (`--mode replay`): plain glyphs `.` empty, `=` platform, `*` bullet, `@` agent_0, `X` agent_1, header `Tick {tick}/{max_ticks}  HP: @={hp0}  X={hp1}`, 0.1 s/frame -> `scripts/train.py:1043-1087`.

---

## 10. The experimental story (chronological)

Framing: the project is an autonomous improvement LOOP. Goal text: verify every claim from first principles, then improve strategies/training in cycles across four lanes (new scripted archetypes, trained-policy gains, config-derived behaviors, novel replay behaviors); a cycle is a gain only if an artifact shows a measurable improvement or a new strategy; stop after 3 consecutive no-gain cycles -> `.pi/goals/active_goal_2026091308233859_mtzjrote-5d1bjc.md:3-5` (same rule `docs/improvement-log.md:3-7`). Goal created 2026-09-13T08:23:38Z, ~7h59m active, ~654K tokens -> `.pi/goals/active_goal_2026091308233859_mtzjrote-5d1bjc.md:10-17,40-41` (see Conflicts for date mismatch).

### 10.0 Phase 0 - first-principles verification (`docs/verification-2026-09-11.md`)
- Claim ledger of 17 checks; tests `290 passed pre-fix, 298 post-fix` -> `docs/verification-2026-09-11.md:7-27` (row 1 at :11). Observation space probe: grid `(6,20,40)`, vector `(6,)` -> `:19`.
- Defects found: **D1** self-play never swapped opponents (CRITICAL, `:31-47`); **D2** double knockout paid agent_1 a win, gap +20.0 (`:49-61`); **D3** `classic` not mirror-symmetric (`:63-75`).
- Redo pass (probes written from first principles, 30/30 assertions, 359 tests): **D4** bullets skipped tiles (`:111-130`), **D5** tower platforms jumpable from below (`:132-147`), **D6** mirror corrupted bullet geometry (`:149-172`).
- Methodology correction (cycle 7): seeded episodes all began from the same columns, so an N-round deterministic matchup replayed ONE episode N times; win-rate tables were deterministic scans with no statistical content -> `docs/verification-2026-09-11.md:200-209`; fix: spawn jitter -> `:211-217`.

### 10.1 Cycle-by-cycle (all cycle sections in `docs/improvement-log.md`)
- **Cycle 1 - make self-play actually self-play** (`:9-48`): pool fix (0 -> 53 samples), symmetric double-KO (+20.0 -> 0.000), symmetric classic. 298 tests. GAIN.
- **Cycle 2 - reviewable match visuals** (`:50-75`): Pillow PNG/GIF renderer + `scripts/render_episode.py`; frame review caught a real bug (an `lru_cache` on the background made successive frames draw over earlier ones, `:69-71`). GAIN.
- **Cycle 3 - zoner & camper archetypes** (`:77-116`): zoner is the strongest scripted baseline; camper holds elevation 189-196 of 200 ticks with 38-39 shots/episode (`:110-111`). GAIN.
- **Cycle 4 - anti-stall run: first trained policy** (`:118-153`):
  - `checkpoints/ppo_final` (150k steps, default rewards, classic only) **ducked on 100% of ticks in every matchup, winning 0 of 84 episodes and dealing 0 damage**; no-damage draw cost only -1 so ducking was a local optimum (`:122-127`).
  - Fix: `--reward-preset anti_stall`, classic+flat, 1M steps, seed 21, 254-330 fps -> `antistall-1m` (`:128-130`). Table: mean win rate **0.000 -> 0.845**; duck 1.00 -> duck 0.07-0.60 / shoot 0.33-0.99; kills every scripted archetype in 10-33 ticks; only `evasive` remains a 500-tick stalemate (`:133-139`).
  - League telemetry in a real run: pool 10, 24515 latest / 5429 historical samples, rate 18.1% vs 20% target, 13 checkpoints (`:141-143`).
  - Discovery: head-to-head of its own checkpoints (100K vs 500K vs 1M) is **100% draws with zero damage**; the policy is a stationary trench gunner that cannot beat a copy of itself (`:144-149`). Verdict GAIN, next target: positioning (`:151-153`).
- **Cycle 5 - redo pass** (`:155-182`): D4-D6 fixed; 359 tests; the cycle-4 checkpoints predate those fixes (`:178-179`). GAIN.
- **Cycle 6 - four-map anti-stall run (NO GAIN)** (`:184-216`): `antistall-4map-1m` seed 33; greedy **0.000** mean, **stand-still rate 1.000**, action mix **duck 1.00**; five checkpoints (100K, snap_300, 500K, snap_450, final) all 0.00 (`:190-198`); cycle-4 policy scores **0.812 on all four maps** (`:199-200`). Monitoring lesson: sampled-action entropy **0.837** and dominant action `shoot` 0.383 looked healthy while the greedy policy was 100% duck (`:203-207`). Corrected in cycle 14: stochastic **0.609** (`:213-216`).
- **Cycle 7 - mixed league + spawn jitter** (`:218-256`): `--scripted-opponents zoner,camper,evasive --scripted-opponent-prob 0.35`; 308 scripted episodes over 20 rollouts (~35%), camper 103 / evasive 108 / zoner 97 (`:224-235`); jitter `[-2, 2]`, scripted vs aggressive now 3 distinct outcomes over 6 seeds (ticks 9/10) instead of one repeated episode (`:236-244`); cycle-4 policy still 0.845, 150k default still 0.000 (`:246-248`). Corrected in cycle 14: this run is **0.844 stochastic**, evasive stalemate solved 0.00 -> 1.00 (`:253-256`). GAIN.
- **Cycle 8 - movement diagnostics** (`:258-278`): `stand_still_rate`/`travel_distance` + `agent_0_stand_still_rate_above_threshold` (default 0.95). Measured: scripted-vs-scripted **0.22** stand-still / 8 tiles; cycle-4 checkpoint **0.83** / 2 tiles; hand-written never-moving fighter **1.00** / 0 tiles (`:274-276`) - reproduced in `evals/20260911T090554Z_standstill-proof-vs-scripted.json:behavior.avg_stand_still_rate.agent_0` = 0.8304843304843305, `:behavior.avg_travel_distance.agent_0` = 2.0 and `evals/20260911T090600Z_standstill-proof-scripted-vs-scripted.json:behavior.avg_stand_still_rate.agent_0` = 0.22424242424242422, `...avg_travel_distance.agent_0` = 8.0 [MEASURED]. GAIN (the loop can see the failure it just produced).
- **Cycle 9 - mixed-league run** (`:280-298`): `mixed-league-1m` seed 55. Re-graded GAIN in cycle 14: stochastic **0.844** (greedy 0.798), evasive solved; its 500K snapshot scored **0.969** (win 0.958) vs final 0.917 on the six-opponent rank suite (`:292-298`).
- **Cycle 10 - rusher archetype** (`:300-333`): built because every archetype fought at range so standing still and trading fire stayed near optimal (stand-still 1.000 across 1M steps, `:304-307`). Duck-march + melee (`:309-315`). Cycle-4 1M checkpoint **loses 0-6 on classic and 0-6 on flat** to rusher while still beating scripted 1.00 (`:319-323`) - reproduced in `evals/20260913T082545Z_rusher-vs-1m.json:matchups.classic.rusher.wins` = {agent_0:0, agent_1:6, draw:0}, `...matchups.flat.rusher.wins` same, `...matchups.classic.scripted.wins` = {agent_0:6,...} [MEASURED]. Round robin: rusher win 0.33 / loss 0.01 / draw 0.66 (`:324-328`). GAIN.
- **Cycle 11 - mixed league with rusher (NO GAIN)** (`:335-351`): `--scripted-opponents rusher,zoner,camper,evasive --scripted-opponent-prob 0.4`, `mixed-league-rusher-1m` seed 61. Greedy **0.000** / stochastic **0.719**; first wins vs rusher 0.00 -> 0.17; camper on classic 1.00 -> 0.17; stand-still 1.000 in both modes (`:347-350`).
- **Cycle 12 - positional replay analysis** (`:353-382`): new `spatial_behavior`. Table (agent_0, first 40 episodes): antistall-1m stand-still 0.901 / travel 4.0 / spawn-camp 0.696 / elevated 0.105 / median lateral range 3; antistall-4map-1m (collapsed) 0.968 / 2.4 / 0.904 / 0.071 / 1; mixed-league-1m 0.873 / 3.5 / 0.746 / 0.361 / 2; mixed-league-rusher-1m (7 mid-run replays) **0.750 / 9.6 / 0.369 / 0.485 / 4** (`:367-372`). The rusher-exposed run moves 2.4x further and camps 37% of frames instead of 75-90% (`:376-379`). GAIN.
- **Cycle 13 - entropy bonus knob** (`:384-402`): `ent_coef` plumbed to PPO + `--ent-coef`, recorded in metadata; 375 tests. GAIN.
- **Cycle 14 - dual-mode evaluation: greedy is a bad promotion metric** (`:404-442`): table greedy -> stochastic: cycle 4 **0.845 -> 0.729**; cycle 6 **0.000 -> 0.609**; cycle 9 **0.798 -> 0.844**; cycle 11 **0.000 -> 0.719** (`:411-419`). Cycle 9 re-graded NO GAIN -> GAIN; cycles 6 and 11 stand as NO GAIN. A deterministic eval measures the MODE of a distribution the policy does not act from, and the mode can be the worst action (`:430-433`). `suite_config.policy_sampling` added (`:434-436`). Still true: stand-still ~1.000 for all four checkpoints (travel 0.0-0.02) (`:437-439`). GAIN (measurement fix).
- **Cycle 15 - entropy-regularised run (NO GAIN)** (`:444-465`): `--ent-coef 0.01`, `entcoef-mixed-1m` seed 71; greedy **0.000** / stochastic **0.708**, stand-still 0.998, travel 0.28 (`:461-463`); the entropy bonus did NOT fix the degenerate greedy mode.
- **Cycle 16 - engagement preset** (`:467-504`): `far_distance`/`far_penalty_per_tile`; 120k smoke: engagement 120k mean distance vs scripted **18.35**, fraction > 6 tiles **0.890**, stand-still 0.916 vs anti-stall 100k control 14.98 / 0.757 / 0.890 - opposite to the intent at 120k (`:491-494`). GAIN as a capability only (`:503-504`).
- **Cycle 17 - duck cooldown mechanic** (`:506-534`): four runs in a row ended at hold position, duck, fire back (stand-still 0.998-1.000, travel 0.0-0.3) (`:510-514`); turtle blocks **12/12** shots at cooldown 0 vs **6/12** at cooldown 2 (`:520-522`). Interaction: the rusher goes from **4-0 wins to 0-4 losses** vs a stationary gunner at `duck_cooldown=2` (`:527-531`). GAIN.
- **Cycle 18 - duck-cooldown run (NO GAIN)** (`:536-572`): `duckcd-mixed-1m` seed 83, `--duck-cooldown 2 --ent-coef 0.01`. **At 100K: win 0.829, stand-still 0.699, travel 6.41 tiles/episode** vs cycle 9 @1M 0.844 / 1.000 / 0.00 (`:551-558`) - first movement ever seen (20-60x more travel, `:560-563`) - **faded by 1M**: greedy **0.750** / stochastic **0.781**, stand-still 1.000, travel 0.01 (`:567-570`).
- **Cycle 19 - strong engagement shaping (NO GAIN)** (`:574-615`): `--far-distance 4 --far-penalty-per-tile 0.02` + cooldown; pre-registered criteria vs measured: stochastic 0.771 (<0.844), greedy 0.750 (<0.85), stand-still 0.993 (>0.90) (`:606-610`); travel 0.36 vs 0.01 without the penalty (`:612-615`). No-gain count 2 (cycles 18, 19).
- **Loop-status correction** (`:617-630`): an earlier claim of three consecutive no-gains was wrong - cycles 16 and 17 are gains; longest no-gain run is two (18, 19), so the loop continued. Verdict sequence: `1-5 gain, 6 no-gain, 7-10 gain, 11 no-gain, 12-14 gain, 15 no-gain, 16-17 gain, 18 no-gain, 19 no-gain` (`:623-625`). Six levers tried vs stand-still: mixed league (7/9/11), spawn jitter (7), entropy (15), passive-distance shaping (16, 19), capped duck cover (17/18) (`:662-668`).
- **Cycle 20 - duck-cooldown SCHEDULE: pressure early, release later (GAIN - first policy that repositions)** (`:672-743`): `--duck-cooldown 3 --duck-cooldown-until 300000`, `cooldown-sched-1m` seed 101 (`:693-697`). Results (8 opponents x classic+flat x 6 rounds): cycle 9 stochastic 0.844 / stand-still 1.000 / travel 0.00; **cycle 20 greedy 0.802 / 0.765 / 4.29; stochastic 0.792 / 0.691 / 7.73** (`:709-715`). Rank (stochastic, 6 opponents x 2 maps x 4 rounds): ppo_500K **1.000**, final **0.979**, 100K 0.750 vs cycle-9 final **0.938**; rank_gate passed; strategy_report 777 issues but zero stand-still flags on cycle-20 artifacts (`:722-732`). Honest caveats: missed the pre-registered 0.844 bar by 0.052 and the movement-criterion mean bar by 0.008; still loses to the rusher (0.00-0.17) (`:734-740`).
- **Cycle 21 - longer hold (NO GAIN)** (`:745-796`): same recipe with `--duck-cooldown-until 500000`, `sched500k-1m` seed 113 (`:756-758`). Table: stochastic 0.844 / stand-still **0.994** / travel 0.32 / rank final **0.833** / rank 500K **0.771** (vs cycle 20's 0.979 / 1.000); greedy 0.844 / 1.000 / 0.00 (`:776-780`); 53 stand-still flags raised on cycle-21 artifacts (`:784-786`). Lesson: 300K of pressure produces repositioning that dissolves by 1M; 500K produces score without movement (`:793-796`).
- **Cycle 22 - staged release (PLANNED in the log, no result recorded)** (`:798-820`): `duck_cooldown` 3 until 200K, 2 from 200K, 1 from 350K, 0 from 500K via `--duck-cooldown-stages '200000:2,350000:1,500000:0'` (`:802-810`); pre-registered gain = rank final >= 0.979 with stand-still <= 0.90, or stochastic >= 0.85, or greedy >= 0.85 with stand-still <= 0.90 (`:815-819`). The checkpoint dir `checkpoints/sched-staged-1m/` exists (1,001,472 steps) but no cycle-22 eval artifact exists in `evals/` [MEASURED] -> outcome UNKNOWN.
- Carried forward (`:822-844`): trained policy has no positioning (stand-still 0.998-1.000 in every mode); rusher assumes cooldown 0; `evasive` denies every lane to every policy; cycle-4 checkpoints trained pre-fix; no long run ever completed at real scale; no CI.
- Unchanged open lead (`:666-670`): the only real movement was the 100K transient -> schedules, not static shaping.

### 10.2 Test-count growth as the project hardened
298 (`:29`) -> 305 (`:68`) -> 359 (`:176`) -> 366 (`:276`) -> 375 (`:399`) -> 377 (`:485`) -> 380 (`:523`) -> 382 (`:638`) -> 383 (`:691`) -> 386 (`:812-813`) (all `docs/improvement-log.md`); 290 before any fix -> `docs/verification-2026-09-11.md:11`.

### 10.3 Autonomous-loop framing docs
- `GOAL.md` (finite autonomous improvement contract: update backlog, 1-3 high-value changes, verify, no real training, no commit unless asked) -> `GOAL.md:1-6,34-52,54-70`; `SPEC.md` (Python 3.12, lanes: maintainability, security, reproducibility, experiment quality, docs) -> `SPEC.md:10-29`; backlog first slice = harden artifact/replay ingestion (done: size-limited `load_eval_summary`/`load_replay`, symlink guard) -> `docs/autonomous_improvement_backlog.md:42-58`; next slice = extract checkpoint-trust helpers out of `scripts/train.py` -> `docs/autonomous_improvement_backlog.md:71-76`.

### 10.4 Checkpoint directories under `checkpoints/` and what each experiment was
Every directory holds `ppo_100K`, `ppo_500K`, `ppo_1M`, `ppo_final` (zip + `.meta.json`), `ppo_snap_50 ... ppo_snap_450` (every 50 rollouts) and a `checkpoint-trust-manifest.json` [MEASURED directory listing]. Each ppo_final zip is ~2.64 MB (`checkpoints/*/ppo_final.meta.json:checkpoint_file.size_bytes`, e.g. 2643849). Rows below are read from `checkpoints/<dir>/ppo_final.meta.json` (keys in brackets) and matched to the log entry that launched them.

| dir | log cycle (docs/improvement-log.md) | num_timesteps | maps (`map_choices`, randomize) | reward preset (win/draw/no_dmg_pen/idle; far) | ent_coef | duck_cooldown / until / released_at | scripted league (`opponent_pool_config`) | pool samples latest/historical (`opponent_pool`) |
|---|---|---|---|---|---|---|---|---|
| (root) ppo_100K / ppo_snap_50 / ppo_final | C4 baseline: 150k, default rewards, classic only (:122-124) | 151552 | classic, False | default (10.0/-1.0/0.0/-0.001) | None | None / None / None | None @ None | 2745 / 153 |
| antistall-1m | C4 anti-stall, seed 21 (:128-130) | 1001472 | ['classic', 'flat'], True | anti_stall (12.0/-5.0/-5.0/-0.01) | None | None / None / None | None @ None | 27762 / 6275 |
| antistall-4map-1m | C6 four-map, seed 33 (:186-187) | 1001472 | ['classic', 'flat', 'split', 'tower'], True | anti_stall (12.0/-5.0/-5.0/-0.01) | None | None / None / None | None @ None | 5005 / 552 |
| mixed-league-1m | C9 mixed league, seed 55 (:285-289) | 1001472 | ['classic', 'flat'], True | anti_stall (12.0/-5.0/-5.0/-0.01) | None | None / None / None | ['zoner', 'camper', 'evasive'] @ 0.35 | 4984 / 746 |
| mixed-league-rusher-1m | C11 + rusher, seed 61 (:339-345) | 1001472 | ['classic', 'flat'], True | anti_stall (12.0/-5.0/-5.0/-0.01) | None | None / None / None | ['rusher', 'zoner', 'camper', 'evasive'] @ 0.4 | 4329 / 693 |
| entcoef-mixed-1m | C15 ent-coef 0.01, seed 71 (:454-456) | 1001472 | ['classic', 'flat'], True | anti_stall (12.0/-5.0/-5.0/-0.01) | 0.01 | None / None / None | ['zoner', 'camper', 'evasive'] @ 0.35 | 5092 / 890 |
| duckcd-mixed-1m | C18 duck cooldown 2, seed 83 (:540-543) | 1001472 | ['classic', 'flat'], True | anti_stall (12.0/-5.0/-5.0/-0.01) | 0.01 | 2 / None / None | ['zoner', 'camper', 'evasive'] @ 0.35 | 8873 / 1730 |
| engagement-strong-1m | C19 far 4 / 0.02 + cooldown, (:587-594) | 1001472 | ['classic', 'flat'], True | anti_stall + far 4/0.02 (12.0/-5.0/-5.0/-0.01) | 0.01 | 2 / None / None | ['zoner', 'camper', 'evasive'] @ 0.35 | 25187 / 5682 |
| cooldown-sched-1m | C20 cooldown 3 until 300000, seed 101 (:693-697) | 1001472 | ['classic', 'flat'], True | anti_stall (12.0/-5.0/-5.0/-0.01) | 0.01 | 3 / 300000 / None | ['zoner', 'camper', 'evasive'] @ 0.35 | 10762 / 2042 |
| sched500k-1m | C21 cooldown 3 until 500000, seed 113 (:756-758) | 1001472 | ['classic', 'flat'], True | anti_stall (12.0/-5.0/-5.0/-0.01) | 0.01 | 3 / 500000 / 500000 | ['zoner', 'camper', 'evasive'] @ 0.35 | 11248 / 2275 |
| sched-staged-1m | C22 staged 200000:2,350000:1,500000:0 (:802-810) - result not logged | 1001472 | ['classic', 'flat'], True | anti_stall (12.0/-5.0/-5.0/-0.01) | 0.01 | 3 / None / 500000 | ['zoner', 'camper', 'evasive'] @ 0.35 | 10616 / 2188 |

Notes: `curriculum` is null in all 11 [MEASURED]. `sched-staged-1m/ppo_500K.meta.json:opponent_pool.duck_cooldown_stage` = {cooldown: 0, step: 500000} while `ppo_final.meta.json:opponent_pool.duck_cooldown_stage` is null [MEASURED]. `cooldown-sched-1m/ppo_final.meta.json:opponent_pool.duck_cooldown_released_at` is null because release recording was only added in cycle 21 (`docs/improvement-log.md:759-761`). The cycle-16 120k engagement smoke checkpoint is not on disk.

### 10.5 Suite artifacts in `evals/` (all `artifact.artifact_type == suite`; numbers read from JSON, rounded to 3 dp)
Columns: `overview.mean_agent_0_win_rate` | `overview.total_episodes` | mean over all matchups of `matchups.<map>.<opp>.behavior.avg_stand_still_rate.agent_0` and `...avg_travel_distance.agent_0` (arithmetic mean of the per-matchup values; absent in the oldest artifacts = n/a) | mean `matchups.<map>.<opp>.draw_rate` | `suite_config.policy_sampling` (absent in artifacts older than cycle 14 = greedy by default [INFERENCE]).

| file | checkpoint (`suite_config.agent_0_policy`) | sampling | maps | mean win | episodes | stand-still | travel | draw |
|---|---|---|---|---|---|---|---|---|
| `evals/20260911T072501Z_ckpt150k-suite.json` | checkpoints/ppo_final.zip | n/a | classic+flat | 0.000 | 40 | n/a | n/a | 0.5 |
| `evals/20260911T083949Z_ckpt150k-default-vs-archetypes.json` | checkpoints/ppo_final.zip | n/a | classic+flat | 0.000 | 84 | n/a | n/a | 0.643 |
| `evals/20260911T084012Z_antistall-1m-vs-archetypes.json` | checkpoints/antistall-1m/ppo_final.zip | n/a | classic+flat | 0.845 | 84 | n/a | n/a | 0.143 |
| `evals/20260911T090102Z_ckpt150k-jitter.json` | checkpoints/ppo_final.zip | n/a | classic+flat | 0.000 | 84 | n/a | n/a | 0.667 |
| `evals/20260911T090119Z_antistall-1m-jitter.json` | checkpoints/antistall-1m/ppo_final.zip | n/a | classic+flat | 0.845 | 84 | n/a | n/a | 0.143 |
| `evals/20260911T100250Z_4map-final-allmaps.json` | checkpoints/antistall-4map-1m/ppo_final.zip | n/a | classic+flat+split+tower | 0.000 | 112 | 1.0 | 0.0 | 0.679 |
| `evals/20260911T100309Z_2map-final-allmaps.json` | checkpoints/antistall-1m/ppo_final.zip | n/a | classic+flat+split+tower | 0.812 | 112 | 0.898 | 1.688 | 0.179 |
| `evals/20260913T082410Z_mixed-league-1m-suite.json` | checkpoints/mixed-league-1m/ppo_final.zip | n/a | classic+flat | 0.798 | 84 | 1.0 | 0.0 | 0.155 |
| `evals/20260913T082545Z_rusher-vs-1m.json` | checkpoints/antistall-1m/ppo_final.zip | n/a | classic+flat | 0.333 | 36 | 0.95 | 1.639 | 0.333 |
| `evals/20260913T091643Z_cycle11-suite.json` | checkpoints/mixed-league-rusher-1m/ppo_final.zip | n/a | classic+flat | 0.000 | 96 | 1.0 | 0.0 | 0.573 |
| `evals/20260913T091809Z_cycle11-stochastic.json` | checkpoints/mixed-league-rusher-1m/ppo_final.zip | n/a | classic+flat | 0.719 | 96 | 1.0 | 0.01 | 0.115 |
| `evals/20260913T091830Z_cycle4-stochastic.json` | checkpoints/antistall-1m/ppo_final.zip | n/a | classic+flat | 0.729 | 96 | 0.896 | 2.823 | 0.125 |
| `evals/20260913T091838Z_cycle9-stochastic.json` | checkpoints/mixed-league-1m/ppo_final.zip | n/a | classic+flat | 0.844 | 96 | 1.0 | 0.0 | 0.021 |
| `evals/20260913T091939Z_cycle6-stochastic.json` | checkpoints/antistall-4map-1m/ppo_final.zip | stochastic | classic+flat+split+tower | 0.609 | 64 | 1.0 | 0.016 | 0.156 |
| `evals/20260913T102236Z_cycle15-greedy.json` | checkpoints/entcoef-mixed-1m/ppo_final.zip | greedy | classic+flat | 0.000 | 96 | 1.0 | 0.0 | 0.594 |
| `evals/20260913T102300Z_cycle15-stochastic.json` | checkpoints/entcoef-mixed-1m/ppo_final.zip | stochastic | classic+flat | 0.708 | 96 | 0.998 | 0.281 | 0.167 |
| `evals/20260913T103159Z_duckcd-100k-stoch.json` | checkpoints/duckcd-mixed-1m/ppo_100K.zip | stochastic | classic+flat | 0.829 | 70 | 0.699 | 6.414 | 0.0 |
| `evals/20260913T112137Z_cycle18-greedy.json` | checkpoints/duckcd-mixed-1m/ppo_final.zip | greedy | classic+flat | 0.750 | 96 | 1.0 | 0.0 | 0.125 |
| `evals/20260913T112149Z_cycle18-stochastic.json` | checkpoints/duckcd-mixed-1m/ppo_final.zip | stochastic | classic+flat | 0.781 | 96 | 1.0 | 0.01 | 0.146 |
| `evals/20260913T121056Z_cycle19-greedy.json` | checkpoints/engagement-strong-1m/ppo_final.zip | greedy | classic+flat | 0.750 | 96 | 1.0 | 0.0 | 0.125 |
| `evals/20260913T121108Z_cycle19-stochastic.json` | checkpoints/engagement-strong-1m/ppo_final.zip | stochastic | classic+flat | 0.771 | 96 | 0.993 | 0.365 | 0.125 |
| `evals/20260913T130410Z_cycle20-greedy.json` | checkpoints/cooldown-sched-1m/ppo_final.zip | greedy | classic+flat | 0.802 | 96 | 0.765 | 4.292 | 0.062 |
| `evals/20260913T130417Z_cycle20-stochastic.json` | checkpoints/cooldown-sched-1m/ppo_final.zip | stochastic | classic+flat | 0.792 | 96 | 0.691 | 7.729 | 0.0 |
| `evals/20260913T151909Z_cycle21-greedy.json` | checkpoints/sched500k-1m/ppo_final.zip | greedy | classic+flat | 0.844 | 96 | 1.0 | 0.0 | 0.031 |
| `evals/20260913T151918Z_cycle21-stochastic.json` | checkpoints/sched500k-1m/ppo_final.zip | stochastic | classic+flat | 0.844 | 96 | 0.994 | 0.323 | 0.01 |

### 10.6 Per-opponent win rate (mean over maps; `matchups.<map>.<opp>.win_rate_agent_0`) for the key suites

| file | aggressive | camper | evasive | idle | random | rusher | scripted | zoner |
|---|---|---|---|---|---|---|---|---|
| `evals/20260911T083949Z_ckpt150k-default-vs-archetypes.json` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | - | 0.0 | 0.0 |
| `evals/20260911T084012Z_antistall-1m-vs-archetypes.json` | 1.0 | 1.0 | 0.0 | 1.0 | 0.92 | - | 1.0 | 1.0 |
| `evals/20260913T082410Z_mixed-league-1m-suite.json` | 0.75 | 1.0 | 0.0 | 1.0 | 0.92 | - | 0.92 | 1.0 |
| `evals/20260913T091809Z_cycle11-stochastic.json` | 0.58 | 0.58 | 1.0 | 1.0 | 1.0 | 0.17 | 0.58 | 0.83 |
| `evals/20260913T091830Z_cycle4-stochastic.json` | 1.0 | 0.92 | 0.0 | 1.0 | 0.92 | 0.0 | 1.0 | 1.0 |
| `evals/20260913T091838Z_cycle9-stochastic.json` | 0.83 | 1.0 | 1.0 | 1.0 | 1.0 | 0.17 | 0.75 | 1.0 |
| `evals/20260913T102236Z_cycle15-greedy.json` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `evals/20260913T102300Z_cycle15-stochastic.json` | 0.33 | 0.67 | 0.92 | 1.0 | 1.0 | 0.17 | 0.67 | 0.92 |
| `evals/20260913T112137Z_cycle18-greedy.json` | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| `evals/20260913T112149Z_cycle18-stochastic.json` | 1.0 | 1.0 | 0.17 | 1.0 | 1.0 | 0.08 | 1.0 | 1.0 |
| `evals/20260913T121056Z_cycle19-greedy.json` | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| `evals/20260913T121108Z_cycle19-stochastic.json` | 1.0 | 1.0 | 0.17 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| `evals/20260913T130410Z_cycle20-greedy.json` | 1.0 | 1.0 | 0.67 | 0.83 | 0.92 | 0.0 | 1.0 | 1.0 |
| `evals/20260913T130417Z_cycle20-stochastic.json` | 0.67 | 1.0 | 1.0 | 1.0 | 0.83 | 0.08 | 0.75 | 1.0 |
| `evals/20260913T151909Z_cycle21-greedy.json` | 0.67 | 0.67 | 1.0 | 1.0 | 1.0 | 0.58 | 0.92 | 0.92 |
| `evals/20260913T151918Z_cycle21-stochastic.json` | 0.83 | 0.75 | 1.0 | 1.0 | 1.0 | 0.58 | 0.75 | 0.83 |

Observation [MEASURED, not stated in the log]: the cycle-21 checkpoint (`sched500k-1m`) is the only trained policy that beats the rusher a majority of the time - win rate **0.58** vs rusher in BOTH greedy and stochastic suites (`evals/20260913T151909Z_cycle21-greedy.json:matchups.<map>.rusher.win_rate_agent_0` and `evals/20260913T151918Z_cycle21-stochastic.json:...`), while cycle 20 (the movement winner) scores 0.00 greedy / 0.09 stochastic and cycle 9 scores 0.17 stochastic. The rank suite excludes rusher (opponents idle,scripted,aggressive,evasive,zoner,camper -> `evals/20260913T132509Z_cycle20-rank.json:rank_config.opponents`), so the 0.979 promotion score is blind to it.

### 10.7 Rank, head-to-head, and gate artifacts (`rankings[].score` etc.)
- `evals/20260911T084255Z_antistall-rank.json` (greedy=True; episodes_per_matchup=4; maps=classic+flat; opponents=idle,scripted,aggressive,evasive,zoner,camper; head_to_head=True):
  - `rankings[0]` ppo_100K score 0.833, mean_win_rate_agent_0 0.833, mean_draw_rate 0.167, worst_map classic 0.833
  - `rankings[1]` ppo_500K score 0.833, mean_win_rate_agent_0 0.833, mean_draw_rate 0.167, worst_map classic 0.833
  - `rankings[2]` ppo_final score 0.833, mean_win_rate_agent_0 0.833, mean_draw_rate 0.167, worst_map classic 0.833
  - `head_to_head.standings`: ppo_100K elo 1000.0 draw_rate 1.0 draws 32/32; ppo_500K elo 1000.0 draw_rate 1.0 draws 32/32; ppo_final elo 1000.0 draw_rate 1.0 draws 32/32
- `evals/20260911T100456Z_4map-checkpoint-rank.json` (greedy=True; episodes_per_matchup=4; maps=classic+flat; opponents=scripted,zoner,camper,idle; head_to_head=False):
  - `rankings[0]` ppo_snap_450 score 0.000, mean_win_rate_agent_0 0.000, mean_draw_rate 0.625, worst_map classic 0.000
  - `rankings[1]` ppo_100K score 0.000, mean_win_rate_agent_0 0.000, mean_draw_rate 0.656, worst_map classic 0.000
  - `rankings[2]` ppo_final score 0.000, mean_win_rate_agent_0 0.000, mean_draw_rate 0.656, worst_map classic 0.000
  - `rankings[3]` ppo_500K score 0.000, mean_win_rate_agent_0 0.000, mean_draw_rate 0.688, worst_map classic 0.000
  - `rankings[4]` ppo_snap_300 score 0.000, mean_win_rate_agent_0 0.000, mean_draw_rate 0.688, worst_map classic 0.000
- `evals/20260913T092210Z_verify-rank-gate.json:passed` = False, `candidate.label` = ppo_snap_450, `failures` = [('score', 0.0), ('mean_low_engagement_rate', 0.625)]
- `evals/20260913T092224Z_cycle9-rank-stochastic.json` (greedy=False; episodes_per_matchup=4; maps=classic+flat; opponents=idle,scripted,aggressive,evasive,zoner,camper; head_to_head=False):
  - `rankings[0]` ppo_500K score 0.969, mean_win_rate_agent_0 0.958, mean_draw_rate 0.042, worst_map classic 0.938
  - `rankings[1]` ppo_100K score 0.927, mean_win_rate_agent_0 0.917, mean_draw_rate 0.021, worst_map flat 0.917
  - `rankings[2]` ppo_final score 0.917, mean_win_rate_agent_0 0.917, mean_draw_rate 0.000, worst_map flat 0.875
- `evals/20260913T092227Z_cycle9-rank-gate.json:passed` = True, `candidate.label` = ppo_500K, `failures` = []
- `evals/20260913T132509Z_cycle20-rank.json` (greedy=False; episodes_per_matchup=4; maps=classic+flat; opponents=idle,scripted,aggressive,evasive,zoner,camper; head_to_head=False):
  - `rankings[0]` ppo_500K score 1.000, mean_win_rate_agent_0 1.000, mean_draw_rate 0.000, worst_map classic 1.000
  - `rankings[1]` ppo_final score 0.979, mean_win_rate_agent_0 0.979, mean_draw_rate 0.000, worst_map flat 0.958
  - `rankings[2]` ppo_100K score 0.750, mean_win_rate_agent_0 0.750, mean_draw_rate 0.000, worst_map flat 0.667
- `evals/20260913T132515Z_cycle9-rank-verify.json` (greedy=False; episodes_per_matchup=4; maps=classic+flat; opponents=idle,scripted,aggressive,evasive,zoner,camper; head_to_head=False):
  - `rankings[0]` ppo_500K score 1.000, mean_win_rate_agent_0 1.000, mean_draw_rate 0.000, worst_map classic 1.000
  - `rankings[1]` ppo_final score 0.938, mean_win_rate_agent_0 0.938, mean_draw_rate 0.000, worst_map classic 0.917
- `evals/20260913T132604Z_cycle20-rank-gate.json:passed` = True, `candidate.label` = ppo_500K, `failures` = []
- `evals/20260913T151926Z_cycle21-rank.json` (greedy=False; episodes_per_matchup=4; maps=classic+flat; opponents=idle,scripted,aggressive,evasive,zoner,camper; head_to_head=False):
  - `rankings[0]` ppo_100K score 0.927, mean_win_rate_agent_0 0.917, mean_draw_rate 0.021, worst_map classic 0.875
  - `rankings[1]` ppo_final score 0.833, mean_win_rate_agent_0 0.833, mean_draw_rate 0.000, worst_map classic 0.833
  - `rankings[2]` ppo_500K score 0.771, mean_win_rate_agent_0 0.771, mean_draw_rate 0.000, worst_map flat 0.750
- `evals/20260913T154104Z_cycle21-rank-gate.json:passed` = True, `candidate.label` = ppo_100K, `failures` = []

### 10.8 Strategy-report artifacts (`issue_count`, `weakness_count`; thresholds in `report_config`: max_draw 0.9, no_damage 0.75, low_engagement 0.5, idle 0.75, stand_still 0.95, dominant_action 0.95, max_weaknesses 10)
- `evals/20260911T073214Z_duck-collapse-check.json`: `issue_count` 20, `weakness_count` 8; top reasons agent_0_dominant_action_rate_above_threshold=8, draw_rate_above_threshold=4, no_damage_rate_above_threshold=4, low_engagement_rate_above_threshold=4
- `evals/20260911T090537Z_stand-still-detector.json`: `issue_count` 145, `weakness_count` 136; top reasons agent_0_dominant_action_rate_above_threshold=49, draw_rate_above_threshold=32, no_damage_rate_above_threshold=32, low_engagement_rate_above_threshold=32
- `evals/20260911T090606Z_stand-still-detector-2.json`: `issue_count` 146, `weakness_count` 136; top reasons agent_0_dominant_action_rate_above_threshold=49, draw_rate_above_threshold=33, no_damage_rate_above_threshold=32, low_engagement_rate_above_threshold=32
- `evals/20260913T092236Z_verify-strategy-report.json`: `issue_count` 611, `weakness_count` 464; top reasons agent_0_stand_still_rate_above_threshold=181, agent_0_dominant_action_rate_above_threshold=133, low_engagement_rate_above_threshold=99, draw_rate_above_threshold=96
- `evals/20260913T130514Z_cycle20-strategy.json`: `issue_count` 777, `weakness_count` 606; top reasons agent_0_stand_still_rate_above_threshold=277, agent_0_dominant_action_rate_above_threshold=154, low_engagement_rate_above_threshold=118, no_damage_rate_above_threshold=113
- `evals/20260913T154106Z_cycle21-strategy.json`: `issue_count` 865, `weakness_count` 854; top reasons agent_0_stand_still_rate_above_threshold=364, agent_0_dominant_action_rate_above_threshold=155, low_engagement_rate_above_threshold=118, no_damage_rate_above_threshold=113
- Of the 364 `agent_0_stand_still_rate_above_threshold` issues in `evals/20260913T154106Z_cycle21-strategy.json:issues[]`, 53 point at cycle-21 artifacts (`issues[].path` contains `cycle21`) and 10 at cycle-20 artifacts [MEASURED by filtering `issues[].reason` and `issues[].path`] - this matches the log claim `53 stand-still flags on cycle-21 artifacts` (`docs/improvement-log.md:785-786`). `evals/20260911T073214Z_duck-collapse-check.json:issue_count` = 20 is the detector first catching the 100%-duck collapse.

### 10.9 The five most telling eval JSONs (narrative picks)
1. **The duck collapse** - `evals/20260911T083949Z_ckpt150k-default-vs-archetypes.json`: `overview.mean_agent_0_win_rate` = 0.0 over `overview.total_episodes` = 84; `matchups.classic.scripted.action_distribution.agent_0['4']` = 1.0 (action 4 = DUCK on 100% of ticks); `matchups.classic.scripted.wins` = {agent_0: 0, agent_1: 6, draw: 0}, `matchups.classic.scripted.damage_dealt` = {agent_0: 0, agent_1: 90}, `matchups.classic.scripted.avg_length` = 36.0; vs evasive/idle/random/zoner every episode is a draw with `avg_length` = 500.0 (`matchups.classic.<opp>.wins.draw` = 6) [MEASURED].
2. **The anti-stall fix and its blind spot** - `evals/20260911T084012Z_antistall-1m-vs-archetypes.json`: `overview.mean_agent_0_win_rate` = 0.845 (84 episodes); per-opponent mean over maps = aggressive 1.0, camper 1.0, evasive 0.0, idle 1.0, random 0.92, scripted 1.0, zoner 1.0 [MEASURED]. Then `evals/20260911T084255Z_antistall-rank.json:head_to_head.standings[0]` = {label ppo_100K, draw_rate 1.0, draws 32, episodes 32, elo 1000.0, wins 0, losses 0} - every standing is 100% draws, Elo never moves from `head_to_head.head_to_head_config.initial_elo` = 1000.0, even though each checkpoint scores `rankings[].score` 0.833 vs the scripted baselines [MEASURED].
3. **The rusher exposes the turtle** - `evals/20260913T082545Z_rusher-vs-1m.json`: `matchups.classic.rusher.wins` = {agent_0: 0, agent_1: 6, draw: 0} with `matchups.classic.rusher.avg_length` = 55.3; `matchups.flat.rusher.wins.agent_1` = 6 (`avg_length` 52.3); same checkpoint vs scripted `matchups.classic.scripted.wins.agent_0` = 6 (`avg_length` 12.7) and vs evasive all 500-tick draws [MEASURED].
4. **Greedy vs stochastic divergence (same weights)** - `evals/20260913T102236Z_cycle15-greedy.json:overview.mean_agent_0_win_rate` = 0.0 (`suite_config.policy_sampling` = greedy) vs `evals/20260913T102300Z_cycle15-stochastic.json:overview.mean_agent_0_win_rate` = 0.708 (`policy_sampling` = stochastic) for `checkpoints/entcoef-mixed-1m/ppo_final.zip`; likewise cycle 11 0.0 vs 0.719 and cycle 6 0.0 vs 0.609 (files `20260913T091643Z_cycle11-suite.json`, `20260913T091809Z_cycle11-stochastic.json`, `20260911T100250Z_4map-final-allmaps.json`, `20260913T091939Z_cycle6-stochastic.json`) [MEASURED]. `evals/20260911T100250Z_4map-final-allmaps.json` also shows mean stand-still 1.0 and travel 0.0.
5. **Movement appears, then dissolves** - `evals/20260913T103159Z_duckcd-100k-stoch.json` (duckcd 100K, stochastic): win 0.829, mean stand-still 0.699, travel 6.414 [MEASURED]; `evals/20260913T130417Z_cycle20-stochastic.json` (cooldown-sched final): `overview.mean_agent_0_win_rate` = 0.7916666666666666, stand-still 0.691, travel 7.729; `evals/20260913T151918Z_cycle21-stochastic.json` (hold to 500K): 0.844, stand-still 0.994, travel 0.323. Within cycle 20, `evals/20260913T130417Z_cycle20-stochastic.json:matchups.classic.rusher` shows the repositioning policy LOSING 6-0 to the rusher (`wins` {agent_0: 0, agent_1: 6}, `behavior.avg_stand_still_rate.agent_0` 0.763, `avg_travel_distance.agent_0` 14.33) [MEASURED].

---

## 11. Repo stats
- **Tests**: **345** `def test_` functions across 20 test files (count of `def test_` in `tests/test_*.py` [MEASURED]); per file: test_artifacts.py 21, test_checkpoints.py 17, test_config.py 14, test_env.py 50, test_eval_modes.py 20, test_evaluation.py 43, test_integration.py 2, test_league.py 11, test_long_run_artifact_smoke.py 6, test_longrun.py 59, test_network.py 3, test_renderer.py 12, test_replay.py 15, test_reward_shaping_smoke.py 3, test_self_play.py 18, test_self_play_sampling_smoke.py 5, test_smoke_suite.py 5, test_strategy.py 19, test_train_eval_smoke.py 12, test_training_callback.py 10. Parametrization expands the executed total: the log reports `386 tests pass` at cycle 22 (`docs/improvement-log.md:812-813`) and 382 at the loop status (`:638`).
- **CLI modes** in `scripts/train.py --mode`: **19** choices (`train, watch, replay, analyze, eval, compare, gate, suite, rank, rank_gate, promotion_audit, audit_summary, artifact_index, strategy_report, long_run_manifest, long_run_check, long_run_status, league_health, checkpoint_trust_manifest`) -> `scripts/train.py:6434-6459`; default `train` (`:6457`). (README says 18 modes, `README.md:34` - see Conflicts.)
- **LOC** [MEASURED line counts]: `src/arena_fighters/` total 4099 lines = evaluation.py 1804, env.py 675, render.py 583, self_play.py 354, config.py 290, replay.py 289, network.py 53, observations.py 50, `__init__.py` 1. `scripts/train.py` 7513 lines (the monolith; backlog calls it out, `docs/autonomous_improvement_backlog.md:16-22`); other scripts: train_eval_smoke.py 553, long_run_artifact_smoke.py 359, reward_shaping_smoke.py 325, smoke_suite.py 312, self_play_sampling_smoke.py 286, render_episode.py 183. Tests total 10,690 lines. Docs: README 646, improvement-log 844, experiments 527, long_run_protocol 354, verification 217.
- **Dependencies** (`pyproject.toml:10-16`): `pettingzoo>=1.24`, `stable-baselines3>=2.3`, `gymnasium>=0.29`, `torch>=2.2`, `numpy`. Dev extra (`:18-22`): `pytest>=8.0`, `tensorboard`. torch pinned to the `pytorch-cu124` index (`:27-35`). Pillow is imported by `src/arena_fighters/render.py:20` but is NOT declared; the module docstring says it arrives via matplotlib through SB3 (`src/arena_fighters/render.py:9-10`).
- **Python**: `requires-python = '>=3.12'` -> `pyproject.toml:9`; `.python-version` = `3.12` [MEASURED]; `SPEC.md:12` says Python 3.12.
- Package name/version: `arena-fighters` 0.1.0 -> `pyproject.toml:6-7`. No CI workflow, tests run locally -> `docs/improvement-log.md:844`.

---

## 12. Showcase assets (`renders/` is git-ignored: `.gitignore` entry `renders/`)
Command that produced them: `python scripts/render_episode.py --agent-policy scripted --opponent aggressive --output-dir renders/demo` (CLAUDE.md); outputs `frames/frame_NNNN.png`, `match.gif`, `contact-sheet.png` -> `scripts/render_episode.py:145-165`; defaults `--cell 24`, `--stride 1`, `--contact-frames 6`, `--gif-duration-ms 90`, contact-sheet `columns=3` -> `scripts/render_episode.py:52-56,165`.

| directory (`renders/`) | match | frames in `frames/` | `match.gif` | `contact-sheet.png` |
|---|---|---|---|---|
| antistall-100k-vs-scripted | antistall-1m checkpoint at 100K steps vs scripted (dir name; title inside image not inspected) | 5 (frame_0000.png .. frame_0004.png), 996x414 px each | `renders/antistall-100k-vs-scripted/match.gif` 54172 B, 720x299, 90 ms/frame, 5 GIF frames | `renders/antistall-100k-vs-scripted/contact-sheet.png` 148267 B, 3020x852 (3 columns x 2 rows) |
| antistall-1m-vs-scripted | `checkpoints/antistall-1m/ppo_final vs scripted @ classic` (title in frame_0000.png): agent_0 ducks (flattened sprite) from tick 10 while firing, scripted dies at tick 15 (final contact-sheet cell shows AGENT 1 0/1) | 9 (frame_0000.png .. frame_0008.png), 996x414 px each | `renders/antistall-1m-vs-scripted/match.gif` 74881 B, 720x299, 90 ms/frame, 9 GIF frames | `renders/antistall-1m-vs-scripted/contact-sheet.png` 162181 B, 3020x852 (3 columns x 2 rows) |
| ppo150k-vs-scripted | `checkpoints/ppo_final vs scripted @ classic` (title in image): the default-reward 150k policy ducks while pink bullets fly, scripted closes to melee; AGENT 0 shows 0/1 at tick 36 | 10 (frame_0000.png .. frame_0009.png), 996x414 px each | `renders/ppo150k-vs-scripted/match.gif` 89132 B, 720x299, 90 ms/frame, 10 GIF frames | `renders/ppo150k-vs-scripted/contact-sheet.png` 156195 B, 3020x852 (3 columns x 2 rows) |
| zoner-vs-aggressive | `zoner vs aggressive @ classic` (title in image): zoner kites with full HP; AGENT 1 0/1 at tick 18 (`docs/improvement-log.md:72-74`) | 10 (frame_0000.png .. frame_0009.png), 996x414 px each | `renders/zoner-vs-aggressive/match.gif` 87480 B, 720x299, 90 ms/frame, 10 GIF frames | `renders/zoner-vs-aggressive/contact-sheet.png` 155942 B, 3020x852 (3 columns x 2 rows) |
(all values [MEASURED] from directory listings / PNG and GIF headers; GIF frame count equals PNG frame count, `Image.n_frames`.)

### 12.1 What one frame looks like (opened `renders/antistall-1m-vs-scripted/frames/frame_0000.png` and the contact sheets)
- Canvas 996 x 414 px [MEASURED]: 40 columns x 24 px cell + 18 px side padding each side (`src/arena_fighters/render.py:46-49`, width = 40*24 + 2*18 = 996 [DERIVED]); height = 62 px HUD + 14 visible rows x 24 + 16 px bottom = 414 [DERIVED] because empty sky above the highest platform is auto-cropped (`top_row = max(0, min(6, highest_platform - 3))`, classic top_row 6, `src/arena_fighters/render.py:448-459`).
- Palette (`src/arena_fighters/render.py:26-44`): vertical dark-navy gradient background (12,16,38) -> (32,40,84) with a faint cell grid and vignette; platforms slate blue fill (52,66,112) with a bright light-blue top rim (122,176,255) and dark border (28,36,66), rounded; agent_0 amber/orange capsule (255,179,71) with a small white facing chevron, agent_1 pink (255,93,143); bullets are glowing comets (core yellow (255,236,120) for agent_0, pink (255,148,196) for agent_1) with trails; HUD text (222,230,255), HP bar track (44,52,80), full green (116,231,149), low red (255,113,113).
- Layout seen in the image: top-left orange label AGENT 0 with a green HP bar and `1/1`; top-right pink label AGENT 1 with mirrored bar and `1/1`; top-centre the title (e.g. `checkpoints/antistall-1m/ppo_final vs scripted @ classic`) with `tick 0` beneath; below, the arena with the classic platforms (two high side platforms, centred mid platform, two low side platforms, full-width floor) and the two fighters on the floor near the left and right ends. HP bar goes empty with `0/1` when a fighter is KO'd. A ducking fighter is drawn as a flattened sprite.
- Contact sheet: 6 frames sampled evenly across the match, 3 per row, 8 px padding, background (8,10,24) -> `src/arena_fighters/render.py:516-551`, `scripts/render_episode.py:158-165`. GIF: palette-quantised to 128 colours, resized to max width 720 with nearest-neighbour -> `src/arena_fighters/render.py:554-583`.

### 12.2 Example ASCII frame (replay-playback glyphs `. = * @ X`, `scripts/train.py:1048-1075`; classic map at tick 0 with default 5/34 spawns, generated from the layout + glyph code, no bullets yet)
```text
Tick 0/500  HP: @=1  X=1
........................................
........................................
........................................
........................................
........................................
........................................
........................................
........................................
........................................
....==========............==========....
........................................
........................................
................========................
........................................
........................................
.====..............................====.
........................................
........................................
.....@............................X.....
========================================
```
(Header format `scripts/train.py:1081`; HP prints as 1 because `start_hp` = 1.)

---

## Conflicts, inconsistencies and caveats (call these out; do not narrate the wrong side)
1. **HP is 1, not 100.** `src/arena_fighters/config.py:21` + `tests/test_config.py:35` + the `1/1` HUD in every render vs damage values 10 / 15 (`config.py:22-23`) and doc/README language about HP, bars and damage (`README.md:33`, `src/arena_fighters/env.py:573-581` 15-cell HP bars). Effect: every hit is a one-hit KO; damage numbers only matter for reward shaping (`env.py:393-398`). Video should say one-hit knockout.
2. **Mode count**: README says `18 modes` (`README.md:34`, list at `README.md:591` has 18) but `scripts/train.py:6436-6456` has 19 (extra `checkpoint_trust_manifest`).
3. **Dates**: every cycle in `docs/improvement-log.md` is headed `2026-09-11` (e.g. `:9`, `:280`, `:672`, `:745`), but eval artifacts for cycles 9-21 are timestamped `20260913...` (e.g. `evals/20260913T082410Z_mixed-league-1m-suite.json`) and the loop goal was created `2026-09-13T08:23:38Z` (`.pi/goals/active_goal_2026091308233859_mtzjrote-5d1bjc.md:10-12` in the JSON header). Only cycles 4-8 evals carry `20260911` stamps. The log/verification-doc date `2026-09-11` (`docs/verification-2026-09-11.md:1`) therefore looks wrong for most of the story; ~8 h of loop time total (`...md:16`).
4. **Cycle 6 comparability**: log says the corrected stochastic 0.609 is below `0.729 cycle-4 / 0.844 cycle-9 on the comparable metric` (`docs/improvement-log.md:213-216`), but `evals/20260913T091939Z_cycle6-stochastic.json` has only 4 opponents (camper, idle, scripted, zoner) / 64 episodes (`overview.total_episodes`), while the cycle-4/9 stochastic suites use 8 opponents / 96 episodes and the greedy 0.000 suite used 7 opponents x 4 maps = 112 episodes (`evals/20260911T100250Z_4map-final-allmaps.json:overview.total_episodes`). Not an apples-to-apples comparison; also 4 maps vs 2 maps.
5. **Cycle-4 league telemetry source**: the log's `24515 latest / 5429 historical, 18.1%` (`docs/improvement-log.md:141-143`) equals `checkpoints/antistall-1m/ppo_snap_450.meta.json` (921,600 steps), not the final (`ppo_final.meta.json`: 27762 / 6275 = 0.184 at 1,001,472 steps) [MEASURED]. Real-run historical rates are 0.053 (root 150k run: 2745/153), 0.099 (4-map), 0.130-0.184 elsewhere, all below the documented 20% target (`CLAUDE.md` Key Design Decisions; `src/arena_fighters/self_play.py:62`) because early training has a single snapshot (always latest, `self_play.py:66`) [INFERENCE for cause; rates MEASURED in `checkpoints/*/ppo_final.meta.json:opponent_pool.historical_sample_rate`].
6. **Promotion metric is blind to the rusher**: cycle 20 is celebrated for rank scores 1.000 / 0.979 (`docs/improvement-log.md:724-728`) but the rank suite excludes rusher and random (`evals/20260913T132509Z_cycle20-rank.json:rank_config.opponents`), and the same checkpoint loses 6-0 to the rusher (`evals/20260913T130417Z_cycle20-stochastic.json:matchups.classic.rusher.wins`). Meanwhile the NO-GAIN cycle-21 checkpoint beats the rusher at 0.58 (greedy and stochastic suites) - a fact absent from the log.
7. **Cycle 21 rank winner**: the rank artifact orders ppo_100K (0.927) > ppo_final (0.833) > ppo_500K (0.771) and the rank gate candidate is ppo_100K (`evals/20260913T151926Z_cycle21-rank.json:rankings`, `evals/20260913T154104Z_cycle21-rank-gate.json:candidate.label`), whereas the log compares only final/500K (`docs/improvement-log.md:776-780`).
8. **Cycle 22 has no recorded outcome**: log says `(planned)` (`docs/improvement-log.md:798`) although `checkpoints/sched-staged-1m/` is a completed 1,001,472-step run, with no cycle-22 eval in `evals/`. Also `docs/improvement-log.md:811-813` says the applied stage is recorded in metadata, yet `sched-staged-1m/ppo_final.meta.json:opponent_pool.duck_cooldown_stage` is null (only `ppo_500K`/`ppo_1M` carry it) [MEASURED]; the run-end writer only stores `duck_cooldown_released_at` (`scripts/train.py:884-891`).
9. **Milestones**: `CLAUDE.md` lists 100K, 500K, 1M, 5M, 10M; `src/arena_fighters/config.py:91-99` and `README.md:35` also include 50M and 100M.
10. **Pillow dependency**: `render.py` docstring says no new dependency (`src/arena_fighters/render.py:9-10`), but `pyproject.toml:10-16` lists no Pillow/matplotlib directly (it arrives via SB3 -> matplotlib [INFERENCE]).
11. **Cycle-4 checkpoints are pre-fix**: trained under the pre-D4/D5/D6 physics and mirror (`docs/improvement-log.md:178-179,836-838`, `docs/verification-2026-09-11.md:193-195`) yet are listed among the `Best artifacts` (`docs/improvement-log.md:656-658`) and used as the baseline for every later comparison.
12. **Self-corrections in the log** (good narrative, but quote the corrected numbers): the cycle-6 0.000 and cycle-7/9 `NO GAIN` grades were overturned in cycle 14 (`docs/improvement-log.md:213-216,253-256,292-298,420-433`); the claim of three consecutive no-gains was wrong (`:617-630`). The cycle-3 table was computed before spawn jitter existed, so every seeded round replayed one episode (`:93-99`).
13. **Camper numbers vs max_ticks**: log reports camper holding elevation `189-196 of 200 ticks` (`docs/improvement-log.md:110-111`) while the configured episode cap is 500 ticks (`src/arena_fighters/config.py:8`) - those runs evidently used a 200-tick cap [INFERENCE].
14. **Two different loop definitions**: `GOAL.md`/`SPEC.md` describe a bounded maintenance loop (no real training, no commit/push unless told: `GOAL.md:38-52`, `SPEC.md:31-38`; next slice = extract checkpoint trust, `docs/autonomous_improvement_backlog.md:71-76`), whereas the goal actually run described a strategy-improvement loop that commits AND pushes (`.pi/goals/active_goal_2026091308233859_mtzjrote-5d1bjc.md:3-5`) and produced `docs/improvement-log.md`. Checkpoint-trust code is still inside the 7513-line `scripts/train.py` (`scripts/train.py:136-480`).
15. **Unverifiable/ephemeral evidence**: the rusher round robin (`/tmp/reverify/tournament-rusher.json`, `docs/improvement-log.md:324-326`), the cycle-12 spatial table (`:367-372`, computed from replay dirs, no saved artifact), the 8-built-in tournament and the 30/30 probes live in `/tmp` (`docs/verification-2026-09-11.md:97-98`) and cannot be re-read; treat those numbers as log-only.
16. **Test counts**: 345 `def test_` functions on disk vs `386 tests pass` in the log (`docs/improvement-log.md:812-813`) - parametrised tests expand the count; do not quote 345 and 386 as the same thing.
17. **Sampling mode in older artifacts**: suites before cycle 14 lack `suite_config.policy_sampling`; they were run greedy by the suite default (`src/arena_fighters/evaluation.py:441-443`) [INFERENCE for the missing key].
18. **`antistall-100k-vs-scripted` render**: description inferred from the directory name only; the title string inside its PNGs was not read.
19. **Sampling noise in rank scores**: the same cycle-9 checkpoints scored ppo_500K 0.969 / ppo_final 0.917 in `evals/20260913T092224Z_cycle9-rank-stochastic.json:rankings` (cited in `docs/improvement-log.md:297-298`) but 1.000 / 0.938 on re-run in `evals/20260913T132515Z_cycle9-rank-verify.json:rankings` (the 0.938 is what cycle 20 compares against, `docs/improvement-log.md:727-728`). With `episodes_per_matchup` = 4 per (map, opponent) (`rank_config.episodes_per_matchup`) stochastic ranks move by ~0.02-0.03, so the cycle-20 0.979 vs 0.938 margin is about the size of the noise; suite win rates use 6 rounds (granularity 1/6 = 0.17), which the log itself admits carries no weight at small scale (`docs/improvement-log.md:498-499`).
