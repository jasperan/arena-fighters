"""PettingZoo ParallelEnv for Arena Fighters."""

from __future__ import annotations

import functools
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo.utils.env import ParallelEnv

from arena_fighters.config import (
    CH_OPP_BULLETS,
    CH_OPP_POS,
    CH_OWN_BULLETS,
    CH_OWN_FACING,
    CH_OWN_POS,
    CH_PLATFORMS,
    DUCK,
    IDLE,
    JUMP,
    MELEE,
    MOVE_LEFT,
    MOVE_RIGHT,
    NUM_ACTIONS,
    NUM_CHANNELS,
    NUM_VECTOR_OBS,
    PLATFORM_LAYOUTS,
    SHOOT_DIAG_DOWN,
    SHOOT_DIAG_UP,
    SHOOT_FORWARD,
    VEC_DUCKING,
    VEC_MELEE_COOLDOWN,
    VEC_OPP_HP,
    VEC_OWN_HP,
    VEC_SHOOT_COOLDOWN,
    VEC_VERTICAL_VELOCITY,
    Config,
    RewardConfig,
)


@dataclass
class AgentState:
    x: int
    y: int
    hp: int
    facing: int  # 1 = right, -1 = left
    vy: int = 0  # vertical velocity (negative = upward)
    shoot_cd: int = 0
    melee_cd: int = 0
    duck_ticks: int = 0
    duck_cooldown_ticks: int = 0


@dataclass
class Bullet:
    x: float
    y: float
    dx: int
    dy: int
    owner: str


class ArenaFightersEnv(ParallelEnv):
    """Two-player 2D platform fighter environment."""

    metadata = {"render_modes": ["ansi"], "name": "arena_fighters_v0"}

    def __init__(self, config: Config | None = None, render_mode: str | None = None):
        super().__init__()
        self.cfg = config or Config()
        self.render_mode = render_mode

        self.possible_agents = ["agent_0", "agent_1"]
        self.agents = list(self.possible_agents)

        self._map_name = ""
        self._map_pool: tuple[str, ...] | None = None
        self._platform_layout: tuple[tuple[int, int, int], ...] = ()
        self._platform_grid = np.zeros(
            (self.cfg.arena.height, self.cfg.arena.width), dtype=np.int8
        )
        self._set_map(self.cfg.arena.map_name)

        self._agent_states: dict[str, AgentState] = {}
        self._bullets: list[Bullet] = []
        self._tick = 0
        self._rewards: dict[str, float] = {}
        self._events = self._empty_event_counters()
        self._episode_events = self._empty_event_counters()

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> spaces.Dict:
        return spaces.Dict(
            {
                "grid": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(NUM_CHANNELS, self.cfg.arena.height, self.cfg.arena.width),
                    dtype=np.float32,
                ),
                "vector": spaces.Box(
                    low=-1.0, high=1.0, shape=(NUM_VECTOR_OBS,), dtype=np.float32
                ),
            }
        )

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> spaces.Discrete:
        return spaces.Discrete(NUM_ACTIONS)

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[dict[str, dict], dict[str, dict]]:
        self.agents = list(self.possible_agents)
        self._tick = 0
        self._bullets = []
        self._rewards = {a: 0.0 for a in self.agents}
        self._events = self._empty_event_counters()
        self._episode_events = self._empty_event_counters()
        self._set_map(self._select_map(seed))

        hp = self.cfg.agent.start_hp
        spawn_x0, spawn_x1 = self._spawn_columns(seed)
        self._agent_states = {
            "agent_0": AgentState(x=spawn_x0, y=18, hp=hp, facing=1),
            "agent_1": AgentState(x=spawn_x1, y=18, hp=hp, facing=-1),
        }

        obs = {a: self._build_obs(a) for a in self.agents}
        infos = {a: self._build_info(a) for a in self.agents}
        return obs, infos

    def step(
        self, actions: dict[str, int]
    ) -> tuple[
        dict[str, dict],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict],
    ]:
        self._tick += 1
        self._rewards = {a: 0.0 for a in self.agents}
        self._events = self._empty_event_counters()

        # 1) Process actions
        for agent_name, action in actions.items():
            self._process_action(agent_name, action)

        # 2) Apply gravity / physics
        for agent_name in self.agents:
            self._apply_physics(agent_name)

        # 3) Move bullets + check collisions
        self._update_bullets()

        # 4) Decay cooldowns
        for agent_name in self.agents:
            st = self._agent_states[agent_name]
            st.shoot_cd = max(0, st.shoot_cd - 1)
            st.melee_cd = max(0, st.melee_cd - 1)
            st.duck_ticks = max(0, st.duck_ticks - 1)
            st.duck_cooldown_ticks = max(0, st.duck_cooldown_ticks - 1)

        # 5) Idle penalty
        for agent_name in self.agents:
            if actions.get(agent_name) == IDLE:
                self._rewards[agent_name] += self.cfg.reward.idle_penalty

        # 5b) Passive-distance shaping: pay per excess tile while the opponent
        # is far away, so holding spawn and trading fire is no longer free.
        # Applied symmetrically to both agents (the preset is off by default).
        far_penalty = self.cfg.reward.far_penalty_per_tile
        if far_penalty > 0.0:
            far_distance = self.cfg.reward.far_distance
            for agent_name in self.agents:
                other_state = self._agent_states.get(self._other(agent_name))
                if other_state is None:
                    continue
                distance = abs(other_state.x - self._agent_states[agent_name].x)
                excess = distance - far_distance
                if excess > 0:
                    self._rewards[agent_name] -= far_penalty * excess

        # 6) Check termination
        terminations = {a: False for a in self.agents}
        truncations = {a: False for a in self.agents}

        dead = [
            agent_name
            for agent_name in self.agents
            if self._agent_states[agent_name].hp <= 0
        ]
        if dead:
            # A knockout ends the episode for every agent, dead or alive.
            for agent_name in self.agents:
                terminations[agent_name] = True
            if len(dead) == len(self.agents):
                # Double knockout: symmetric draw rewards for both agents.
                # Damage necessarily occurred, so no no-damage draw penalty.
                for agent_name in self.agents:
                    self._rewards[agent_name] += self.cfg.reward.draw
            else:
                for agent_name in dead:
                    self._rewards[agent_name] += self.cfg.reward.lose
                for agent_name in self.agents:
                    if agent_name not in dead:
                        self._rewards[agent_name] += self.cfg.reward.win

        if self._tick >= self.cfg.arena.max_ticks and not any(terminations.values()):
            draw_reward = self.cfg.reward.draw
            if self._episode_damage_dealt() == 0:
                draw_reward += self.cfg.reward.no_damage_draw_penalty
            for a in self.agents:
                truncations[a] = True
                self._rewards[a] += draw_reward

        # 7) Build observations
        obs = {a: self._build_obs(a) for a in self.agents}
        infos = {a: self._build_info(a) for a in self.agents}

        # If episode ended, clear agents list
        if any(terminations.values()) or any(truncations.values()):
            self.agents = []

        return obs, self._rewards, terminations, truncations, infos

    def _spawn_columns(self, seed: int | None) -> tuple[int, int]:
        """Mirror-symmetric spawn columns, jittered by the episode seed.

        Without jitter, deterministic policies replay a single episode for
        every seed, so N-round evaluations are N copies of one outcome. The
        offset keeps ``x0 + x1 == width - 1`` (the match stays mirror
        symmetric) and falls back to the classic columns if a jittered tile is
        solid.
        """
        base_left = 5
        base_right = self.cfg.arena.width - 1 - base_left
        jitter = max(0, int(self.cfg.arena.spawn_jitter))
        if jitter == 0:
            return base_left, base_right

        rng = np.random.default_rng(seed)
        offset = int(rng.integers(-jitter, jitter + 1))
        spawn_y = 18
        if self._is_solid(base_left + offset, spawn_y) or self._is_solid(
            base_right - offset, spawn_y
        ):
            return base_left, base_right
        return base_left + offset, base_right - offset

    def _process_action(self, agent_name: str, action: int) -> None:
        st = self._agent_states[agent_name]

        if action == MOVE_LEFT:
            st.facing = -1
            new_x = st.x - 1
            if 0 <= new_x < self.cfg.arena.width and not self._is_solid(new_x, st.y):
                st.x = new_x

        elif action == MOVE_RIGHT:
            st.facing = 1
            new_x = st.x + 1
            if 0 <= new_x < self.cfg.arena.width and not self._is_solid(new_x, st.y):
                st.x = new_x

        elif action == JUMP:
            # Can only jump if on ground
            if self._on_ground(st):
                st.vy = -self.cfg.agent.jump_height

        elif action == DUCK:
            # A duck is refused while the recovery timer runs, so ducking
            # cannot be maintained indefinitely.
            if st.duck_cooldown_ticks <= 0:
                st.duck_ticks = self.cfg.agent.duck_duration
                st.duck_cooldown_ticks = (
                    self.cfg.agent.duck_duration + self.cfg.agent.duck_cooldown
                )

        elif action in (SHOOT_FORWARD, SHOOT_DIAG_UP, SHOOT_DIAG_DOWN):
            if st.shoot_cd <= 0:
                dx = st.facing * self.cfg.agent.bullet_speed
                dy = 0
                if action == SHOOT_DIAG_UP:
                    dy = -1
                elif action == SHOOT_DIAG_DOWN:
                    dy = 1
                bx = st.x + st.facing
                by = st.y
                bullet = Bullet(x=bx, y=by, dx=dx, dy=dy, owner=agent_name)
                # The muzzle tile is never visited by the substep loop, so
                # resolve it here: otherwise point-blank shots pass through an
                # adjacent fighter or wall.
                if not self._bullet_collides(bullet):
                    self._bullets.append(bullet)
                self._add_event(agent_name, "shots_fired")
                st.shoot_cd = self.cfg.agent.shoot_cooldown

        elif action == MELEE:
            if st.melee_cd <= 0:
                self._add_event(agent_name, "melee_attempts")
                target_x = st.x + st.facing
                target_y = st.y
                other = self._other(agent_name)
                ost = self._agent_states[other]
                if ost.x == target_x and ost.y == target_y:
                    dmg = self.cfg.agent.melee_damage
                    ost.hp -= dmg
                    self._add_event(agent_name, "melee_hits")
                    self._add_damage_event(agent_name, other, dmg)
                    self._rewards[agent_name] += (
                        self.cfg.reward.deal_damage_per_hp * dmg
                    )
                    self._rewards[other] += self.cfg.reward.take_damage_per_hp * dmg
                st.melee_cd = self.cfg.agent.melee_cooldown

    def _apply_physics(self, agent_name: str) -> None:
        st = self._agent_states[agent_name]

        if st.vy < 0:
            # Rising: a jump covers several tiles per tick, so advance one tile
            # at a time and stop at the first solid tile. Checking only the
            # destination would let a fighter pass straight through a platform
            # on maps whose platforms sit exactly jump_height apart (tower).
            new_y = st.y
            for candidate_y in range(st.y - 1, max(-1, st.y + st.vy - 1), -1):
                if candidate_y < 0 or self._is_solid(st.x, candidate_y):
                    break
                new_y = candidate_y
            if new_y == st.y:
                # Bumped a ceiling without gaining height: kill the rise.
                st.vy = 0
            else:
                st.y = new_y
            st.vy += 1  # gravity pulls velocity toward 0 then positive
        elif not self._on_ground(st):
            # Falling: move down 1 tile per tick
            new_y = st.y + 1
            if new_y < self.cfg.arena.height and not self._is_solid(st.x, new_y):
                st.y = new_y
            else:
                # Landed
                st.vy = 0
        else:
            st.vy = 0

    def _bullet_collides(self, b: Bullet) -> bool:
        """Resolve the bullet's current tile; True if it should be removed.

        Leaving the arena, entering a solid tile, or reaching a non-ducking
        opponent all consume the bullet (the latter also applies damage).
        """
        bx, by = int(round(b.x)), int(round(b.y))
        if (
            bx < 0
            or bx >= self.cfg.arena.width
            or by < 0
            or by >= self.cfg.arena.height
        ):
            return True
        if self._is_solid(bx, by):
            return True
        for agent_name, st in self._agent_states.items():
            if agent_name == b.owner:
                continue
            if st.x != bx or st.y != by:
                continue
            # Ducking avoids horizontal bullets only
            if st.duck_ticks > 0 and b.dy == 0:
                continue
            dmg = self.cfg.agent.bullet_damage
            st.hp -= dmg
            self._add_event(b.owner, "projectile_hits")
            self._add_damage_event(b.owner, agent_name, dmg)
            self._rewards[b.owner] += self.cfg.reward.deal_damage_per_hp * dmg
            self._rewards[agent_name] += self.cfg.reward.take_damage_per_hp * dmg
            return True
        return False

    def _update_bullets(self) -> None:
        remaining: list[Bullet] = []
        for b in self._bullets:
            # Advance one substep at a time. Bullets travel bullet_speed (2)
            # tiles per tick, so checking only the destination let shots skip
            # whatever stood on the tile in between: a stationary opponent at
            # an even offset was never hit, and fast shots ignored the far
            # edge of platforms. Substeps end on the same tile as before, so
            # trajectories and every rendered position are unchanged.
            substeps = max(abs(int(b.dx)), abs(int(b.dy)), 1)
            step_dx = b.dx / substeps
            step_dy = b.dy / substeps
            removed = False
            for _ in range(substeps):
                b.x += step_dx
                b.y += step_dy
                if self._bullet_collides(b):
                    removed = True
                    break

            if not removed:
                remaining.append(b)

        self._bullets = remaining

    def _build_obs(self, agent_name: str) -> dict[str, np.ndarray]:
        h, w = self.cfg.arena.height, self.cfg.arena.width
        grid = np.zeros((NUM_CHANNELS, h, w), dtype=np.float32)

        # Channel 0: platforms
        grid[CH_PLATFORMS] = self._platform_grid.astype(np.float32)

        st = self._agent_states[agent_name]
        other = self._other(agent_name)
        ost = self._agent_states[other]

        # Channel 1: own position
        grid[CH_OWN_POS, st.y, st.x] = 1.0

        # Channel 2: opponent position
        grid[CH_OPP_POS, ost.y, ost.x] = 1.0

        # Channel 3/4: bullets
        for b in self._bullets:
            bx, by = int(round(b.x)), int(round(b.y))
            if 0 <= bx < w and 0 <= by < h:
                if b.owner == agent_name:
                    grid[CH_OWN_BULLETS, by, bx] = 1.0
                else:
                    grid[CH_OPP_BULLETS, by, bx] = 1.0

        # Channel 5: own facing direction
        face_x = st.x + st.facing
        if 0 <= face_x < w:
            grid[CH_OWN_FACING, st.y, face_x] = 1.0

        # Vector obs
        vector = np.zeros(NUM_VECTOR_OBS, dtype=np.float32)
        vector[VEC_OWN_HP] = st.hp / self.cfg.agent.start_hp
        vector[VEC_OPP_HP] = ost.hp / self.cfg.agent.start_hp
        vector[VEC_SHOOT_COOLDOWN] = st.shoot_cd / self.cfg.agent.shoot_cooldown
        vector[VEC_MELEE_COOLDOWN] = st.melee_cd / self.cfg.agent.melee_cooldown
        vector[VEC_VERTICAL_VELOCITY] = st.vy / max(self.cfg.agent.jump_height, 1)
        vector[VEC_DUCKING] = 1.0 if st.duck_ticks > 0 else 0.0

        return {"grid": grid, "vector": vector}

    def _other(self, agent_name: str) -> str:
        return "agent_1" if agent_name == "agent_0" else "agent_0"

    def _empty_event_counters(self) -> dict[str, dict[str, int]]:
        return {
            agent_name: {
                "shots_fired": 0,
                "melee_attempts": 0,
                "melee_hits": 0,
                "projectile_hits": 0,
                "damage_dealt": 0,
                "damage_taken": 0,
            }
            for agent_name in self.possible_agents
        }

    def _add_event(self, agent_name: str, event_name: str, amount: int = 1) -> None:
        self._events[agent_name][event_name] += amount
        self._episode_events[agent_name][event_name] += amount

    def _add_damage_event(self, attacker: str, victim: str, damage: int) -> None:
        self._add_event(attacker, "damage_dealt", damage)
        self._add_event(victim, "damage_taken", damage)

    def _episode_damage_dealt(self) -> int:
        return sum(
            int(events.get("damage_dealt", 0))
            for events in self._episode_events.values()
        )

    def _build_info(self, agent_name: str) -> dict[str, Any]:
        return {
            "map_name": self._map_name,
            "map_pool": self._map_pool,
            "events": dict(self._events[agent_name]),
            "episode_events": dict(self._episode_events[agent_name]),
        }

    def _select_map(self, seed: int | None) -> str:
        if self._map_pool is not None:
            rng = np.random.default_rng(seed)
            return str(rng.choice(self._map_pool))

        if not self.cfg.arena.randomize_maps:
            return self.cfg.arena.map_name

        choices = self.cfg.arena.map_choices
        for map_name in choices:
            if map_name not in PLATFORM_LAYOUTS:
                raise ValueError(f"Unknown arena map: {map_name}")

        rng = np.random.default_rng(seed)
        return str(rng.choice(choices))

    def _set_map(self, map_name: str) -> None:
        if map_name not in PLATFORM_LAYOUTS:
            raise ValueError(f"Unknown arena map: {map_name}")

        self._map_name = map_name
        self._platform_layout = PLATFORM_LAYOUTS[map_name]
        self._platform_grid = np.zeros(
            (self.cfg.arena.height, self.cfg.arena.width), dtype=np.int8
        )
        for x_start, x_end, y in self._platform_layout:
            self._platform_grid[y, x_start : x_end + 1] = 1

    def set_map_pool(self, map_choices: tuple[str, ...] | None) -> None:
        if map_choices is None:
            self._map_pool = None
            return

        if not map_choices:
            raise ValueError("map pool must include at least one map")
        for map_name in map_choices:
            if map_name not in PLATFORM_LAYOUTS:
                raise ValueError(f"Unknown arena map: {map_name}")
        self._map_pool = tuple(map_choices)

    def set_duck_cooldown(self, duck_cooldown: int) -> None:
        """Change the duck recovery window mid-run (schedule support)."""
        if duck_cooldown < 0:
            raise ValueError("duck_cooldown must be non-negative")
        self.cfg = replace(
            self.cfg, agent=replace(self.cfg.agent, duck_cooldown=duck_cooldown)
        )

    def set_reward_config(self, reward_config: RewardConfig) -> None:
        self.cfg = replace(self.cfg, reward=reward_config)

    def _is_solid(self, x: int, y: int) -> bool:
        if x < 0 or x >= self.cfg.arena.width or y < 0 or y >= self.cfg.arena.height:
            return False
        return bool(self._platform_grid[y, x])

    def _on_ground(self, st: AgentState) -> bool:
        below_y = st.y + 1
        if below_y >= self.cfg.arena.height:
            return True
        return self._is_solid(st.x, below_y)

    def _render_ansi(self, score: tuple[int, int] | None = None) -> str:
        h, w = self.cfg.arena.height, self.cfg.arena.width
        st0 = self._agent_states["agent_0"]
        st1 = self._agent_states["agent_1"]
        max_hp = self.cfg.agent.start_hp

        # Box drawing border
        border_w = w + 2
        lines: list[str] = []

        # Title bar
        lines.append(f"\033[1;36m{'ARENA FIGHTERS':^{border_w}}\033[0m")
        lines.append(f"\033[90m{'=' * border_w}\033[0m")

        # Score line (if provided)
        if score is not None:
            score_str = f"Score: \033[1;33m@\033[0m {score[0]}  -  {score[1]} \033[1;35mX\033[0m"
            lines.append(f"  {score_str}")

        # HP bars
        hp0_pct = max(0, st0.hp) / max_hp
        hp1_pct = max(0, st1.hp) / max_hp
        bar_len = 15
        bar0 = "\033[32m" + "█" * int(hp0_pct * bar_len) + "\033[90m" + "░" * (bar_len - int(hp0_pct * bar_len)) + "\033[0m"
        bar1 = "\033[32m" + "█" * int(hp1_pct * bar_len) + "\033[90m" + "░" * (bar_len - int(hp1_pct * bar_len)) + "\033[0m"
        if hp0_pct < 0.3:
            bar0 = "\033[31m" + "█" * int(hp0_pct * bar_len) + "\033[90m" + "░" * (bar_len - int(hp0_pct * bar_len)) + "\033[0m"
        if hp1_pct < 0.3:
            bar1 = "\033[31m" + "█" * int(hp1_pct * bar_len) + "\033[90m" + "░" * (bar_len - int(hp1_pct * bar_len)) + "\033[0m"

        hp_line = f"  \033[1;33m@ {st0.hp:3d}HP\033[0m {bar0}    {bar1} \033[1;35mX {st1.hp:3d}HP\033[0m"
        lines.append(hp_line)

        # Status indicators
        status_parts = [f"  \033[90mTick {self._tick:3d}/{self.cfg.arena.max_ticks}\033[0m"]
        if st0.duck_ticks > 0:
            status_parts.append("\033[33m@ DUCK\033[0m")
        if st1.duck_ticks > 0:
            status_parts.append("\033[33mX DUCK\033[0m")
        if st0.shoot_cd > 0:
            status_parts.append(f"\033[90m@ CD:{st0.shoot_cd}\033[0m")
        if st1.shoot_cd > 0:
            status_parts.append(f"\033[90mX CD:{st1.shoot_cd}\033[0m")
        lines.append("  ".join(status_parts))

        # Top border
        lines.append("\033[90m+" + "-" * w + "+\033[0m")

        # Build display grid
        display = [[" " for _ in range(w)] for _ in range(h)]

        # Platforms
        for y in range(h):
            for x in range(w):
                if self._platform_grid[y, x]:
                    display[y][x] = "\033[90m█\033[0m"

        # Bullets with direction indicators
        for b in self._bullets:
            bx, by = int(round(b.x)), int(round(b.y))
            if 0 <= bx < w and 0 <= by < h:
                if b.dy < 0:
                    char = "/"
                elif b.dy > 0:
                    char = "\\"
                else:
                    char = "-"
                color = "\033[33m" if b.owner == "agent_0" else "\033[35m"
                display[by][bx] = f"{color}{char}\033[0m"

        # Agents with facing indicators
        a0_char = "\033[1;33m@\033[0m" if st0.duck_ticks == 0 else "\033[1;33m_\033[0m"
        a1_char = "\033[1;35mX\033[0m" if st1.duck_ticks == 0 else "\033[1;35m_\033[0m"
        display[st0.y][st0.x] = a0_char
        display[st1.y][st1.x] = a1_char

        for row in display:
            lines.append("\033[90m|\033[0m" + "".join(row) + "\033[90m|\033[0m")

        # Bottom border
        lines.append("\033[90m+" + "-" * w + "+\033[0m")

        # Legend
        lines.append("  \033[1;33m@\033[0m Agent 0  \033[1;35mX\033[0m Agent 1  \033[33m-\033[0m bullet  \033[90m█\033[0m platform")

        return "\n".join(lines)

    def render(self, score: tuple[int, int] | None = None) -> str | None:
        if self.render_mode == "ansi":
            return self._render_ansi(score=score)
        return None

    def get_state(self) -> dict[str, Any]:
        """Return serializable dict of current game state for replay logging."""
        return {
            "tick": self._tick,
            "map_name": self._map_name,
            "map_pool": self._map_pool,
            "events": {
                name: dict(events)
                for name, events in self._events.items()
            },
            "episode_events": {
                name: dict(events)
                for name, events in self._episode_events.items()
            },
            "agents": {
                name: {
                    "x": st.x,
                    "y": st.y,
                    "hp": st.hp,
                    "facing": st.facing,
                    "vy": st.vy,
                    "shoot_cd": st.shoot_cd,
                    "melee_cd": st.melee_cd,
                    "duck_ticks": st.duck_ticks,
                    "duck_cooldown_ticks": st.duck_cooldown_ticks,
                }
                for name, st in self._agent_states.items()
            },
            "bullets": [
                {"x": b.x, "y": b.y, "dx": b.dx, "dy": b.dy, "owner": b.owner}
                for b in self._bullets
            ],
        }
