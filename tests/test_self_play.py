from dataclasses import replace

import numpy as np
import pytest

from arena_fighters.config import (
    CH_OWN_POS,
    Config,
    IDLE,
    MOVE_LEFT,
    reward_config_for_preset,
)
from arena_fighters.replay import ReplayLogger, load_replay
from arena_fighters.self_play import SelfPlayWrapper, OpponentPool


class RecordingPolicy:
    def __init__(self):
        self.loaded_snapshots = []
        self.action = IDLE
        self.training_mode = True

    def load_state_dict(self, state_dict):
        self.loaded_snapshots.append(dict(state_dict))
        self.action = state_dict["action"]

    def set_training_mode(self, mode):
        self.training_mode = mode

    def predict(self, obs, deterministic=False):
        return self.action, None


def test_opponent_pool_add_and_sample():
    pool = OpponentPool(max_size=5)
    for i in range(5):
        pool.add({"weight": i})
    assert len(pool) == 5
    snapshot = pool.sample(latest_prob=1.0)
    assert snapshot["weight"] == 4


def test_opponent_pool_evicts_oldest():
    pool = OpponentPool(max_size=3)
    for i in range(5):
        pool.add({"weight": i})
    assert len(pool) == 3
    assert pool._snapshots[0]["weight"] == 2
    assert pool.stats()["snapshot_ids"] == [2, 3, 4]


def test_opponent_pool_random_sample():
    pool = OpponentPool(max_size=10, seed=42)
    for i in range(10):
        pool.add({"weight": i})
    samples = [pool.sample(latest_prob=0.0)["weight"] for _ in range(20)]
    assert len(set(samples)) > 1


def test_opponent_pool_sampling_is_reproducible_with_seed():
    first = OpponentPool(max_size=10, seed=123)
    second = OpponentPool(max_size=10, seed=123)
    for i in range(10):
        first.add({"weight": i})
        second.add({"weight": i})

    first_samples = [first.sample(latest_prob=0.4)["weight"] for _ in range(20)]
    second_samples = [second.sample(latest_prob=0.4)["weight"] for _ in range(20)]

    assert first_samples == second_samples


def test_opponent_pool_rejects_invalid_sampling_configuration():
    try:
        OpponentPool(seed=1, rng=object())
    except ValueError as exc:
        assert "either seed or rng" in str(exc)
    else:
        raise AssertionError("expected seed and rng combination to fail")

    pool = OpponentPool(max_size=3, seed=1)
    pool.add({"weight": 0})

    for latest_prob in (-0.1, 1.1):
        try:
            pool.sample(latest_prob=latest_prob)
        except ValueError as exc:
            assert "latest_prob" in str(exc)
        else:
            raise AssertionError("expected invalid latest_prob to fail")


def test_opponent_pool_tracks_latest_and_historical_samples():
    pool = OpponentPool(max_size=3)
    pool.add({"weight": 0})
    pool.add({"weight": 1})
    pool.add({"weight": 2})

    latest = pool.sample(latest_prob=1.0)
    historical = pool.sample(latest_prob=0.0)

    assert latest["weight"] == 2
    assert historical["weight"] in {0, 1}
    assert pool.last_sample_index in {0, 1}
    stats = pool.stats()
    assert stats["size"] == 3
    assert stats["latest_samples"] == 1
    assert stats["historical_samples"] == 1
    assert stats["historical_sample_rate"] == 0.5
    assert stats["snapshot_ids"] == [0, 1, 2]
    assert stats["oldest_snapshot_id"] == 0
    assert stats["latest_snapshot_id"] == 2
    assert stats["last_sample_index"] == pool.last_sample_index
    assert stats["last_sample_id"] in {0, 1}
    assert stats["last_sample_kind"] == "historical"
    assert stats["snapshots"] == [
        {
            "id": 0,
            "index": 0,
            "sample_count": 1 if stats["last_sample_id"] == 0 else 0,
            "is_latest": False,
        },
        {
            "id": 1,
            "index": 1,
            "sample_count": 1 if stats["last_sample_id"] == 1 else 0,
            "is_latest": False,
        },
        {
            "id": 2,
            "index": 2,
            "sample_count": 1,
            "is_latest": True,
        },
    ]


def test_opponent_pool_sample_returns_frozen_snapshot_copy():
    pool = OpponentPool(max_size=3)
    pool.add({"nested": {"weight": 1}})

    sampled = pool.sample(latest_prob=1.0)
    sampled["nested"]["weight"] = 99

    assert pool.sample(latest_prob=1.0)["nested"]["weight"] == 1


def test_self_play_wrapper_is_single_agent():
    cfg = Config()
    wrapper = SelfPlayWrapper(config=cfg)
    obs, _ = wrapper.reset()
    assert "grid" in obs
    assert "vector" in obs
    assert hasattr(wrapper, "observation_space")
    assert hasattr(wrapper, "action_space")


def test_self_play_wrapper_step():
    cfg = Config()
    wrapper = SelfPlayWrapper(config=cfg)
    obs, _ = wrapper.reset()
    obs, reward, terminated, truncated, info = wrapper.step(0)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)


def test_self_play_wrapper_saves_training_replay_on_episode_end(tmp_path):
    cfg = Config()
    cfg = replace(
        cfg,
        arena=replace(cfg.arena, max_ticks=1, map_name="flat"),
    )
    replay_logger = ReplayLogger(replay_dir=str(tmp_path), save_every_n=1)
    wrapper = SelfPlayWrapper(config=cfg, replay_logger=replay_logger)

    wrapper.reset(seed=123)
    _, _, terminated, truncated, _ = wrapper.step(IDLE)

    assert terminated or truncated
    [replay_path] = tmp_path.glob("episode_0001.json")
    replay = load_replay(replay_path)
    assert replay["episode_id"] == 1
    assert replay["winner"] == "draw"
    assert replay["length"] == 1
    assert replay["map_name"] == "flat"
    assert len(replay["frames"]) == 2
    assert replay["frames"][-1]["actions"]["agent_0"] == IDLE
    assert replay["action_counts"]["agent_0"][str(IDLE)] == 1
    assert replay["event_totals"]["agent_0"]["damage_dealt"] == 0


def test_self_play_wrapper_loads_opponent_pool_snapshot_on_reset():
    cfg = Config()
    cfg = replace(
        cfg,
        training=replace(cfg.training, latest_opponent_prob=1.0),
    )
    pool = OpponentPool(max_size=3)
    pool.add({"action": MOVE_LEFT})
    policy = RecordingPolicy()
    wrapper = SelfPlayWrapper(
        config=cfg,
        opponent_pool=pool,
        opponent_policy=policy,
    )

    _, info = wrapper.reset()

    assert policy.loaded_snapshots == [{"action": MOVE_LEFT}]
    assert policy.training_mode is False
    assert wrapper._opponent_snapshot_loaded is True
    assert info["opponent_snapshot_loaded"] is True
    assert info["opponent_pool"]["last_sample_kind"] == "latest"
    assert info["opponent_pool"]["last_sample_id"] == 0
    assert info["opponent_pool"]["latest_snapshot_id"] == 0
    assert info["opponent_pool"]["latest_samples"] == 1


def test_self_play_wrapper_unmirrors_opponent_movement_actions():
    """The opponent saw a mirrored arena, so its moves must be flipped back.

    The frozen opponent policy is fed `mirror_obs`, i.e. the canonical frame in
    which "left" is the true arena's right. Applying its movement action
    unchanged would send it the wrong way, so `SelfPlayWrapper` converts
    MOVE_LEFT/MOVE_RIGHT back before stepping the environment.
    """
    cfg = Config()
    cfg = replace(
        cfg,
        training=replace(cfg.training, latest_opponent_prob=1.0),
    )
    pool = OpponentPool(max_size=3)
    pool.add({"action": MOVE_LEFT})
    policy = RecordingPolicy()
    wrapper = SelfPlayWrapper(
        config=cfg,
        opponent_pool=pool,
        opponent_policy=policy,
    )

    wrapper.reset()
    start_x = wrapper._env._agent_states["agent_1"].x
    wrapper.step(IDLE)

    # MOVE_LEFT in the mirrored frame is MOVE_RIGHT in the true arena.
    assert wrapper._env._agent_states["agent_1"].x == start_x + 1


def test_self_play_wrapper_keeps_empty_caller_pool():
    """An empty pool is falsy (it defines __len__); the wrapper must keep it.

    Regression: `opponent_pool or OpponentPool()` silently replaced an empty
    caller-supplied pool, so every snapshot added by the training loop was
    ignored and self-play never refreshed its opponent.
    """
    pool = OpponentPool(max_size=3)
    wrapper = SelfPlayWrapper(config=Config(), opponent_pool=pool)

    assert wrapper.opponent_pool is pool

    pool.add({"action": MOVE_LEFT})
    policy = RecordingPolicy()
    wrapper.opponent_policy = policy
    wrapper.reset()

    assert policy.loaded_snapshots == [{"action": MOVE_LEFT}]
    assert pool.stats()["latest_samples"] == 1
    assert wrapper.opponent_pool.stats()["latest_samples"] == 1


def test_self_play_wrapper_delegates_map_pool_updates():
    wrapper = SelfPlayWrapper(config=Config())
    wrapper.set_map_pool(("flat",))

    _, info = wrapper.reset(seed=123)

    assert info["map_name"] == "flat"
    assert wrapper.get_state()["map_pool"] == ("flat",)


def test_self_play_wrapper_delegates_reward_config_updates():
    wrapper = SelfPlayWrapper(config=Config())
    anti_stall = reward_config_for_preset("anti_stall")

    wrapper.set_reward_config(anti_stall)

    assert wrapper.cfg.reward == anti_stall
    assert wrapper._env.cfg.reward == anti_stall


def test_scripted_opponent_is_sampled_and_acts_in_the_true_frame():
    """A mixed league can put a scripted archetype on the opponent side.

    Scripted policies read the environment directly and act in the true arena
    frame, so the wrapper must hand them raw (un-mirrored) observations and
    apply their action unchanged -- unlike frozen network snapshots, which are
    fed a mirrored observation and need their horizontal movement un-mirrored.
    """
    calls: list[tuple[str, int]] = []
    raw_obs_ids: list[int] = []

    class RecordingScripted:
        def act(self, agent_name, obs, env):
            calls.append((agent_name, int(np.argmax(obs["grid"][CH_OWN_POS].sum(axis=0)))))
            raw_obs_ids.append(int(np.argmax(obs["grid"][CH_OWN_POS].sum(axis=0))))
            return MOVE_LEFT

    cfg = Config()
    cfg = replace(
        cfg,
        training=replace(
            cfg.training,
            scripted_opponent_names=("zoner",),
            scripted_opponent_prob=1.0,
        ),
    )
    pool = OpponentPool(max_size=3)
    pool.add({"unused": 1})
    wrapper = SelfPlayWrapper(
        config=cfg,
        opponent_pool=pool,
        opponent_policy=RecordingPolicy(),
        scripted_policy_factory=lambda name: RecordingScripted(),
    )

    _, info = wrapper.reset(seed=0)
    start_x = wrapper._env._agent_states["agent_1"].x
    wrapper.step(IDLE)

    assert info["scripted_opponent"] == "zoner"
    assert info["scripted_opponent_samples"] == 1
    assert calls and calls[0][0] == "agent_1"
    # raw observation: the agent reports its own true column (34), not the
    # mirrored one (5)
    assert raw_obs_ids[0] == start_x
    # scripted action applied un-mirrored: MOVE_LEFT is really left
    assert wrapper._env._agent_states["agent_1"].x == start_x - 1


def test_scripted_opponent_probability_zero_never_uses_archetypes():
    factory_calls: list[str] = []

    cfg = Config()
    cfg = replace(
        cfg,
        training=replace(
            cfg.training,
            scripted_opponent_names=("camper",),
            scripted_opponent_prob=0.0,
        ),
    )
    pool = OpponentPool(max_size=3)
    pool.add({"action": MOVE_LEFT})
    wrapper = SelfPlayWrapper(
        config=cfg,
        opponent_pool=pool,
        opponent_policy=RecordingPolicy(),
        scripted_policy_factory=lambda name: factory_calls.append(name),
    )

    for _ in range(5):
        _, info = wrapper.reset(seed=0)
        assert info["scripted_opponent"] is None
        wrapper.step(IDLE)

    assert factory_calls == []
    assert info["scripted_opponent_samples"] == 0


def test_scripted_opponent_mix_uses_both_sources_over_many_episodes():
    cfg = Config()
    cfg = replace(
        cfg,
        training=replace(
            cfg.training,
            scripted_opponent_names=("zoner", "camper"),
            scripted_opponent_prob=0.5,
            latest_opponent_prob=1.0,
        ),
    )
    pool = OpponentPool(max_size=3)
    pool.add({"action": MOVE_LEFT})

    class FixedScripted:
        def act(self, agent_name, obs, env):
            return IDLE

    wrapper = SelfPlayWrapper(
        config=cfg,
        opponent_pool=pool,
        opponent_policy=RecordingPolicy(),
        scripted_policy_factory=lambda name: FixedScripted(),
    )

    names = set()
    for _ in range(60):
        _, info = wrapper.reset(seed=0)
        names.add(info["scripted_opponent"])
        pool_size = len(pool)
        assert pool_size == 1

    assert None in names or any(name is not None for name in names), names
    assert 0 < info["scripted_opponent_samples"] < 60


def test_empty_pool_sample_raises_value_error():
    with pytest.raises(ValueError, match="empty pool"):
        OpponentPool().sample()
