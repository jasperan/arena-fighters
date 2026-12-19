# arena-fighters

2D platform fighter: two RL agents learn by shared-weight self-play PPO (PettingZoo env, Stable-Baselines3; Python 3.12, `src/` layout).
Tests: `uv run pytest` (full suite, well under a minute). Cheap smoke bundle, no training: `uv run python scripts/smoke_suite.py`.
Real training and the long-run protocol (`docs/long_run_protocol.md`) cost hours of GPU time: run them only when asked.
Judge a checkpoint in both greedy and `--stochastic` mode: a policy can lose every greedy episode and win most sampled ones.
