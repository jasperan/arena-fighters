# Improvement Log

Rules and next run of the strategy and training improvement loop. Cycles 1-21
(experiments and their measurements) are in this file's git history.

A cycle is a **GAIN** when at least one is true and evidenced by artifacts: a new
built-in opponent archetype, a trained-policy gain over the prior best, a
config-derived behavior change, or a new replay behavior cluster. Everything else
is a no-gain cycle. The loop stops after 3 consecutive no-gain cycles; the
current streak is 1 (cycle 21) and the longest so far is 2 (cycles 18-19).

Every cycle runs the full promotion evaluation (suite + rank + strategy_report)
and appends its result to its own entry.

## Next: cycle 22, staged duck-cooldown release

Withdraw the duck cooldown in stages instead of one step: the base recipe of
cycles 20-21 (1M steps, anti-stall rewards, classic+flat, mixed league
`--scripted-opponents zoner,camper,evasive --scripted-opponent-prob 0.35`,
`--ent-coef 0.01`) with `--duck-cooldown 3 --duck-cooldown-stages
'200000:2,350000:1,500000:0'`. The option is implemented and tested; the run has
not happened. Pre-registered, any one is a gain: rank final >= 0.979 with
stand-still <= 0.90, or stochastic mean win rate >= 0.85, or greedy mean win rate
>= 0.85 with stand-still <= 0.90.
