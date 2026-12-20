# DSRL — Diffusion Steering RL for pi0.5 (real robot, single process)

Freeze a flow/diffusion VLA (pi0.5) and train SAC over its **initial-noise latent**
(dsrl_pi0 / Wagenmaker et al. 2025). One `env.step(noise)` decodes the noise through
pi0.5 and runs one action chunk, so the SAC decision is chunk-level.

## Run
    python -m lerobot.policies.dsrl.train_dsrl
Edit the `TRAIN = DSRLTrainConfig(...)` line for a run. Keys during a rollout:
SPACE=start, ESC=stop. Outcome keys depend on `reward_mode`:
- 2-key (hard_fail / pi0_minimum_time / widowx_zero_one): UP=success, DOWN=fail
- graded: UP=a (perfect), RIGHT=b (weak success), LEFT=d (near-miss fail), DOWN=c (fail)

## Reward schemes (configuration_dsrl.py, DSRLRewardConfig)
Table-driven: each outcome -> (reward, terminated, truncated); keys -> outcomes via `key_kinds`.
- hard_fail        : -1/step, success 0 (term), fail = -1/(1-g) doomed (term)
- pi0_minimum_time : -1/step, success 0 (term), fail/timeout truncate
- widowx_zero_one  : 0/step, +1 success (term), fail/timeout truncate   [paper WidowX]
- graded           : 4 human labels a/b/d/c, all terminal; rewards configurable

## Schedule (episode units)
warmup_episodes (N(0,I) base-policy episodes before the actor drives),
start_learning_after_episodes (SAC updates begin; defaults to warmup/2),
max_training_episodes, save_every_episodes. Checkpoints resume everything (actor, critics,
optimizers, buffer, episode/step). Logs per-chunk Q(obs,noise) and a per-episode Q-spread
over N(0,I) draws (action-sensitivity).

## PRECONDITION — when DSRL can work (read before reusing)
DSRL's only lever is the VLA's **initial noise**; it helps only if that noise induces
**behavioral diversity**. A VLA behavior-cloned on consistent demos collapses to a
near-deterministic map and effectively ignores its noise -> DSRL has no lever, regardless
of reward / parameterization / SAC tuning.

Probe BEFORE committing to a run: fix the object position, run the base policy ~15-20x with
fresh N(0,I), and check whether the outcome varies. If outcomes are near-constant, DSRL will
not help this checkpoint -> use action-editing (RLT) instead.

(For pi05_mug_bf16_full_03_inference_40 we confirmed noise-insensitivity: full iid 50x32
N(0,I), fresh every chunk, yet near-constant outcomes and near-identical joint-3 motion.)
