# recovery_rl — learning to get the two arms unstuck

LiRA keeps the arms safe but doesn't get them out of a deadlock. This folder builds the data and, later,
the RL policy that takes over when an arm is stuck. It imports `../lira` and doesn't change it.

```
rollout.py    DualPushT: dual_pusht_sim.py headless, with synchronous inference (a seed replays exactly)
trigger.py    StuckTrigger: "this arm can't follow its target", per phase
snapshot.py   Snapshot: one stuck moment saved to disk, restorable into the two-arm sim
collect.py    runs seeds to the end, saving snapshots every time an arm gets stuck
env.py        RecoveryEnv: an episode starts from a snapshot; the RL policy drives both probes until Push-T runs 3 s without getting stuck
sort_snapshots.py  splits snapshots/ into easy/ (holding still recovers) and hard/ (it doesn't)
train.py      PPO (Stable-Baselines3) on env.py, checkpointing as it goes
episode.py    runs env episodes with a stand-in policy (random / zero): to watch one, or time the env
full_run.py   a whole seed, start to finish: Push-T drives, the RL policy takes over whenever an arm gets stuck
```

Watch an episode (red: the RL policy's probe targets, blue: Push-T's):

```
../lira/.venv/bin/python episode.py --view                            in a window, episode after episode
../lira/.venv/bin/python episode.py --record videos/episode.mp4       one episode on video
```

## Collect stuck states

From this directory, with LiRA's venv. Keep training and test seeds in separate ranges and out dirs:

```
../lira/.venv/bin/python collect.py --seeds 0:100     --zigzag --out data/train
../lira/.venv/bin/python collect.py --seeds 1000:1020 --zigzag --out data/test
```

Each run goes until both arms are done pushing or 300 s, whatever the outcome. Each time an arm gets stuck
it saves a snapshot, then one every 2 s while it stays stuck (3 at most); after the arm has followed its
target again for 1 s, the next stuck stretch gets its own. An interrupted collection picks up where it
stopped. A run takes about as long as the sim time it covers, so 100 seeds take up to ~3 hours on 3 workers.

## Sort them

```
../lira/.venv/bin/python sort_snapshots.py data/train data/test
```

Each snapshot runs one episode with the arms held still (zero action). Recovered: it goes to `easy/` --
the obstacle moved on, nothing to learn. Timed out: `hard/` -- train on these. Nothing is dropped: `easy/`
stays for checking the policy generalizes (it shouldn't make easy cases worse).

## Train

```
../lira/.venv/bin/python train.py --name ppo
```

It prints success_rate and ep_rew_mean every update. Ctrl+C stops it, saving a checkpoint first. Every 50k
steps it pauses ~5 min to score the policy on 40 test hard and 20 test easy snapshots (eval/ in the logs),
and keeps the best so far in `runs/ppo/best/`. Curves, in another terminal:

```
../lira/.venv/bin/tensorboard --logdir runs
```

Score any checkpoint, or a stand-in (zero, random), on the same test snapshots:

```
../lira/.venv/bin/python evaluate.py runs/ppo/best/ppo_best.zip
```

Resume: the same command again -- it carries on from the newest checkpoint in `runs/ppo/checkpoints/`.

## Full run

A whole seed with Push-T and the RL policy together. `none` instead of a checkpoint: Push-T and the CBF
alone, to compare. Use test seeds (1000 and up): training used 0-99.

```
../lira/.venv/bin/python full_run.py runs/ppo/best/ppo_best.zip --seed 1000 --view
../lira/.venv/bin/python full_run.py none --seed 1000 --view
../lira/.venv/bin/python full_run.py runs/ppo/best/ppo_best.zip --seed 1000 --record videos/full.mp4
```

Seed 1000 with `runs/ppo_posture/best/ppo_best.zip`:

| Front | Top |
|---|---|
| <img src="videos/posture_1000_front.webp" width="400"> | <img src="videos/posture_1000_top.webp" width="400"> |

## Next

1. more varied data: start pushing from a random spot around the T (now always the nearest spot behind it)
2. the hand-written baseline (lower-coverage arm yields), on the same snapshots
3. validation: checkpoints on data/test/hard and easy/, then full runs
