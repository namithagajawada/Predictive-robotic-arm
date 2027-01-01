# AI-Based Predictive Robotic Arm — handoff notes

Predicts Rock / Paper / Scissors from camera hand landmarks before the throw is finished, and drives a simulated arm. B.Tech major project, Phase I.

## Current result

Final model `models/rps_gru_live.keras`: 71 webcam rounds, one participant, curl10a + GRU(64), trained with "wait" targets. Commit rule unchanged (p >= 0.8 for 3 ticks). All held-out:

| Test | Old training | New training |
|---|---|---|
| 5-fold CV | 87.3% (3 seeds) | **95.5%** (5 seeds, 339/355) |
| Train on one session, test on the other (3 seeds) | 81.7% | **95.8%** |
| 5-fold CV, randomly 3D-rotated | 85.0% | 95.8% |
| Median commit Rock / Paper / Scissors (CV) | 733 / 583 / 500 ms | 733 / 650 / 558 ms |

New-model confusion (5 seeds; columns Rock, Paper, Scissors, no commit): Rock 123/0/1/1, Paper 0/100/5/0, Scissors 5/4/116/0.

What changed:
- **Wait targets:** until the fingers are half open (or the fist has landed) the training target is 1/3, 1/3, 1/3, so the model stays undecided instead of guessing from a fist.
- **Fixed training window** of about 1.1 s after the throw, not a cut set by an older model.
- **One label fix**, `PAPER_20261109_081701_9` -> Scissors (index and middle open, ring and pinky closed for 0.6 s). See `data/live_label_fixes.json`; set it to `{}` to undo.

Caveats:
- Paper/Scissors commit about 60 ms later. If the old model is simply made stricter (p >= 0.95) it reaches 94.4% in CV at similar speed, so at equal speed the CV gain is within noise. The gain on a new session is larger (89.2% -> 95.8%).
- The earlier 84.5% (120/142, still quoted in the report) used the original label, 2 other seeds and trimmed test rounds. The like-for-like old figure is 87.3%.
- 71 rounds from one person on one day; the approach was chosen on these rounds. New recordings are the real test.
- Previous model: `models/rps_gru_live_71rounds_v1.keras`.

## Live use (31 Dec 2026 - 1 Jan 2027)

- **Resting fist = Rock** (`scripts/rock_rule.py`, ported to `web/core.js`): a closed fist that has come down and stays still counts as Rock even when the model is unsure. Before this, Rock shown on the third shake was never answered. Check: `scripts/rock_rule_test.py`.
- Website test by the same participant as the training data: 15/15 right. An earlier practice run of 6 rounds had 3/6 (in 3 rounds the hand did not show the requested move). Other people are not tested yet.

## Hardware (being built)

- Hand: Hatsyflatsy, "Robotic hand servo powered", https://www.thingiverse.com/thing:2171811 (CC BY-NC-SA). `hardware/servo_base_plate_kst215.stl` is that design's servo plate with the single slot widened from 23.0 to 23.6 mm (same licence).
- Plan: 5 MG90S servos driven by a NodeMCU ESP8266; the laptop runs the model. Separate servo supply, common ground.

## Commands

```bash
.venv/bin/python scripts/rps_demo.py
```
Live demo: 3 shakes, then throw. Space = new round, q = quit.


```bash
.venv/bin/python scripts/improve_cv.py --configs full:wait:curl10a old:hard:curl10a --seeds 3
```
Runs the comparison (add `--session` for the session split).

```bash
.venv/bin/python scripts/improve_score.py
```
Prints accuracy, commit times and confusion for every saved run.

`live_rot_metrics.py` and `train_live_rot.py` measure the previous training method (84.5%).

```bash
.venv/bin/python scripts/train_live_final.py --web
```
Retrains on all rounds. **Overwrites** `models/rps_gru_live.keras` and `web/model.json`.

```bash
.venv/bin/python scripts/rps_demo.py --record ROCK
```
Records new rounds (also `PAPER`, `SCISSORS`). Run from the macOS Terminal app (camera permission).

## Public collection site

https://rps-early-guess-2568.web.app (`/play` = no saving). Firebase project `rps-early-guess-2568`, free Spark plan. `web/collect.*` uploads landmarks only to a write-only database (`database.rules.json`).

```bash
.venv/bin/python scripts/pull_friends.py
```
Downloads new rounds to `data/friends/` and prints accuracy per person. Keep this folder as a test set; do not train on it before scoring.

```bash
firebase deploy
```
Publishes a new version. Run it after `train_live_final.py --web`, otherwise the site keeps the old model.

## Pipeline

- MediaPipe Hand Landmarker 0.10.21 → 21 × (x, y, z) per frame, camera ≈ 22–29 fps.
- `scripts/rich_features.py`: `raw_features` → `to_grid` (resample to 60 Hz) → `derive`.
  - `curl10a` (final): 4 curls, 4 curl velocities, wrist height vs EMA, wrist speed.
  - `rich27`: adds 3D curls, joint angles, fingertip spreads, thumb distances.
- Model: GRU(64) → Dropout(0.3) → Dense(3 softmax) at every time step; Adam, 25 epochs, batch 32.
- Augmentation (`train_live_rot.py`): 3D rotation (roll ±45°, pitch/yaw ±30°, p=0.8), speed 0.7–1.5×, delay, dropped frames, noise.
- Decision (`live_rule_sweep.decide`): Paper/Scissors need p ≥ 0.8 for 3 ticks after 150 ms; Rock only 100 ms after the hand arrives back down.

## Data

`data/live/*.npz`: `lm` (T,21,3), `t`, `fps`, `label`, `throw_idx`, `commit_idx`, `predicted`. Two recording sessions, both 2026-11-09: names with `_07…` (34 rounds) and `_08…` (37 rounds).

## What to try next

1. **More data**, ideally other people and other days, kept aside as a test set first.
2. **Shake counter / hand arrival.** Several remaining misses are rounds where the throw started early or very late, which the model cannot fix.
3. Standard error is about +/-2.5 points with 71 rounds; treat smaller gains as noise.

Already tried: adding 3D curls and fingertip spreads (`curl17`) gave no gain. Synthetic simulated rounds did not help (90% vs 85% without them, on an earlier, smaller set). No difference between 30 and 60 fps beyond noise.

## Rules

- Accuracy must use the live commit rule, on original (un-augmented) held-out rounds, grouped by round. Features must stay causal.
- Back up `models/rps_gru_live.keras` before retraining; an overwritten model is only recoverable from git if it was committed.
- If features or architecture change, update `scripts/rps_demo.py` (NumPy GRU), `scripts/export_web_model.py` and `web/core.js`, then run `web/parity_test.mjs`.
- The report (`report/`) and `web/viz_data.json` still show the previous model (84.5%). Update it only if asked.
- Never commit `captures/` (face screenshots), `usable/` (videos) or `data/friends/`. The report and paper are kept out of the public repository.
