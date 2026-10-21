# Course project: NeuroFlow on a 2x2 city grid

An AI (Deep Q-Network) controls the traffic lights of four junctions in the
SUMO traffic simulator. It cuts waiting time by about 78% compared with
normal fixed-timer lights. A YOLOv8 camera module counts vehicles and spots
accidents in video.

## Run it (Windows): double-click in this order

1. `1_setup_windows.bat`: installs everything (once, 5-10 minutes)
2. `2_run_demo_windows.bat`: tests the included trained model, makes the charts, runs the R analysis and opens the live viewer
3. `3_train_your_own_windows.bat` (optional): trains a new model from scratch (25-45 minutes)

Results appear in the `results` folder.

## What is in this folder

| File or folder | What it does |
|---|---|
| `train.py` | trains the AI |
| `evaluate.py` | tests every controller on 15 traffic scenarios it never saw |
| `make_charts.py` | report charts |
| `view_comparison.py` | live side-by-side view: normal lights vs NeuroFlow |
| `run_all.py` | train + test + charts in one go |
| `run_vision.py` | YOLOv8 camera module on a video |
| `r_analysis/` | R script: significance tests and ggplot2 charts |
| `neuroflow/` | the AI itself: simulator environment, Deep Q-Network, controllers |
| `vision/` | the camera module |
| `sumo_env/` | the road network and traffic files |
| `reference_model/` | an already-trained model and its results |
| `old_version_v1/` | the first version, kept to show what was fixed |

Full detail follows below.

---


# NeuroFlow — AI traffic-light control (v2.1)

NeuroFlow controls the traffic lights of a 2×2 city grid (4 signalised
junctions, SUMO simulator) with a Deep Q-Network, and includes a YOLOv8
vision module for vehicle counting, accident detection and red-light
violations on camera footage.

## You train the model yourself

No trained model is included. You train it on your own computer, then test
it. `REFERENCE_RESULTS.md` shows what this exact code scored when it was
trained separately, so you can compare.

### Steps (VS Code terminal, Windows / Mac / Linux)

```
pip install -r requirements.txt

python train.py            # 1. train: 2 runs x 150 episodes, keeps the better (~25-45 min)
python evaluate.py         # 2. held-out test of all controllers (~1-3 min)
python make_charts.py      # 3. report charts -> results/
python view_comparison.py  # 4. live side-by-side: normal lights vs NeuroFlow
```

Or all of it plus a comparison video in one go: `python run_all.py`.
In a hurry? `python train.py --runs 1` trains one run only (half the time).

While training, every 5 episodes you'll see a line like
`validation: avg wait 4.10 s (+76.6% vs fixed)  <- best so far, saved`.
Expect about 70-76% from the first checks on, a dip to the mid-60s while
the model is still exploring (around episodes 30-60), then 70-77% for the
rest. Validation uses only 4 scenarios, so it jumps a few points between
checks; that is normal. At the end of each run the 3 best snapshots are
re-checked on 8 scenarios (2 of them heavy traffic) and the winner is kept.
You can stop with Ctrl+C at any time; the best model so far is saved.

### What to expect

On the 15 held-out test scenarios, three independent training runs of this
code gave **77.7%, 76.8% and 77.8% less waiting** than the normal fixed-timer
lights. With the default 2 runs (seeds 1 and 2) the re-check picks the better
one, which here was seed 2: 77.8%. Your numbers will differ a little, because
PyTorch on different hardware doesn't train bit-identically; **75-79%** is
normal.

## Results (held-out test, 15 unseen scenarios)

Reference run (default settings, the run the re-check chose):

| Controller | Avg wait / vehicle | vs fixed timer | Avg trip time | Ambulance wait |
|---|---|---|---|---|
| Fixed timer (normal lights) | 17.8 s | — | 70.7 s | 18.5 s |
| Random (coin flip) | 11.8 s | 34% less | 66.8 s | 13.7 s |
| Max-pressure (rule) | 6.9 s | 61% less | 60.6 s | 6.9 s |
| Actuated (hand-tuned rule) | 5.2 s | 71% less | 56.0 s | 5.1 s |
| **NeuroFlow (full system)** | **3.95 s** | **77.8% less** | 55.4 s | 0.0 s |

NeuroFlow beat the fixed timer, max-pressure and the hand-tuned actuated
rule in **15 of 15** scenarios (worst scenario: 75.6% less waiting than the
fixed timer; on average 22.8% less than the actuated rule). The actuated rule uses the same sensor
information as NeuroFlow, so the gap between them is what learning adds
over careful hand-tuning.

Rush hour: the test traffic patterns at 2× and 3× normal volume (3× is 1.5×
above anything seen in training), 5 scenarios each, every vehicle finished:

| Traffic volume | Fixed timer | Actuated rule | NeuroFlow |
|---|---|---|---|
| 1× (the 15 scenarios above) | 17.8 s | 5.2 s (71% less) | 3.95 s (78% less) |
| 2× | 18.8 s | 7.3 s (61% less) | 4.2 s (78% less) |
| 3× | 21.2 s | 9.7 s (54% less) | 5.4 s (75% less) |

Three training runs at a glance (test):

| Run | Normal | 2× | 3× |
|---|---|---|---|
| Seed 0 | 77.7% | 77.2% | 69.7% |
| Seed 1 | 76.8% | 76.8% | 75.0% |
| Seed 2 (kept by default) | 77.8% | 77.5% | 74.5% |

### How the test works

Test = 15 traffic scenarios never used for training or for choosing the model
(the original traffic file with 5 SUMO seeds, plus 10 randomised traffic
patterns). Each controller runs the full hour and then until every vehicle
has finished its trip, so no controller looks good by leaving cars stuck.
Main metric: **average waiting time per vehicle**.

Three separate sets of scenarios are used: training (fresh random traffic
every episode), validation and re-check (choosing which snapshot to keep),
and test (only in evaluate.py).

## How it works

| Part | Choice |
|---|---|
| Junctions controlled | all four (A0, A1, B0, B1), one shared network |
| Decision | every 5 s per junction: green to North–South or East–West |
| Safety rules | 3 s amber on every change, minimum green 10 s, plus a **safety layer** the AI cannot override: while cars wait on the red road, (1) no road keeps green longer than 60 s, (2) no road keeps green when it is completely empty |
| Observation (39 values) | which road is green and for how long; for each of the 8 incoming lanes: vehicles, stopped vehicles, vehicles arriving within 60 m, mean speed; ambulance approaching on each road |
| Reward | reduction in accumulated waiting time on the junction's incoming lanes (ambulance waiting ×10) |
| Learner | Double DQN, Huber loss, soft target updates, 128-128 MLP, replay 100k |
| Training | 150 episodes, each a fresh randomised hour of traffic (0.7–2× volume, random arrivals); exploration over the first 30%, then learning rate decays 1e-3 → 1e-4; safety layer active |
| Model selection | snapshot every 5 episodes scored on 4 validation scenarios; the 3 best re-checked on 8 (2 heavy); best of 2 runs kept |
| Ambulance priority | if an ambulance approaches on a red road, that junction switches at once |

### What changed from v2.0, and why

Every change below was tested on separate "dev" scenarios before being kept;
the test set was only used for the final numbers.

| Change | Effect measured |
|---|---|
| Richer observation (time in phase, cars about to arrive, lane speed) | reaches a good policy far earlier (≈70% by episode 5-10 instead of ~100) |
| Safety layer: 60 s cap | removes the training collapses where the model held one road green until traffic jammed (seen as −67% / −236% checks in v2.0) |
| Safety layer: no green on an empty road | fixes a real gridlock found in testing: at 3× traffic one model kept green on an empty road while 52 cars waited, and 127 cars never finished; with the rule that model scored 73% less waiting than the fixed timer |
| Training on 0.7–2× traffic (was 0.8–1.25×) | at 3× traffic, 69–75% less waiting instead of 65–73% (and one model gridlocking); no loss at normal traffic |
| Learning-rate decay; re-check top 3 snapshots on 8 scenarios; best of 2 runs | less luck in which model is kept |
| Result (test, 3 seeds, normal traffic) | v2.0: 73.0–78.0% (mean 75.2%) → v2.1: 76.8–77.8% (mean 77.4%) |

Tried and dropped (no gain beyond noise): deciding every 2 or 3 s instead
of 5 s (slower, less stable), giving each junction its upstream neighbour's
queue, ensembles of snapshots. Across all variants the best scores cluster
at about 77-78%, which suggests this is close to the limit for this network
under the 10 s minimum-green and 3 s amber safety rules.

Older v2.0 models (`.pth` files) still load and run with every script
(without the safety layer, which they were not trained with).

## Statistics and charts in R

After `python evaluate.py`, the R script re-analyses the same results:
paired t-tests and Wilcoxon tests (NeuroFlow vs every controller over the
15 test scenarios), 95% confidence intervals, a linear regression of the
training curve, and five ggplot2 charts.

```
Rscript r_analysis/neuroflow_analysis.R          # writes results/r_analysis/
```

Needs R from r-project.org (on Windows, add R's `bin` folder to PATH or run
it from RStudio with `source("r_analysis/neuroflow_analysis.R")` after
setting the working directory to the project folder). The packages
jsonlite and ggplot2 install automatically on first run.

## Other commands

```
python view_comparison.py --reuse            # replay the last recording instantly
python view_comparison.py --save results/comparison.mp4
python view_comparison.py --scenario random --seed 9003
python run_vision.py --source intersection.mp4   # YOLO vision module
python test_incident_logic.py                    # accident-logic unit tests
```

Viewer keys: SPACE pause, + / - speed, a / d jump 30 s, r restart, q quit.

## Project layout

```
neuroflow/env.py       SUMO environment for the 4-junction grid (+ safety cap)
neuroflow/agent.py     Double DQN (shared across junctions)
neuroflow/runner.py    controllers (fixed timer, max-pressure, actuated, DQN, ambulance priority) + evaluation
train.py / evaluate.py / view_comparison.py / make_charts.py / run_all.py
sumo_env/              network, routes, SUMO config
vision/                YOLOv8 detector, overlay, config
r_analysis/            R script: significance tests, regression, ggplot2 charts
results/               created when you train: model, snapshots, test results, charts, training log
old_version_v1/                the original v1 code and why it was replaced
```

## Fixed from v1 (see old_version_v1/README.md)

1. The old environment read two *outgoing* lanes as incoming and ignored two real incoming roads.
2. SUMO's own 42 s program kept running underneath, so "keep green" never actually kept it.
3. Only one of the four junctions was controlled.
4. The route file wasn't sorted by time, so SUMO silently dropped 4 of the 5 ambulances.
5. Checkpoints were chosen by the best single training episode, which often picked an early, mostly random model.

## Limitations

- Simulation only (SUMO); not validated on a real junction.
- The vision module is not connected to the controller; the controller reads vehicle counts from SUMO.
- Detector defaults are yolov8s, confidence 0.25, 1280 px. Measured on 548 labelled traffic
  images, the old default (yolov8n, conf 0.5) missed 69% of vehicles; this setting misses 28%.
  Tricycles (auto-rickshaws) and motorbikes are still missed most often: fine-tune on Indian
  traffic data before using camera counts to drive the signals. First run downloads yolov8s.pt.
- The grid is small; routes are straight-through only (no turns).
