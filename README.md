# NeuroFlow: AI Traffic-Signal Control with Deep Reinforcement Learning

NeuroFlow controls the traffic lights of a 2×2 city grid (four junctions) in the
[SUMO](https://eclipse.dev/sumo/) traffic simulator using a **Double Deep Q-Network**.
On 15 traffic scenarios it never saw during training, it cuts average waiting
time by **77.8%** compared with normal fixed-timer lights. A YOLOv8 vision module
counts vehicles and flags accidents in camera footage, and an **R** analysis
checks the results statistically.

![Held-out test results](docs/images/chart_test_comparison.png)

## Results

Held-out test: 15 unseen scenarios. Each controller runs the full hour and then
until every vehicle has finished, so no controller can look good by leaving cars stuck.

| Controller | Avg wait per vehicle | Less waiting than fixed timer |
|---|---|---|
| Fixed timer (normal lights) | 17.8 s | — |
| Random (coin flip) | 11.8 s | 34.0% |
| Max-pressure (rule from research) | 6.9 s | 61.0% |
| Actuated (hand-tuned rule) | 5.2 s | 70.7% |
| **NeuroFlow** | **3.95 s** | **77.8%** |

- NeuroFlow beat every other controller in **15 of 15** scenarios.
- Rush hour: 77.5% less waiting at 2× traffic and 74.5% at 3× (3× is beyond anything seen in training).
- Ambulances waited **0 s** with priority on (18.5 s under the fixed timer).
- Three independent training runs: 76.8%, 77.7% and 77.8%.

![Rush hour](docs/images/chart_rush_hour.png)

## Statistical analysis in R

[`r_analysis/neuroflow_analysis.R`](r_analysis/neuroflow_analysis.R) re-analyses
the test results independently of the Python code. It uses paired t-tests,
Wilcoxon signed-rank tests, 95% confidence intervals, a linear regression of the
training curve, and ggplot2 charts.

| NeuroFlow vs | Less waiting (95% CI) | Better in | Paired t-test p | Wilcoxon p |
|---|---|---|---|---|
| Fixed timer | 77.8% (76.9–78.7%) | 15/15 | 2.2 × 10⁻²⁰ | 0.0007 |
| Random | 66.4% (64.9–67.8%) | 15/15 | 5.2 × 10⁻¹⁷ | 0.0007 |
| Max-pressure | 43.0% (40.6–45.5%) | 15/15 | 1.2 × 10⁻¹³ | 0.0007 |
| Actuated rule | 22.8% (17.1–28.6%) | 15/15 | 1.4 × 10⁻⁵ | 0.0007 |

<p float="left">
  <img src="docs/images/r_2_per_scenario.png" width="49%" />
  <img src="docs/images/r_5_learning_trend.png" width="49%" />
</p>

Full R output: [`docs/r_report.txt`](docs/r_report.txt).

## How it works

| Part | Choice |
|---|---|
| Decision | every 5 s per junction: green to North–South or East–West |
| Observation (39 values) | phase and time in phase; for each of 8 incoming lanes: vehicles, stopped vehicles, vehicles arriving within 60 m, mean speed; ambulance approaching |
| Reward | reduction in accumulated waiting time on the junction's incoming lanes (ambulance waiting ×10) |
| Learner | Double DQN, 39 → 128 → 128 → 2 network, Huber loss, Adam, replay buffer of 100k, soft target updates |
| Safety layer | rules the AI cannot override: no green longer than 60 s, no green on an empty road while cars wait |
| Signal rules | 3 s amber on every change, at least 10 s green |
| Training | 150 episodes of fresh random traffic (0.7–2× volume); the best snapshot is chosen on separate validation scenarios |

![Training curve](docs/images/chart_training_curve.png)

## Run it

Needs Python 3.11 (and R for the analysis). In a terminal inside this folder (VS Code: Terminal > New Terminal):

```
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Use the included trained model:

```
New-Item -ItemType Directory -Force results
Copy-Item reference_model\* results\
python evaluate.py                    # held-out test of all controllers
python make_charts.py                 # charts -> results/
python view_comparison.py             # live side-by-side: normal lights vs NeuroFlow
Rscript r_analysis\neuroflow_analysis.R
```

Or train your own from scratch (25–45 minutes):

```
python run_all.py
```

On Windows you can also double-click `1_setup_windows.bat`, then `2_run_demo_windows.bat` or `3_train_your_own_windows.bat`.

## Project structure

```
neuroflow/          the AI: SUMO environment, Double DQN agent, controllers
vision/             YOLOv8 vehicle counting, accident and red-light detection
r_analysis/         R statistics and ggplot2 charts
sumo_env/           2x2 road network and traffic files
reference_model/    an already-trained model and its test results
train.py            training (validation-based model selection)
evaluate.py         held-out test of every controller
make_charts.py      report charts
view_comparison.py  live viewer
run_vision.py       vision module on a video
old_version_v1/     the first version, kept to show what was fixed
docs/               charts, R report, full technical details (DETAILS.md)
```

## Limitations

- Simulation only (SUMO); not tested on a real junction.
- The vision module is not connected to the controller; the controller reads vehicle counts from the simulator.
- Small grid with straight-through traffic only.

Full technical details, including what changed from the first version and why: [`docs/DETAILS.md`](docs/DETAILS.md).
