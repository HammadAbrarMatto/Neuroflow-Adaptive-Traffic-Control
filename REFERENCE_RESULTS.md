# Reference results (compare your own run with these)

Produced by unzipping this exact package and running `python run_all.py`
with all defaults: 2 training runs (seeds 1 and 2) x 150 episodes; the
re-check kept seed 2. Training took about 23 minutes on 2 CPU cores.

Your numbers will differ a little (PyTorch doesn't train bit-identically on
different hardware). 75-79% less waiting at normal traffic is normal.

Three independent training runs of this code (held-out test):

| Run | Normal traffic | 2x traffic | 3x traffic |
|---|---|---|---|
| Seed 0 | 77.7% | 77.2% | 69.7% |
| Seed 1 | 76.8% | 76.8% | 75.0% |
| Seed 2 (kept by default) | 77.8% | 77.5% | 74.5% |

For comparison, v2.0 (the version before this one) gave 73.0%, 78.0% and
74.6% at normal traffic over the same three seeds.

Full output of `python evaluate.py` for the kept model:

```
Testing 6 controllers on 15 held-out scenarios ...

A) Original traffic file, 5 seeds
  controller                          avg wait  vs fixed   travel   queue  ambulance
  Fixed timer (42 s)                   17.51 s     +0.0%    70.5s    5.70     22.1 s
  Random (coin flip)                   12.09 s    +31.0%    67.1s    3.94     14.9 s
  Max-pressure (rule)                   7.27 s    +58.5%    61.0s    2.38      7.5 s
  Actuated (hand-tuned rule)            6.34 s    +63.8%    57.3s    2.07      6.1 s
  NeuroFlow (DQN)                       4.24 s    +75.8%    55.7s    1.40      7.2 s
  NeuroFlow + ambulance priority        4.15 s    +76.3%    55.5s    1.36      0.0 s

B) 10 randomised traffic patterns
  controller                          avg wait  vs fixed   travel   queue  ambulance
  Fixed timer (42 s)                   17.95 s     +0.0%    70.9s    5.93     16.7 s
  Random (coin flip)                   11.58 s    +35.5%    66.6s    3.84     13.1 s
  Max-pressure (rule)                   6.78 s    +62.2%    60.4s    2.25      6.6 s
  Actuated (hand-tuned rule)            4.64 s    +74.1%    55.3s    1.55      4.7 s
  NeuroFlow (DQN)                       3.81 s    +78.8%    55.4s    1.27      5.6 s
  NeuroFlow + ambulance priority        3.84 s    +78.6%    55.3s    1.28      0.0 s

ALL 15 held-out scenarios
  controller                          avg wait  vs fixed   travel   queue  ambulance
  Fixed timer (42 s)                   17.80 s     +0.0%    70.7s    5.85     18.5 s
  Random (coin flip)                   11.75 s    +34.0%    66.8s    3.88     13.7 s
  Max-pressure (rule)                   6.94 s    +61.0%    60.6s    2.29      6.9 s
  Actuated (hand-tuned rule)            5.21 s    +70.7%    56.0s    1.72      5.1 s
  NeuroFlow (DQN)                       3.95 s    +77.8%    55.5s    1.32      6.2 s
  NeuroFlow + ambulance priority        3.95 s    +77.8%    55.4s    1.31      0.0 s

NeuroFlow + ambulance priority vs fixed timer, per scenario: min +75.6%  median +77.8%  max +80.7%   (better in 15/15 scenarios)
NeuroFlow + ambulance priority vs max-pressure: better in 15/15 scenarios, mean +43.0%
NeuroFlow + ambulance priority vs actuated rule: better in 15/15 scenarios, mean +22.8%
C) Rush hour: test patterns 9001-9005 at 2x and 3x normal traffic
  traffic  controller                          avg wait  vs fixed  unfinished
  2x       Fixed timer (42 s)                   18.80 s     +0.0%           0
  2x       Actuated (hand-tuned rule)            7.32 s    +61.1%           0
  2x       NeuroFlow + ambulance priority        4.22 s    +77.5%           0
  3x       Fixed timer (42 s)                   21.16 s     +0.0%           0
  3x       Actuated (hand-tuned rule)            9.65 s    +54.4%           0
  3x       NeuroFlow + ambulance priority        5.39 s    +74.5%           0

```
