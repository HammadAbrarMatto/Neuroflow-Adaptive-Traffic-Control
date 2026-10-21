# Legacy (v1) code

The original single-intersection DQN (main.py, configs/, agent/, utils/,
sumo_env/traffic_env.py) and its results. Kept for reference and for the
report's "what went wrong" section. It is NOT used by the current project.

Known problems in v1 (all fixed in ../neuroflow/):
1. Queue measurement read 2 outgoing lanes as incoming and ignored 2 real
   incoming roads, so the agent saw half the traffic wrongly.
2. SUMO's own 42 s program kept running underneath, so "keep green" did not
   actually keep the green.
3. Only junction A0 was controlled; A1/B0/B1 ran fixed timers.
4. The route file was not sorted by time, so SUMO silently dropped 4 of the
   5 ambulances (only amb_5 ever drove).
