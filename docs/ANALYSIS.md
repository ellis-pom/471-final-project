# Final analysis

All episodes are 30 steps. Returns are sums of the CAGE 2 Blue reward (higher is better).
Data: `results/sample_final/`.

## Summary
- With tuned settings, the Q-agent beats the scripted RestoreOnly rule's return against the attacker it trained on.
- A B_line-trained agent does **not** generalise to Meander.
- The checkpoint's 500-episode settings were unreliable across training seeds.

## 1. Reliability at the checkpoint settings
10 seeds, 500 episodes, α = 0.1, final ε = 0.05, B_line, evaluation seed 100:
median −16.5, mean −43.3 ± 55.6, worst −204.0. 8/10 beat Random (−59.3). The training curves
(`convergence_500ep.png`) include exploration and hide the failing seed.

## 2. Tuning
24 settings × 10 seeds on B_line, scored on seed 200 (`tuning.csv`, `scripts/tune.py`).
Chosen: **α = 0.05, final ε = 0.05, 5000 episodes** (median −13.3, mean −12.7, worst −13.5).
Several other settings are close, and picking the best of 24 on the same scores is optimistic.

## 3. Generalisation
10 seeds per training attacker, tuned settings, evaluation seed 100 (`generalization.csv`).

| Trained on | Tested on | Median | Mean | Worst | OpSrv lost | Steps in unvisited states |
|---|---|---|---|---|---|---|
| B_line | B_line | −13.3 | −13.3 | −13.9 | 0% | 0% |
| B_line | Meander | −26.4 | −27.8 | −33.5 | 23% | 45% |
| Meander | Meander | −13.5 | −14.8 | −28.2 | 1% | 0% |
| Meander | B_line | −15.6 | −52.8 | −214.2 | 20% | 0% |

| Baseline | vs B_line | vs Meander |
|---|---|---|
| RestoreOnly | −15.9 | −17.6 |
| Random | −59.3 | −28.3 |
| Sleep | −217.1 | −39.9 |

B_line → Meander is about Random's return and loses Op_Server0 more often than Random (14%).
The likely main cause is unvisited states, where the all-zero row defaults to Sleep (D9); we have
not isolated it experimentally. Meander → B_line fails on some seeds despite visiting every state
it meets, so coverage alone does not guarantee transfer.

## 4. Operational metrics
Final-step ground truth, including red's foothold (`metrics.csv`).

| Agent | Tested on | Restores/ep | Hosts / privileged held | OpSrv lost |
|---|---|---|---|---|
| Q (B_line) | B_line | 9.4 | 2.1 / 1.4 | 0% |
| RestoreOnly | B_line | 14.8 | 1.1 / 1.1 | 0% |
| Q (Meander) | Meander | 9.2 | 2.9 / 2.6 | 1% |
| RestoreOnly | Meander | 16.8 | 1.2 / 1.1 | 0% |
| Q (B_line) | Meander | 2.6 | 5.7 / 5.5 | 23% |

The Q-agent restores less than RestoreOnly but leaves red holding more hosts. Its higher return
reflects how the reward weighs Restore cost against footholds, not stronger containment.

## Limitations
- One episode length (30). Longer episodes were not tested.
- Tuning used B_line only; Meander training was not tuned separately.
- One evaluation seed (50 episodes) for reporting. It was also used to inspect the checkpoint settings,
  though not to choose the tuned ones.
- No statistical significance tests.

## Reproduce
```bash
python scripts/multiseed.py
python scripts/tune.py
python scripts/generalize.py --episodes 5000 --alpha 0.05 --eps-end 0.05
python scripts/metrics.py
```
