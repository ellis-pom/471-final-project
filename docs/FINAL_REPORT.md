# Defending a Simulated Network with Tabular Q-Learning

**DRAFT: the team must review, rewrite in its own words and confirm every claim before submitting.**

CS471 Artificial Intelligence. Ellis Pomales III, William Kim, Brendan Gibbons.

## 1. Problem
A Blue defender protects an enterprise network (User, Enterprise and Operational subnets) from an
automated Red attacker trying to disrupt the Operational Server, while keeping disruption low.
Blue's view is partial and noisy: benign "green" users cause false alarms. We use CybORG CAGE
Challenge 2 unchanged. Our work is the wrapper, state abstraction, agent, baselines and experiments.

We ask two questions:
1. Can a small, explainable Q-learning agent beat simple baselines?
2. Does a policy learned against one attacker work against another it never trained on?

## 2. Algorithm
Q-learning is off-policy temporal-difference control. After each step:

    Q(s,a) ← Q(s,a) + α [ r + γ · max_a' Q(s',a') − Q(s,a) ]

Behaviour is ε-greedy, with ε falling linearly from 1.0 to a floor over the first 80% of training.
The target uses the best next action whatever the agent actually does next, which makes it off-policy.

| Choice | Value | Justification |
|---|---|---|
| γ | 0.95 | About a 20-step horizon, enough to anticipate an attack that takes many steps |
| α | 0.05 (tuned; checkpoint 0.1) | Rewards are noisy, so average over more samples |
| Final ε | 0.05 | Keeps a little exploration late in training |
| Training episodes | 5000 (tuned; checkpoint 500) | 500 was unreliable across seeds (section 5.1) |
| Initial Q | 0 | All rewards are ≤ 0, so untried actions look attractive |
| Final step | bootstrapped | The 30-step cutoff is a time limit, not an end state |

Q-learning's convergence guarantee assumes a Markov state and suitably decaying learning rates.
**Neither holds here:** 18 states hide much of the network, and α is constant. We therefore report
measured behaviour and do not claim convergence to an optimal policy.

## 3. Implementation
**States (18).** Flagged User hosts (0, 1, 2+) × flagged Enterprise hosts (0, 1, 2+) × Operational
Server flagged (no, yes). A host is flagged if its Activity is not None or Compromised is not No.

**Actions (11).** Sleep, Monitor, and Analyse, Remove or Restore on User, Enterprise or Operational.
A subnet action targets its most suspicious host: by compromise level, then activity, then a fixed order.

**Reward.** The CAGE 2 default: −0.1 per step for each rooted User host, −1 for each rooted
Enterprise host or Operational Server, −10 for each Impact on the server, and −1 per Restore.

**Code.** `abstraction.py` and `actions.py` are pure functions, `env_wrapper.py` is the only code
that touches CybORG, and `q_agent.py` knows nothing about networks. See `docs/WALKTHROUGH.md`.

Design findings: CybORG runs Monitor automatically each step, so our Monitor action duplicates
Sleep. Privilege escalation is visible to Blue only after Analyse. Full log: `DECISIONS.md`.

## 4. Methodology
- **Attackers:** B_line (heads straight for the server) and Meander (spreads through the network).
- **Baselines:** Sleep, Random, and RestoreOnly (restore the most critical flagged subnet). They
  see the same 18 states as the agent.
- **Seeds:** training 0–9, tuning 200, reporting 100. Evaluation is greedy with no learning,
  50 episodes of 30 steps.
- **Tuning:** α ∈ {0.02, 0.05, 0.1, 0.2} × final ε ∈ {0.05, 0.15} × episodes ∈ {500, 2000, 5000},
  10 seeds each, against B_line only.
- **Metrics:** return, Restores per episode, and, from simulator ground truth at the final step,
  hosts Red holds and how often it holds privileged access on the server ("server lost").
- **Correctness:** 22 tests, including a hand-computed update, a toy problem where the agent recovers
  the known optimal policy, a check that evaluation does not change the Q-table, and a
  reproducibility check. See the README table.

## 5. Results

### 5.1 Checkpoint settings were unreliable
At 500 episodes, 10 seeds gave median −16.5, mean −43.3, standard deviation 55.6 across seeds,
and worst −204.0. The training curves looked similar for all seeds and hid the failure.

![Training curves](../results/sample_final/convergence_500ep.png)

### 5.2 Tuning
α = 0.05, final ε = 0.05, 5000 episodes: median −13.3, mean −12.7, worst −13.5 on seed 200.
Several settings were close. Choosing the best of 24 makes its tuning score optimistic, which is
why results below use seed 100.

### 5.3 Performance and generalisation
Mean return (higher is better). Q rows summarise 10 training seeds.

| Defender | vs B_line: return, server lost | vs Meander: return, server lost |
|---|---|---|
| Q trained on B_line | **−13.3**, 0% | −27.8, 23% |
| Q trained on Meander | −52.8 (median −15.6), 20% | **−14.8**, 1% |
| RestoreOnly | −15.9, 0% | −17.6, 0% |
| Random | −59.3, 64% | −28.3, 14% |
| Sleep | −217.1, 100% | −39.9, 36% |

Episode-to-episode spread against B_line (standard deviation): Q seed 0 9.7, Random 37.6,
Sleep 17.8, RestoreOnly 0.5. So the Q-agent's average is better than RestoreOnly's, but it is
less consistent from episode to episode.

### 5.4 Operational metrics

| Defender | Attacker | Restores | Hosts / privileged held by Red |
|---|---|---|---|
| Q (B_line) | B_line | 9.4 | 2.1 / 1.4 |
| RestoreOnly | B_line | 14.8 | 1.1 / 1.1 |
| Q (Meander) | Meander | 9.2 | 2.9 / 2.6 |
| RestoreOnly | Meander | 16.8 | 1.2 / 1.1 |
| Q (B_line) | Meander | 2.6 | 5.7 / 5.5 |

Counts include Red's starting foothold.

## 6. What the agent learned, and where it fails

**Policy (10 B_line-trained seeds).** All seeds restore the Operational subnet when only the server
is flagged, and restore Enterprise when 2+ Enterprise hosts are flagged with no other flags.
In low-threat states the seeds disagree widely.

**B_line trace (seed 0).** From step 10 the agent settles into a loop on Enterprise: mostly Remove,
with a Restore when two hosts are flagged. The server is never reached, but Red keeps User3. The
loop contains the attack without evicting it.

**Meander trace (seed 0).** At step 10, two User hosts are flagged, a state never seen in B_line
training. The Q-row is all zeros, so the agent picks Sleep. It sleeps for the remaining 21 steps,
and Red roots the server and impacts it at step 30. Return: −44.6.

Across seeds, 45% of B_line-agent steps against Meander were in never-visited states. This and the
trace point to missing experience as a main cause; we did not isolate it experimentally.
Meander-trained agents also fail on some B_line seeds despite no unvisited states, so seeing a
state is not enough to guarantee a good action in it.

## 7. Limitations
- The abstraction hides which hosts are flagged and how badly, so the state is not Markov.
- Unvisited states default to Sleep, a dangerous fallback.
- 30-step episodes only.
- Tuning used B_line only, so Meander results may be under-tuned.
- One reporting seed (50 episodes), and no statistical significance tests. Seed 100 was also used to
  inspect checkpoint results, though not to choose settings.
- The 22 tests cover the core package, not the experiment scripts.
- Results come from one simulator and scenario and do not show real-network performance.

## 8. Tactical implications
- **A learned policy is tied to the attacker it saw.** Do not deploy one against unfamiliar
  behaviour without testing it.
- **Design the fallback.** An unfamiliar situation should trigger a safe rule or alert a human,
  not silence. We have not tested such a fallback.
- **Reward defines "good".** The agent saves Restores by tolerating cheap footholds. If any
  persistence is unacceptable, the reward must say so; RestoreOnly contains better.
- **Simple rules remain strong.** RestoreOnly never lost the server against either attacker.

## 9. Future work
Train against a mix of attackers; fall back to RestoreOnly in unvisited states; tune Meander
separately; test 50 and 100 steps; report intervals over several evaluation seeds.

## 10. Reproducibility
Setup is in `README.md` (Python 3.9, pinned `requirements.txt`, CybORG submodule). Data:
`results/sample_final/`.

```bash
python -m pytest -v
python scripts/multiseed.py
python scripts/tune.py
python scripts/generalize.py --episodes 5000 --alpha 0.05 --eps-end 0.05
python scripts/metrics.py
python -m cyberq.inspect_policy --qtable results/generalization/bline_seed_0/qtable.npy
python -m cyberq.evaluate --qtable results/generalization/bline_seed_0/qtable.npy --out results/trace --red meander --trace
```

## Contributions and AI assistance
Implementation and drafting were done with Claude Code, an AI coding assistant, which the course
allows. Final-phase steps were directed by: Ellis Pomales III, multi-seed runs; William Kim, tuning
and analysis; Brendan Gibbons, generalisation and operational metrics. *(Team: confirm, and add
other work.)*
