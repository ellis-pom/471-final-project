# Code walkthrough (for the team)

## Data flow in one step

```
            ┌──────────────────────── CybORG (CAGE 2 simulator) ────────────────────────┐
            │  Red agent (B_line / Meander) + Green users + Blue's chosen action act      │
            │  Reward for Blue computed; Monitor runs automatically for Blue              │
            └───────────────┬────────────────────────────────────────▲──────────────────┘
                            │ BlueTableWrapper: 13-row table          │ real action, e.g.
                            │ (Hostname, Activity, Compromised)       │ Restore(hostname="Op_Server0")
                            ▼                                         │
   env_wrapper.AbstractDefenderEnv.step()                             │
     abstraction.table_to_host_status()   {host: (activity, compromised)}
     abstraction.abstract_state()         count flagged per subnet -> bins -> state 0..17
                            │                                         │
                            ▼                                         │
               (state, reward, done, info)          env_wrapper.make_cyborg_action(verb, host)
                            │                                         ▲
                            ▼                                         │
   q_agent.QLearningAgent                                actions.resolve_action(a, host_status)
     update(s, a, r, s', terminal=False)  <- learn        "Restore-Operational" -> most suspicious
     select_action(s')  epsilon-greedy    -> action 0..10    host in Operational subnet
                            └─────────────────────────────────────────┘
```

The agent only ever sees integers: a state index 0–17, an action index 0–10, and a float reward.
Everything about networks and hosts stays in the wrapper, the abstraction and the actions modules.

## The Q-learning loop (`src/cyberq/train.py::train`)

```python
state = env.reset()
while not done:
    action = agent.select_action(state)                 # epsilon-greedy
    next_state, reward, done, _ = env.step(action)      # act in CybORG
    agent.update(state, action, reward, next_state, terminal=False)
    state = next_state
agent.end_episode()                                     # decay epsilon
```

1. **`QLearningAgent.select_action`** (`q_agent.py`): with probability ε it picks a uniformly random action (explore); otherwise it picks `argmax Q[state]` (exploit), with ties going to the lowest index. With `greedy=True` (evaluation), ε is ignored.
2. **`AbstractDefenderEnv.step`** (`env_wrapper.py`): turns the action into a real host, runs one CybORG step, re-reads the blue table and computes the new state.
3. **`QLearningAgent.update`**: `target = r + γ·max Q[s']`, `Q[s,a] += α·(target − Q[s,a])`, and adds one to `visits[s,a]`. We pass `terminal=False` even on the last step, because the 30-step cutoff is a time limit, not a real end (DECISIONS D8).
4. **`QLearningAgent.end_episode`**: ε moves linearly toward 0.05.
5. After training, **`save`** writes `qtable.npy`, `visits.npy` and `meta.json`.

## Each file in plain English

| File | What it does |
|---|---|
| `abstraction.py` | Defines "flagged" and turns the 13-host blue table into one number from 0 to 17. Pure functions, so everything is tested by hand. Also provides the state labels like `User:1 \| Ent:2+ \| OpSrv:yes`. |
| `actions.py` | The list of 11 actions, plus the rule for which host "Restore-Enterprise" actually hits (the most suspicious one, or a fixed default). |
| `env_wrapper.py` | The bridge to CybORG. It builds the simulator with the chosen red agent, seeds it, translates actions, ends the episode at 30 steps, and reports ground-truth red presence for evaluation metrics only. |
| `q_agent.py` | The learner: Q-table (18×11), visit counts, ε-greedy, TD update, ε decay, save/load. It knows nothing about cyber. |
| `baselines.py` | Comparison policies that use the same 18 states: Sleep (do nothing), Random, and RestoreOnly (restore the most critical flagged subnet). |
| `config.py` | Default hyperparameters and seeds in one place. |
| `train.py` | Runs the loop above, prints progress, writes `train_log.csv`, and optionally plots the reward curve. |
| `evaluate.py` | Runs the trained policy greedily (no learning) and the baselines on the same held-out seed. Prints mean ± std return, restores, red footprint and the action distribution. `--trace` narrates one episode step by step. |
| `inspect_policy.py` | Explains the Q-table: for each state it shows the best action, the runner-up, the gap between them and the number of visits, and marks never-visited states. Exports CSVs for Excel or pandas. |
| `scripts/smoke_env.py` | Prints the raw simulator view, so we can check what Blue actually sees. |
| `tests/` | `test_q_update` (TD math, greedy, ε decay), `test_abstraction`, `test_actions`, `test_save_load`, `test_toy_mdp` (the agent solves a 4-state corridor with a known optimum), `test_integration` (real simulator, reproducibility, evaluation doesn't learn). |

## How to read the outputs

- **`train_log.csv`**: one row per episode with return, ε, number of states seen, number of nonzero Q entries, and mean |TD error|.
- **`policy.csv`**: if `state_visits` = 0, that row means nothing. A small `gap` means the agent hardly prefers its choice.
- **`eval_results.csv`**: one row per agent per episode. Use it for box plots and spread.
- **`action_distribution.csv`**: answers "did it just spam one action?"

## Final experiments

> The scripts, data and `docs/ANALYSIS.md` named in this section are on the `final-experiments`
> branch. They are not on `main` until that branch is merged.

None of these change the agent, the 18 states or the 11 actions. They call the same
`train` and `run_episode` functions many times.

| Script | Question it answers | Output (in `results/`) |
|---|---|---|
| `scripts/multiseed.py` | Does the checkpoint result hold across 10 training seeds? | `multiseed_bline/` |
| `scripts/tune.py` | Which α, final ε and episode count are reliable? (24 settings, about 55 min on 28 threads) | `tuning/` |
| `scripts/generalize.py` | Does a policy trained on one attacker work on the other? | `generalization/` |
| `scripts/metrics.py` | What did defence cost, and what did red still hold? (run after `generalize.py`) | `generalization/metrics.csv` |

The committed copies of the result tables are in `results/sample_final/`.

**Seeds.** Training uses 0–9. Tuning is scored on 200. Final results are scored on 100, so the
tuned settings were not chosen using the numbers we report.

## Questions you should be able to answer

**Why tabular Q-learning?** 18 × 11 = 198 values is small enough to learn quickly and to read by hand.

**What does "off-policy" mean here?** The agent behaves ε-greedily, but its target uses
`max Q(s', ·)`, the value of the greedy policy.

**Why bootstrap on the last step?** Step 30 is a time limit, not an end state (DECISIONS D8).

**Why did 500 episodes sometimes fail?** One of 10 seeds scored −204. The gaps between Q-values
were tiny (at most 0.08), so noise could decide the greedy action.

**What were the tuned settings?** α = 0.05, final ε = 0.05, 5000 episodes. `config.py` still holds
the checkpoint defaults, so pass these as flags.

**Why does the B_line agent fail against Meander?** Meander flags 2+ User hosts, which B_line
training never produced. Those rows are all zeros, so the agent picks action 0, Sleep.
45% of its evaluation steps were in never-visited states. We have not run an experiment that
isolates this as the only cause.

**Is the Q-agent better than RestoreOnly?** By return, on the attacker it trained on: −13.3 against
−15.9, with fewer restores. By containment, no: red holds about 2.1 hosts at the end against 1.1.

**Why is that not a contradiction?** Restore costs −1 each time, while a rooted User host costs only
−0.1 per step. Tolerating a User foothold can be cheaper than removing it.

**What is one weakness of the abstraction?** It counts flagged hosts but not which host or how badly
it is compromised, so different network situations can look identical to the agent.
