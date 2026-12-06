"""Operational metrics for the agents saved by generalize.py (no retraining).

    python scripts/metrics.py --runs results/generalization

Restores per episode is Blue's disruption cost; hosts held and Op_Server lost
come from simulator ground truth at the final step (DECISIONS D11).
"""
import argparse
import csv
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cyberq import config
from cyberq.baselines import RandomAgent, RestoreOnlyAgent, SleepAgent
from cyberq.env_wrapper import AbstractDefenderEnv
from cyberq.evaluate import GreedyQ, run_episode
from cyberq.q_agent import QLearningAgent

REDS = ["bline", "meander"]
KEYS = ["return", "restores", "red_hosts_end", "red_privileged_end", "opserver_lost"]


def measure(job):
    name, source, red, steps = job
    if name.startswith("Q"):
        policy = GreedyQ(QLearningAgent.load(source))
    else:
        policy = {"Random": lambda: RandomAgent(seed=config.EVAL_SEED),
                  "Sleep": SleepAgent, "RestoreOnly": RestoreOnlyAgent}[name]()
    env = AbstractDefenderEnv(red=red, max_steps=steps, seed=config.EVAL_SEED)
    res = [run_episode(env, policy) for _ in range(config.EVAL_EPISODES)]
    return name, red, [float(np.mean([r[k] for r in res])) for k in KEYS]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="results/generalization")
    p.add_argument("--steps", type=int, default=config.MAX_STEPS, help="episode length; match generalize.py")
    args = p.parse_args()

    jobs = []
    for red in REDS:
        for train_red in REDS:
            runs = sorted(glob.glob(os.path.join(args.runs, f"{train_red}_seed_*")))
            assert runs, f"no {train_red} runs in {args.runs}; run generalize.py first"
            jobs += [(f"Q ({train_red})", run, red, args.steps) for run in runs]
        jobs += [(name, None, red, args.steps) for name in ("Random", "Sleep", "RestoreOnly")]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(measure, jobs))

    rows = []
    for name, red in dict.fromkeys((n, r) for n, r, _ in results):
        values = np.mean([v for n, r, v in results if (n, r) == (name, red)], axis=0)
        rows.append([name, red] + [round(float(x), 3) for x in values])
    with open(os.path.join(args.runs, "metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "eval_red"] + KEYS)
        w.writerows(rows)
    print(f"{'agent':<14} {'eval vs':<8} {'return':>8} {'restores':>8} {'hosts':>6} {'priv':>6} {'OpSrv lost':>10}")
    for name, red, ret, restores, hosts, priv, lost in rows:
        print(f"{name:<14} {red:<8} {ret:>8.1f} {restores:>8.1f} {hosts:>6.1f} {priv:>6.1f} {lost:>10.0%}")


if __name__ == "__main__":
    main()
