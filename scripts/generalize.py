"""Does a policy trained against one red agent hold up against the other?

    python scripts/generalize.py --seeds 10 --episodes 500 --alpha 0.1 --eps-end 0.05

Trains --seeds agents on each red agent, evaluates every greedy policy against
both, and writes generalization.csv to --out. "unvisited" is the share of
evaluation steps spent in a state the agent never updated in training, where it
can only fall back to the default action (DECISIONS D9).
"""
import argparse
import contextlib
import csv
import io
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cyberq import config
from cyberq.baselines import RandomAgent, RestoreOnlyAgent, SleepAgent
from cyberq.env_wrapper import AbstractDefenderEnv
from cyberq.evaluate import GreedyQ, run_episode
from cyberq.train import parse_args as train_args, train

REDS = ["bline", "meander"]


class CountUnvisited:
    """Wraps a greedy Q policy and counts steps in never-visited states."""
    name = "Q-agent"

    def __init__(self, agent):
        self.policy = GreedyQ(agent)
        self.seen = agent.visits.sum(axis=1) > 0
        self.steps = self.unvisited = 0

    def select_action(self, state):
        self.steps += 1
        self.unvisited += not self.seen[state]
        return self.policy.select_action(state)


def evaluate_policy(policy, red, steps=config.MAX_STEPS):
    env = AbstractDefenderEnv(red=red, max_steps=steps, seed=config.EVAL_SEED)
    res = [run_episode(env, policy) for _ in range(config.EVAL_EPISODES)]
    return (float(np.mean([r["return"] for r in res])),
            float(np.mean([r["opserver_lost"] for r in res])))


def run_seed(job):
    train_red, seed, args = job
    with contextlib.redirect_stdout(io.StringIO()):
        agent = train(train_args([
            "--red", train_red, "--seed", str(seed), "--episodes", str(args.episodes), "--steps", str(args.steps),
            "--alpha", str(args.alpha), "--eps-end", str(args.eps_end),
            "--out", os.path.join(args.out, f"{train_red}_seed_{seed}")]))
    rows = []
    for eval_red in REDS:
        policy = CountUnvisited(agent)
        ret, lost = evaluate_policy(policy, eval_red, args.steps)
        rows.append((f"Q ({train_red})", seed, eval_red, ret, lost, policy.unvisited / policy.steps))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--episodes", type=int, default=config.TRAIN_EPISODES)
    p.add_argument("--steps", type=int, default=config.MAX_STEPS, help="episode length (train and eval)")
    p.add_argument("--alpha", type=float, default=config.ALPHA)
    p.add_argument("--eps-end", type=float, default=config.EPS_END)
    p.add_argument("--out", default="results/generalization")
    args = p.parse_args()
    assert args.seeds <= config.EVAL_SEED, "training seeds must not include the evaluation seed"
    os.makedirs(args.out, exist_ok=True)

    with ProcessPoolExecutor() as pool:
        rows = [row for result in pool.map(run_seed, [(r, s, args) for r in REDS for s in range(args.seeds)])
                for row in result]
    for eval_red in REDS:
        for base in (RandomAgent(seed=config.EVAL_SEED), SleepAgent(), RestoreOnlyAgent()):
            rows.append((base.name, "", eval_red, *evaluate_policy(base, eval_red, args.steps), ""))

    with open(os.path.join(args.out, "generalization.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "train_seed", "eval_red", "mean_return", "opserver_lost_rate", "unvisited_share"])
        w.writerows(rows)

    print(f"{'agent':<14} {'eval vs':<8} {'median':>8} {'mean':>8} {'worst':>8} {'OpSrv lost':>10} {'unvisited':>9}")
    for agent, eval_red in dict.fromkeys((r[0], r[2]) for r in rows):
        group = [r for r in rows if (r[0], r[2]) == (agent, eval_red)]
        ret = np.array([r[3] for r in group])
        unvisited = f"{np.mean([r[5] for r in group]):.0%}" if agent.startswith("Q") else "-"
        print(f"{agent:<14} {eval_red:<8} {np.median(ret):>8.1f} {ret.mean():>8.1f} {ret.min():>8.1f} "
              f"{np.mean([r[4] for r in group]):>10.0%} {unvisited:>9}")


if __name__ == "__main__":
    main()
