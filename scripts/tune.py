"""Grid-search alpha, final epsilon and episode count against B_line.

    python scripts/tune.py            # full grid, 240 runs, ~55 min on 28 threads

Scored on seed 200 so that the reporting seed (100) plays no part in choosing.
"""
import argparse
import contextlib
import csv
import io
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cyberq import config
from cyberq.env_wrapper import AbstractDefenderEnv
from cyberq.evaluate import GreedyQ, run_episode
from cyberq.train import parse_args as train_args, train

TUNE_SEED = 200


def run(job):
    alpha, eps_end, episodes, seed, out = job
    with contextlib.redirect_stdout(io.StringIO()):
        agent = train(train_args([
            "--alpha", str(alpha), "--eps-end", str(eps_end), "--episodes", str(episodes),
            "--seed", str(seed), "--out", os.path.join(out, "runs", f"{alpha}_{eps_end}_{episodes}_{seed}")]))
    env = AbstractDefenderEnv(red="bline", max_steps=config.MAX_STEPS, seed=TUNE_SEED)
    return np.mean([run_episode(env, GreedyQ(agent))["return"] for _ in range(config.EVAL_EPISODES)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2])
    p.add_argument("--eps-ends", type=float, nargs="+", default=[0.05, 0.15])
    p.add_argument("--episodes", type=int, nargs="+", default=[500, 2000, 5000])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--out", default="results/tuning")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    grid = list(itertools.product(args.alphas, args.eps_ends, args.episodes))
    with ProcessPoolExecutor() as pool:
        scores = list(pool.map(run, [(*g, s, args.out) for g in grid for s in range(args.seeds)]))
    rows = []
    for i, g in enumerate(grid):
        r = np.array(scores[args.seeds * i:args.seeds * (i + 1)])
        rows.append([*g, round(float(np.median(r)), 1), round(float(r.mean()), 1),
                     round(float(r.min()), 1), int((r > -20).sum()), args.seeds])
    header = ["alpha", "eps_end", "episodes", "median", "mean", "worst", "seeds_above_-20", "seeds"]
    with open(os.path.join(args.out, "tuning.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(*header)
    for row in rows:
        print(*row)


if __name__ == "__main__":
    main()
