"""Train several seeds, evaluate each greedy policy, and plot the spread.

    python scripts/multiseed.py --seeds 10 --episodes 500 --out results/multiseed_bline

Why: one seed says little here (checkpoint returns ranged -61 to -17 over 3 seeds).
Outputs in --out: seed_N/ (normal train.py files), summary.csv, convergence.png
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


def evaluate_policy(policy, red):
    # Same protocol as evaluate.py (DECISIONS D10): fresh env, held-out seed.
    env = AbstractDefenderEnv(red=red, max_steps=config.MAX_STEPS, seed=config.EVAL_SEED)
    res = [run_episode(env, policy) for _ in range(config.EVAL_EPISODES)]
    return np.mean([r["return"] for r in res]), np.mean([r["opserver_lost"] for r in res])


def run_seed(job):
    seed, episodes, red, out = job
    run_dir = os.path.join(out, f"seed_{seed}")
    with contextlib.redirect_stdout(io.StringIO()):  # parallel logs would interleave
        agent = train(train_args(["--episodes", str(episodes), "--red", red,
                                  "--seed", str(seed), "--out", run_dir]))
    with open(os.path.join(run_dir, "train_log.csv")) as f:
        returns = [float(row["return"]) for row in csv.DictReader(f)]
    return seed, returns, evaluate_policy(GreedyQ(agent), red)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=10, help="train seeds 0..N-1")
    p.add_argument("--episodes", type=int, default=config.TRAIN_EPISODES)
    p.add_argument("--red", default=config.RED, choices=["bline", "meander"])
    p.add_argument("--out", default="results/multiseed_bline")
    p.add_argument("--window", type=int, default=25, help="moving-average window for the plot")
    args = p.parse_args()
    assert args.seeds <= config.EVAL_SEED, "training seeds must not include the evaluation seed"
    os.makedirs(args.out, exist_ok=True)

    jobs = [(s, args.episodes, args.red, args.out) for s in range(args.seeds)]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(run_seed, jobs))

    rows = [(f"Q seed {s}", ret, lost) for s, _, (ret, lost) in results]
    baselines = {a.name: evaluate_policy(a, args.red)
                 for a in (RandomAgent(seed=config.EVAL_SEED), SleepAgent(), RestoreOnlyAgent())}
    rows += [(name, ret, lost) for name, (ret, lost) in baselines.items()]
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "mean_return", "opserver_lost_rate"])
        w.writerows((n, round(float(r), 2), round(float(l), 3)) for n, r, l in rows)
    for name, ret, lost in rows:
        print(f"{name:<12} {ret:>8.1f} {lost:>6.0%}")
    q = np.array([ret for _, _, (ret, _) in results])
    print(f"\nQ-agent across {args.seeds} seeds: mean {q.mean():.1f}, std {q.std():.1f}, "
          f"median {np.median(q):.1f}, best {q.max():.1f}, worst {q.min():.1f}")
    print(f"Seeds beating Random: {(q > baselines['Random'][0]).sum()}/{args.seeds}; "
          f"beating RestoreOnly: {(q > baselines['RestoreOnly'][0]).sum()}/{args.seeds}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w_ = min(args.window, args.episodes)
    curves = np.array([np.convolve(r, np.ones(w_) / w_, mode="valid") for _, r, _ in results])
    x = np.arange(w_, args.episodes + 1)
    mean, std = curves.mean(axis=0), curves.std(axis=0)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, curves.T, color="gray", alpha=0.25, linewidth=0.7)
    ax.fill_between(x, mean - std, mean + std, alpha=0.2, label="±1 std across seeds")
    ax.plot(x, mean, linewidth=2, label=f"mean of {args.seeds} seeds")
    for (name, (ret, _)), style in zip(baselines.items(), ["--", ":", "-."]):
        ax.axhline(ret, color="black", linestyle=style, linewidth=1, label=f"{name} (eval)")
    ax.set_xlabel("episode")
    ax.set_ylabel(f"return ({w_}-episode moving average)")
    ax.set_title(f"Training return vs {args.red} (includes exploration)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "convergence.png"), dpi=130)


if __name__ == "__main__":
    main()
