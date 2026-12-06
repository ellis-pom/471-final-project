"""Tests for the experiment scripts in scripts/ (multi-seed, tuning, generalisation, metrics).

The scripts are not part of the package, so they are loaded from their file paths.
Tests marked slow run the real simulator with a handful of short episodes.
"""
import argparse
import importlib.util
import os

import numpy as np
import pytest

from cyberq import config
from cyberq.baselines import SleepAgent
from cyberq.q_agent import QLearningAgent

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "scripts")


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generalize = load_script("generalize")
metrics = load_script("metrics")
tune = load_script("tune")


def test_seeds_are_kept_apart():
    """Correctness property: tuning is scored on a different seed from the reported
    results, and neither collides with the training seeds (0-9) the scripts use."""
    assert tune.TUNE_SEED != config.EVAL_SEED
    assert min(tune.TUNE_SEED, config.EVAL_SEED) > 9


def test_unvisited_counter_counts_only_never_visited_states():
    """Correctness property: the 'unvisited share' in generalization.csv counts a step
    only when the agent never updated that state in training, and the wrapper does
    not change the action (it is still the greedy argmax)."""
    agent = QLearningAgent(18, 11)
    agent.q[3, 7] = 1.0
    agent.visits[3, 7] = 5           # state 3 visited; every other state never visited
    policy = generalize.CountUnvisited(agent)
    actions = [policy.select_action(s) for s in (3, 3, 12, 0)]
    assert actions == [7, 7, 0, 0]   # argmax; unvisited all-zero rows give Sleep (D9)
    assert (policy.steps, policy.unvisited) == (4, 2)


@pytest.mark.slow
def test_untrained_agent_scores_exactly_like_sleep(tmp_path):
    """Correctness property: metrics.py evaluates a saved Q-table under the same
    conditions as the baselines. An all-zero table always picks Sleep (D9), so it
    must reproduce the Sleep baseline's metrics exactly."""
    QLearningAgent(18, 11).save(str(tmp_path))
    _, _, q_values = metrics.measure(("Q (bline)", str(tmp_path), "bline", 10))
    _, _, sleep_values = metrics.measure(("Sleep", None, "bline", 10))
    assert q_values == sleep_values
    assert sleep_values[metrics.KEYS.index("restores")] == 0


@pytest.mark.slow
def test_tuning_run_is_reproducible(tmp_path):
    """Correctness property: one tuning job (train, then score on the tuning seed)
    gives the same score when repeated, so tuning.csv can be regenerated exactly."""
    job = (0.1, 0.05, 3, 0, str(tmp_path))
    assert tune.run(job) == tune.run(job)


@pytest.mark.slow
def test_generalization_rows_are_well_formed(tmp_path):
    """Correctness property: one generalisation job trains on one attacker and evaluates
    against both, with returns <= 0 and rates between 0 and 1. Episode length is passed
    through to training (the saved metadata records it)."""
    args = argparse.Namespace(episodes=3, steps=12, alpha=0.1, eps_end=0.05, out=str(tmp_path))
    rows = generalize.run_seed(("bline", 0, args))
    assert [r[2] for r in rows] == ["bline", "meander"]
    for agent, seed, _, ret, lost, unvisited in rows:
        assert (agent, seed) == ("Q (bline)", 0)
        assert ret <= 0 and 0 <= lost <= 1 and 0 <= unvisited <= 1
    assert QLearningAgent.load(str(tmp_path / "bline_seed_0")).meta["max_steps"] == 12


def test_sleep_baseline_is_the_untrained_default():
    """Correctness property: SleepAgent picks action 0, the same action an unvisited
    Q-row falls back to, which is what makes the Sleep comparison above meaningful."""
    assert all(SleepAgent().select_action(s) == int(np.argmax(np.zeros(11))) for s in range(18))
