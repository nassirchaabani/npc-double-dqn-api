import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .compare_baselines import (
    evaluate_policy,
    greedy_model_policy,
    random_policy,
    shortest_path_policy,
)
from .train import train

# spaced by 2,000 so that runs never share a training episode,
# and none of them uses the evaluation seeds (10,000 to 10,499)
SEEDS = [0, 2000, 4000, 6000, 8000, 12000, 14000, 16000, 18000, 20000]
METRICS = ["success_rate", "collision_rate", "timeout_rate", "mean_reward"]


def run(job):
    algorithm, seed, episodes = job
    torch.set_num_threads(1)
    path = train(episodes, seed=seed, output=f"artifacts/seeds/{algorithm}_{seed}.pt", algorithm=algorithm)
    return algorithm, {"seed": seed, **evaluate_policy(greedy_model_policy(path), 500)}


def summarize(runs):
    summary = {}
    for metric in METRICS:
        values = np.array([r[metric] for r in runs])
        summary[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--output", default="artifacts/multi_seed_results.json")
    args = parser.parse_args()

    runs = {"dqn": [], "double_dqn": []}
    jobs = [(algorithm, seed, 2000) for seed in SEEDS for algorithm in runs]
    with ProcessPoolExecutor(args.jobs) as pool:
        for algorithm, result in pool.map(run, jobs):
            runs[algorithm].append(result)

    gaps = [b["success_rate"] - a["success_rate"] for a, b in zip(runs["dqn"], runs["double_dqn"])]
    results = {
        "random": evaluate_policy(random_policy(), 500),
        "shortest_path": evaluate_policy(shortest_path_policy, 500),
        "summary": {name: summarize(r) for name, r in runs.items()},
        "double_dqn_minus_dqn": {"mean": float(np.mean(gaps)), "std": float(np.std(gaps, ddof=1))},
        "runs": runs,
    }
    Path(args.output).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "runs"}, indent=2))
