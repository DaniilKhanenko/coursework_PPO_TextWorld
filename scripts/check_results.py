"""Recompute the reported metrics from the episode logs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


SETUPS = ("tfidf_words", "tfidf_bigrams", "minilm")
SEEDS = (11, 22, 33)
GAME_IDS = {"train": range(42, 54), "test": range(100, 120)}
SPLITS = {"train": ("train", 1), "test": ("test", 1), "test_sampled": ("test", 5)}


def read_episodes(path, games, repeats):
    episodes = pd.read_csv(path)
    expected = {(f"{games}_{i}", j) for i in GAME_IDS[games] for j in range(repeats)}
    keys = list(zip(episodes.game, episodes.episode))
    assert len(keys) == len(expected) and set(keys) == expected, path
    assert episodes.steps.between(1, 30).all(), path
    np.testing.assert_array_equal(episodes.won, episodes.normalized_score)
    return episodes


def check(root):
    by_seed = pd.read_csv(root / "ppo_results.csv").set_index(["setup", "seed", "split"])
    comparison = pd.read_csv(root / "comparison.csv").set_index("setup")
    assert len(by_seed) == len(SETUPS) * len(SEEDS) * len(SPLITS)
    print("Представление        выборка, %     жадно, %")
    for setup in SETUPS:
        sampled, greedy = [], []
        for seed in SEEDS:
            run = root / "runs" / setup / f"seed_{seed}"
            progress = json.loads((run / "progress.json").read_text())
            assert progress["status"] == "complete" and progress["step"] == 16384, run
            assert progress["first_step_ok"] and progress["first_update_ok"], run
            curve = pd.read_csv(run / "learning_curve.csv")
            np.testing.assert_array_equal(curve.step, np.arange(256, 16385, 256))
            assert np.isfinite(curve.to_numpy()).all(), run
            for split, (games, repeats) in SPLITS.items():
                episodes = read_episodes(run / f"{split}_episodes.csv", games, repeats)
                row = by_seed.loc[(setup, seed, split)]
                np.testing.assert_allclose(
                    [episodes.won.mean(), episodes.normalized_score.mean(), episodes.steps.mean()],
                    [row.win_rate, row.score, row.steps],
                )
                if split == "test_sampled":
                    sampled.append(episodes.won.mean())
                if split == "test":
                    greedy.append(episodes.won.mean())
        row = comparison.loc[setup]
        np.testing.assert_allclose(
            [np.mean(sampled), np.std(sampled, ddof=1), np.mean(greedy)],
            [row.sampled_win_rate, row.sampled_sd, row.greedy_win_rate],
        )
        print(f"{setup:18} {100*np.mean(sampled):5.1f} ± {100*np.std(sampled, ddof=1):.1f} {100*np.mean(greedy):10.1f}")
    baseline = read_episodes(root / "random_test_episodes.csv", "test", 5)
    print(f"Случайная политика: {100*baseline.won.mean():.1f}% побед")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("results"))
    check(parser.parse_args().directory)
