"""Reevaluate one saved policy on the 20 test games."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
import torch

from .environment import create_games
from .models import ActorCritic
from .ppo import evaluate
from .representations import MiniLMEncoder, TfidfEncoder


def replay(setup, seed):
    root = Path("results")
    run = root / "runs" / setup / f"seed_{seed}"
    checkpoint = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    if setup == "minilm":
        encoder = MiniLMEncoder()
    else:
        encoder = TfidfEncoder()
        encoder.vectorizer = joblib.load(root / "encoders" / f"{setup}.joblib")
        encoder.dim = len(encoder.vectorizer.get_feature_names_out())
    assert encoder.dim == checkpoint["encoder_dim"]
    model = ActorCritic(encoder.dim, checkpoint["config"]["hidden"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    torch.set_num_threads(1)
    games = create_games(range(100, 120), "test")
    actual = evaluate(model, encoder, games, seed=2026, max_steps=checkpoint["config"]["max_steps"])
    saved = pd.read_csv(run / "test_episodes.csv")
    pd.testing.assert_frame_equal(actual, saved)
    print(f"{setup}, seed {seed}: {actual.won.sum()} из {len(actual)} побед. Все эпизоды совпали.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setup", choices=("tfidf_words", "tfidf_bigrams", "minilm"))
    parser.add_argument("--seed", type=int, choices=(11, 22, 33), default=11)
    args = parser.parse_args()
    replay(args.setup, args.seed)
