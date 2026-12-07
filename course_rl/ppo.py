from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
import json
import random

import numpy as np
import pandas as pd
import torch

from .environment import make_env, state_parts
from .models import ActorCritic, batch_inputs


@dataclass
class PPOConfig:
    total_steps: int = 16384
    rollout_steps: int = 256
    batch_size: int = 64
    epochs: int = 4
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.02
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 64
    max_steps: int = 30


def encode_observation(encoder, info):
    state = encoder.vectors(state_parts(info)).reshape(-1) / np.sqrt(3)
    commands = info["admissible_commands"]
    return state, encoder.vectors(commands), commands


def compute_gae(rewards, values, next_values, dones, gamma, gae_lambda):
    advantages = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for i in reversed(range(len(rewards))):
        delta = rewards[i] + gamma * next_values[i] - values[i]
        running = delta + gamma * gae_lambda * (1 - dones[i]) * running
        advantages[i] = running
    return advantages, advantages + np.asarray(values, dtype=np.float32)


def write_progress(path, **values):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(values, indent=2), encoding="utf-8")
    temporary.replace(path)


def train_ppo(name, encoder, gamefiles, seed, config, output_dir="run/results/runs"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    run_dir = Path(output_dir) / name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    model = ActorCritic(encoder.dim, config.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    env = make_env(gamefiles, seed=seed, max_steps=config.max_steps)
    episodes, history = [], []
    global_step, episode_steps, previous_score = 0, 0, 0
    started = perf_counter()
    _, info = env.reset()
    progress_path = run_dir / "progress.json"
    first_step_ok = first_update_ok = False

    try:
        while global_step < config.total_steps:
            states, candidates, choices, old_logs = [], [], [], []
            rewards, values, next_values, dones = [], [], [], []
            length = min(config.rollout_steps, config.total_steps - global_step)
            for _ in range(length):
                state, actions, commands = encode_observation(encoder, info)
                with torch.no_grad():
                    distribution, value = model(*batch_inputs([state], [actions]))
                    choice = distribution.sample()
                    log_prob = distribution.log_prob(choice).item()
                _, score, done, next_info = env.step(commands[choice.item()])
                reward = float(score - previous_score)
                terminal = next_info["won"] or next_info["lost"]
                with torch.no_grad():
                    next_state = encoder.vectors(state_parts(next_info)).reshape(-1) / np.sqrt(3)
                    next_value = 0.0 if terminal else model.value(next_state).item()
                states.append(state)
                candidates.append(actions)
                choices.append(choice.item())
                old_logs.append(log_prob)
                rewards.append(reward)
                values.append(value.item())
                next_values.append(next_value)
                dones.append(done)
                global_step += 1
                episode_steps += 1
                info, previous_score = next_info, score

                if global_step == 1:
                    assert np.isfinite([log_prob, value.item(), reward]).all()
                    first_step_ok = True
                    write_progress(progress_path, setup=name, seed=seed, step=1,
                                   status="first_step_ok", elapsed_s=perf_counter() - started)
                    print(f"{name}, seed={seed}: step=1 OK, reward={reward:.0f}", flush=True)
                if done:
                    episodes.append({
                        "step": global_step, "won": bool(info["won"]),
                        "score": float(score), "length": episode_steps,
                    })
                    _, info = env.reset()
                    episode_steps, previous_score = 0, 0

            advantages, returns = compute_gae(
                rewards, values, next_values, dones, config.gamma, config.gae_lambda,
            )
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            losses = []
            for _ in range(config.epochs):
                for indices in np.array_split(np.random.permutation(length),
                                              max(1, int(np.ceil(length / config.batch_size)))):
                    inputs = batch_inputs([states[i] for i in indices],
                                          [candidates[i] for i in indices])
                    distribution, predicted = model(*inputs)
                    selected = torch.as_tensor(np.asarray(choices)[indices], dtype=torch.long)
                    log_prob = distribution.log_prob(selected)
                    log_ratio = log_prob - torch.as_tensor(np.asarray(old_logs)[indices], dtype=torch.float32)
                    if not first_update_ok:
                        assert torch.allclose(log_ratio, torch.zeros_like(log_ratio), atol=1e-4)
                    ratio = log_ratio.exp()
                    advantage = torch.as_tensor(advantages[indices])
                    target = torch.as_tensor(returns[indices])
                    clipped = ratio.clamp(1 - config.clip, 1 + config.clip)
                    actor_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
                    value_loss = (predicted - target).square().mean()
                    entropy = distribution.entropy().mean()
                    loss = actor_loss + config.value_coef * value_loss - config.entropy_coef * entropy
                    assert torch.isfinite(loss), "Некорректный PPO loss"
                    before = model.actor[-1].weight.detach().clone() if not first_update_ok else None
                    optimizer.zero_grad()
                    loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                    assert torch.isfinite(grad_norm), "Некорректный градиент"
                    optimizer.step()
                    if not first_update_ok:
                        assert not torch.equal(before, model.actor[-1].weight)
                        first_update_ok = True
                    losses.append([actor_loss.item(), value_loss.item(), entropy.item()])

            elapsed = perf_counter() - started
            means = np.mean(losses, axis=0)
            recent = episodes[-100:]
            history.append({
                "step": global_step, "elapsed_s": elapsed,
                "success_rate": np.mean([e["won"] for e in recent]) if recent else 0.0,
                "mean_score": np.mean([e["score"] for e in recent]) if recent else 0.0,
                "actor_loss": means[0], "value_loss": means[1], "entropy": means[2],
            })
            remaining = elapsed / global_step * (config.total_steps - global_step)
            write_progress(progress_path, setup=name, seed=seed, step=global_step,
                           total_steps=config.total_steps, status="training",
                           elapsed_s=elapsed, estimated_remaining_s=remaining,
                           first_step_ok=first_step_ok, first_update_ok=first_update_ok)
            if len(history) == 1 or global_step % 8192 == 0:
                print(f"{name}, seed={seed}: {global_step}/{config.total_steps}, "
                      f"win100={history[-1]['success_rate']:.2f}, ETA={remaining:.0f}s", flush=True)
    finally:
        env.close()

    elapsed = perf_counter() - started
    metadata = {
        "setup": name, "seed": seed, "config": asdict(config), "encoder_dim": encoder.dim,
        "train_seconds": elapsed, "steps_per_second": config.total_steps / elapsed,
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "first_step_ok": first_step_ok, "first_update_ok": first_update_ok,
    }
    torch.save({"state_dict": model.state_dict(), **metadata}, run_dir / "model.pt")
    pd.DataFrame(history).to_csv(run_dir / "learning_curve.csv", index=False)
    pd.DataFrame(episodes).to_csv(run_dir / "training_episodes.csv", index=False)
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_progress(progress_path, **metadata, step=global_step, status="complete")
    print(f"{name}, seed={seed}: complete, {elapsed:.1f}s", flush=True)
    return model, metadata


def evaluate(model, encoder, gamefiles, seed, repeats=1, deterministic=True, max_steps=30):
    rows = []
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(seed)
        for gamefile in gamefiles:
            env = make_env(gamefile, max_steps=max_steps)
            try:
                for episode in range(repeats):
                    _, info = env.reset()
                    score = 0
                    for step in range(1, max_steps + 1):
                        commands = info["admissible_commands"]
                        if model is None:
                            choice = rng.integers(len(commands))
                        else:
                            state, actions, commands = encode_observation(encoder, info)
                            distribution, _ = model(*batch_inputs([state], [actions]))
                            choice = (distribution.logits.argmax(-1) if deterministic
                                      else distribution.sample()).item()
                        _, score, done, info = env.step(commands[choice])
                        if done:
                            break
                    rows.append({
                        "game": Path(gamefile).stem, "episode": episode,
                        "won": bool(info["won"]), "score": float(score),
                        "normalized_score": float(score) / max(info["max_score"], 1),
                        "steps": step,
                    })
            finally:
                env.close()
    return pd.DataFrame(rows)


def run_setup(name, encoder, train_files, test_files, seeds, config):
    rows = []
    for seed in seeds:
        model, metadata = train_ppo(name, encoder, train_files, seed, config)
        for split, files, repeats, deterministic in [
            ("train", train_files, 1, True),
            ("test", test_files, 1, True),
            ("test_sampled", test_files, 5, False),
        ]:
            episodes = evaluate(model, encoder, files, seed=2026,
                                repeats=repeats, deterministic=deterministic,
                                max_steps=config.max_steps)
            episodes.to_csv(Path("run/results/runs") / name / f"seed_{seed}" / f"{split}_episodes.csv", index=False)
            rows.append({
                "setup": name, "seed": seed, "split": split,
                "win_rate": episodes.won.mean(), "score": episodes.normalized_score.mean(),
                "steps": episodes.steps.mean(),
                "success_steps": episodes.loc[episodes.won, "steps"].mean(),
                **{key: metadata[key] for key in ("train_seconds", "steps_per_second", "trainable_parameters")},
            })
    result = pd.DataFrame(rows)
    result.to_csv(Path("run/results/runs") / name / "results.csv", index=False)
    return result
