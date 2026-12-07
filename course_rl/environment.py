from pathlib import Path
import random

import numpy as np
import textworld
import textworld.gym
from textworld.envs.wrappers import Filter, Limit
from textworld.gym.envs.utils import shuffled_cycle


STATE_FIELDS = ("objective", "description", "inventory")


def create_games(seeds, split):
    files = []
    for seed in seeds:
        options = textworld.GameOptions()
        options.seeds = seed
        options.nb_rooms = 3
        options.nb_objects = 5
        options.quest_length = 3
        options.path = str(Path("games") / f"{split}_{seed}.z8")
        gamefile, _ = textworld.make(options)
        files.append(gamefile)
    return files


class TextWorldPool:
    def __init__(self, gamefiles, infos, seed, max_steps):
        rng = np.random.RandomState(seed)
        files = list(gamefiles)
        rng.shuffle(files)
        self.games = shuffled_cycle(files, rng=rng)
        self.infos, self.max_steps = infos, max_steps
        self.loaded = {}
        self.active = None

    def reset(self):
        gamefile = next(self.games)
        if gamefile not in self.loaded:
            env = textworld.start(gamefile, request_infos=self.infos)
            self.loaded[gamefile] = Filter(Limit(env, max_episode_steps=self.max_steps))
        self.active = self.loaded[gamefile]
        return self.active.reset()

    def step(self, command):
        return self.active.step(command)

    def close(self):
        for env in self.loaded.values():
            env.close()


def make_env(gamefiles, seed=42, max_steps=30):
    if isinstance(gamefiles, (str, Path)):
        gamefiles = [str(gamefiles)]
    infos = textworld.EnvInfos(
        description=True, inventory=True, objective=True,
        admissible_commands=True, won=True, lost=True, max_score=True,
    )
    return TextWorldPool(gamefiles, infos, seed, max_steps)


def state_parts(info):
    return [info[key] for key in STATE_FIELDS]


def collect_corpus(gamefiles, episodes=5, seed=42, max_steps=30):
    rng = random.Random(seed)
    states, commands = [], []
    for gamefile in gamefiles:
        env = make_env(gamefile, max_steps=max_steps)
        try:
            for _ in range(episodes):
                _, info = env.reset()
                for step in range(max_steps + 1):
                    states.append(state_parts(info))
                    commands.extend(info["admissible_commands"])
                    if step == max_steps:
                        break
                    _, _, done, info = env.step(rng.choice(info["admissible_commands"]))
                    if done:
                        states.append(state_parts(info))
                        break
        finally:
            env.close()
    texts = [text for state in states for text in state] + commands
    return {"states": states, "commands": commands, "texts": texts}
