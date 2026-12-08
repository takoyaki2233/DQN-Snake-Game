"""Train Stable-Baselines3 DQN on Snake, plot scores, and showcase the model."""

from contextlib import closing
import csv
import os
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
import torch

from game import SnakeGame
from plot import plot_curves


WIDTH, HEIGHT = 5, 5
TIME_OUT = 50
REWARDS = {"move": -0.01, "food": 10.0, "death": -10.0, "win": 20.0}
SEED = 42
TRAIN_STEPS = 10000
EPISODE_CSV = Path("DQN_episodes.csv")
MODEL_PATH = Path("DQN.zip")
PLOT_PATH = Path("DQN.png")
DQN_PARAMS = {
    "learning_rate": 0.001,
    "buffer_size": 20_000,
    "learning_starts": 128,
    "batch_size": 64,
    "gamma": 0.99,
    "train_freq": 1,
    "gradient_steps": 1,
    "target_update_interval": 250,
    "exploration_fraction": 0.5,
    "exploration_final_eps": 0.05,
    "policy_kwargs": {"net_arch": [128, 128]},
    "device": "cpu",
}


class SnakeObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.width = env.width
        self.area = env.width * env.height
        self.observation_space = gym.spaces.Box(-1, 1, (2 * self.area + 2,), dtype=np.float32)

    def observation(self, obs):
        """Flatten two grids (ordered body and food), plus the direction.

        >>> env = SnakeObservation(SnakeGame(2, 2))
        >>> raw = dict(snake=np.array([1, 0, 0, 0, -1, -1, -1, -1]),
        ...            food=np.array([1, 1]), direction=np.array([1, 0]))
        >>> env.observation(raw).tolist()
        [0.25, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]
        """
        state = np.zeros(self.observation_space.shape, dtype=np.float32)
        snake = obs["snake"].reshape(-1, 2)
        x, y = snake[snake[:, 0] >= 0].T
        state[y * self.width + x] = np.arange(len(x), 0, -1) / self.area
        food_x, food_y = obs["food"]
        if food_x >= 0:
            state[self.area + food_y * self.width + food_x] = 1.0
        state[-2:] = obs["direction"]
        return state


def make_env(render_mode=None):
    return SnakeObservation(SnakeGame(WIDTH, HEIGHT, time_out=TIME_OUT,
                                      rewards=REWARDS, render_mode=render_mode))


def showcase(model):
    with closing(make_env("human")) as env:
        obs, _ = env.reset()
        while not env.unwrapped.window_closed:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action.item())
            if (terminated or truncated) and not env.unwrapped.window_closed:
                obs, _ = env.reset()


class EpisodeScores(BaseCallback):
    """Collect scores from completed training episodes.

    >>> callback = EpisodeScores()
    >>> callback.num_timesteps = 5
    >>> callback.locals = {"dones": [False, True], "infos": [{"score": 2}, {"score": 3}]}
    >>> callback._on_step()
    True
    >>> callback.scores
    [(5, 3)]
    """

    def __init__(self):
        super().__init__()
        self.scores = []

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.scores.append((self.num_timesteps, info["score"]))
        return True

    def _on_training_end(self):
        print(f"Completed episodes: {len(self.scores)}")
        with EPISODE_CSV.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("episode", "training_steps", "score"))
            for episode, (step, score) in enumerate(self.scores, start=1):
                writer.writerow((episode, step, score))
                print(f"Episode {episode}: {score}")
        print(f"Saved: {EPISODE_CSV}")


def main():
    if TRAIN_STEPS < 1:
        raise SystemExit("TRAIN_STEPS must be positive")

    torch.set_num_threads(1)
    with closing(make_env()) as env:
        model = DQN("MlpPolicy", env, seed=SEED, **DQN_PARAMS)
        model.learn(total_timesteps=TRAIN_STEPS, callback=EpisodeScores())
        model.save(MODEL_PATH)
        print(f"Saved: {MODEL_PATH}")

    plot_curves([EPISODE_CSV], PLOT_PATH)
    print(f"Saved: {PLOT_PATH}")
    if sys.platform == "win32":
        try:
            os.startfile(PLOT_PATH.resolve())
        except OSError as error:
            print(f"Could not open {PLOT_PATH}: {error}", file=sys.stderr)
    showcase(model)


if __name__ == "__main__":
    if sys.argv[1:]:
        raise SystemExit("Usage: python dqn.py")
    main()
