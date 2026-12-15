"""Train Stable-Baselines3 DQN on Snake, plot scores, and showcase the model."""

import csv
from pathlib import Path
import subprocess
import sys

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
import torch

from game import SnakeGame


WIDTH, HEIGHT = 5, 5
TIME_OUT = 50
REWARDS = {"move": -0.4, "food": 20.0, "death": -10.0, "win": 100.0}
SEED = 67
TRAIN_STEPS = 240_0000
EPISODE_CSV = Path("DQN_episodes.csv")
MODEL_PATH = Path("DQN.zip")
DQN_PARAMS = {
    "learning_rate": 0.001,
    "buffer_size": 20_000,
    "learning_starts": 128,
    "batch_size": 64,
    "gamma": 0.99,
    "train_freq": 2,
    "gradient_steps": 1,
    "target_update_interval": 250,
    "exploration_fraction": 50_000 / TRAIN_STEPS,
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

        >>> env = SnakeObservation(SnakeGame(2, 2, render_mode=None,
        ...                                  time_out=TIME_OUT, rewards=REWARDS))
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


def make_env(render_mode):
    return SnakeObservation(SnakeGame(WIDTH, HEIGHT, render_mode=render_mode,
                                      time_out=TIME_OUT, rewards=REWARDS))


def showcase(model):
    import pygame

    clock = pygame.time.Clock()
    with make_env("human") as env:
        obs, _ = env.reset()
        while not env.unwrapped.window_closed:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action.item())
            clock.tick(15)
            if (terminated or truncated) and not env.unwrapped.window_closed:
                obs, _ = env.reset()


class EpisodeScores(BaseCallback):
    """Print and collect scores from completed training episodes.

    >>> callback = EpisodeScores()
    >>> callback.num_timesteps = 5
    >>> callback.locals = {"dones": [False, True], "infos": [{"score": 2}, {"score": 3}]}
    >>> callback._on_step()
    Episode 1: 3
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
                score = info["score"]
                self.scores.append((self.num_timesteps, score))
                #print(f"Episode {len(self.scores)}: {score}", flush=True)
        return True

    def _on_training_end(self):
        print(f"Completed episodes: {len(self.scores)}")
        with EPISODE_CSV.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("episode", "training_steps", "score"))
            for episode, (step, score) in enumerate(self.scores, start=1):
                writer.writerow((episode, step, score))
        print(f"Saved: {EPISODE_CSV}")


def main():
    torch.set_num_threads(1)
    with make_env(render_mode=None) as env:
        model = DQN("MlpPolicy", env, seed=SEED, **DQN_PARAMS)
        model.learn(total_timesteps=TRAIN_STEPS, callback=EpisodeScores())
        model.save(MODEL_PATH)
        print(f"Saved: {MODEL_PATH}")

    plot_process = subprocess.Popen([sys.executable, Path(__file__).with_name("plot.py"), EPISODE_CSV])
    showcase(model)
    plot_process.wait()


if __name__ == "__main__":
    if sys.argv[1:]:
        raise SystemExit("Usage: python dqn.py")
    main()
