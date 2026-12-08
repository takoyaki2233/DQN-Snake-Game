"""Gymnasium Snake environment with optional Pygame rendering."""

from operator import index

import gymnasium as gym
from gymnasium import spaces
from gymnasium.error import ResetNeeded
import numpy as np

STRAIGHT, TURN_RIGHT, TURN_LEFT = 0, 1, 2


class SnakeGame(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 15}
    DEFAULT_REWARDS = {"move": -0.01, "food": 10.0, "death": -10.0, "win": 20.0}

    def __init__(self, width=5, height=5, *, render_mode=None, fps=15,
                 time_out=None, rewards=None):
        width, height = index(width), index(height)
        if width < 1 or height < 1:
            raise ValueError("board dimensions must be positive")
        if time_out is not None:
            time_out = index(time_out)
            if time_out < 1:
                raise ValueError("time_out must be positive")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render mode: {render_mode!r}")
        if fps <= 0:
            raise ValueError("fps must be positive")

        self.width, self.height = width, height
        self.render_mode, self.fps = render_mode, fps
        self.metadata = {**self.metadata, "render_fps": fps}
        self.time_out = time_out
        self.rewards = self.DEFAULT_REWARDS.copy()
        if rewards is not None:
            self.rewards.update(rewards)

        last_cell = np.array([width - 1, height - 1], dtype=np.int32)
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Dict({
            "snake": spaces.Box(-1, np.tile(last_cell, width * height), dtype=np.int32),
            "food": spaces.Box(-1, last_cell, dtype=np.int32),
            "direction": spaces.Box(-1, 1, shape=(2,), dtype=np.int8),
            "steps_since_food": spaces.Box(0, np.iinfo(np.int32).max,
                                           shape=(1,), dtype=np.int32),
        })
        self._renderer = None
        self._needs_reset = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.snake = [(0, 0)]
        self.direction = (1, 0)
        self.steps = 0
        self.steps_since_food = 0
        self.food = self.spawn_food()
        self.game_over = self.food is None
        self.is_timed_out = False
        self.reason = "win" if self.game_over else None
        self._needs_reset = False
        self.render()
        return self._observation(), self._info()

    def _observation(self):
        snake = np.full((self.width * self.height, 2), -1, dtype=np.int32)
        snake[:len(self.snake)] = self.snake
        return {
            "snake": snake.ravel(),
            "food": np.array(self.food if self.food is not None else (-1, -1), dtype=np.int32),
            "direction": np.array(self.direction, dtype=np.int8),
            "steps_since_food": np.array([self.steps_since_food], dtype=np.int32),
        }

    def _info(self, ate_food=False):
        return {"score": len(self.snake) - 1, "ate_food": ate_food,
                "reason": self.reason}

    def spawn_food(self):
        body = set(self.snake)
        legal = [(x, y) for x in range(self.width)
                 for y in range(self.height) if (x, y) not in body]
        return legal[self.np_random.integers(len(legal))] if legal else None

    def in_bound(self, pos):
        x, y = pos
        return 0 <= x < self.width and 0 <= y < self.height

    def step(self, action):
        if self._needs_reset:
            raise ResetNeeded("call reset() before stepping a new episode")
        if not self.action_space.contains(action):
            raise ValueError(f"invalid Snake action: {action!r}")

        self.steps += 1
        # On a 1x1 board, report the win on the first step.
        event, ate_food = ("win", False) if self.game_over else self._move(action)
        self._needs_reset = self.game_over or self.is_timed_out
        self.render()
        return (self._observation(), float(self.rewards[event]), self.game_over,
                self.is_timed_out, self._info(ate_food))

    def _move(self, action):
        dx, dy = self.direction
        if action == TURN_RIGHT:
            dx, dy = -dy, dx
        elif action == TURN_LEFT:
            dx, dy = dy, -dx
        x, y = self.snake[0]
        head = (x + dx, y + dy)
        ate_food = head == self.food
        body = self.snake if ate_food else self.snake[:-1]
        self.steps_since_food += 1

        if not self.in_bound(head) or head in body:
            self.game_over = True
            self.reason = "death"
            return "death", False

        self.direction = (dx, dy)
        self.snake.insert(0, head)
        if ate_food:
            self.steps_since_food = 0
            self.food = self.spawn_food()
            self.game_over = self.food is None
            self.reason = "win" if self.game_over else None
            return ("win" if self.game_over else "food"), True

        self.snake.pop()
        if self.time_out is not None and self.steps_since_food >= self.time_out:
            self.is_timed_out = True
            self.reason = "time_out"
        return "move", False

    @property
    def window_closed(self):
        return self._renderer is not None and not self._renderer.running

    def render(self):
        """In human mode, reset and step also render the current board."""
        if self.render_mode is None:
            return
        if self._renderer is None:
            from play import Renderer
            self._renderer = Renderer(self)
        self._renderer.render(self)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
