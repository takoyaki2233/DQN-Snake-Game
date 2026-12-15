"""Gymnasium Snake environment with optional Pygame rendering."""

import gymnasium as gym
from gymnasium import spaces
from gymnasium.error import ResetNeeded
import numpy as np

STRAIGHT, TURN_RIGHT, TURN_LEFT = 0, 1, 2


class SnakeGame(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, width, height, *, render_mode, time_out, rewards):
        self.width, self.height = width, height
        self.render_mode = render_mode
        self.time_out = time_out
        self.rewards = rewards.copy()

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
        self.reason = "win" if self.food is None else None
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

    @property
    def game_over(self):
        return self.reason in ("death", "win")

    @property
    def is_timed_out(self):
        return self.reason == "time_out"

    def step(self, action):
        if self._needs_reset:
            raise ResetNeeded("call reset() before stepping a new episode")
        self.steps += 1
        event, ate_food = self._move(action)
        self._needs_reset = self.reason is not None
        self.render()
        return (self._observation(), float(self.rewards[event]), self.game_over,
                self.is_timed_out, self._info(ate_food))

    def _move(self, action):
        if self.food is None:  # A 1x1 board starts full.
            return "win", False

        dx, dy = self.direction
        dx, dy = {
            STRAIGHT: (dx, dy),
            TURN_RIGHT: (-dy, dx),
            TURN_LEFT: (dy, -dx),
        }[action]
        x, y = self.snake[0]
        x, y = x + dx, y + dy
        head = (x, y)
        self.steps_since_food += 1

        # Food never overlaps the snake, so the tail vacates on any move into it.
        if not (0 <= x < self.width and 0 <= y < self.height) or head in self.snake[:-1]:
            self.reason = "death"
            return "death", False

        self.direction = (dx, dy)
        self.snake.insert(0, head)
        if head == self.food:
            self.steps_since_food = 0
            self.food = self.spawn_food()
            if self.food is None:
                self.reason = "win"
                return "win", True
            return "food", True

        self.snake.pop()
        if self.time_out is not None and self.steps_since_food >= self.time_out:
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
