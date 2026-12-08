"""Algorithm-independent Snake environment; importing it needs no Pygame."""

import random

STRAIGHT, TURN_RIGHT, TURN_LEFT = 0, 1, 2


class SnakeGame:
    action_count = 3
    DEFAULT_REWARDS = {"move": -0.01, "food": 10.0, "death": -10.0, "win": 20.0}

    def __init__(self, width=5, height=5, *, render_mode=None, fps=15,
                 time_out=None, rewards=None):
        self.rewards = self.DEFAULT_REWARDS.copy()
        if rewards is not None:
            self.rewards.update(rewards)
        self.width, self.height = width, height
        self.render_mode, self.fps = render_mode, fps
        self.time_out = time_out
        self.rng = random.Random()
        self._renderer = None
        self.reset()

    def reset(self, *, seed=None):
        # Without a new seed, continue the RNG stream across episodes.
        if seed is not None:
            self.rng.seed(seed)
        self.snake = [(0, 0)]
        self.direction = (1, 0)
        self.steps = 0
        self.steps_since_food = 0
        self.food = self.spawn_food()
        self.game_over = self.food is None
        self.is_timed_out = False
        self.reason = "win" if self.game_over else None
        return self._observation(), self._info()

    def _observation(self):
        return {
            "snake": tuple(self.snake),  # Ordered, immutable snapshot: head to tail.
            "direction": self.direction,
            "food": self.food,
            "width": self.width,
            "height": self.height,
            "steps": self.steps,
            "steps_since_food": self.steps_since_food,
            "time_out": self.time_out,
            "game_over": self.game_over,
            "is_timed_out": self.is_timed_out,
        }

    def _info(self, ate_food=False):
        return {"score": len(self.snake) - 1, "ate_food": ate_food,
                "reason": self.reason}

    def spawn_food(self):
        body = set(self.snake)
        legal = [(x, y) for x in range(self.width)
                 for y in range(self.height) if (x, y) not in body]
        return self.rng.choice(legal) if legal else None

    def in_bound(self, pos):
        x, y = pos
        return 0 <= x < self.width and 0 <= y < self.height

    def step(self, action):
        dx, dy = self.direction
        if action == TURN_RIGHT:
            dx, dy = -dy, dx
        elif action == TURN_LEFT:
            dx, dy = dy, -dx
        x, y = self.snake[0]
        head = (x + dx, y + dy)
        ate_food = head == self.food
        body = self.snake if ate_food else self.snake[:-1]
        self.steps += 1
        self.steps_since_food += 1

        if not self.in_bound(head) or head in body:
            self.game_over = True
            self.reason = "death"
            reward = self.rewards["death"]
        else:
            self.direction = (dx, dy)
            self.snake.insert(0, head)
            if ate_food:
                self.steps_since_food = 0
                self.food = self.spawn_food()
                self.game_over = self.food is None
                self.reason = "win" if self.game_over else None
                reward = self.rewards["win" if self.game_over else "food"]
            else:
                self.snake.pop()
                reward = self.rewards["move"]
            if not self.game_over and self.time_out is not None:
                self.is_timed_out = self.steps_since_food >= self.time_out
                if self.is_timed_out:
                    self.reason = "time_out"

        return (self._observation(), reward, self.game_over,
                self.is_timed_out, self._info(ate_food))

    def render(self):
        """Return False on window close/Esc; headless rendering is a no-op."""
        if self.render_mode is None:
            return True
        if self._renderer is None:
            from play import Renderer
            self._renderer = Renderer(self)
        return self._renderer.render(self)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
