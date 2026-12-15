import importlib.util
import subprocess
import sys
import unittest

from gymnasium.error import ResetNeeded
from gymnasium.utils.env_checker import check_env
from gymnasium.wrappers import FlattenObservation
import numpy as np

from game import SnakeGame, STRAIGHT, TURN_LEFT, TURN_RIGHT


REWARDS = {"move": -0.01, "food": 10.0, "death": -10.0, "win": 20.0}


class EnvironmentTests(unittest.TestCase):
    def test_gymnasium_contract(self):
        game = SnakeGame(4, 3, render_mode=None, time_out=5, rewards=REWARDS)
        with self.assertRaises(ResetNeeded):
            game.step(STRAIGHT)
        check_env(game, skip_render_check=True)
        for env in (game, FlattenObservation(game)):
            self.assertTrue(env.observation_space.contains(env.observation_space.sample()))

    def test_seed_snapshot_and_headless(self):
        game = SnakeGame(5, 5, render_mode=None, time_out=None, rewards=REWARDS)
        obs, info = game.reset(seed=42)
        same_obs, same_info = game.reset(seed=42)
        self.assertEqual(info, same_info)
        for key in obs:
            np.testing.assert_array_equal(obs[key], same_obs[key])
        old_snake = obs['snake'].copy()
        game.step(STRAIGHT)
        np.testing.assert_array_equal(obs['snake'], old_snake)
        self.assertEqual(old_snake[:4].tolist(), [0, 0, -1, -1])
        same_obs['snake'][:] = -1
        self.assertEqual(game.snake[0], (1, 0))
        self.assertIsNone(game.render())
        game.close()
        game.close()
        subprocess.run([sys.executable, '-c',
                        'import sys; from game import SnakeGame; '
                        'g = SnakeGame(5, 5, render_mode=None, time_out=None, '
                        f'rewards={REWARDS!r}); g.render(); g.close(); '
                        'assert "pygame" not in sys.modules; '
                        'assert "play" not in sys.modules'], check=True)

    def test_turns_and_death(self):
        game = SnakeGame(5, 5, render_mode=None, time_out=None, rewards=REWARDS)
        game.reset()
        game.food = (4, 4)
        self.assertEqual(game.step(TURN_RIGHT)[0]['snake'][:2].tolist(), [0, 1])
        self.assertEqual(game.step(TURN_LEFT)[0]['snake'][:2].tolist(), [1, 1])
        game.reset()
        _, reward, game_over, is_timed_out, info = game.step(TURN_LEFT)
        self.assertEqual((reward, game_over, is_timed_out, info['reason']),
                         (-10.0, True, False, 'death'))
        with self.assertRaises(ResetNeeded):
            game.step(STRAIGHT)

    def test_food_rewards_and_win(self):
        game = SnakeGame(5, 5, render_mode=None, time_out=None,
                         rewards={**REWARDS, 'food': 7, 'win': 30})
        game.reset()
        game.food = (1, 0)
        obs, reward, game_over, is_timed_out, info = game.step(STRAIGHT)
        self.assertEqual(obs['snake'][:6].tolist(), [1, 0, 0, 0, -1, -1])
        self.assertEqual((reward, obs['steps_since_food'].item()), (7, 0))
        self.assertEqual(info, {'score': 1, 'ate_food': True, 'reason': None})
        self.assertFalse(game_over or is_timed_out)
        game = SnakeGame(2, 1, render_mode=None, time_out=1,
                         rewards={**REWARDS, 'win': 30})
        game.reset()
        obs, reward, game_over, is_timed_out, info = game.step(STRAIGHT)
        self.assertEqual((reward, game_over, is_timed_out, info['reason']),
                         (30, True, False, 'win'))
        self.assertEqual(obs['food'].tolist(), [-1, -1])
        game = SnakeGame(1, 1, render_mode=None, time_out=None, rewards=REWARDS)
        _, info = game.reset()
        self.assertEqual(info['reason'], 'win')
        self.assertEqual(game.step(STRAIGHT)[1:4], (20.0, True, False))

    def test_time_out_and_reset(self):
        game = SnakeGame(5, 5, render_mode=None, time_out=2, rewards=REWARDS)
        game.reset()
        game.food = (4, 4)
        self.assertFalse(game.step(STRAIGHT)[3])
        obs, reward, game_over, is_timed_out, info = game.step(STRAIGHT)
        self.assertEqual((reward, game_over, is_timed_out, info['reason']),
                         (-0.01, False, True, 'time_out'))
        self.assertEqual(obs['steps_since_food'].item(), 2)
        obs, _ = game.reset()
        self.assertEqual((game.steps, obs['steps_since_food'].item()), (0, 0))
        self.assertFalse(game.game_over or game.is_timed_out)
        game = SnakeGame(5, 5, render_mode=None, time_out=2, rewards=REWARDS)
        game.reset()
        game.food = (2, 0)
        game.step(STRAIGHT)
        self.assertFalse(game.step(STRAIGHT)[3])  # Food resets the counter at the limit.
        self.assertEqual(game.steps_since_food, 0)
        game = SnakeGame(5, 5, render_mode=None, time_out=None, rewards=REWARDS)
        game.reset()
        game.food = (4, 4)
        game.step(STRAIGHT)
        for action in (TURN_RIGHT,) * 20:
            self.assertFalse(game.step(action)[3])

    def test_tail_vacates_but_body_collides(self):
        game = SnakeGame(4, 4, render_mode=None, time_out=None, rewards=REWARDS)
        game.reset()
        game.snake = [(1, 1), (1, 2), (0, 2), (0, 1)]
        game.direction = (0, -1)
        game.food = (3, 3)
        obs, _, game_over, _, _ = game.step(TURN_LEFT)
        self.assertFalse(game_over)
        self.assertEqual(obs['snake'][:8].tolist(), [0, 1, 1, 1, 1, 2, 0, 2])
        game.snake = [(1, 1), (1, 2), (0, 2), (0, 1), (0, 0)]
        game.direction = (0, -1)
        self.assertTrue(game.step(TURN_LEFT)[2])

@unittest.skipUnless(importlib.util.find_spec('pygame'), 'Pygame not installed')
class RenderingTests(unittest.TestCase):
    def test_render_close_escape_and_manual(self):
        import pygame
        from play import run

        game = SnakeGame(5, 5, render_mode='human', time_out=None, rewards=REWARDS)
        try:
            game.reset()
            self.assertTrue(pygame.display.get_init())
            self.assertFalse(game.window_closed)
            pygame.event.post(pygame.event.Event(pygame.QUIT))
            game.step(STRAIGHT)
            self.assertTrue(game.window_closed)
            self.assertFalse(game.game_over or game.is_timed_out)
            game.close()
            game.reset()
            self.assertFalse(game.window_closed)
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
            self.assertIsNone(game.render())
            self.assertTrue(game.window_closed)
        finally:
            game.close()
            game.close()

        # Drive the actual manual loop, including reset and reverse filtering.
        from unittest.mock import patch
        events = iter(pygame.event.Event(pygame.KEYDOWN, key=key) for key in
                      (pygame.K_LEFT, pygame.K_DOWN, pygame.K_r, pygame.K_ESCAPE))
        with patch('pygame.event.wait', side_effect=lambda: next(events)):
            run(5, 5)

    @unittest.skipUnless(importlib.util.find_spec('stable_baselines3')
                         and importlib.util.find_spec('matplotlib'), 'DQN dependencies not installed')
    def test_dqn_showcase_restarts_until_escape(self):
        from unittest.mock import Mock, call, patch

        import pygame

        from dqn import showcase
        from play import Renderer

        model = Mock()
        model.predict.return_value = (np.array(TURN_LEFT), None)
        render = Renderer.render
        starts = 0

        def render_and_escape(renderer, game):
            nonlocal starts
            if game.steps == 0:
                starts += 1
                self.assertLessEqual(starts, 3)
                if starts == 3:
                    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
            return render(renderer, game)

        with patch.object(Renderer, 'render', render_and_escape), patch('pygame.time.Clock') as clock:
            showcase(model)

        self.assertEqual(starts, 3)
        self.assertEqual(model.predict.call_count, 2)
        self.assertEqual(clock.return_value.tick.call_args_list, [call(15), call(15)])
        self.assertFalse(pygame.display.get_init())


if __name__ == '__main__':
    unittest.main()
