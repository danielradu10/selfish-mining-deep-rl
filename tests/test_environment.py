import unittest

import numpy as np
from gymnasium.error import ResetNeeded
from gymnasium.utils.env_checker import check_env

from baselines.honest_mining import honest_action
from environments.bitcoin_env import Action, BitcoinConfig, BitcoinEnv


class EnvironmentTests(unittest.TestCase):
    def test_reset_and_gymnasium_contract(self):
        env = BitcoinEnv()
        check_env(env, skip_render_check=True)
        observation, info = env.reset(seed=42)
        self.assertEqual(observation.tolist(), [0, 0, 0])
        self.assertEqual(info["steps"], 0)
        self.assertEqual(info["relative_reward"], 0.0)

    def test_seed_and_spaces(self):
        for process in ("fixed", "iid", "brown"):
            with self.subTest(process=process):
                config = BitcoinConfig(alpha_process=process, alpha_std=0.1, max_hidden_blocks=3)
                left, right = BitcoinEnv(config), BitcoinEnv(config)
                left.reset(seed=42)
                right.reset(seed=42)
                for action in np.random.default_rng(99).integers(0, 3, size=1000):
                    lobs, lr, lt, lx, li = left.step(action)
                    robs, rr, rt, rx, ri = right.step(action)
                    self.assertTrue(left.observation_space.contains(lobs))
                    self.assertTrue(left.action_space.contains(li["executed_action"]))
                    np.testing.assert_array_equal(lobs, robs)
                    np.testing.assert_array_equal(li["action_mask"], ri["action_mask"])
                    self.assertEqual((lr, lt, lx, li["alpha"]), (rr, rt, rx, ri["alpha"]))

    def test_invalid_moves_are_mapped_or_rejected(self):
        env = BitcoinEnv(BitcoinConfig(alpha=0, max_hidden_blocks=1))
        env.reset(seed=42)
        with self.assertRaises(ValueError):
            env.step(3)
        self.assertEqual(env.steps, 0)
        observation, _, _, _, info = env.step(Action.OVERRIDE)
        self.assertEqual(info["executed_action"], Action.WAIT)
        self.assertEqual(observation.tolist(), [0, 1, 0])
        observation, _, _, _, info = env.step(Action.WAIT)
        self.assertEqual(observation.tolist(), [0, 2, 0])
        self.assertEqual(info["action_mask"].tolist(), [True, False, False])
        _, _, _, _, info = env.step(Action.WAIT)
        self.assertEqual(info["honest_blocks"], 2)

    def test_private_boundary_forces_override(self):
        env = BitcoinEnv(BitcoinConfig(alpha=1, reward_reference=0.4, max_hidden_blocks=1))
        env.reset(seed=42)
        env.step(Action.WAIT)
        observation, _, _, _, info = env.step(Action.WAIT)
        self.assertEqual(observation.tolist(), [2, 0, 0])
        self.assertEqual(info["action_mask"].tolist(), [False, True, False])
        observation, reward, _, _, info = env.step(Action.WAIT)
        self.assertEqual(observation.tolist(), [1, 0, 0])
        self.assertAlmostEqual(reward, 0.6)
        self.assertEqual(info["strategic_blocks"], 1)

    def test_public_fork_outcomes(self):
        for gamma, last_state, strategic in [(1, [0, 1, 0], 1), (0, [1, 2, 0], 0)]:
            with self.subTest(gamma=gamma):
                env = BitcoinEnv(BitcoinConfig(gamma=gamma, reward_reference=0.4))
                env.reset(seed=3)
                self.assertEqual(env.step(Action.WAIT)[0].tolist(), [1, 0, 0])
                self.assertEqual(env.step(Action.WAIT)[0].tolist(), [2, 0, 0])
                self.assertEqual(env.step(Action.OVERRIDE)[0].tolist(), [1, 0, 0])
                self.assertEqual(env.step(Action.WAIT)[0].tolist(), [1, 1, 0])
                self.assertEqual(env.step(Action.ADOPT_OR_MATCH)[0].tolist(), [1, 1, 2])
                observation, reward, _, _, info = env.step(Action.WAIT)
                self.assertEqual(observation.tolist(), last_state)
                self.assertAlmostEqual(reward, strategic * 0.6)
                self.assertEqual(info["strategic_blocks_delta"], strategic)
                _, reward, _, _, info = env.step(Action.ADOPT_OR_MATCH)
                self.assertAlmostEqual(reward, -0.4 * last_state[1])
                self.assertEqual(info["honest_blocks"], last_state[1])

    def test_catch_up_cannot_match(self):
        env = BitcoinEnv()
        env.reset(seed=9)
        env.step(Action.WAIT)
        obs, _, _, _, info = env.step(Action.WAIT)
        self.assertEqual(obs.tolist(), [1, 1, 1])
        self.assertEqual(info["action_mask"].tolist(), [False, False, True])
        self.assertEqual(env.step(Action.WAIT)[0][2], 0)

    def test_fork_persists_when_strategic_miner_extends(self):
        env = BitcoinEnv(BitcoinConfig(reward_reference=0.4))
        env.reset(seed=8)
        env.step(Action.WAIT)
        env.step(Action.WAIT)
        env.step(Action.ADOPT_OR_MATCH)
        obs, _, _, _, info = env.step(Action.WAIT)
        self.assertEqual(obs.tolist(), [2, 1, 2])
        self.assertEqual(info["action_mask"].tolist(), [False, True, True])
        obs, reward, _, _, info = env.step(Action.OVERRIDE)
        self.assertEqual(obs.tolist(), [0, 0, 0])
        self.assertAlmostEqual(reward, 1.2)
        self.assertEqual(info["strategic_blocks"], 2)

    def test_truncation_requires_reset(self):
        env = BitcoinEnv(BitcoinConfig(episode_length=1))
        with self.assertRaises(ResetNeeded):
            env.step(Action.WAIT)
        env.reset(seed=1)
        _, _, terminated, truncated, info = env.step(Action.WAIT)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["steps"], 1)
        self.assertEqual(info["strategic_blocks"] + info["honest_blocks"], 0)
        with self.assertRaises(ResetNeeded):
            env.step(Action.WAIT)

    def test_honest_share_and_block_discovery_probability(self):
        for alpha in (0.15, 0.4):
            with self.subTest(alpha=alpha):
                env = BitcoinEnv(BitcoinConfig(alpha=alpha, episode_length=40_000))
                obs, _ = env.reset(seed=2026)
                for _ in range(env.config.episode_length):
                    obs, _, _, _, info = env.step(honest_action(obs))
                discovery_rate = info["strategic_discoveries"] / info["discoveries"]
                self.assertAlmostEqual(discovery_rate, alpha, delta=0.012)
                self.assertAlmostEqual(info["relative_reward"], alpha, delta=0.012)
                self.assertEqual(info["strategic_blocks"] + info["honest_blocks"], 20_000)
