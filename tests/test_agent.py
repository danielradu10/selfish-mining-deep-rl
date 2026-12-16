import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from agents.dueling_dqn import AgentConfig, DuelingDQN
from agents.replay_buffer import Transition, UniformReplayBuffer
from environments.bitcoin_env import BitcoinConfig, BitcoinEnv


class AgentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = BitcoinConfig()
        self.agent = DuelingDQN(self.config, AgentConfig(), seed=42)

    def test_dueling_network_centers_advantage(self):
        network = self.agent.online
        observations = torch.tensor([[0, 0, 0], [1, 1, 2]])
        values = network(observations)
        self.assertEqual(values.shape, (2, 3))
        with torch.no_grad():
            network.advantage.weight.zero_()
            network.advantage.bias.copy_(torch.tensor([1.0, 4.0, 7.0]))
        differences = network(observations) - network(observations).mean(dim=1, keepdim=True)
        torch.testing.assert_close(differences, torch.tensor([[-3.0, 0.0, 3.0]]).expand(2, 3))

    def test_target_uses_target_network_and_masks_invalid_actions(self):
        with torch.no_grad():
            for network, bias in (
                (self.agent.target, [-3.0, 0.0, 3.0]),
                (self.agent.online, [3.0, 0.0, -3.0]),
            ):
                network.advantage.weight.zero_()
                network.value.weight.zero_()
                network.value.bias.zero_()
                network.advantage.bias.copy_(torch.tensor(bias))
        obs = torch.tensor([[1, 1, 0], [1, 0, 0]])
        result = self.agent.next_state_values(obs, torch.tensor([[True, False, True], [False, True, False]]))
        torch.testing.assert_close(result, torch.tensor([3.0, 0.0]))
        self.assertEqual(self.agent.act(np.array([1, 0, 0]), np.array([False, True, True])), 1)

    def test_uniform_replay_and_learning_checkpoint(self):
        env = BitcoinEnv(self.config)
        obs, info = env.reset(seed=5)
        replay = UniformReplayBuffer(capacity=10, seed=7)
        for _ in range(20):
            action = self.agent.act(obs, info["action_mask"], epsilon=1)
            next_obs, reward, terminated, _, info = env.step(action)
            replay.add(Transition(obs, action, reward, next_obs, terminated, info["action_mask"]))
            obs = next_obs
        self.assertEqual(len(replay), 10)
        before = self.agent.online.advantage.weight.detach().clone()
        self.assertTrue(np.isfinite(self.agent.learn(replay.sample(8))))
        self.assertFalse(torch.equal(before, self.agent.online.advantage.weight))
        self.assertTrue(torch.equal(before, self.agent.target.advantage.weight))
        self.agent.sync_target()
        self.assertTrue(torch.equal(self.agent.online.advantage.weight, self.agent.target.advantage.weight))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            self.agent.save(path)
            restored = DuelingDQN.load(path)
            self.assertEqual(restored.env_config, self.config)
            torch.testing.assert_close(restored.online(torch.as_tensor(obs)), self.agent.online(torch.as_tensor(obs)))
