import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from agents.dueling_dqn import AgentConfig, DuelingDQN
from agents.replay_buffer import Transition
from environments.bitcoin_env import BitcoinConfig, BitcoinEnv


class TargetTests(unittest.TestCase):
    def test_masked_disagreement(self):
        for mode, expected in (("standard", [0.792, 0.297]), ("double", [0.495, 0.297])):
            agent = DuelingDQN(BitcoinConfig(), AgentConfig(target_mode=mode), 42)
            with torch.no_grad():
                for network, q in ((agent.online, [0.2, 0.9, 0.4]), (agent.target, [0.3, 0.5, 0.8])):
                    network.advantage.weight.zero_()
                    network.advantage.bias.copy_(torch.tensor(q))
                    network.value.weight.zero_()
                    network.value.bias.fill_(sum(q) / 3)
            masks = torch.tensor([[True, True, True], [True, False, False]])
            with patch.object(agent.online, "forward", wraps=agent.online.forward) as forward:
                values = agent.next_state_values(torch.zeros((2, 3), dtype=torch.long), masks)
                self.assertEqual(forward.call_count, int(mode == "double"))
            self.assertFalse(values.requires_grad)
            torch.testing.assert_close(agent.config.discount * values, torch.tensor(expected))

    def test_time_limit_and_terminal_in_learning(self):
        config = BitcoinConfig(episode_length=1)
        env = BitcoinEnv(config)
        obs, info = env.reset(seed=42)
        nxt, reward, terminated, truncated, info = env.step(2)
        self.assertTrue(truncated and not terminated)
        transition = Transition(obs, 2, reward, nxt, terminated, info["action_mask"])
        for mode in ("standard", "double"):
            agent = DuelingDQN(config, AgentConfig(target_mode=mode), 42)
            with torch.no_grad():
                for param in agent.target.parameters():
                    param.zero_()
                agent.target.value.bias.fill_(2)
            with patch.object(F, "smooth_l1_loss", wraps=F.smooth_l1_loss) as loss:
                agent.learn([transition, transition._replace(terminated=True)])
                torch.testing.assert_close(loss.call_args.args[1], torch.tensor(
                    [reward + 1.98, reward], dtype=torch.float32))
            self.assertTrue(all(p.grad is None for p in agent.target.parameters()))
            self.assertTrue(any(p.grad is not None for p in agent.online.parameters()))
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.pt"
                agent.save(path)
                restored = DuelingDQN.load(path)
                self.assertEqual(restored.config, agent.config)
                torch.testing.assert_close(restored.online.state_dict(), agent.online.state_dict())

    def test_legacy_demo(self):
        path = Path("checkpoints/dueling_dqn.pt")
        if not path.exists():
            self.skipTest("Demo checkpoint unavailable")
        self.assertEqual(DuelingDQN.load(path).config.target_mode, "standard")

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            AgentConfig(target_mode="unknown")
