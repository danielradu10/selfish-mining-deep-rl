from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from environments.bitcoin_env import BitcoinConfig
from agents.replay_buffer import Transition


@dataclass(frozen=True)
class AgentConfig:
    hidden_size: int = 64
    learning_rate: float = 0.001
    discount: float = 0.99
    target_mode: str = "standard"

    def __post_init__(self) -> None:
        if self.target_mode not in ("standard", "double"):
            raise ValueError("Invalid target mode")
        if self.hidden_size < 1 or not 0 < self.learning_rate or not 0 <= self.discount <= 1:
            raise ValueError("Invalid hidden size, learning rate or discount")


class DuelingNetwork(nn.Module):
    def __init__(self, branch_states: int, hidden_size: int) -> None:
        super().__init__()
        self.branch_states = branch_states
        self.features = nn.Sequential(
            nn.Linear(2 * branch_states + 3, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.value = nn.Linear(hidden_size, 1)
        self.advantage = nn.Linear(hidden_size, 3)

    def forward(self, observations: Tensor) -> Tensor:
        branches = F.one_hot(observations[..., :2], self.branch_states).flatten(-2)
        fork = F.one_hot(observations[..., 2], 3)
        features = self.features(torch.cat((branches, fork), dim=-1).float())
        advantage = self.advantage(features)
        return self.value(features) + advantage - advantage.mean(dim=-1, keepdim=True)


class DuelingDQN:
    def __init__(self, env_config: BitcoinConfig, config: AgentConfig, seed: int) -> None:
        self.env_config = env_config
        self.config = config
        self.rng = np.random.default_rng(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.online = DuelingNetwork(env_config.max_hidden_blocks + 2, config.hidden_size)
            self.target = DuelingNetwork(env_config.max_hidden_blocks + 2, config.hidden_size)
        self.sync_target()
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)

    @torch.no_grad()
    def act(self, observation: np.ndarray, mask: np.ndarray, epsilon: float = 0.0) -> int:
        valid_actions = np.flatnonzero(mask)
        if len(valid_actions) == 1:
            return int(valid_actions[0])
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.choice(valid_actions))
        values = self.online(torch.as_tensor(observation))
        return int(values.masked_fill(~torch.as_tensor(mask), -torch.inf).argmax().item())

    @torch.no_grad()
    def next_state_values(self, observations: Tensor, masks: Tensor) -> Tensor:
        values = self.target(observations)
        if self.config.target_mode == "double":
            legal = self.online(observations).masked_fill(~masks, -torch.inf)
            actions = legal.argmax(dim=1, keepdim=True)
            return values.gather(1, actions).squeeze(1)
        return values.masked_fill(~masks, -torch.inf).amax(dim=1)

    def learn(self, batch: list[Transition]) -> float:
        observations, actions, rewards, next_observations, terminated, masks = zip(*batch)
        predictions = self.online(torch.from_numpy(np.stack(observations)))
        selected = predictions.gather(1, torch.tensor(actions).unsqueeze(1)).squeeze(1)
        next_values = self.next_state_values(
            torch.from_numpy(np.stack(next_observations)), torch.from_numpy(np.stack(masks))
        )
        targets = torch.tensor(rewards, dtype=torch.float32) + (
            self.config.discount * next_values.masked_fill(torch.tensor(terminated), 0.0)
        )
        loss = F.smooth_l1_loss(selected, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        return float(loss.item())

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    def save(self, path: Path, training: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "version": 1,
            "training": training,
            "environment": asdict(self.env_config),
            "agent": asdict(self.config),
            "weights": self.online.state_dict(),
        }, path)

    @classmethod
    def load(cls, path: Path) -> "DuelingDQN":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["version"] != 1:
            raise ValueError("Unsupported checkpoint version")
        agent = cls(BitcoinConfig(**checkpoint["environment"]), AgentConfig(**checkpoint["agent"]), seed=0)
        agent.online.load_state_dict(checkpoint["weights"])
        agent.online.eval()
        agent.sync_target()
        return agent
