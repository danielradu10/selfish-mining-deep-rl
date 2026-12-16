from dataclasses import dataclass
from enum import IntEnum

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.error import ResetNeeded


class Action(IntEnum):
    ADOPT_OR_MATCH = 0
    OVERRIDE = 1
    WAIT = 2


class Fork(IntEnum):
    NORMAL = 0
    CATCH_UP = 1
    FORKING = 2


@dataclass(frozen=True)
class BitcoinConfig:
    alpha: float = 0.4
    gamma: float = 0.5
    max_hidden_blocks: int = 20
    episode_length: int = 1000
    reward_reference: float | None = None
    alpha_process: str = "fixed"
    alpha_std: float = 0.0
    alpha_bounds: tuple[float, float] = (0.0, 0.5)
    alpha_update_interval: int = 1

    def __post_init__(self) -> None:
        if not 0 <= self.alpha <= 1 or not 0 <= self.gamma <= 1:
            raise ValueError("alpha and gamma must be in [0, 1]")
        if self.reward_reference is None and self.alpha > 0.5:
            raise ValueError("Set reward_reference explicitly when alpha exceeds 0.5")
        if self.reward_reference is not None and not 0 <= self.reward_reference <= 1:
            raise ValueError("reward_reference must be in [0, 1]")
        for value in (self.max_hidden_blocks, self.episode_length, self.alpha_update_interval):
            if type(value) is not int or value < 1:
                raise ValueError("Block cap, episode length and update interval must be positive integers")
        if self.alpha_process not in {"fixed", "iid", "brown"}:
            raise ValueError("alpha_process must be fixed, iid or brown")
        low, high = self.alpha_bounds
        if not np.isfinite(self.alpha_std) or self.alpha_std < 0 or not 0 <= low <= high <= 1:
            raise ValueError("Invalid alpha standard deviation or bounds")
        if self.alpha_process == "brown" and (high < 1e-6 or self.alpha == 0):
            raise ValueError("Brownian alpha requires positive nominal alpha and upper bound")


def selfish_mining_reference(alpha: float, gamma: float) -> float:
    honest = 1 - alpha
    return (alpha * honest**2 * (4 * alpha + gamma * (1 - 2 * alpha)) - alpha**3) / (
        1 - alpha * (1 + (2 - alpha) * alpha)
    )


class BitcoinEnv(gym.Env):
    """Single-agent longest-chain model based on SquirRL SM_env."""

    metadata = {"render_modes": []}
    render_mode = None

    def __init__(self, config: BitcoinConfig | None = None) -> None:
        self.config = config if config is not None else BitcoinConfig()
        cap = self.config.max_hidden_blocks + 2
        self.observation_space = spaces.MultiDiscrete([cap, cap, len(Fork)])
        self.action_space = spaces.Discrete(len(Action))
        reference = self.config.reward_reference
        self.reward_reference = (
            selfish_mining_reference(self.config.alpha, self.config.gamma)
            if reference is None else reference
        )
        self._needs_reset = True

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._state = (0, 0, Fork.NORMAL)
        self.current_alpha = self.config.alpha
        self._other_hash_power = 1 - self.config.alpha
        self.steps = self.discoveries = self.strategic_discoveries = 0
        self.strategic_blocks = self.honest_blocks = 0
        self.episode_return = 0.0
        self._needs_reset = False
        return self._observation(), self._info()

    def action_mask(self, observation: tuple[int, int, int] | np.ndarray) -> np.ndarray:
        strategic_branch_length, honest_branch_length, fork_status = observation
        if strategic_branch_length > self.config.max_hidden_blocks:
            return np.array([False, True, False])
        if honest_branch_length > self.config.max_hidden_blocks:
            return np.array([True, False, False])
        can_adopt = strategic_branch_length < honest_branch_length
        can_match = honest_branch_length > 0 and fork_status == Fork.NORMAL
        can_override = strategic_branch_length > honest_branch_length
        return np.array([can_adopt or can_match, can_override, True], dtype=bool)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self._needs_reset:
            raise ResetNeeded("Call reset before stepping")
        if not self.action_space.contains(action):
            raise ValueError(f"Action {action!r} is outside Discrete({len(Action)})")

        strategic_branch_length, honest_branch_length, fork_status = self._state
        mask = self.action_mask(self._state)
        executed = Action(int(action) if mask[action] else int(mask.argmax()))
        strategic = honest = 0
        if executed == Action.ADOPT_OR_MATCH:
            if strategic_branch_length < honest_branch_length:
                action_name = "adopt"
                honest = honest_branch_length
                self._state = (0, 0, Fork.NORMAL)
            else:
                action_name = "match"
                self._state = (strategic_branch_length, honest_branch_length, Fork.FORKING)
        elif executed == Action.OVERRIDE:
            action_name = "override"
            strategic = honest_branch_length + 1
            self._state = (strategic_branch_length - strategic, 0, Fork.NORMAL)
        else:
            action_name = "wait"
            self.discoveries += 1
            draw = self.np_random.random()
            if draw < self.current_alpha:
                self.strategic_discoveries += 1
                next_fork_status = Fork.NORMAL
                if strategic_branch_length + 1 == honest_branch_length:
                    next_fork_status = Fork.CATCH_UP
                elif fork_status == Fork.FORKING:
                    next_fork_status = Fork.FORKING
                self._state = (strategic_branch_length + 1, honest_branch_length, next_fork_status)
            elif fork_status == Fork.FORKING and draw < (
                self.current_alpha + (1 - self.current_alpha) * self.config.gamma
            ):
                strategic = honest_branch_length
                self._state = (strategic_branch_length - honest_branch_length, 1, Fork.NORMAL)
            else:
                self._state = (strategic_branch_length, honest_branch_length + 1, Fork.NORMAL)

        self.steps += 1
        self._update_alpha()
        self.strategic_blocks += strategic
        self.honest_blocks += honest
        reward = strategic * (1 - self.reward_reference) - honest * self.reward_reference
        self.episode_return += reward
        truncated = self.steps >= self.config.episode_length
        self._needs_reset = truncated
        info = self._info()
        info.update(
            requested_action=int(action),
            executed_action=int(executed),
            action_name=action_name,
            strategic_blocks_delta=strategic,
            honest_blocks_delta=honest,
        )
        return self._observation(), reward, False, truncated, info

    def _update_alpha(self) -> None:
        config = self.config
        if config.alpha_process == "fixed" or self.steps % config.alpha_update_interval:
            return
        low, high = config.alpha_bounds
        if config.alpha_process == "iid":
            self.current_alpha = float(np.clip(
                self.np_random.normal(config.alpha, config.alpha_std), low, high
            ))
        else:
            low = max(low, 1e-6)
            minimum = config.alpha * (1 - high) / high
            maximum = config.alpha * (1 - low) / low
            self._other_hash_power = float(np.clip(
                self.np_random.normal(self._other_hash_power, config.alpha_std), minimum, maximum
            ))
            self.current_alpha = config.alpha / (config.alpha + self._other_hash_power)

    def _observation(self) -> np.ndarray:
        return np.asarray(self._state, dtype=np.int64)

    def _info(self) -> dict:
        total = self.strategic_blocks + self.honest_blocks
        return {
            "action_mask": self.action_mask(self._state),
            "strategic_blocks": self.strategic_blocks,
            "honest_blocks": self.honest_blocks,
            "relative_reward": self.strategic_blocks / total if total else 0.0,
            "alpha": self.current_alpha,
            "fork_status": self._state[2].name.lower(),
            "steps": self.steps,
            "discoveries": self.discoveries,
            "strategic_discoveries": self.strategic_discoveries,
            "episode_return": self.episode_return,
        }
