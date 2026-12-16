import numpy as np

from environments.bitcoin_env import Action


def honest_action(observation: np.ndarray) -> int:
    strategic_branch_length, honest_branch_length, _ = observation
    if strategic_branch_length < honest_branch_length:
        return Action.ADOPT_OR_MATCH
    if strategic_branch_length > honest_branch_length:
        return Action.OVERRIDE
    return Action.WAIT
