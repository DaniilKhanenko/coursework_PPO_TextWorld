import unittest

import numpy as np
import torch

from course_rl.models import ActorCritic, batch_inputs
from course_rl.ppo import compute_gae


class PPOTests(unittest.TestCase):
    def test_timeout_bootstraps_without_using_next_episode(self):
        advantages, returns = compute_gae(
            rewards=[0, 0, 1], values=[1, 2, 0], next_values=[2, 4, 0],
            dones=[False, True, True], gamma=0.5, gae_lambda=1,
        )
        np.testing.assert_allclose(advantages, [0, 0, 1])
        np.testing.assert_allclose(returns, [1, 2, 1])

    def test_padding_has_zero_probability(self):
        model = ActorCritic(dim=2, hidden=4)
        states = np.ones((2, 6), dtype=np.float32)
        commands = [np.ones((2, 2)), np.ones((1, 2))]
        policy, values = model(*batch_inputs(states, commands))
        self.assertEqual(values.shape, (2,))
        self.assertEqual(policy.probs[1].tolist(), [1.0, 0.0])
        torch.testing.assert_close(policy.probs.sum(dim=1), torch.ones(2))
