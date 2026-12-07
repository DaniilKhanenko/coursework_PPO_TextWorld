import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def batch_inputs(states, candidates):
    size = max(len(actions) for actions in candidates)
    actions = np.zeros((len(states), size, candidates[0].shape[1]), dtype=np.float32)
    mask = np.zeros((len(states), size), dtype=bool)
    for i, values in enumerate(candidates):
        actions[i, :len(values)] = values
        mask[i, :len(values)] = True
    return (
        torch.as_tensor(np.stack(states), dtype=torch.float32),
        torch.from_numpy(actions), torch.from_numpy(mask),
    )


class ActorCritic(nn.Module):
    def __init__(self, dim, hidden=64):
        super().__init__()
        self.state_net = nn.Sequential(nn.Linear(3 * dim, hidden), nn.Tanh())
        self.action_net = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh())
        self.actor = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1),
        )
        self.critic = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, states, actions, mask):
        state = self.state_net(states)
        action = self.action_net(actions)
        expanded = state.unsqueeze(1).expand_as(action)
        features = torch.cat([expanded, action, expanded * action], dim=-1)
        logits = self.actor(features).squeeze(-1).masked_fill(~mask, -1e9)
        return Categorical(logits=logits), self.critic(state).squeeze(-1)

    def value(self, state):
        values = torch.as_tensor(state, dtype=torch.float32)
        return self.critic(self.state_net(values)).squeeze(-1)
