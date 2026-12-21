"""A 256-wide residual actor with an optional matching residual critic."""

from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(width, width)
        self.activation = nn.Tanh()

    def forward(self, x):
        return x + self.activation(self.linear(x))


class ResidualActorPolicy(ActorCriticPolicy):
    def __init__(self, *args, residual_critic=False, **kwargs):
        # Older residual-actor checkpoints use the original 128-wide critic.
        self.residual_critic = residual_critic
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(), "residual_critic": self.residual_critic}

    def _residual_branch(self, width):
        return nn.Sequential(nn.Linear(self.features_dim, width), nn.Tanh(), ResidualBlock(width)).to(self.device)

    def _build_mlp_extractor(self):
        width = 256
        value_layers = [width, width] if self.residual_critic else self.net_arch["vf"]
        self.mlp_extractor = MlpExtractor(
            self.features_dim, {"pi": [width, width], "vf": value_layers},
            self.activation_fn, self.device,
        )
        self.mlp_extractor.policy_net = self._residual_branch(width)
        if self.residual_critic:
            self.mlp_extractor.value_net = self._residual_branch(width)
