"""An SB3 PPO policy with a frozen grasp actor and a learned placement actor."""

import math

import torch
from torch import nn
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy

from .env.curriculum import OBS_FIELDS, PLACEMENT_MARGIN
from .env.reach_pose import OBS_FIELDS as REACH_FIELDS
from .residual_actor import ResidualActorPolicy


def field_indices():
    offset = 0
    indices = {}
    for key, width in OBS_FIELDS.items():
        indices[key] = list(range(offset, offset + width))
        offset += width
    return indices


FIELDS = field_indices()
PICK, PLACE = FIELDS["grasp_or_place"]
GRIP = FIELDS["gripper_position_normalized"][0]
GAP = FIELDS["support_gap"][0]
MARGIN = FIELDS["support_margin"][0]
GRIP_CONTEXT = tuple(i for key in (
    "gripper_position_normalized", "gripper_command_normalized", "tcp_position_error_over_0_1",
    "object_relative_goal", "has_bilateral_contact", "support_gap", "support_margin", "support_contact",
) for i in FIELDS[key])
# 观测里的支撑余量按 0.1 m 归一化；与放置判定共用同一个容差。
MARGIN_TOL = PLACEMENT_MARGIN / 0.1


class PlacementPolicy(ActorCriticPolicy):
    """Preserve the validated grasp actions and learn the placement actions through returns."""

    def __init__(self, *args, support_conditioned_gripper=False, **kwargs):
        self.support_conditioned_gripper = support_conditioned_gripper
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(),
                "support_conditioned_gripper": self.support_conditioned_gripper}

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.mlp_extractor.policy_net.requires_grad_(False)
        self.action_net.requires_grad_(False)
        self.log_std.requires_grad_(False)
        self.placement_arm = nn.Sequential(nn.Linear(self.features_dim, 64), nn.Tanh(), nn.Linear(64, 6))
        self.placement_gripper = nn.Sequential(nn.Linear(len(GRIP_CONTEXT), 32), nn.Tanh(), nn.Linear(32, 1))
        for branch in (self.placement_arm, self.placement_gripper):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)
        self.placement_log_std = nn.Parameter(torch.tensor([math.log(0.024)] * 6 + [math.log(0.9)]))
        self.optimizer = self.optimizer_class(
            (param for param in self.parameters() if param.requires_grad), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _distribution(self, features):
        placing = features[:, PLACE:PLACE + 1] > 0.5
        reference = features.clone()
        # The inherited arm controller was trained for motion toward a pose. Preserve
        # that interface while the new placement heads learn from support feedback.
        reference[:, PICK:PLACE + 1] = features.new_tensor([1., 0.])
        reference[:, sum(REACH_FIELDS.values()) + 2:] = 0.
        grasp = self.action_net(self.mlp_extractor.forward_actor(features))
        arm_reference = self.action_net(self.mlp_extractor.forward_actor(reference))[:, :6]
        arm = arm_reference + 0.15 * torch.tanh(self.placement_arm(features))
        grip = torch.tanh(self.placement_gripper(features[:, GRIP_CONTEXT]))
        # Limit the amplitude in both directions while a held object is off the support.
        # PPO still chooses the sign, timing, and magnitude within the available range.
        if self.support_conditioned_gripper:
            gap = features[:, GAP]
            aligned = (features[:, MARGIN] >= MARGIN_TOL) & (gap >= -0.03) & (gap <= 0.05)
            grip_authority = torch.where(aligned, 1., 0.08)
            grip = grip * grip_authority[:, None]
        placement = torch.cat((arm, grip), dim=1)
        mean = torch.where(placing, placement, grasp)

        # This scales symmetric exploration, never the gripper mean or its direction.
        near_support = ((features[:, GAP] >= -0.03) & (features[:, GAP] <= 0.12)
                        & (features[:, MARGIN] >= MARGIN_TOL) & (features[:, GRIP] < 0.8))
        gripper_scale = torch.where(near_support, 1., 0.10)
        if self.support_conditioned_gripper:
            gripper_scale = torch.minimum(gripper_scale, grip_authority)
        log_std = self.placement_log_std.expand_as(mean)
        placement_std = torch.cat((log_std[:, :6], log_std[:, 6:] + gripper_scale.log()[:, None]), dim=1)
        scales = torch.where(placing, placement_std, self.log_std)
        return DiagGaussianDistribution(mean.shape[-1]).proba_distribution(mean, scales)

    def get_distribution(self, obs):
        return self._distribution(self.extract_features(obs))

    def forward(self, obs, deterministic=False):
        distribution = self.get_distribution(obs)
        actions = distribution.get_actions(deterministic=deterministic)
        return actions, self.predict_values(obs), distribution.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        distribution = self.get_distribution(obs)
        return self.predict_values(obs), distribution.log_prob(actions), distribution.entropy()


class ResidualPlacementPolicy(PlacementPolicy, ResidualActorPolicy):
    """The same placement heads with an inherited 256-wide residual grasp actor."""
