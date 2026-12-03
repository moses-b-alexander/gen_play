"""Original forward/backward policy with a velocity-centered Gaussian action head."""
import torch
from ai.attender import Attender
from ai.constants import action_dim, player_state_slice, state_slice
from ai.pf import PF
from common.constants import all_players


_VELOCITY = player_state_slice("velocity")
_ACCELERATION = player_state_slice("acceleration")
_PLAY_LENGTH = state_slice("play_true_length")


class ResearchPF(PF):
    """Keep the original estimator and add a bounded learned correction to velocity."""
    def __init__(self, *, motion_scale, center="velocity", query_skip=True, reward_kind="yardage",
                 balance_weight=.15, physical_balance=False, window_weight=0., role_profile=None,
                 role_coefficients=None, all_role_irl=None, role_cadence=None,
                 energy_weight=0., energy_stride=6, activation_checkpointing=True, **kwargs):
        super().__init__(**kwargs)
        if center not in ("velocity", "zero"):
            raise ValueError("Unknown action center")
        self.center = center
        self.reward_kind = reward_kind
        if role_profile is not None:
            from ai.role_tuning import role_profiles
            if reward_kind != "role" or role_profile not in role_profiles():
                raise ValueError("A role profile requires role rewards and a known profile name")
        self.role_profile = role_profile
        if role_coefficients is not None and (reward_kind != "role" or role_profile is not None):
            raise ValueError("Fitted role coefficients require the role reward and no other role profile")
        self.role_coefficients = role_coefficients
        if all_role_irl is not None and (reward_kind != "role" or role_profile or role_coefficients):
            raise ValueError("All-role IRL must be the sole role reward")
        if energy_stride < 1 or energy_weight < 0:
            raise ValueError("Use a positive energy stride and nonnegative energy weight")
        self.all_role_irl = all_role_irl
        self.role_cadence = role_cadence
        self.energy_weight = energy_weight
        self.energy_stride = energy_stride
        self.encoder.checkpoints = activation_checkpointing
        self.balance_weight = balance_weight
        self.physical_balance = physical_balance
        self.window_weight = window_weight
        self.parameter_observer = None
        self.register_buffer("motion_scale",torch.as_tensor(motion_scale, dtype=torch.float32,device=self.device))
        self.encoder.local_temperature = True
        for module in self.encoder.modules():
            if isinstance(module, Attender):
                module.retain_query = query_skip

    def action_parameters(self,state,raw_mean,raw_sigma,prior_only=False):
        """Both fitting and free-running generation use the identical Gaussian action law."""
        if self.center=="velocity":
            center = state[..., _VELOCITY]
            if self.backwards:
                center = center-state[..., _ACCELERATION]
        else:
            center = torch.zeros_like(raw_mean)
        center = torch.where(state[..., _PLAY_LENGTH] > 1, center, 0.)
        if prior_only:
            return center, self.motion_scale.expand_as(raw_sigma)
        correction = 4 * self.motion_scale * (raw_mean / self.decoder.max_delta)
        sigma_fraction = (raw_sigma-self.decoder.min_stdv)/(self.decoder.max_stdv-self.decoder.min_stdv)
        return center + correction, self.motion_scale*(.4+1.2*sigma_fraction)

    def forward(self,states,training):
        raw = super().forward(states,training)
        raw_mean,raw_std = raw.reshape(2,self.trajectory_length-2,-1,all_players,action_dim).unbind(0)
        current = states.tensor.to(self.device).reshape(self.trajectory_length-1,-1,all_players,self.dim_start)[1:]
        mu,sigma = self.action_parameters(current,raw_mean,raw_std)
        output = torch.stack([mu,sigma]).reshape_as(raw)
        if self.parameter_observer is not None:
            self.parameter_observer(output)
        return output
