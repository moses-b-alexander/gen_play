"""Original forward/backward policy with a velocity-centered Gaussian action head."""
import torch
from ai.attender import Attender
from ai.pf import PF


class ResearchPF(PF):
    """Keep the original estimator and add a bounded learned correction to velocity."""
    def __init__(self, *, motion_scale, center="velocity", query_skip=True, reward_kind="yardage",
                 balance_weight=.15, physical_balance=False, window_weight=0., **kwargs):
        super().__init__(**kwargs)
        if center not in ("velocity", "zero"):
            raise ValueError("Unknown action center")
        self.center = center
        self.reward_kind = reward_kind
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
            center = state[...,41:43]
            if self.backwards:
                center = center-state[...,28:30]
        else:
            center = torch.zeros_like(raw_mean)
        center = torch.where(state[...,27:28] > 1, center, 0.)
        if prior_only:
            return center, self.motion_scale.expand_as(raw_sigma)
        correction = 4 * self.motion_scale * (raw_mean / self.decoder.max_delta)
        sigma_fraction = (raw_sigma-self.decoder.min_stdv)/(self.decoder.max_stdv-self.decoder.min_stdv)
        return center + correction, self.motion_scale*(.4+1.2*sigma_fraction)

    def forward(self,states,training):
        raw = super().forward(states,training)
        raw_mean,raw_std = raw.reshape(2,self.trajectory_length-2,-1,22,2).unbind(0)
        current = states.tensor.to(self.device).reshape(self.trajectory_length-1,-1,22,self.dim_start)[1:]
        mu,sigma = self.action_parameters(current,raw_mean,raw_std)
        output = torch.stack([mu,sigma]).reshape_as(raw)
        if self.parameter_observer is not None:
            self.parameter_observer(output)
        return output
