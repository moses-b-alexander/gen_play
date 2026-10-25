
from math import log
import torch
import torch.nn as nn


class Attender(nn.Module):
    def __init__(
        self,
        dim_embedding: int, num_heads: int,
        dropout: float,
        pow_iters: int
    ) -> None:
        super().__init__()

        self.num_heads = num_heads

        self.dim_embedding = dim_embedding

        self.num_heads = max(1, min(self.num_heads, self.dim_embedding - 1))
        while self.dim_embedding % self.num_heads != 0:
            self.num_heads -= 1

        self.dim_head = self.dim_embedding // self.num_heads

        self.log_scale = nn.Parameter(
            torch.full((self.num_heads, 1, 1), log(4.0)))

        self.w_q = nn.Linear(dim_embedding, dim_embedding, bias=False)
        self.w_k = nn.Linear(dim_embedding, dim_embedding, bias=False)
        self.w_v = nn.Linear(dim_embedding, dim_embedding, bias=False)
        self.w_o = nn.Linear(dim_embedding, dim_embedding, bias=False)

        with torch.no_grad():
            Wp_q = self.w_q.weight.view(
                self.num_heads, self.dim_head, self.dim_embedding)
            for h in range(self.num_heads):  nn.init.orthogonal_(Wp_q[h])
            self.w_q.weight.copy_(Wp_q.view_as(self.w_q.weight))
            Wp_k = self.w_k.weight.view(
                self.num_heads, self.dim_head, self.dim_embedding)
            for h in range(self.num_heads):  nn.init.orthogonal_(Wp_k[h])
            self.w_k.weight.copy_(Wp_k.view_as(self.w_k.weight))
            nn.init.xavier_uniform_(self.w_v.weight)
            nn.init.xavier_uniform_(self.w_o.weight)

        self.w_q = nn.utils.parametrizations.spectral_norm(
            module=self.w_q, n_power_iterations=pow_iters)
        self.w_k = nn.utils.parametrizations.spectral_norm(
            module=self.w_k, n_power_iterations=pow_iters)
        self.w_o = nn.utils.parametrizations.spectral_norm(
            module=self.w_o, n_power_iterations=pow_iters)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x1: torch.Tensor, x2: torch.Tensor, x3: torch.tensor
    ) -> torch.Tensor:
        x1 = x1
        x2 = x2
        x3 = x3

        x_shape = x1.shape
        N, TB, d = x_shape
        N *= 2

        q_p = self.w_q(x1)
        k_p = self.w_k(x2)
        v_p = self.w_v(x3)

        q_h = q_p.view(N//2, TB, self.num_heads, self.dim_head)
        k_h = k_p.view(N//2, TB, self.num_heads, self.dim_head)
        v_h = v_p.view(N//2, TB, self.num_heads, self.dim_head)

        q_b = q_h.permute(1, 2, 0, 3).contiguous()
        k_b = k_h.permute(1, 2, 0, 3).contiguous()
        v_b = v_h.permute(1, 2, 0, 3).contiguous()

        qk_b = q_b @ k_b.transpose(-2, -1)
        qq_b = q_b.pow(2).sum(dim=-1, keepdim=True)
        kk_b = k_b.pow(2).sum(dim=-1).unsqueeze(-2)
        n_qk = ((2.0 * qk_b) - qq_b - kk_b).clamp(max=0.0) / self.dim_head

        scale = self.log_scale.exp()
        n_a = self.dropout(torch.softmax(n_qk * scale, dim=-1))
        n_qkv = n_a @ v_b

        n_o = n_qkv.permute(2, 0, 1, 3).reshape(N//2, TB, self.dim_embedding)
        z_f = self.w_o(n_o)

        return z_f
