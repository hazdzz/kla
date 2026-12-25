from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from einops import rearrange, repeat
from torch.nn import functional as F

from fla.layers.utils import get_layer_cache, repad_hidden_states, unpad_hidden_states, update_layer_cache
from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from fla.modules.causal_conv1d import causal_conv1d
from fla.modules.norm.l2norm import l2_norm
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.cache_utils import Cache


class KaczmarzLinearAttention(nn.Module):
    """
    Kaczmarz Linear Attention (KLA) layer implementation.

    Reference:
        - `Kaczmarz Linear Attention <https://arxiv.org/abs/2605.08587>`_
        - `Gated Delta Networks: Improving Mamba2 with Delta Rule <https://arxiv.org/abs/2412.06464>`_

    Compared with `GatedDeltaNet`, KLA preserves the recurrent state layout,
    gating structure, short convolutions, and chunkwise/recurrent hardware kernels, while changing
    the residual-write step size to the key-norm-normalized Kaczmarz projection coefficient:
        beta_t = eta_t / (||k_t||_2^2 + kaczmarz_eps),   where eta_t = sigmoid(b_proj(x_t))
    with UNNORMALIZED keys `k_t` and L2-normalized queries `q_t / ||q_t||_2`.

    Args:
        hidden_size (int, Optional):
            The hidden size of the input. Default: 2048.
        expand_v (float, Optional):
            The expansion ratio for the value dimension. Default: 2.0.
        head_dim (int, Optional):
            The dimension of each head. Default: 256.
        num_heads (int, Optional):
            The number of query/key heads. Default: 6.
        num_v_heads (int, Optional):
            The number of heads for the value projection, equal to `num_heads` if `None`.
            GVA (Grouped Value Attention) is applied if `num_v_heads` > `num_heads`,
            where `num_v_heads` must be divisible by `num_heads`. Default: `None`.
        mode (str, Optional):
            Which kernel to use (`chunk` or `fused_recurrent`). Default: `chunk`.
        use_gate (bool, Optional):
            Whether to use output gate. Default: `True`.
        use_short_conv (bool, Optional):
            Whether to use short convolutions. Default: `True`.
        allow_neg_eigval (bool, Optional):
            Allow negative eigenvalues by scaling `eta_t` by 2.0 (so `eta_t in (0, 2)`). Default: `False`.
        conv_size (int, Optional):
            The kernel size of the short convolution, only used when `use_short_conv` is `True`. Default: 4.
        conv_bias (bool, Optional):
            Whether to use bias in the short convolution. Default: `False`.
        layer_idx (int, Optional):
            The index of the layer (required when using `past_key_values` cache). Default: `None`.
        norm_eps (float, Optional):
            The epsilon value for the output normalization layer. Default: 1e-5.
        output_gate_activation (str, Optional):
            Activation applied by the output gate when `use_gate=True` (`swish`, `silu`, or `sigmoid`).
            Default: `swish`.
        kaczmarz_eps (float, Optional):
            Numerical stabilizer `eps` in `beta_t = eta_t / (||k_t||_2^2 + eps)`.
            Paper Appendix C uses `1e-6`. Default: 1e-6.
        use_q_l2norm (bool, Optional):
            Whether to L2-normalize `q` before state readout (`o_t = S_t^T q_t / ||q_t||_2`),
            as specified in KLA Algorithm 1. Note that `k` is NEVER L2-normalized in KLA. Default: `True`.
        q_l2norm_eps (float, Optional):
            Epsilon for query L2 normalization. Default: 1e-6.
        use_beta_bias (bool, Optional):
            Whether to include a bias term in `b_proj`. Default `False` matches FLA v0.6.1 `GatedDeltaNet`
            parameter shapes; set `True` to match the KLA paper's `lit_gpt` reference repo. Default: `False`.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        expand_v: float = 2,
        head_dim: int = 256,
        num_heads: int = 6,
        num_v_heads: int | None = None,
        mode: str = 'chunk',
        use_gate: bool = True,
        use_short_conv: bool = True,
        allow_neg_eigval: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        layer_idx: int | None = None,
        norm_eps: float = 1e-5,
        output_gate_activation: str = 'swish',
        kaczmarz_eps: float = 1e-6,
        use_q_l2norm: bool = True,
        q_l2norm_eps: float = 1e-6,
        use_beta_bias: bool = False,
        **kwargs,
    ) -> KaczmarzLinearAttention:
        super().__init__()

        self.mode = mode
        self.allow_neg_eigval = allow_neg_eigval
        self.hidden_size = hidden_size
        self.expand_v = expand_v

        self.use_gate = use_gate
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias

        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_v_heads = num_v_heads if num_v_heads is not None else num_heads

        self.head_k_dim = head_dim
        self.head_v_dim = int(self.head_dim * self.expand_v)
        self.key_dim = int(self.num_heads * self.head_k_dim)
        self.value_dim = int(self.num_v_heads * self.head_v_dim)
        self.layer_idx = layer_idx

        self.kaczmarz_eps = kaczmarz_eps
        self.use_q_l2norm = use_q_l2norm
        self.q_l2norm_eps = q_l2norm_eps
        self.use_beta_bias = use_beta_bias

        if kaczmarz_eps < 0:
            raise ValueError(f"kaczmarz_eps must be non-negative, got {kaczmarz_eps}.")
        if not math.isclose(self.num_v_heads * self.head_dim * expand_v, self.value_dim, rel_tol=1e-5):
            raise ValueError(
                f"expand_v={expand_v} does not produce an integer value when multiplied by key_dim={self.key_dim}. "
                f"Resulting value_dim would be {self.num_v_heads * self.head_dim * expand_v}, which is invalid for nn.Linear.",
            )
        if self.num_v_heads > self.num_heads and self.num_v_heads % self.num_heads != 0:
            raise ValueError(f"num_v_heads={self.num_v_heads} must be divisible by num_heads={self.num_heads}.")

        if not math.isclose(head_dim * expand_v, self.head_v_dim, rel_tol=1e-5):
            raise ValueError(
                f"expand_v={expand_v} does not produce an integer value when multiplied by head_dim={head_dim}. "
                f"Resulting head_v_dim would be {head_dim * expand_v}, which is invalid for FusedRMSNormGated.",
            )
        assert mode in ['chunk', 'fused_recurrent'], f"Not supported mode `{mode}`."
        if output_gate_activation not in ('swish', 'silu', 'sigmoid'):
            raise ValueError(f"output_gate_activation must be 'swish', 'silu', or 'sigmoid', got {output_gate_activation!r}.")

        self.q_proj = nn.Linear(in_features=hidden_size, out_features=self.key_dim, bias=False)
        self.k_proj = nn.Linear(in_features=hidden_size, out_features=self.key_dim, bias=False)
        self.v_proj = nn.Linear(in_features=hidden_size, out_features=self.value_dim, bias=False)
        self.a_proj = nn.Linear(in_features=hidden_size, out_features=self.num_v_heads, bias=False)
        self.b_proj = nn.Linear(in_features=hidden_size, out_features=self.num_v_heads, bias=use_beta_bias)

        A = torch.empty(self.num_v_heads, dtype=torch.float32).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        dt_min = 0.001
        dt_max = 0.1
        dt_init_floor = 1e-4
        dt = torch.exp(torch.rand(self.num_v_heads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = torch.clamp(dt, min=dt_init_floor)
        # inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        if use_short_conv:
            self.conv_size = conv_size
            self.q_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.value_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
        else:
            warnings.warn(
                "ShortConvolution is crucial to the performance. "
                "Do not turn it off, i.e., setting `use_short_conv=False` unless you know what you are doing.",
            )
        if use_gate:
            self.g_proj = nn.Linear(in_features=hidden_size, out_features=self.value_dim, bias=False)
            self.o_norm = FusedRMSNormGated(hidden_size=self.head_v_dim, eps=norm_eps, activation=output_gate_activation)
        else:
            self.o_norm = RMSNorm(hidden_size=self.head_v_dim, eps=norm_eps, dtype=torch.float32)
        self.o_proj = nn.Linear(in_features=self.value_dim, out_features=hidden_size, bias=False)

    def _use_fused_qkv_conv(self, last_state: dict | None, use_cache: bool | None, cu_seqlens: torch.Tensor | None) -> bool:
        if not (self.use_short_conv and last_state is None and not use_cache and cu_seqlens is None):
            return False
        return (
            self.q_conv1d.backend == self.k_conv1d.backend == self.v_conv1d.backend and
            self.q_conv1d.activation == self.k_conv1d.activation == self.v_conv1d.activation and
            self.q_conv1d.kernel_size == self.k_conv1d.kernel_size == self.v_conv1d.kernel_size
        )

    def _compute_kaczmarz_beta(self, hidden_states: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """
        Compute KLA's key-norm-normalized step size in FP32:
            eta_t  = sigmoid(b_proj(x_t))  (scaled by 2 if allow_neg_eigval=True)
            beta_t = eta_t / (||k_t||_2^2 + kaczmarz_eps)
        """
        eta = torch.sigmoid(self.b_proj(hidden_states).float())
        if self.allow_neg_eigval:
            eta = eta * 2.0

        # k has shape [B, T, H, K]; compute ||k_t||_2^2 in float32 to avoid fp16/bf16 overflow or underflow.
        k_norm_sq = k.float().square().sum(dim=-1)
        if self.num_v_heads > self.num_heads:
            k_norm_sq = repeat(k_norm_sq, '... h -> ... (h g)', g=self.num_v_heads // self.num_heads)

        return eta / (k_norm_sq + self.kaczmarz_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs: Unpack[dict],
    ) -> tuple[torch.Tensor, torch.Tensor | None, Cache | None]:
        if attention_mask is not None:
            assert len(attention_mask.shape) == 2, (
                "Expected attention_mask as a 0-1 matrix with shape [batch_size, seq_len] "
                "for padding purposes (0 indicating padding). "
                "Arbitrary attention masks of shape [batch_size, seq_len, seq_len] are not allowed."
            )

        batch_size, q_len, _ = hidden_states.shape
        if torch.is_grad_enabled():
            mode = 'chunk'
        elif q_len <= 64 and not self.training:
            mode = 'fused_recurrent'
        else:
            mode = self.mode
        if self.training:
            assert mode == 'chunk', "Only chunk mode is supported in training."

        last_state = get_layer_cache(module=self, past_key_values=past_key_values)

        cu_seqlens = kwargs.get('cu_seqlens')
        hidden_states, indices, cu_seqlens = unpad_hidden_states(
            hidden_states=hidden_states,
            cu_seqlens=cu_seqlens,
            attention_mask=attention_mask,
            q_len=q_len,
        )

        conv_state_q, conv_state_k, conv_state_v = None, None, None
        if self._use_fused_qkv_conv(last_state=last_state, use_cache=use_cache, cu_seqlens=cu_seqlens):
            qkv = torch.cat([self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)], dim=-1)
            qkv_weight = torch.cat(
                [
                    self.q_conv1d.weight.squeeze(1),
                    self.k_conv1d.weight.squeeze(1),
                    self.v_conv1d.weight.squeeze(1),
                ],
                dim=0,
            )
            if self.conv_bias:
                qkv_bias = torch.cat([self.q_conv1d.bias, self.k_conv1d.bias, self.v_conv1d.bias], dim=0)
            else:
                qkv_bias = None
            qkv, _ = causal_conv1d(
                x=qkv,
                weight=qkv_weight,
                bias=qkv_bias,
                activation=self.q_conv1d.activation,
                backend=self.q_conv1d.backend,
            )
            q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        elif self.use_short_conv:
            if last_state is not None:
                conv_state_q, conv_state_k, conv_state_v = last_state['conv_state']
            q, conv_state_q = self.q_conv1d(
                x=self.q_proj(hidden_states),
                cache=conv_state_q,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
            k, conv_state_k = self.k_conv1d(
                x=self.k_proj(hidden_states),
                cache=conv_state_k,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
            v, conv_state_v = self.v_conv1d(
                x=self.v_proj(hidden_states),
                cache=conv_state_v,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
        else:
            q = F.silu(self.q_proj(hidden_states))
            k = F.silu(self.k_proj(hidden_states))
            v = F.silu(self.v_proj(hidden_states))

        q, k = map(lambda x: rearrange(x, '... (h d) -> ... h d', d=self.head_k_dim), (q, k))
        v = rearrange(v, '... (h d) -> ... h d', d=self.head_v_dim)

        # KLA critical difference #1: L2-normalize ONLY `q` (using FLA's Triton l2_norm), NOT `k`!
        if self.use_q_l2norm:
            q = l2_norm(q, eps=self.q_l2norm_eps)

        # KLA critical difference #2: Compute Kaczmarz step size beta_t = eta_t / (||k_t||_2^2 + eps) in FP32.
        beta = self._compute_kaczmarz_beta(hidden_states=hidden_states, k=k)

        # KLA critical difference #3: Disable in-kernel qk L2-norm and in-kernel beta sigmoid!
        recurrent_state = last_state['recurrent_state'] if last_state is not None else None
        if mode == 'chunk':
            o, recurrent_state = chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=self.a_proj(hidden_states),
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=False,
                use_beta_sigmoid_in_kernel=False,
                allow_neg_eigval=False,
                state_v_first=True,
                cu_seqlens=cu_seqlens,
                use_gate_in_kernel=True,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
            )
        elif mode == 'fused_recurrent':
            o, recurrent_state = fused_recurrent_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=self.a_proj(hidden_states),
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=False,
                use_gate_in_kernel=True,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                use_beta_sigmoid_in_kernel=False,
                allow_neg_eigval=False,
                state_v_first=True,
                cu_seqlens=cu_seqlens,
            )
        else:
            raise NotImplementedError(f"Not supported mode `{mode}`.")

        update_layer_cache(
            module=self,
            past_key_values=past_key_values,
            recurrent_state=recurrent_state,
            conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
            offset=q_len,
        )

        if self.use_gate:
            g = rearrange(self.g_proj(hidden_states), '... (h d) -> ... h d', d=self.head_v_dim)
            o = self.o_norm(o, g)
        else:
            o = self.o_norm(o)
        o = rearrange(o, 'b t h d -> b t (h d)')
        o = self.o_proj(o)
        o = repad_hidden_states(hidden_states=o, indices=indices, batch_size=batch_size, q_len=q_len)

        return o, None, past_key_values


KLA = KaczmarzLinearAttention
