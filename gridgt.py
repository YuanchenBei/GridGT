"""GridGT for power flow and optimal power flow on fixed grid topologies."""

from __future__ import annotations

import math
import warnings
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter

S_BASE = 100.0
DEG2RAD = math.pi / 180.0
EPS_SQRT = 1e-6
EPS_NUM = 1e-9


def wrap_angle_rad(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _slack_mask(mask: torch.Tensor) -> torch.Tensor:
    return (mask[:, 0] == 1) & (mask[:, 1] == 1) & (mask[:, 2] == 0) & (mask[:, 3] == 0)


def infer_bus_types(mask: torch.Tensor):
    """Infer bus types from the [P, Q, V, theta] mask."""
    m_p, m_q, m_v, m_theta = mask[:, 0], mask[:, 1], mask[:, 2], mask[:, 3]
    pq = (m_p == 0) & (m_q == 0) & (m_v == 1) & (m_theta == 1)
    pv = (m_p == 0) & (m_q == 1) & (m_v == 0) & (m_theta == 1)
    sl = _slack_mask(mask)
    no = ~(pq | pv | sl)
    if no.any():
        warnings.warn(
            "GridGT: unrecognised bus-type mask pattern; treating as PQ.",
            UserWarning,
            stacklevel=2,
        )
        pq = pq | no
    return pq, pv, sl


def _scatter_softmax_4d(scores: torch.Tensor, idx: torch.Tensor, num_nodes: int) -> torch.Tensor:
    shape = scores.shape
    flat = scores.reshape(shape[0], -1)
    mx = scatter(flat, idx, dim=0, dim_size=num_nodes, reduce="max")
    flat = flat - mx[idx]
    ex = torch.exp(flat)
    denom = scatter(ex, idx, dim=0, dim_size=num_nodes, reduce="sum")
    return (ex / (denom[idx] + EPS_NUM)).reshape(shape)


class ChannelEmbedding(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.unsqueeze(-1))


class ChannelReadout(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        return self.mlp(e).squeeze(-1)


def _smooth_l1_elementwise(pred: torch.Tensor, target: torch.Tensor, beta: float) -> torch.Tensor:
    if beta <= 0:
        raise ValueError("kcl_huber_beta must be positive.")
    try:
        return F.smooth_l1_loss(pred, target, reduction="none", beta=beta)
    except TypeError:
        return F.smooth_l1_loss(pred, target, reduction="none")


def _kcl_predict_pq(
    u: torch.Tensor,
    v: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    j_idx, i_idx = edge_index[0], edge_index[1]
    g, b = edge_attr[:, 0], edge_attr[:, 1]

    term_real = g * u[j_idx] - b * v[j_idx]
    term_imag = b * u[j_idx] + g * v[j_idx]

    sum_real = scatter(term_real, i_idx, dim=0, dim_size=u.size(0), reduce="sum")
    sum_imag = scatter(term_imag, i_idx, dim=0, dim_size=u.size(0), reduce="sum")

    p_pred = u * sum_real + v * sum_imag
    q_pred = v * sum_real - u * sum_imag
    return p_pred, q_pred


def _kcl_loss_rectangular(
    u: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor,
    q: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    mask_p: torch.Tensor,
    mask_q: torch.Tensor,
    batch: torch.Tensor,
    num_graphs: int,
    power_scale: Optional[torch.Tensor] = None,
    huber_beta: float = 1.0,
) -> torch.Tensor:
    p_pred, q_pred = _kcl_predict_pq(u, v, edge_index, edge_attr)

    if power_scale is not None:
        s = power_scale[batch]
        p_pred = p_pred / s
        p = p / s
        q_pred = q_pred / s
        q = q / s

    dp = _smooth_l1_elementwise(p_pred, p, huber_beta)
    dq = _smooth_l1_elementwise(q_pred, q, huber_beta)

    loss_p = torch.zeros_like(dp)
    loss_q = torch.zeros_like(dq)
    loss_p[mask_p] = dp[mask_p]
    loss_q[mask_q] = dq[mask_q]

    graph_loss_p = scatter(loss_p, batch, dim=0, dim_size=num_graphs, reduce="sum")
    graph_loss_q = scatter(loss_q, batch, dim=0, dim_size=num_graphs, reduce="sum")

    cnt_p = scatter(mask_p.float(), batch, dim=0, dim_size=num_graphs, reduce="sum").clamp_(
        min=1.0
    )
    cnt_q = scatter(mask_q.float(), batch, dim=0, dim_size=num_graphs, reduce="sum").clamp_(
        min=1.0
    )

    return ((graph_loss_p / cnt_p) + (graph_loss_q / cnt_q)).mean()


def _to_maxs_graph_matrix(
    maxs: Optional[torch.Tensor],
    num_graphs: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    g = int(num_graphs)
    if maxs is None:
        return torch.ones(g, 4, device=device, dtype=dtype)
    maxs = maxs.to(device=device, dtype=dtype)
    if maxs.dim() == 2 and maxs.size(-1) == 4:
        if maxs.size(0) == g:
            return maxs
        if maxs.size(0) == 1:
            return maxs.expand(g, -1).contiguous()
    if maxs.dim() == 1:
        n = maxs.numel()
        if n == 4:
            return maxs.unsqueeze(0).expand(g, 4).contiguous()
        if n == g * 4:
            return maxs.view(g, 4)
    raise ValueError(
        f"Unsupported maxs shape {tuple(maxs.shape)} for num_graphs={g}; "
        "expected [4], [G*4], [G, 4], or [1, 4]."
    )


def _maxs_per_node(
    data,
    batch: torch.Tensor,
    num_graphs: int,
    ref: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    device, dtype = ref.device, ref.dtype
    maxs_y = getattr(data, "maxs", None)
    maxs_x = getattr(data, "maxsX", None)
    if maxs_x is None:
        maxs_x = maxs_y
    my = _to_maxs_graph_matrix(maxs_y, num_graphs, device, dtype)
    mx = _to_maxs_graph_matrix(maxs_x, num_graphs, device, dtype)
    return mx[batch], my[batch]


def _input_transform_from_node(
    x: torch.Tensor,
    maxs_x: torch.Tensor,
    s_base_mva: float = S_BASE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode [P, Q, V, bus type] using the bus code as an angle in degrees."""
    maxs_x = maxs_x.to(device=x.device, dtype=x.dtype)
    if maxs_x.dim() == 1:
        maxs_x = maxs_x.unsqueeze(0).expand(x.size(0), -1)
    v_pu = x[:, 2] * maxs_x[:, 2]
    theta_rad = x[:, 3] * maxs_x[:, 3] * DEG2RAD
    x_a = torch.stack([v_pu * torch.cos(theta_rad), v_pu * torch.sin(theta_rad)], dim=-1)
    sb = float(s_base_mva)
    p_pu = x[:, 0] * maxs_x[:, 0] / sb
    q_pu = x[:, 1] * maxs_x[:, 1] / sb
    x_b = torch.stack([p_pu, q_pu], dim=-1)
    return x_a, x_b


def _x_norm_to_y_norm(
    x: torch.Tensor, maxs_x_node: torch.Tensor, maxs_y_node: torch.Tensor
) -> torch.Tensor:
    return x * maxs_x_node / maxs_y_node.clamp(min=1e-6)


def _batch_vector(data, num_nodes: int, device: torch.device) -> torch.Tensor:
    batch = getattr(data, "batch", None)
    if batch is None:
        return torch.zeros(num_nodes, dtype=torch.long, device=device)
    return batch


def _channel_mse(diff_1d: torch.Tensor, mask_1d: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if not mask_1d.any():
        return ref.new_tensor(0.0)
    return diff_1d.pow(2)[mask_1d].mean()


def _is_directed(edge_index: torch.Tensor) -> bool:
    if edge_index.size(1) == 0:
        return False
    src0 = edge_index[0, 0]
    dst0 = edge_index[1, 0]
    return src0 not in edge_index[1, edge_index[0, :] == dst0]


def _to_undirected(edge_index: torch.Tensor, edge_attr: torch.Tensor):
    if _is_directed(edge_index):
        edge_index_rev = torch.stack([edge_index[1], edge_index[0]], dim=0)
        edge_index = torch.cat([edge_index, edge_index_rev], dim=1)
        edge_attr = torch.cat([edge_attr, edge_attr], dim=0)
    return edge_index, edge_attr


def _has_known_bidirectional_edges(data) -> bool:
    for name in (
        "gridgt_edges_bidirectional",
        "edges_bidirectional",
        "is_bidirectional",
        "is_undirected",
    ):
        value = getattr(data, name, None)
        if isinstance(value, bool):
            return value
    return False


def _diff_edge_weight(edge_attr: torch.Tensor) -> torch.Tensor:
    g = edge_attr[:, 0]
    b = edge_attr[:, 1]
    return torch.sqrt(g * g + b * b + 1e-12)


def _k_hop_stack(
    h0: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    k_hops: int,
    j_idx: Optional[torch.Tensor] = None,
    i_idx: Optional[torch.Tensor] = None,
    edge_weight: Optional[torch.Tensor] = None,
    edge_den: Optional[torch.Tensor] = None,
) -> list[torch.Tensor]:
    if k_hops < 0:
        raise ValueError(f"k_hops must be >= 0, got {k_hops}")

    n = int(h0.size(0))
    if j_idx is None or i_idx is None:
        j_idx, i_idx = edge_index[0], edge_index[1]
    w = _diff_edge_weight(edge_attr) if edge_weight is None else edge_weight
    den = (
        scatter(w.abs(), i_idx, dim=0, dim_size=n, reduce="sum").clamp(min=1e-6).unsqueeze(-1)
        if edge_den is None
        else edge_den
    )

    out = [h0]
    h_prev = h0
    for _ in range(k_hops):
        msg = h_prev[j_idx] * w.unsqueeze(-1)
        h_next = scatter(msg, i_idx, dim=0, dim_size=n, reduce="sum") / den
        out.append(h_next)
        h_prev = h_next
    return out


class PhysicsTransformerLayer(nn.Module):
    """Pass admittance-weighted messages between streams."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mask_feat_dim: int = 16,
        dropout: float = 0.1,
        cross_coupling_init: float = 0.01,
        residual_max_scale: float = 0.1,
        residual_gate_init: float = -5.0,
        k_hops: int = 2,
    ):
        super().__init__()
        self.H = num_heads
        self.d_h = hidden_dim // num_heads
        self.hidden_dim = hidden_dim
        self.mask_feat_dim = int(mask_feat_dim)
        self.scale = math.sqrt(self.d_h)

        self.residual_max_scale = float(residual_max_scale)
        self.k_hops = int(k_hops)

        self.log_admittance_eps = 1e-6

        self.W_Q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_K = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.w_G = nn.Parameter(torch.zeros(num_heads, 2, 2))
        self.w_B = nn.Parameter(torch.zeros(num_heads, 2, 2))
        self.cross_coupling = nn.Parameter(torch.tensor(float(cross_coupling_init)))

        self.W_O = nn.Linear(hidden_dim, hidden_dim)

        self.norm_pre_attn = nn.LayerNorm(hidden_dim)
        self.adaln_attn = nn.Linear(self.mask_feat_dim, 2 * hidden_dim)
        self.adaln_ffn = nn.Linear(self.mask_feat_dim, 2 * hidden_dim)
        nn.init.zeros_(self.adaln_attn.weight)
        nn.init.zeros_(self.adaln_attn.bias)
        nn.init.zeros_(self.adaln_ffn.weight)
        nn.init.zeros_(self.adaln_ffn.bias)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.drop = nn.Dropout(dropout)

        hop_count = self.k_hops + 1
        hop_dim = hop_count * (2 * hidden_dim)
        cond_dim = self.mask_feat_dim
        res_in_dim = hop_dim + cond_dim
        res_hid = max(2 * hidden_dim, 64)
        self.msg_res = nn.Sequential(
            nn.Linear(max(res_in_dim, 1), res_hid),
            nn.SiLU(),
            nn.Linear(res_hid, 2 * hidden_dim),
        )
        self.residual_gate_logit = nn.Parameter(torch.tensor(float(residual_gate_init)))

    def _apply_adaln(self, h: torch.Tensor, cond: torch.Tensor, mod: nn.Linear):
        gs = mod(cond)
        scale, shift = gs.split(self.hidden_dim, dim=-1)
        if h.dim() == 3:
            scale = scale.unsqueeze(1)
            shift = shift.unsqueeze(1)
        return h * (1.0 + scale) + shift

    def _build_residual_input(self, hops: list[torch.Tensor], cond: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.cat(hops, dim=-1), cond], dim=-1)

    def _compute_alpha(
        self,
        scores: torch.Tensor,
        g_e: torch.Tensor,
        b_e: torch.Tensor,
        i_idx: torch.Tensor,
        num_nodes: int,
        log_g: Optional[torch.Tensor] = None,
        log_b: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if log_g is None:
            log_g = torch.log(g_e.abs() + self.log_admittance_eps)
        if log_b is None:
            log_b = torch.log(b_e.abs() + self.log_admittance_eps)
        log_admittance_term = (
            log_g[:, None, None, None] * self.w_G + log_b[:, None, None, None] * self.w_B
        )
        return _scatter_softmax_4d(scores + log_admittance_term, i_idx, num_nodes)

    def forward(
        self,
        E_src: torch.Tensor,
        E_tgt: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        mask_feat: torch.Tensor,
        update_voltage: bool,
        j_idx: Optional[torch.Tensor] = None,
        i_idx: Optional[torch.Tensor] = None,
        g_e: Optional[torch.Tensor] = None,
        b_e: Optional[torch.Tensor] = None,
        log_g: Optional[torch.Tensor] = None,
        log_b: Optional[torch.Tensor] = None,
        residual_edge_weight: Optional[torch.Tensor] = None,
        residual_edge_den: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_nodes = int(mask_feat.size(0))
        num_heads, d_h = self.H, self.d_h
        if j_idx is None or i_idx is None:
            j_idx, i_idx = edge_index[0], edge_index[1]
        num_edges = edge_index.size(1)

        if g_e is None:
            g_e = edge_attr[:, 0]
        if b_e is None:
            b_e = edge_attr[:, 1]

        h_attn = self.norm_pre_attn(E_src)
        h_attn = self._apply_adaln(h_attn, mask_feat, self.adaln_attn)

        Q = self.W_Q(h_attn).view(num_nodes, 2, num_heads, d_h)
        K = self.W_K(h_attn).view(num_nodes, 2, num_heads, d_h)
        S = torch.einsum("euhd,evhd->ehuv", Q[i_idx], K[j_idx]) / self.scale

        alpha = self._compute_alpha(S, g_e, b_e, i_idx, num_nodes, log_g=log_g, log_b=log_b)

        a_00 = alpha[:, :, 0, 0].unsqueeze(-1)
        a_01 = alpha[:, :, 0, 1].unsqueeze(-1)
        a_10 = alpha[:, :, 1, 0].unsqueeze(-1)
        a_11 = alpha[:, :, 1, 1].unsqueeze(-1)

        # eta = -cross_coupling
        cc = self.cross_coupling
        E_h = h_attn.view(num_nodes, 2, num_heads, d_h)
        E_i = E_h[i_idx]
        E_j = E_h[j_idx]

        R_dot = E_i[:, 0] * E_j[:, 0] + E_i[:, 1] * E_j[:, 1]
        R_cross = E_i[:, 1] * E_j[:, 0] - E_i[:, 0] * E_j[:, 1]

        g_mod = g_e.view(-1, 1, 1)
        b_mod = b_e.view(-1, 1, 1)

        b_k = -b_mod
        m0_phys = a_00 * (g_mod * R_dot) + (cc * a_01) * (b_k * R_cross)
        m1_phys = (cc * a_10) * (-b_k * R_dot) + a_11 * (g_mod * R_cross)
        m_phys = torch.stack([m0_phys, m1_phys], dim=2)

        M_phys = scatter(
            m_phys.reshape(num_edges, num_heads * 2 * d_h),
            i_idx,
            dim=0,
            dim_size=num_nodes,
            reduce="sum",
        ).view(num_nodes, num_heads, 2, d_h)
        delta_phys = self.W_O(M_phys.permute(0, 2, 1, 3).reshape(num_nodes, 2, num_heads * d_h))

        if update_voltage:
            h0 = h_attn.reshape(num_nodes, 2 * self.hidden_dim)
            hops = _k_hop_stack(
                h0=h0,
                edge_index=edge_index,
                edge_attr=edge_attr,
                k_hops=self.k_hops,
                j_idx=j_idx,
                i_idx=i_idx,
                edge_weight=residual_edge_weight,
                edge_den=residual_edge_den,
            )
            z = self._build_residual_input(hops, mask_feat)
            delta_res = self.msg_res(z).view(num_nodes, 2, self.hidden_dim)
            lam = self.residual_max_scale * torch.sigmoid(self.residual_gate_logit)
            delta = delta_phys + lam * delta_res
        else:
            delta = delta_phys

        x = self.norm1(E_tgt + self.drop(delta))
        x_mod = self._apply_adaln(x, mask_feat, self.adaln_ffn)
        x = self.norm2(x + self.drop(self.ffn(x_mod)))
        return x


class GridGT(nn.Module):
    """Alternate voltage-to-power and power-to-voltage updates on a PyG batch."""

    def __init__(self, model_params: dict):
        super().__init__()
        self.edge_dim = 2
        hidden_dim = int(model_params.get("hidden_dim", 64))
        num_layers = int(model_params.get("num_layers", 4))
        num_heads = int(model_params.get("num_heads", 4))
        dropout = float(model_params.get("dropout", 0.1))

        self.bus_type_dim = int(model_params.get("bus_type_dim", 16))
        self.s_base = float(model_params.get("s_base_mva", S_BASE))
        self.polar_w_p = 1.0
        self.polar_w_q = 1.0
        self.polar_w_v = 1.0
        self.polar_w_theta = 1.0

        self.lambda_phasor = 1.0
        self.lambda_polar = 1.0
        self.lambda_kcl_max = float(model_params["lambda_kcl"])
        self.warmup_steps = int(model_params["warmup_steps"])
        self.kcl_huber_beta = 1.0

        if num_layers % 2 != 0:
            num_layers += 1
        if hidden_dim % num_heads != 0:
            hidden_dim = (hidden_dim // num_heads + 1) * num_heads

        self.hidden_dim = hidden_dim

        self.gridgt_cond_emb_mode = str(model_params["gridgt_cond_emb_mode"]).strip().lower()
        if self.gridgt_cond_emb_mode not in ("mask", "type"):
            raise ValueError(
                f"gridgt_cond_emb_mode must be 'mask' or 'type'; got {self.gridgt_cond_emb_mode!r}."
            )
        mask_feat_dim = self.bus_type_dim
        residual_max_scale = 0.1
        residual_gate_init = -9.0
        k_hops = int(model_params["gridgt_k_hops"])
        cc_init = 0.01

        self.embed_a = ChannelEmbedding(hidden_dim)
        self.embed_b = ChannelEmbedding(hidden_dim)

        self.mask_embed = nn.Sequential(
            nn.Linear(4, mask_feat_dim),
            nn.SiLU(),
            nn.Linear(mask_feat_dim, mask_feat_dim),
        )
        self.type_cond_emb = nn.Embedding(3, mask_feat_dim)
        self.mask_to_hidden = nn.Linear(mask_feat_dim, self.hidden_dim)
        nn.init.zeros_(self.mask_to_hidden.weight)
        nn.init.zeros_(self.mask_to_hidden.bias)
        self.mask_stream_gate = nn.Parameter(torch.tensor(0.0))

        self.layers = nn.ModuleList(
            [
                PhysicsTransformerLayer(
                    hidden_dim=self.hidden_dim,
                    num_heads=num_heads,
                    mask_feat_dim=mask_feat_dim,
                    dropout=dropout,
                    cross_coupling_init=cc_init,
                    residual_max_scale=residual_max_scale,
                    residual_gate_init=residual_gate_init,
                    k_hops=k_hops,
                )
                for _ in range(num_layers)
            ]
        )

        self.readout_a = ChannelReadout(hidden_dim)
        self.readout_b = ChannelReadout(hidden_dim)
        self.register_buffer("_step", torch.zeros(1, dtype=torch.long))
        self._xa_hat = None

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        edge_attr = getattr(
            data,
            "edge_attr",
            torch.ones(edge_index.size(1), self.edge_dim, device=x.device, dtype=x.dtype),
        )
        mask = getattr(data, "mask", torch.ones(x.size(0), 4, device=x.device, dtype=torch.bool))

        if not _has_known_bidirectional_edges(data):
            edge_index, edge_attr = _to_undirected(edge_index, edge_attr)

        j_idx, i_idx = edge_index[0], edge_index[1]
        g_e = edge_attr[:, 0]
        b_e = edge_attr[:, 1]
        log_eps = self.layers[0].log_admittance_eps if len(self.layers) > 0 else 1e-6
        log_g = torch.log(g_e.abs() + log_eps)
        log_b = torch.log(b_e.abs() + log_eps)

        residual_edge_weight = _diff_edge_weight(edge_attr)
        residual_edge_den = (
            scatter(residual_edge_weight.abs(), i_idx, dim=0, dim_size=x.size(0), reduce="sum")
            .clamp(min=1e-6)
            .unsqueeze(-1)
        )

        batch = _batch_vector(data, x.size(0), x.device)
        num_graphs = int(batch.max().item()) + 1
        maxs_x_node, maxs_y_node = _maxs_per_node(data, batch, num_graphs, x)

        m0 = maxs_y_node[:, 0].clamp(min=1e-6)
        m1 = maxs_y_node[:, 1].clamp(min=1e-6)
        m2 = maxs_y_node[:, 2].clamp(min=1e-6)
        m3 = maxs_y_node[:, 3].clamp(min=1e-6)

        x_a, x_b = _input_transform_from_node(x, maxs_x_node, self.s_base)
        E_a, E_b = self.embed_a(x_a), self.embed_b(x_b)

        if self.gridgt_cond_emb_mode == "type":
            pq_mask, pv_mask, sl_mask = infer_bus_types(mask)
            bus_type_id = torch.zeros(mask.size(0), dtype=torch.long, device=mask.device)
            bus_type_id[pq_mask] = 0
            bus_type_id[pv_mask] = 1
            bus_type_id[sl_mask] = 2
            cond_feat = self.type_cond_emb(bus_type_id)
        else:
            sl_mask = _slack_mask(mask)
            cond_feat = self.mask_embed(mask.float())

        gate = torch.sigmoid(self.mask_stream_gate)
        stream_delta = self.mask_to_hidden(cond_feat).unsqueeze(1)
        E_a = E_a + gate * stream_delta
        E_b = E_b + gate * stream_delta

        for i in range(0, len(self.layers), 2):
            E_b = self.layers[i](
                E_a,
                E_b,
                edge_index,
                edge_attr,
                cond_feat,
                update_voltage=False,
                j_idx=j_idx,
                i_idx=i_idx,
                g_e=g_e,
                b_e=b_e,
                log_g=log_g,
                log_b=log_b,
                residual_edge_weight=residual_edge_weight,
                residual_edge_den=residual_edge_den,
            )
            E_a = self.layers[i + 1](
                E_b,
                E_a,
                edge_index,
                edge_attr,
                cond_feat,
                update_voltage=True,
                j_idx=j_idx,
                i_idx=i_idx,
                g_e=g_e,
                b_e=b_e,
                log_g=log_g,
                log_b=log_b,
                residual_edge_weight=residual_edge_weight,
                residual_edge_den=residual_edge_den,
            )

        xa_hat, xb_hat = self.readout_a(E_a), self.readout_b(E_b)

        u_hat, v_hat = xa_hat[:, 0], xa_hat[:, 1]
        V_hat_pu = torch.sqrt(u_hat**2 + v_hat**2 + EPS_SQRT)
        theta_hat_rad = torch.atan2(v_hat, u_hat)

        P_hat_pu, Q_hat_pu = xb_hat[:, 0], xb_hat[:, 1]
        P_out = P_hat_pu * (self.s_base / m0)
        Q_out = Q_hat_pu * (self.s_base / m1)
        V_out = V_hat_pu / m2
        theta_out = (theta_hat_rad / DEG2RAD) / m3

        y_pred = torch.stack([P_out, Q_out, V_out, theta_out], dim=1)

        if sl_mask.any():
            y_pred = y_pred.clone()
            slack_theta = y_pred[sl_mask, 3]
            slack_batch = batch[sl_mask]
            graph_slack_shifts = scatter(
                slack_theta, slack_batch, dim=0, dim_size=num_graphs, reduce="mean"
            )
            y_pred[:, 3] = y_pred[:, 3] - graph_slack_shifts[batch]

        mask_given = ~mask
        x_y = _x_norm_to_y_norm(x, maxs_x_node, maxs_y_node)
        y_out = torch.where(mask_given, x_y, y_pred)

        if self.training:
            V_out_pu = y_out[:, 2] * maxs_y_node[:, 2]
            theta_corrected_rad = y_out[:, 3] * maxs_y_node[:, 3] * DEG2RAD
            self._xa_hat = torch.stack(
                [
                    V_out_pu * torch.cos(theta_corrected_rad),
                    V_out_pu * torch.sin(theta_corrected_rad),
                ],
                dim=1,
            )
        else:
            self._xa_hat = None
        return y_out

    def compute_loss(self, data, logits: torch.Tensor) -> torch.Tensor:
        """Compute the loss for the most recent forward pass."""
        mask = getattr(
            data, "mask", torch.ones(logits.size(0), 4, device=logits.device, dtype=torch.bool)
        )
        mask_pred, mask_given = mask, ~mask

        batch = _batch_vector(data, logits.size(0), logits.device)
        num_graphs = int(batch.max().item()) + 1
        maxs_x_node, maxs_y_node = _maxs_per_node(data, batch, num_graphs, logits)

        m3 = maxs_y_node[:, 3].clamp(min=1e-6)
        loss = logits.sum() * 0.0

        # PF targets use V = 0 at PV buses.
        if self._xa_hat is not None:
            V_true_pu = data.y[:, 2] * maxs_y_node[:, 2]
            theta_true_rad = data.y[:, 3] * maxs_y_node[:, 3] * DEG2RAD
            xa_true = torch.stack(
                [V_true_pu * torch.cos(theta_true_rad), V_true_pu * torch.sin(theta_true_rad)],
                dim=1,
            )
            phasor_mask = mask_pred[:, 2] | mask_pred[:, 3]
            if phasor_mask.any():
                loss = loss + self.lambda_phasor * F.mse_loss(
                    self._xa_hat[phasor_mask], xa_true[phasor_mask]
                )

        diff_P_norm = logits[:, 0] - data.y[:, 0]
        diff_Q_norm = logits[:, 1] - data.y[:, 1]
        diff_V_norm = logits[:, 2] - data.y[:, 2]
        diff_theta_norm = wrap_angle_rad((logits[:, 3] - data.y[:, 3]) * m3 * DEG2RAD) / (
            m3 * DEG2RAD
        )

        loss_P = _channel_mse(diff_P_norm, mask_pred[:, 0], logits)
        loss_Q = _channel_mse(diff_Q_norm, mask_pred[:, 1], logits)
        loss_V = _channel_mse(diff_V_norm, mask_pred[:, 2], logits)
        loss_theta = _channel_mse(diff_theta_norm, mask_pred[:, 3], logits)

        loss_polar_chan = (
            self.polar_w_p * loss_P
            + self.polar_w_q * loss_Q
            + self.polar_w_v * loss_V
            + self.polar_w_theta * loss_theta
        )
        if mask_pred.any():
            loss = loss + self.lambda_polar * loss_polar_chan

        # Compare P and Q in dataset units with per-unit estimates.
        if self.training and self._step.item() >= self.warmup_steps:
            P_mix = torch.where(
                mask_given[:, 0],
                data.x[:, 0] * maxs_x_node[:, 0],
                logits[:, 0] * maxs_y_node[:, 0],
            )
            Q_mix = torch.where(
                mask_given[:, 1],
                data.x[:, 1] * maxs_x_node[:, 1],
                logits[:, 1] * maxs_y_node[:, 1],
            )
            V_mix = torch.where(
                mask_given[:, 2],
                data.x[:, 2] * maxs_x_node[:, 2],
                logits[:, 2] * maxs_y_node[:, 2],
            ).clamp(min=1e-6)

            theta_mix_rad = wrap_angle_rad(
                torch.where(
                    mask_given[:, 3],
                    data.x[:, 3] * maxs_x_node[:, 3],
                    logits[:, 3] * maxs_y_node[:, 3],
                )
                * DEG2RAD
            )

            u_mix = V_mix * torch.cos(theta_mix_rad)
            v_mix = V_mix * torch.sin(theta_mix_rad)

            ea_phys = data.edge_attr
            if hasattr(data, "edge_scale") and data.edge_scale is not None:
                ea_phys = ea_phys * data.edge_scale[:2].unsqueeze(0)

            P_known = torch.where(
                mask_given[:, 0], data.x[:, 0] * maxs_x_node[:, 0], torch.zeros_like(data.x[:, 0])
            )
            Q_known = torch.where(
                mask_given[:, 1], data.x[:, 1] * maxs_x_node[:, 1], torch.zeros_like(data.x[:, 1])
            )
            absS_known = torch.sqrt(P_known**2 + Q_known**2 + EPS_NUM)
            valid = (mask_given[:, 0] | mask_given[:, 1]).float()
            raw_scale = (
                (
                    scatter(absS_known * valid, batch, dim=0, dim_size=num_graphs, reduce="sum")
                    / scatter(valid, batch, dim=0, dim_size=num_graphs, reduce="sum").clamp(
                        min=1.0
                    )
                )
                .clamp(min=1.0)
                .detach()
            )

            graph_power_scale = torch.sqrt(raw_scale)

            L_kcl = _kcl_loss_rectangular(
                u_mix,
                v_mix,
                P_mix,
                Q_mix,
                data.edge_index,
                ea_phys,
                mask_given[:, 0],
                mask_given[:, 1],
                batch,
                num_graphs,
                power_scale=graph_power_scale,
                huber_beta=self.kcl_huber_beta,
            )

            lam = (
                min(1.0, (self._step.item() - self.warmup_steps) / max(1, self.warmup_steps))
                * self.lambda_kcl_max
            )
            loss = loss + lam * L_kcl
        if self.training:
            self._step += 1

        return loss
