import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax as geo_softmax


class ConfidenceTransformerConv(MessagePassing):
    def __init__(self, in_channels, out_channels, heads=4, edge_dim=None, dropout=0.2):
        super().__init__(aggr='add', node_dim=0)
        self.H = heads
        self.dk = out_channels
        self.lin_q = nn.Linear(in_channels, heads * out_channels)
        self.lin_k = nn.Linear(in_channels, heads * out_channels)
        self.lin_v = nn.Linear(in_channels, heads * out_channels)
        self.lin_e = nn.Linear(edge_dim, heads * out_channels) if edge_dim is not None else None
        self.dropout = dropout
        self.saving_attn = None          # kept for interpretability (inference.py)

    def forward(self, x, edge_index, edge_attr, conf_bias=None):
        H, dk = self.H, self.dk
        q = self.lin_q(x).view(-1, H, dk)
        k = self.lin_k(x).view(-1, H, dk)
        v = self.lin_v(x).view(-1, H, dk)
        e = self.lin_e(edge_attr).view(-1, H, dk) if self.lin_e is not None else None
        if conf_bias is None:
            conf_bias = x.new_zeros(edge_index.size(1))
        out = self.propagate(edge_index, q=q, k=k, v=v, e=e, conf_bias=conf_bias)
        self.saving_attn = (edge_index, self._alpha.detach())
        return out.reshape(-1, H * dk)

    def message(self, q_i, k_j, v_j, e, conf_bias, index, ptr, size_i):
        if e is not None:
            k_j = k_j + e
            v_j = v_j + e
        # scaled dot-product logit per head : [E, H]
        alpha = (q_i * k_j).sum(dim=-1) / math.sqrt(self.dk)
        # ---- idea 3 : additive confidence bias (same for every head) ----
        alpha = alpha + conf_bias.unsqueeze(-1)
        alpha = geo_softmax(alpha, index, ptr, size_i)      # softmax over j in N(i)
        self._alpha = alpha
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return v_j * alpha.unsqueeze(-1)


class ConfidenceBias(nn.Module):
    """b_ij = -P_ij / tau + (gamma/2)(log c_i + log c_j),  tau = softplus(theta)."""
    def __init__(self, initial_tau=8.0, initial_gamma=1.0):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor([math.log(math.expm1(initial_tau))]))
        self.gamma_raw = nn.Parameter(torch.tensor([math.log(math.expm1(initial_gamma))]))

    def forward(self, edge_pae, plddt, edge_index):
        j, i = edge_index[0], edge_index[1]          # PyG: source=j, target=i
        tau = F.softplus(self.theta) + 1e-3
        gamma = F.softplus(self.gamma_raw)
        confidence = normalize_plddt(plddt)
        ci = confidence[i].clamp_min(1e-4)
        cj = confidence[j].clamp_min(1e-4)
        return -(edge_pae.clamp_min(0.0) / tau) + 0.5 * gamma * (
            torch.log(ci) + torch.log(cj)
        )


class UncertaintyEdge(nn.Module):
    def __init__(
        self, pair_dim=128, pair_proj=32, pae_bins=16, pae_max=32.0,
        use_pair_repr=True,
    ):
        super().__init__()
        self.use_pair_repr = use_pair_repr
        self.pair_proj = nn.Linear(pair_dim, pair_proj) if use_pair_repr else None
        self.pae_bins = pae_bins
        self.pae_max = pae_max

    def forward(self, h_E_geo, edge_pae, edge_contact, edge_pair):
        feats = [h_E_geo]
        if edge_pae is not None:
            feats.append(rbf(edge_pae, D_min=0.0, D_max=self.pae_max, D_count=self.pae_bins))
        if edge_contact is not None:
            feats.append(edge_contact.unsqueeze(-1))
        if self.use_pair_repr and edge_pair is not None:
            feats.append(self.pair_proj(edge_pair))
        return torch.cat([f for f in feats if f is not None], dim=-1)


class SeqBranch(nn.Module):
    """Structure-independent branch s_i = MLP(z_i) from the AF3 single embedding."""
    def __init__(self, in_dim, hidden):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden)
        )

    def forward(self, z):
        return self.mlp(z)


class ConfidenceGate(nn.Module):
    """Confidence-prior gate with alpha -> 0/1 as pLDDT -> 0/1."""
    def __init__(self, hidden):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden + 1, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1)
        )

    def forward(self, g, plddt):
        confidence = normalize_plddt(plddt).unsqueeze(-1)
        confidence_logit = torch.logit(confidence.clamp(1e-4, 1.0 - 1e-4))
        learned_logit = self.mlp(torch.cat([g, confidence], dim=-1))
        return torch.sigmoid(learned_logit + confidence_logit)


class EdgeMLP(nn.Module):
    def __init__(self, num_hidden, dropout=0.2):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(num_hidden)
        self.W11 = nn.Linear(3 * num_hidden, num_hidden, bias=True)
        self.act = nn.GELU()

    def forward(self, h_V, edge_index, h_E):
        src, dst = edge_index[0], edge_index[1]
        h_EV = torch.cat([h_V[src], h_E, h_V[dst]], dim=-1)
        h_E = self.norm(h_E + self.dropout(self.act(self.W11(h_EV))))
        return h_E


class Context(nn.Module):
    def __init__(self, num_hidden):
        super().__init__()
        self.V_MLP_g = nn.Sequential(
            nn.Linear(num_hidden, num_hidden), nn.ReLU(),
            nn.Linear(num_hidden, num_hidden), nn.Sigmoid())

    def forward(self, h_V, batch_id):
        c_V = scatter_mean(h_V, batch_id, dim=0)
        return h_V * self.V_MLP_g(c_V[batch_id])


class ConfidenceGNNLayer(nn.Module):
    def __init__(self, num_hidden, context=False, dropout=0.2, num_heads=4):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(num_hidden)
        self.attention = ConfidenceTransformerConv(
            in_channels=num_hidden, out_channels=num_hidden // num_heads,
            heads=num_heads, edge_dim=num_hidden, dropout=dropout)
        self.edge_update = EdgeMLP(num_hidden, dropout)
        if context:
            self.context = Context(num_hidden)
        self.saving_attn = None

    def forward(self, h_V, edge_index, h_E, batch_id, conf_bias=None):
        dh = self.attention(h_V, edge_index, h_E, conf_bias=conf_bias)
        self.saving_attn = self.attention.saving_attn
        h_V = self.norm(h_V + self.dropout(dh))
        h_E = self.edge_update(h_V, edge_index, h_E)
        if hasattr(self, 'context'):
            h_V = self.context(h_V, batch_id)
        return h_V, h_E


class Graph_encoder(nn.Module):
    def __init__(self, hidden_dim, num_layers=4, drop_rate=0.2, context=False):
        super().__init__()
        self.node_embedding = nn.LazyLinear(hidden_dim)
        self.edge_embedding = nn.LazyLinear(hidden_dim)
        self.norm_nodes = nn.LayerNorm(hidden_dim)
        self.norm_edges = nn.LayerNorm(hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.W_e = nn.Linear(hidden_dim, hidden_dim)
        self.layers = nn.ModuleList(
            ConfidenceGNNLayer(hidden_dim, dropout=drop_rate, num_heads=4, context=context)
            for _ in range(num_layers))

    def forward(self, h_V, edge_index, h_E, batch_id, conf_bias=None):
        h_V = self.W_v(self.norm_nodes(self.node_embedding(h_V)))
        h_E = self.W_e(self.norm_edges(self.edge_embedding(h_E)))
        for layer in self.layers:
            h_V, h_E = layer(h_V, edge_index, h_E, batch_id, conf_bias=conf_bias)
        return h_V



class GraphModel(nn.Module):
    def __init__(self, hidden_dim, num_layers, dropout, device,
                 node_geo_features=None, edge_geo_features=None,
                 af3_dim=384, pair_dim=128,
                 use_pair_edge=True, use_pair_repr=True,
                 use_conf_attn=True):
        super().__init__()
        self.af3_dim = af3_dim
        self.use_pair_edge = use_pair_edge
        self.use_pair_repr = use_pair_repr
        self.use_conf_attn = use_conf_attn
        self.h_V_dropout = nn.Dropout(dropout / 2)

        context = True
        self.Graph_encoder = Graph_encoder(hidden_dim, num_layers, dropout, context=context)

        # idea 2
        self.edge_feature = (
            UncertaintyEdge(pair_dim=pair_dim, use_pair_repr=use_pair_repr)
            if use_pair_edge else None
        )
        # idea 3
        self.conf_bias = ConfidenceBias() if use_conf_attn else None


        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2, bias=False), nn.ELU(),
            nn.Linear(hidden_dim // 2, 2, bias=True))

        self.node_geo_features = node_geo_features
        self.edge_geo_features = edge_geo_features
        self.to(device)

    def forward(self, X, h_V, edge_index, batch_id,
                sequence_id=None,
                plddt=None, edge_pae=None, edge_contact=None, edge_pair=None,
                node_mask=None):
        # geometric features (unchanged)
        h_V_geo, h_E_geo = get_geo_feat(
            X, edge_index, self.node_geo_features, self.edge_geo_features,
            batch_id=batch_id, sequence_id=sequence_id,
        )
        if node_mask is not None:
            node_mask = node_mask.bool().reshape(-1)
            h_V = h_V.clone()
            h_V[node_mask] = 0.0
            if h_V_geo is not None:
                h_V_geo = h_V_geo.clone()
                h_V_geo[node_mask] = 0.0

        # ---- idea 2 : uncertainty-aware edge features ----
        if self.use_pair_edge:
            h_E = self.edge_feature(h_E_geo, edge_pae, edge_contact, edge_pair)
        else:
            h_E = h_E_geo

        # structure-branch node input
        z = h_V[:, :self.af3_dim]                       # AF3 single embedding slice
        h_V_struct = self.h_V_dropout(h_V)
        if h_V_geo is not None:
            h_V_struct = torch.cat([h_V_struct, h_V_geo], dim=-1)

        conf_bias = None
        if self.use_conf_attn and edge_pae is not None and plddt is not None:
            conf_bias = self.conf_bias(edge_pae, plddt, edge_index)

        g = self.Graph_encoder(h_V_struct, edge_index, h_E, batch_id, conf_bias=conf_bias)


        return self.head(g)


def build_model(args):
    return GraphModel(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        node_geo_features=getattr(
            args, 'node_geo_features',
            ['node_angles', 'node_dist', 'node_direction'],
        ),
        edge_geo_features=getattr(
            args, 'edge_geo_features',
            ['pos_embeddings', 'edge_orientation', 'edge_dist', 'edge_direction'],
        ),
        af3_dim=getattr(args, 'af3_dim', 384),
        pair_dim=getattr(args, 'pair_dim', 128),
        use_pair_edge=getattr(args, 'use_pair_edge', True),
        use_pair_repr=getattr(args, 'use_pair_repr', True),
        use_conf_attn=getattr(args, 'use_conf_attn', True),
        device=args.device,
    )


"""
Geometric feature helpers
"""
def get_geo_feat(
    X, edge_index, node_geo_features=None, edge_geo_features=None,
    batch_id=None, sequence_id=None,
):
    pos_embeddings = positional_embeddings(edge_index)
    node_angles = get_angle(X, batch_id=batch_id, sequence_id=sequence_id)
    node_dist, edge_dist = get_distance(X, edge_index)
    node_direction, edge_direction, edge_orientation = get_direction_orientation(X, edge_index)
    nodes = {'node_angles': node_angles, 'node_dist': node_dist, 'node_direction': node_direction}
    edges = {'pos_embeddings': pos_embeddings, 'edge_orientation': edge_orientation,
             'edge_dist': edge_dist, 'edge_direction': edge_direction}
    geo_node_feat = torch.cat([nodes[n] for n in node_geo_features], dim=-1) if node_geo_features else None
    geo_edge_feat = torch.cat([edges[n] for n in edge_geo_features], dim=-1) if edge_geo_features else None
    return geo_node_feat, geo_edge_feat


def positional_embeddings(edge_index, num_embeddings=16):
    d = edge_index[0] - edge_index[1]
    frequency = torch.exp(torch.arange(0, num_embeddings, 2, dtype=torch.float32, device=edge_index.device)
                          * -(np.log(10000.0) / num_embeddings))
    angles = d.unsqueeze(-1) * frequency
    return torch.cat((torch.cos(angles), torch.sin(angles)), -1)


def compute_dihedral_atan2(a, b, c, d):
    b0, b1, b2 = a - b, c - b, d - c
    b1 = F.normalize(b1, dim=-1)
    v = b0 - torch.sum(b0 * b1, dim=-1, keepdim=True) * b1
    w = b2 - torch.sum(b2 * b1, dim=-1, keepdim=True) * b1
    x = torch.sum(v * w, dim=-1)
    y = torch.sum(torch.cross(b1, v, dim=-1) * w, dim=-1)
    return torch.atan2(y, x)


def get_angle(X, batch_id=None, sequence_id=None, eps=1e-7):
    if batch_id is not None:
        if sequence_id is None:
            sequence_id = torch.zeros_like(batch_id)
        boundaries = torch.ones(X.shape[0], dtype=torch.bool, device=X.device)
        boundaries[1:] = (
            (batch_id[1:] != batch_id[:-1])
            | (sequence_id[1:] != sequence_id[:-1])
        )
        starts = boundaries.nonzero(as_tuple=False).flatten().tolist()
        starts.append(X.shape[0])
        output = X.new_zeros((X.shape[0], 12))
        for start, end in zip(starts[:-1], starts[1:]):
            output[start:end] = get_angle(X[start:end], eps=eps)
        return output

    num_res = X.shape[0]
    if num_res < 2:
        return torch.zeros(num_res, 12, device=X.device, dtype=X.dtype)
    atoms = X[:, :3].reshape(-1, 3)
    dX = atoms[1:] - atoms[:-1]
    U = F.normalize(dX, dim=-1)
    N, CA, C = X[:, 0], X[:, 1], X[:, 2]
    dihedrals = torch.zeros(num_res, 3, device=X.device, dtype=X.dtype)
    dihedrals[1:, 0] = compute_dihedral_atan2(C[:-1], N[1:], CA[1:], C[1:])
    dihedrals[:-1, 1] = compute_dihedral_atan2(N[:-1], CA[:-1], C[:-1], N[1:])
    dihedrals[:-1, 2] = compute_dihedral_atan2(CA[:-1], C[:-1], N[1:], CA[1:])
    dihedral_feats = torch.cat([torch.cos(dihedrals), torch.sin(dihedrals)], dim=1)
    u_2, u_1 = U[:-2], U[1:-1]
    cosD = torch.clamp((u_2 * u_1).sum(-1), -1 + eps, 1 - eps)
    D = F.pad(torch.acos(cosD), [1, 2]).reshape(-1, 3)
    bond_angle_feats = torch.cat([torch.cos(D), torch.sin(D)], dim=1)
    return torch.cat([dihedral_feats, bond_angle_feats], dim=1)


def rbf(D, D_min=0., D_max=20., D_count=16):
    D_mu = torch.linspace(D_min, D_max, D_count, device=D.device).view([1, -1])
    D_sigma = (D_max - D_min) / D_count
    return torch.exp(-((D.unsqueeze(-1) - D_mu) / D_sigma) ** 2)


def get_distance(X, edge_index):
    dist_vec = (X[:, :, None, :] - X[:, None, :, :]).norm(dim=-1)
    diag_mask = torch.triu(
        torch.ones(5, 5, dtype=torch.bool, device=X.device), diagonal=1
    )
    node_dist = rbf(dist_vec[:, diag_mask]).reshape(X.shape[0], -1)
    edge_vec = (X[edge_index[0], :, None, :] - X[edge_index[1], None, :, :]).norm(dim=-1)
    edge_dist = rbf(edge_vec).reshape(edge_vec.shape[0], -1)
    return node_dist, edge_dist


def get_direction_orientation(X, edge_index):
    X_N, X_Ca, X_C = X[:, 0], X[:, 1], X[:, 2]
    u = F.normalize(X_Ca - X_N, dim=-1)
    v = F.normalize(X_C - X_Ca, dim=-1)
    b = F.normalize(u - v, dim=-1)
    n = F.normalize(torch.cross(u, v, dim=-1), dim=-1)
    local_frame = torch.stack([b, n, torch.cross(b, n, dim=-1)], dim=-1)
    node_j, node_i = edge_index
    t = F.normalize(X[:, [0, 2, 3, 4]] - X_Ca.unsqueeze(1), dim=-1)
    node_direction = torch.matmul(t, local_frame).reshape(t.shape[0], -1)
    t = F.normalize(X[node_j] - X_Ca[node_i].unsqueeze(1), dim=-1)
    edge_direction_ji = torch.matmul(t, local_frame[node_i]).reshape(t.shape[0], -1)
    t = F.normalize(X[node_i] - X_Ca[node_j].unsqueeze(1), dim=-1)
    edge_direction_ij = torch.matmul(t, local_frame[node_j]).reshape(t.shape[0], -1)
    edge_direction = torch.cat([edge_direction_ji, edge_direction_ij], dim=-1)
    r = torch.matmul(local_frame[node_i].transpose(-1, -2), local_frame[node_j])
    return node_direction, edge_direction, quaternions(r)


def quaternions(R):
    diag = torch.diagonal(R, dim1=-2, dim2=-1)
    Rxx, Ryy, Rzz = diag.unbind(-1)
    magnitudes = 0.5 * torch.sqrt(torch.abs(1 + torch.stack(
        [Rxx - Ryy - Rzz, -Rxx + Ryy - Rzz, -Rxx - Ryy + Rzz], -1)))
    _R = lambda i, j: R[:, i, j]
    signs = torch.sign(torch.stack([_R(2, 1) - _R(1, 2), _R(0, 2) - _R(2, 0), _R(1, 0) - _R(0, 1)], -1))
    xyz = signs * magnitudes
    w = torch.sqrt(F.relu(1 + diag.sum(-1, keepdim=True))) / 2.
    return F.normalize(torch.cat((xyz, w), -1), dim=-1)


def normalize_plddt(plddt):
    """Accept pLDDT stored either in [0, 1] or the conventional [0, 100]."""
    plddt = plddt.to(dtype=torch.float32)
    scale = torch.where(
        plddt.detach().amax() > 1.5,
        plddt.new_tensor(100.0),
        plddt.new_tensor(1.0),
    )
    return (plddt / scale).clamp(0.0, 1.0)
