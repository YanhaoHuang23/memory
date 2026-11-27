# emt_online_token_memory.py
# EmT (graph->token + transformer) + FANKey-based Online Token Memory
#
# Method type:
#   - token-level online memory
#   - train-online / test-frozen protocol
#
# Key properties:
#   - memory persists across forward passes within a fold
#   - memory should be reset at fold boundary (e.g., each LOSO fold)
#   - read uses snapshot to avoid inplace autograd issues
#   - write is done in no_grad
#   - write score = lam * novelty + (1-lam) * importance
#   - importance can be energy-based or step-level delta-based
#   - read gate suppresses low-similarity noisy memory retrieval
#
# Important clarification:
#   - this is NOT a sample-level prototype bank
#   - this is NOT a pure temporal state accumulation module
#   - this is a persistent online retrieval memory at token/time-step level

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.nn.utils import weight_norm
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ---------------------------
# FANKey retrieval key encoder
# ---------------------------
class FANKeyEncoder(nn.Module):
    """
    FANKey-based retrieval key encoder.

    Input:
        q: token representation of shape (B, D)

    Output:
        key_p: periodic retrieval key, shape (B, Dk)
        key_g: auxiliary aperiodic component, shape (B, Dg)

    Notes:
        - key_p is used for memory retrieval and novelty computation
        - key_g is retained for extensibility / auxiliary analysis
    """
    def __init__(self, dim, p_ratio=0.25, use_p_bias=True):
        super().__init__()
        assert 0 < p_ratio < 0.5

        p_dim = max(1, int(dim * p_ratio))
        g_dim = dim - 2 * p_dim
        if g_dim < 1:
            p_dim = max(1, (dim - 1) // 2)
            g_dim = dim - 2 * p_dim

        self.dim = dim
        self.p_dim = p_dim
        self.g_dim = g_dim
        self.kp_dim = 2 * p_dim

        self.lin_p = nn.Linear(dim, p_dim, bias=use_p_bias)
        self.lin_g = nn.Linear(dim, g_dim, bias=True)

        nn.init.kaiming_uniform_(self.lin_p.weight, nonlinearity="relu")
        nn.init.kaiming_uniform_(self.lin_g.weight, nonlinearity="relu")
        if self.lin_p.bias is not None:
            nn.init.zeros_(self.lin_p.bias)
        nn.init.zeros_(self.lin_g.bias)

    def forward(self, q):
        p = self.lin_p(q)                  # (B, p_dim)
        g = F.gelu(self.lin_g(q))          # (B, g_dim)
        key_p = torch.cat([torch.cos(p), torch.sin(p)], dim=-1)  # (B, 2*p_dim)
        key_g = g
        return key_p, key_g


# ---------------------------
# Gated Residual Fusion
# ---------------------------
class GatedResidualFuse(nn.Module):
    """
    Gated residual fusion: when memory read is uninformative, the gate
    learns to fall back to the original query, avoiding noise injection.

        out = g * transform([q, read]) + (1 - g) * q

    bypass_init_bias: negative value makes gate start near 0 (bypass mode),
        so memory read must prove useful via gradient before being trusted.
        Default -2.0 for conservative bypass (sigmoid(-2) ≈ 0.12).
    """
    def __init__(self, dim, bypass_init_bias=-2.0):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid(),
        )
        self.transform = nn.Linear(dim * 2, dim)

        if bypass_init_bias != 0.0:
            nn.init.constant_(self.gate[0].bias, bypass_init_bias)

    def forward(self, q, read):
        combined = torch.cat([q, read], dim=-1)
        g = self.gate(combined)
        h = self.transform(combined)
        return g * h + (1.0 - g) * q


# ---------------------------
# Online token memory with FANKey retrieval
# ---------------------------
class OnlineTokenMemoryFAN(nn.Module):
    """
    Token-level online memory with FANKey retrieval.

    This module maintains a persistent memory bank across forward passes
    within a training fold.

    Protocol:
      - training : mem_update=True  (online write enabled)
      - testing  : mem_update=False (read-only frozen memory)
      - reset() should be called at fold boundary

    Memory granularity:
      - memory items are token-level representations, not sample-level prototypes

    Write score:
      score = lam * novelty + (1 - lam) * importance

    importance_mode:
      - "energy": ||q_t||
      - "delta" : ||q_t - q_{t-1}||

    Notes:
      - delta is a step-level intra-sequence token difference
      - this module is NOT a sample-level prototype bank
      - this module is NOT trial-wise temporal state accumulation
    """
    def __init__(
        self,
        dim,
        mem_size=128,
        p_ratio=0.25,
        lam=0.6,
        write_tau=0.25,
        mem_temperature=1.0,
        mem_topk=None,               # None=full softmax, int=topk
        read_sim_tau=0.30,           # read gate threshold
        importance_mode="delta",     # "energy" or "delta"
        imp_alpha=1.0,
        write_max_per_step=1,        # per time step: write at most K tokens across batch
        eps=1e-6
    ):
        super().__init__()
        self.dim = dim
        self.mem_size = mem_size
        self.lam = lam
        self.write_tau = write_tau
        self.mem_temperature = mem_temperature
        self.mem_topk = mem_topk
        self.read_sim_tau = read_sim_tau
        self.importance_mode = importance_mode
        self.imp_alpha = imp_alpha
        self.write_max_per_step = write_max_per_step
        self.eps = eps

        self.key_encoder = FANKeyEncoder(dim, p_ratio=p_ratio)
        kp_dim = self.key_encoder.kp_dim

        self.fuse = GatedResidualFuse(dim, bypass_init_bias=-2.0)

        # Persistent token memory bank shared within current fold
        self.register_buffer("mem_kp", torch.zeros(mem_size, kp_dim), persistent=True)
        self.register_buffer("mem_v",  torch.zeros(mem_size, dim),    persistent=True)
        self.register_buffer("mem_sc", torch.full((mem_size,), -1e9), persistent=True)
        self.register_buffer("mem_len", torch.zeros((), dtype=torch.long), persistent=True)

    @staticmethod
    def _cosine_sim(q, k, eps=1e-6):
        """
        q: (B, d)
        k: (M, d)
        return: (B, M)
        """
        qn = q / (q.norm(dim=-1, keepdim=True) + eps)
        kn = k / (k.norm(dim=-1, keepdim=True) + eps)
        return qn @ kn.t()

    def reset(self):
        with torch.no_grad():
            self.mem_kp.zero_()
            self.mem_v.zero_()
            self.mem_sc.fill_(-1e9)
            self.mem_len.zero_()

    def _snapshot(self):
        """
        Snapshot only valid prefix [0:mem_len] to reduce clone cost.
        """
        M = int(self.mem_len.item())
        if M <= 0:
            return None, None, 0
        kp = self.mem_kp[:M].detach().clone()
        vv = self.mem_v[:M].detach().clone()
        return kp, vv, M

    def _read_from_snap(self, q_kp, kp_snap, v_snap, M):
        """
        q_kp: (B, kp_dim)
        kp_snap: (M, kp_dim)
        v_snap:  (M, D)
        """
        B = q_kp.size(0)
        D = v_snap.size(-1) if M > 0 else self.dim
        if M <= 0:
            return torch.zeros((B, D), device=q_kp.device, dtype=q_kp.dtype)

        sims = self._cosine_sim(q_kp, kp_snap, eps=self.eps)  # (B,M)
        max_sim = sims.max(dim=-1).values                     # (B,)
        can_read = max_sim >= self.read_sim_tau

        if not can_read.any():
            return torch.zeros((B, D), device=q_kp.device, dtype=q_kp.dtype)

        if self.mem_topk is not None and self.mem_topk > 0:
            k = min(self.mem_topk, M)
            topv, topi = torch.topk(sims, k=k, dim=-1)                  # (B,k)
            attn = torch.softmax(topv / self.mem_temperature, dim=-1)   # (B,k)
            gathered = v_snap[topi]                                     # (B,k,D)
            read_all = torch.einsum("bk,bkd->bd", attn, gathered)
        else:
            attn = torch.softmax(sims / self.mem_temperature, dim=-1)   # (B,M)
            read_all = attn @ v_snap                                     # (B,D)

        read = torch.where(can_read.unsqueeze(-1), read_all,
                           torch.zeros_like(read_all))
        return read

    def _novelty_from_snap(self, q_kp, kp_snap, M):
        """
        novelty = 1 - max_sim
        """
        if M <= 0:
            return torch.ones((q_kp.size(0),), device=q_kp.device, dtype=q_kp.dtype)
        sims = self._cosine_sim(q_kp, kp_snap, eps=self.eps)  # (B,M)
        max_sim = sims.max(dim=-1).values
        return 1.0 - max_sim

    def _write_one(self, kp_vec, v_vec, score):
        """
        kp_vec: (kp_dim,) detached
        v_vec : (D,) detached
        score : float
        """
        if self.mem_len.item() < self.mem_size:
            idx = int(self.mem_len.item())
            self.mem_kp[idx].copy_(kp_vec)
            self.mem_v[idx].copy_(v_vec)
            self.mem_sc[idx] = score
            self.mem_len += 1
        else:
            j = int(torch.argmin(self.mem_sc).item())
            if score > float(self.mem_sc[j].item()):
                self.mem_kp[j].copy_(kp_vec)
                self.mem_v[j].copy_(v_vec)
                self.mem_sc[j] = score

    def forward(self, x, mem_update=True):
        """
        Args:
            x: token sequence of shape (B, S, D)
            mem_update:
                True  -> enable online memory write (training mode)
                False -> disable write, read-only frozen memory (test mode)

        Returns:
            memory-enhanced token sequence of shape (B, S, D)

        Behavior:
            For each time step t:
              1. read from persistent token memory using q_t
              2. fuse q_t with retrieved memory vector
              3. optionally write q_t into memory if mem_update=True
        """
        B, S, D = x.shape
        outs = []
        prev_q = None

        for t in range(S):
            q = x[:, t, :]                 # (B,D)
            q_kp, _ = self.key_encoder(q)  # (B,kp_dim)

            # READ uses snapshot
            kp_snap, v_snap, M = self._snapshot()
            if M > 0:
                read = self._read_from_snap(q_kp, kp_snap, v_snap, M)  # (B,D)
            else:
                read = torch.zeros((B, D), device=q.device, dtype=q.dtype)

            h = self.fuse(q, read)  # (B,D)
            outs.append(h.unsqueeze(1))

            # WRITE in no_grad
            if mem_update:
                with torch.no_grad():
                    if M > 0:
                        novelty = self._novelty_from_snap(q_kp, kp_snap, M)  # (B,)
                    else:
                        novelty = torch.ones((B,), device=q.device, dtype=q.dtype)

                    if self.importance_mode == "energy":
                        imp_raw = q.norm(dim=-1)
                    else:  # "delta"
                        if prev_q is None:
                            imp_raw = q.norm(dim=-1)
                        else:
                            imp_raw = (q - prev_q).norm(dim=-1)

                    importance = torch.sigmoid(self.imp_alpha * imp_raw)   # (B,)
                    score = self.lam * novelty + (1.0 - self.lam) * importance

                    k_write = min(self.write_max_per_step, B)
                    topv, topi = torch.topk(score, k=k_write, dim=0)

                    for j in range(k_write):
                        si = float(topv[j].item())
                        if (si <= self.write_tau) and (t != 0):
                            continue
                        bi = int(topi[j].item())
                        self._write_one(q_kp[bi].detach(), q[bi].detach(), si)

            prev_q = q.detach()

        return torch.cat(outs, dim=1)  # (B,S,D)


# ---------------------------
# Graph modules (same as EmT)
# ---------------------------
class GCN(Module):
    def __init__(self, in_features, out_features, bias=True):
        super(GCN, self).__init__()
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = Parameter(torch.FloatTensor(out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, data):
        graph, adj = data
        adj = self.norm_adj(adj)
        support = torch.matmul(graph, self.weight)
        out = torch.matmul(adj, support)
        if self.bias is not None:
            out = F.relu(out + self.bias)
        else:
            out = F.relu(out)
        return (out, adj)

    def norm_adj(self, adj):
        rowsum = torch.sum(adj, dim=-1)
        mask = (rowsum == 0).float()
        rowsum = rowsum + mask
        d_inv_sqrt = torch.pow(rowsum, -0.5)
        d_mat_inv_sqrt = torch.diag_embed(d_inv_sqrt)
        return torch.mm(torch.mm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)


class ChebyNet(Module):
    def __init__(self, K, in_feature, out_feature):
        super(ChebyNet, self).__init__()
        self.K = K
        self.filter_weight = nn.Parameter(torch.FloatTensor(K, 1, in_feature, out_feature), requires_grad=True)
        self.filter_bias = nn.Parameter(torch.zeros((1, 1, out_feature), dtype=torch.float32), requires_grad=True)
        nn.init.normal_(self.filter_weight, 0, 0.1)
        nn.init.normal_(self.filter_bias, 0, 0.1)

    def get_L(self, adj):
        degree = torch.sum(adj, dim=1)
        degree_norm = torch.div(1.0, torch.sqrt(degree) + 1.0e-5)
        degree_matrix = torch.diag(degree_norm)
        L = - torch.matmul(torch.matmul(degree_matrix, adj), degree_matrix)
        return L

    def chebyshev(self, x, L):
        x1 = torch.matmul(L, x)
        x_ = torch.stack((x, x1), dim=1)
        if self.K > 1:
            for k in range(2, self.K):
                x_current = 2 * torch.matmul(L, x_[:, -1]) - x_[:, -2]
                x_ = torch.cat((x_, x_current.unsqueeze(1)), dim=1)

        x_ = x_.permute(1, 0, 2, 3)  # (K,B,C,F)
        out = torch.matmul(x_, self.filter_weight)  # (K,B,C,outF)
        out = torch.sum(out, dim=0)                 # (B,C,outF)
        out = F.relu(out + self.filter_bias)
        return out

    def forward(self, data):
        x, adj = data
        L = self.get_L(adj)
        out = self.chebyshev(x, L)
        return (out, adj)


class GraphEncoder(nn.Module):
    def __init__(self, num_layers, num_node, in_features, out_features, K,
                 graph2token='Linear', encoder_type='Cheby'):
        super().__init__()
        assert graph2token in ['Linear', 'AvgPool', 'MaxPool', 'Flatten']
        self.graph2token = graph2token
        self.K = K

        if graph2token == 'Linear':
            self.tokenizer = nn.Linear(num_node * out_features, out_features)
        else:
            self.tokenizer = None

        layers = []
        for i in range(num_layers):
            fin = in_features if i == 0 else out_features
            layers.append(self.get_layer(encoder_type, fin, out_features))
        self.encoder = nn.Sequential(*layers)

    def get_layer(self, encoder_type, in_features, out_features):
        assert encoder_type in ['Cheby', 'GCN']
        return GCN(in_features, out_features) if encoder_type == 'GCN' else ChebyNet(self.K, in_features, out_features)

    def forward(self, x, adj):
        x, _ = self.encoder((x, adj))
        if self.tokenizer is not None:
            return self.tokenizer(x.view(x.size(0), -1))
        if self.graph2token == 'AvgPool':
            return torch.mean(x, dim=-1)
        if self.graph2token == 'MaxPool':
            return torch.max(x, dim=-1)[0]
        return x.view(x.size(0), -1)


# ---------------------------
# Transformer (same as EmT)
# ---------------------------
class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x):
        return self.fn(self.norm(x))


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, anchor=3, dropout=0., alpha=0.25):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.attend = nn.Softmax(dim=-1)

        anchor = int(anchor)
        self.STA = nn.Sequential(
            nn.Dropout(alpha * dropout),
            weight_norm(nn.Conv2d(self.heads, self.heads, (anchor, 1),
                                  stride=1, padding=(int(0.5*(anchor-1)), 0))),
        )
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = [rearrange(t, 'b n (h d) -> b h n d', h=self.heads) for t in qkv]
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(dots)
        out = torch.matmul(attn, v)
        out = self.STA(out)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class TTransformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0., alpha=0.25):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout, alpha=alpha)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout)),
            ]) for _ in range(depth)
        ])

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


# ---------------------------
# EmT + online token memory
# ---------------------------
class EmT_OnlineTokenMemory(nn.Module):
    """
    EmT backbone + token-level online memory + transformer classifier

    Pipeline:
        graph/token encoder -> online token memory -> transformer -> classifier

    Notes:
        - memory bank is token-level and persistent within a fold
        - train-time: online memory update enabled
        - test-time : memory frozen, read-only
    """
    def __init__(
        self,
        layers_graph=(1, 2),
        layers_transformer=4,
        num_adj=2,
        num_chan=62,
        num_feature=5,
        hidden_graph=32,
        K=2,
        num_head=8,
        dim_head=16,
        dropout=0.25,
        num_class=3,
        alpha=0.25,
        graph2token='Linear',
        encoder_type='Cheby',
        # memory hparams
        mem_size=128,
        mem_lam=0.6,
        mem_write_tau=0.25,
        mem_p_ratio=0.25,
        mem_topk=None,
        mem_temperature=1.0,
        read_sim_tau=0.30,
        importance_mode="delta",
        imp_alpha=1.0,
        write_max_per_step=1,
        # write switch
        mem_update=True,
    ):
        super().__init__()
        self.graph_encoder_type = encoder_type
        self.num_feature = num_feature
        self.mem_update = bool(mem_update)

        self.GE1 = GraphEncoder(layers_graph[0], num_chan, num_feature, hidden_graph, K, graph2token, encoder_type)
        self.GE2 = GraphEncoder(layers_graph[1], num_chan, num_feature, hidden_graph, K, graph2token, encoder_type)

        self.adjs = nn.Parameter(torch.FloatTensor(num_adj, num_chan, num_chan), requires_grad=True)
        nn.init.xavier_uniform_(self.adjs)

        token_dim = hidden_graph
        if graph2token in ['AvgPool', 'MaxPool']:
            token_dim = num_chan
        if graph2token == 'Flatten':
            token_dim = num_chan * hidden_graph

        self.to_GNN_out = nn.Linear(num_chan * num_feature, token_dim, bias=False)

        self.memory = OnlineTokenMemoryFAN(
            dim=token_dim,
            mem_size=mem_size,
            p_ratio=mem_p_ratio,
            lam=mem_lam,
            write_tau=mem_write_tau,
            mem_temperature=mem_temperature,
            mem_topk=mem_topk,
            read_sim_tau=read_sim_tau,
            importance_mode=importance_mode,
            imp_alpha=imp_alpha,
            write_max_per_step=write_max_per_step,
        )

        self.transformer = TTransformer(
            dim=token_dim,
            depth=layers_transformer,
            heads=num_head,
            dim_head=dim_head,
            mlp_dim=dim_head,
            dropout=dropout,
            alpha=alpha
        )
        self.cls = nn.Linear(token_dim, num_class)

    def reset_memory(self):
        self.memory.reset()

    def set_mem_update(self, flag: bool):
        self.mem_update = bool(flag)

    def get_adj(self, self_loop=True):
        n = self.adjs.shape[-1]
        adj = F.relu(self.adjs + self.adjs.transpose(2, 1))
        if self_loop:
            adj = adj + torch.eye(n, device=adj.device)
        return adj

    def forward(self, x, mem_update=None):
        """
        x: (B,S,C,F)
        mem_update:
          - None: use self.mem_update
          - True/False: override
        """
        if mem_update is None:
            mem_update = self.mem_update

        B, S, C, Fdim = x.shape
        if Fdim != self.num_feature:
            raise ValueError(f"[EmT_OnlineTokenMemory] num_feature mismatch: got {Fdim}, expected {self.num_feature}")

        x = rearrange(x, 'b s c f -> (b s) c f')  # (B*S,C,F)

        if self.graph_encoder_type == 'Cheby':
            adjs = self.get_adj(self_loop=False)
        else:
            adjs = self.get_adj(self_loop=True)

        x_flat = self.to_GNN_out(x.view(x.size(0), -1))
        x1 = self.GE1(x, adjs[0])
        x2 = self.GE2(x, adjs[1])
        tok = torch.mean(torch.stack([x_flat, x1, x2], dim=1), dim=1)  # (B*S,D)

        tok = rearrange(tok, '(b s) d -> b s d', b=B, s=S)  # (B,S,D)

        tok = self.memory(tok, mem_update=mem_update)
        tok = self.transformer(tok)
        out = tok.mean(dim=1)
        return self.cls(out)


if __name__ == "__main__":
    x = torch.randn(8, 20, 62, 5).to(DEVICE)
    model = EmT_OnlineTokenMemory(num_feature=5, num_class=3, mem_size=64).to(DEVICE)
    model.reset_memory()
    y = model(x, mem_update=True)
    print(y.shape)