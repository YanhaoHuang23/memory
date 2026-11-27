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
        importance_norm="batch",     # "raw" keeps the old sigmoid(norm) behavior
        imp_alpha=1.0,
        write_max_per_step=1,        # per time step: write at most K tokens across batch
        # clinical/audit extensions
        n_classes=None,
        class_balanced=False,
        subject_balanced=False,
        site_balanced=False,
        balance_strength=0.05,
        transition_write=False,
        transition_ema_alpha=0.3,
        bypass_init_bias=-2.0,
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
        self.importance_norm = importance_norm
        self.imp_alpha = imp_alpha
        self.write_max_per_step = write_max_per_step
        self.n_classes = n_classes
        self.class_balanced = bool(class_balanced)
        self.subject_balanced = bool(subject_balanced)
        self.site_balanced = bool(site_balanced)
        self.balance_strength = float(balance_strength)
        self.transition_write = bool(transition_write)
        self.transition_ema_alpha = float(transition_ema_alpha)
        self.eps = eps

        self.key_encoder = FANKeyEncoder(dim, p_ratio=p_ratio)
        kp_dim = self.key_encoder.kp_dim

        self.fuse = GatedResidualFuse(dim, bypass_init_bias=bypass_init_bias)

        # Persistent token memory bank shared within current fold
        self.register_buffer("mem_kp", torch.zeros(mem_size, kp_dim), persistent=True)
        self.register_buffer("mem_v",  torch.zeros(mem_size, dim),    persistent=True)
        self.register_buffer("mem_sc", torch.full((mem_size,), -1e9), persistent=True)
        self.register_buffer("mem_y", torch.full((mem_size,), -1, dtype=torch.long), persistent=True)
        self.register_buffer("mem_subject", torch.full((mem_size,), -1, dtype=torch.long), persistent=True)
        self.register_buffer("mem_site", torch.full((mem_size,), -1, dtype=torch.long), persistent=True)
        self.register_buffer("mem_step", torch.full((mem_size,), -1, dtype=torch.long), persistent=True)
        self.register_buffer("mem_conf", torch.full((mem_size,), -1.0), persistent=True)
        self.register_buffer("mem_len", torch.zeros((), dtype=torch.long), persistent=True)
        self.register_buffer("_write_clock", torch.zeros((), dtype=torch.long), persistent=True)
        self.register_buffer("_ema_ctx", torch.zeros(dim), persistent=False)
        self.register_buffer("_ema_initialized", torch.zeros((), dtype=torch.bool), persistent=False)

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
            self.mem_y.fill_(-1)
            self.mem_subject.fill_(-1)
            self.mem_site.fill_(-1)
            self.mem_step.fill_(-1)
            self.mem_conf.fill_(-1.0)
            self.mem_len.zero_()
            self._write_clock.zero_()
            self._ema_ctx.zero_()
            self._ema_initialized.fill_(False)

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

    def _read_from_snap(self, q_kp, kp_snap, v_snap, M, return_info=False):
        """
        q_kp: (B, kp_dim)
        kp_snap: (M, kp_dim)
        v_snap:  (M, D)
        """
        B = q_kp.size(0)
        D = v_snap.size(-1) if M > 0 else self.dim
        if M <= 0:
            read = torch.zeros((B, D), device=q_kp.device, dtype=q_kp.dtype)
            if not return_info:
                return read
            info = {
                "max_sim": torch.full((B,), -1.0, device=q_kp.device, dtype=q_kp.dtype),
                "can_read": torch.zeros((B,), device=q_kp.device, dtype=torch.bool),
                "top_indices": torch.full((B, 1), -1, device=q_kp.device, dtype=torch.long),
                "top_values": torch.full((B, 1), -1.0, device=q_kp.device, dtype=q_kp.dtype),
            }
            return read, info

        sims = self._cosine_sim(q_kp, kp_snap, eps=self.eps)  # (B,M)
        max_sim, max_idx = sims.max(dim=-1)                   # (B,)
        can_read = max_sim >= self.read_sim_tau

        if not can_read.any():
            read = torch.zeros((B, D), device=q_kp.device, dtype=q_kp.dtype)
            if not return_info:
                return read
            info = {
                "max_sim": max_sim.detach(),
                "can_read": can_read.detach(),
                "top_indices": max_idx.detach().unsqueeze(-1),
                "top_values": max_sim.detach().unsqueeze(-1),
            }
            return read, info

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
        if return_info:
            if self.mem_topk is None or self.mem_topk <= 0:
                topv, topi = max_sim.unsqueeze(-1), max_idx.unsqueeze(-1)
            info = {
                "max_sim": max_sim.detach(),
                "can_read": can_read.detach(),
                "top_indices": topi.detach(),
                "top_values": topv.detach(),
            }
            return read, info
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

    def _meta_count(self, meta, value, M):
        if value is None or value < 0 or M <= 0:
            return 0
        return int((meta[:M] == int(value)).sum().item())

    def _meta_counts_for_batch(self, meta, values, M):
        if values is None or M <= 0:
            return None
        vals = values.detach().long()
        out = torch.zeros_like(vals, dtype=torch.float32)
        valid = vals >= 0
        if valid.any():
            out[valid] = (meta[:M].unsqueeze(0) == vals[valid].unsqueeze(1)).sum(dim=1).float()
        return out

    def _balanced_bonus(self, labels, subjects, sites, M, device, dtype):
        bonus = torch.zeros((labels.size(0) if labels is not None else subjects.size(0) if subjects is not None else sites.size(0),),
                            device=device, dtype=dtype)
        if self.class_balanced and labels is not None:
            counts = self._meta_counts_for_batch(self.mem_y, labels, M)
            if counts is not None:
                bonus = bonus + self.balance_strength / torch.sqrt(counts + 1.0)
        if self.subject_balanced and subjects is not None:
            counts = self._meta_counts_for_batch(self.mem_subject, subjects, M)
            if counts is not None:
                bonus = bonus + self.balance_strength / torch.sqrt(counts + 1.0)
        if self.site_balanced and sites is not None:
            counts = self._meta_counts_for_batch(self.mem_site, sites, M)
            if counts is not None:
                bonus = bonus + self.balance_strength / torch.sqrt(counts + 1.0)
        return bonus

    def _normalize_importance(self, imp_raw):
        if self.importance_norm == "raw":
            return torch.sigmoid(self.imp_alpha * imp_raw)
        if self.importance_norm == "log":
            return torch.sigmoid(self.imp_alpha * torch.log1p(imp_raw))
        if self.importance_norm == "batch":
            center = imp_raw.mean()
            scale = imp_raw.std(unbiased=False).clamp(min=self.eps)
            return torch.sigmoid(self.imp_alpha * ((imp_raw - center) / scale))
        raise ValueError(f"Unknown importance_norm: {self.importance_norm}")

    def _update_ema(self, q_mean):
        alpha = self.transition_ema_alpha
        if not bool(self._ema_initialized.item()):
            self._ema_ctx.copy_(q_mean)
            self._ema_initialized.fill_(True)
        else:
            self._ema_ctx.mul_(1.0 - alpha).add_(q_mean, alpha=alpha)

    def _transition_score(self, q):
        if not bool(self._ema_initialized.item()):
            return torch.ones((q.size(0),), device=q.device, dtype=q.dtype)
        ctx = self._ema_ctx.unsqueeze(0)
        denom = ctx.norm(dim=-1).clamp(min=self.eps)
        deviation = (q - ctx).norm(dim=-1) / denom
        return torch.sigmoid(deviation)

    def _eviction_index(self, label=-1, subject=-1, site=-1):
        candidates = None
        M = int(self.mem_len.item())

        if self.class_balanced and self.n_classes is not None and label is not None and label >= 0:
            quota = max(1, math.ceil(self.mem_size / int(self.n_classes)))
            label_count = self._meta_count(self.mem_y, int(label), M)
            if label_count >= quota:
                idx = torch.nonzero(self.mem_y[:M] == int(label), as_tuple=False).flatten()
                if idx.numel() > 0:
                    candidates = idx
            elif M > 0:
                valid = self.mem_y[:M]
                over = []
                for c in range(int(self.n_classes)):
                    if int((valid == c).sum().item()) > quota:
                        over.append(c)
                if over:
                    mask = torch.zeros((M,), device=self.mem_y.device, dtype=torch.bool)
                    for c in over:
                        mask |= valid == c
                    idx = torch.nonzero(mask, as_tuple=False).flatten()
                    if idx.numel() > 0:
                        candidates = idx

        if candidates is None and self.subject_balanced and subject is not None and subject >= 0:
            idx = torch.nonzero(self.mem_subject[:M] == int(subject), as_tuple=False).flatten()
            if idx.numel() > 0:
                candidates = idx

        if candidates is None and self.site_balanced and site is not None and site >= 0:
            idx = torch.nonzero(self.mem_site[:M] == int(site), as_tuple=False).flatten()
            if idx.numel() > 0:
                candidates = idx

        if candidates is None or candidates.numel() == 0:
            return int(torch.argmin(self.mem_sc[:M]).item())
        local = torch.argmin(self.mem_sc[candidates]).item()
        return int(candidates[local].item())

    def _set_slot(self, idx, kp_vec, v_vec, score, label=-1, subject=-1, site=-1, confidence=-1.0):
        self.mem_kp[idx].copy_(kp_vec)
        self.mem_v[idx].copy_(v_vec)
        self.mem_sc[idx] = score
        self.mem_y[idx] = int(label) if label is not None else -1
        self.mem_subject[idx] = int(subject) if subject is not None else -1
        self.mem_site[idx] = int(site) if site is not None else -1
        self.mem_step[idx] = int(self._write_clock.item())
        self.mem_conf[idx] = float(confidence) if confidence is not None else -1.0
        self._write_clock += 1

    def _write_one(self, kp_vec, v_vec, score, label=-1, subject=-1, site=-1, confidence=-1.0):
        """
        kp_vec: (kp_dim,) detached
        v_vec : (D,) detached
        score : float
        """
        if self.mem_len.item() < self.mem_size:
            idx = int(self.mem_len.item())
            self._set_slot(idx, kp_vec, v_vec, score, label, subject, site, confidence)
            self.mem_len += 1
            return idx, True
        else:
            j = self._eviction_index(label=label, subject=subject, site=site)
            underrepresented = False
            if self.class_balanced and self.n_classes is not None and label is not None and label >= 0:
                quota = max(1, math.ceil(self.mem_size / int(self.n_classes)))
                underrepresented = self._meta_count(self.mem_y, int(label), self.mem_size) < quota
            if score > float(self.mem_sc[j].item()) or underrepresented:
                self._set_slot(j, kp_vec, v_vec, score, label, subject, site, confidence)
                return j, True
        return -1, False

    @property
    def mem_len_total(self):
        return int(self.mem_len.item())

    def memory_summary(self):
        M = int(self.mem_len.item())
        out = {"mem_len": M, "mem_size": int(self.mem_size)}
        if M > 0:
            if self.n_classes is not None:
                out["class_counts"] = [
                    int((self.mem_y[:M] == c).sum().item()) for c in range(int(self.n_classes))
                ]
            out["known_subjects"] = int(torch.unique(self.mem_subject[:M][self.mem_subject[:M] >= 0]).numel())
            out["known_sites"] = int(torch.unique(self.mem_site[:M][self.mem_site[:M] >= 0]).numel())
        return out

    def forward(
        self,
        x,
        mem_update=True,
        write_labels=None,
        subject_ids=None,
        site_ids=None,
        write_confidence=None,
        return_stats=False,
    ):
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
        labels = write_labels.detach().long() if write_labels is not None else None
        subjects = subject_ids.detach().long() if subject_ids is not None else None
        sites = site_ids.detach().long() if site_ids is not None else None
        confidence = write_confidence.detach() if write_confidence is not None else None
        stats = {
            "max_sim": [],
            "can_read": [],
            "top_indices": [],
            "top_values": [],
            "writes": [],
        } if return_stats else None

        for t in range(S):
            q = x[:, t, :]                 # (B,D)
            q_kp, _ = self.key_encoder(q)  # (B,kp_dim)

            # READ uses snapshot
            kp_snap, v_snap, M = self._snapshot()
            if M > 0:
                if return_stats:
                    read, read_info = self._read_from_snap(q_kp, kp_snap, v_snap, M, return_info=True)
                    stats["max_sim"].append(read_info["max_sim"].detach().cpu())
                    stats["can_read"].append(read_info["can_read"].detach().cpu())
                    stats["top_indices"].append(read_info["top_indices"].detach().cpu())
                    stats["top_values"].append(read_info["top_values"].detach().cpu())
                else:
                    read = self._read_from_snap(q_kp, kp_snap, v_snap, M)  # (B,D)
            else:
                read = torch.zeros((B, D), device=q.device, dtype=q.dtype)
                if return_stats:
                    stats["max_sim"].append(torch.full((B,), -1.0))
                    stats["can_read"].append(torch.zeros((B,), dtype=torch.bool))
                    stats["top_indices"].append(torch.full((B, 1), -1, dtype=torch.long))
                    stats["top_values"].append(torch.full((B, 1), -1.0))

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

                    importance = self._normalize_importance(imp_raw)   # (B,)
                    if self.transition_write:
                        trans = self._transition_score(q)
                        self._update_ema(q.mean(dim=0))
                        importance = importance * trans

                    score = self.lam * novelty + (1.0 - self.lam) * importance
                    if labels is not None or subjects is not None or sites is not None:
                        score = score + self._balanced_bonus(labels, subjects, sites, M, q.device, q.dtype)
                        score = score.clamp(max=1.0)

                    k_write = min(self.write_max_per_step, B)
                    topv, topi = torch.topk(score, k=k_write, dim=0)

                    for j in range(k_write):
                        si = float(topv[j].item())
                        if (si <= self.write_tau) and (t != 0):
                            continue
                        bi = int(topi[j].item())
                        label = int(labels[bi].item()) if labels is not None else -1
                        subject = int(subjects[bi].item()) if subjects is not None else -1
                        site = int(sites[bi].item()) if sites is not None else -1
                        conf = float(confidence[bi].item()) if confidence is not None else -1.0
                        slot, did_write = self._write_one(
                            q_kp[bi].detach(),
                            q[bi].detach(),
                            si,
                            label=label,
                            subject=subject,
                            site=site,
                            confidence=conf,
                        )
                        if return_stats and did_write:
                            stats["writes"].append({
                                "t": int(t),
                                "batch_index": bi,
                                "slot": int(slot),
                                "score": si,
                                "label": label,
                                "subject": subject,
                                "site": site,
                            })

            prev_q = q.detach()

        out = torch.cat(outs, dim=1)  # (B,S,D)
        if return_stats:
            stats["max_sim"] = torch.stack(stats["max_sim"], dim=1) if stats["max_sim"] else None
            stats["can_read"] = torch.stack(stats["can_read"], dim=1) if stats["can_read"] else None
            stats["top_indices"] = torch.stack(stats["top_indices"], dim=1) if stats["top_indices"] else None
            stats["top_values"] = torch.stack(stats["top_values"], dim=1) if stats["top_values"] else None
            stats["summary"] = self.memory_summary()
            return out, stats
        return out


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
        importance_norm="batch",
        imp_alpha=1.0,
        write_max_per_step=1,
        class_balanced_mem=False,
        subject_balanced_mem=False,
        site_balanced_mem=False,
        balance_strength=0.05,
        transition_write=False,
        transition_ema_alpha=0.3,
        bypass_init_bias=-2.0,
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
            importance_norm=importance_norm,
            imp_alpha=imp_alpha,
            write_max_per_step=write_max_per_step,
            n_classes=num_class,
            class_balanced=class_balanced_mem,
            subject_balanced=subject_balanced_mem,
            site_balanced=site_balanced_mem,
            balance_strength=balance_strength,
            transition_write=transition_write,
            transition_ema_alpha=transition_ema_alpha,
            bypass_init_bias=bypass_init_bias,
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

    def memory_summary(self):
        return self.memory.memory_summary()

    def forward(
        self,
        x,
        mem_update=None,
        write_labels=None,
        subject_ids=None,
        site_ids=None,
        write_confidence=None,
        return_memory_info=False,
    ):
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

        mem_out = self.memory(
            tok,
            mem_update=mem_update,
            write_labels=write_labels,
            subject_ids=subject_ids,
            site_ids=site_ids,
            write_confidence=write_confidence,
            return_stats=return_memory_info,
        )
        if return_memory_info:
            tok, mem_stats = mem_out
        else:
            tok = mem_out
        tok = self.transformer(tok)
        out = tok.mean(dim=1)
        logits = self.cls(out)
        if return_memory_info:
            return logits, mem_stats
        return logits


if __name__ == "__main__":
    x = torch.randn(8, 20, 62, 5).to(DEVICE)
    model = EmT_OnlineTokenMemory(num_feature=5, num_class=3, mem_size=64).to(DEVICE)
    model.reset_memory()
    y = model(x, mem_update=True)
    print(y.shape)
