from math import sqrt
from torch import FloatTensor
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import pdist, squareform

class GraphAttentionLayer(nn.Module):
    """
    Simple GAT layer, similar to https://arxiv.org/abs/1710.10903
    """

    def __init__(self, in_features, out_features, dropout, alpha, concat=True):
        super(GraphAttentionLayer, self).__init__()
        self.dropout = dropout
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.concat = concat

        self.W = nn.Parameter(nn.init.xavier_uniform(torch.Tensor(in_features, out_features).type(torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor), gain=np.sqrt(2.0)), requires_grad=True)
        self.a = nn.Parameter(nn.init.xavier_uniform(torch.Tensor(2*out_features, 1).type(torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor), gain=np.sqrt(2.0)), requires_grad=True)

        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, input, adj):
        h = torch.mm(input, self.W)
        N = h.size()[0]

        a_input = torch.cat([h.repeat(1, N).view(N * N, -1), h.repeat(N, 1)], dim=1).view(N, -1, 2 * self.out_features)
        e = self.leakyrelu(torch.matmul(a_input, self.a).squeeze(2))

        zero_vec = -9e15*torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        attention = F.dropout(attention, self.dropout, training=self.training)
        h_prime = torch.matmul(attention, h)

        if self.concat:
            return F.elu(h_prime)
        else:
            return h_prime

    def __repr__(self):
        return self.__class__.__name__ + ' (' + str(self.in_features) + ' -> ' + str(self.out_features) + ')'

class linear(nn.Module):
    def __init__(self, in_features, out_features):
        super(linear, self).__init__()
        self.weight = Parameter(FloatTensor(in_features, out_features))
        self.register_parameter('bias', None)
        stdv = 1. / sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
    def forward(self, x):
        x = x.matmul(self.weight)
        return x

class GraphConvolution(Module):
    """
    Simple GCN layer, similar to https://arxiv.org/abs/1609.02907
    """

    def __init__(self, in_features, out_features, bias=False, residual=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()
        if not residual:
            self.residual = lambda x: 0
        elif (in_features == out_features):
            self.residual = lambda x: x
        else:
            self.residual = nn.Conv1d(in_channels=in_features, out_channels=out_features, kernel_size=5, padding=2)
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            self.bias.data.fill_(0.1)

    def forward(self, input, adj):
        # To support batch operations
        support = input.matmul(self.weight)
        output = adj.matmul(support)

        if self.bias is not None:
            output = output + self.bias
        if self.in_features != self.out_features and self.residual:
            input = input.permute(0,2,1)
            res = self.residual(input)
            res = res.permute(0,2,1)
            output = output + res
        else:
            output = output + self.residual(input)

        return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'


class SimilarityAdj(Module):

    def __init__(self, in_features, out_features):
        super(SimilarityAdj, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight0 = Parameter(FloatTensor(in_features, out_features))
        self.weight1 = Parameter(FloatTensor(in_features, out_features))
        self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight0)
        nn.init.xavier_uniform_(self.weight1)

    def forward(self, input, seq_len):
        # To support batch operations
        theta = torch.matmul(input, self.weight0)
        phi = torch.matmul(input, self.weight0)
        phi2 = phi.permute(0, 2, 1)
        sim_graph = torch.matmul(theta, phi2)

        theta_norm = torch.norm(theta, p=2, dim=2, keepdim=True)  # B*T*1
        phi_norm = torch.norm(phi, p=2, dim=2, keepdim=True)  # B*T*1
        x_norm_x = theta_norm.matmul(phi_norm.permute(0, 2, 1))
        sim_graph = sim_graph / (x_norm_x + 1e-20)

        output = torch.zeros_like(sim_graph)
        if seq_len is None:
            for i in range(sim_graph.shape[0]):
                tmp = sim_graph[i]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = F.softmax(adj2, dim=1)
                output[i] = adj2
        else:
            for i in range(len(seq_len)):
                tmp = sim_graph[i, :seq_len[i], :seq_len[i]]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = F.softmax(adj2, dim=1)
                output[i, :seq_len[i], :seq_len[i]] = adj2

        return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'

class DistanceAdj(Module):

    def __init__(self):
        super(DistanceAdj, self).__init__()
        self.sigma = Parameter(FloatTensor(1))
        self.sigma.data.fill_(0.1)

    def forward(self, batch_size, max_seqlen):
        # To support batch operations
        self.arith = np.arange(max_seqlen).reshape(-1, 1)
        dist = pdist(self.arith, metric='cityblock').astype(np.float32)
        self.dist = torch.from_numpy(squareform(dist)).to('cuda')
        self.dist = torch.exp(-self.dist / torch.exp(torch.tensor(1.)))
        self.dist = torch.unsqueeze(self.dist, 0).repeat(batch_size, 1, 1).to('cuda')
        return self.dist

class PlasticAdjacency(nn.Module):
    def __init__(self,
                 feat_dim: int,
                 steps: int = 2,
                 k_top: int = 16,
                 tau: float = 0.5,
                 alpha: float = 0.2,
                 sym: bool = True,
                 use_gate: bool = True,
                 use_norm: bool = True,
                 k_ratio: float = None,
                 min_k: int = 4,
                 local_keep: int = 1,
                 topk_mode: str = "either",
                 entropy_temp: float = 1.0,
                 trace_mode: str = "ema",
                 lam_trace: float = 0.7,
                 ):
        super().__init__()
        self.steps = steps
        self.k_top = k_top
        self.tau = tau
        self.alpha = alpha
        self.sym = sym
        self.use_gate = use_gate
        self.use_norm = use_norm

        self.k_ratio = k_ratio
        self.min_k = min_k
        self.local_keep = local_keep
        self.topk_mode = topk_mode
        self.entropy_temp = entropy_temp

        self.trace_mode = trace_mode
        self.lam_trace = lam_trace

        self.W_h = nn.Linear(feat_dim, feat_dim, bias=False)

        if use_gate:
            self.gate = nn.Sequential(
                nn.LayerNorm(feat_dim),
                nn.Linear(feat_dim, feat_dim//4),
                nn.GELU(),
                nn.Linear(feat_dim//4, 1),
                nn.Sigmoid()
            )

        self.proj_q = nn.Linear(feat_dim, feat_dim, bias=False)
        self.proj_k = nn.Linear(feat_dim, feat_dim, bias=False)

    @torch.no_grad()
    def _row_entropy_k(self, row_scores, T, valid_len):
        row = row_scores.clone()
        row = row - row.max(dim=-1, keepdim=True).values
        p = torch.softmax(row / max(self.entropy_temp, 1e-6), dim=-1)  # [B,1,T] or [B,T]
        if valid_len is not None:
            mask = torch.arange(T, device=row.device).view(1, -1) < valid_len  # [1,T]
            p = p * mask
            Z = p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            p = p / Z
        entropy = -(p * (p.clamp_min(1e-12)).log()).sum(dim=-1)  # [B] or [B,1]
        H_max = (valid_len.float().log() if valid_len is not None else torch.tensor(float(T), device=row.device).log())
        H_max = torch.clamp(H_max, min=1.0)
        ratio = torch.clamp(entropy / H_max, 0.0, 1.0)
        return ratio  # [B] or [B,1]

    @torch.no_grad()
    def _ensure_local_time_neighbors(self, topk_mask_bool):
        if self.local_keep <= 0:
            return topk_mask_bool
        B, T, _ = topk_mask_bool.shape
        device = topk_mask_bool.device
        idx = torch.arange(T, device=device)
        keep = topk_mask_bool.clone()
        for d in range(1, self.local_keep + 1):
            i = idx.view(1, -1, 1).expand(B, -1, T)
            j_plus = (idx + d).clamp(max=T - 1).view(1, 1, -1).expand(B, T, -1)
            j_minus = (idx - d).clamp(min=0).view(1, 1, -1).expand(B, T, -1)
            keep.scatter_(-1, j_plus, True)
            keep.scatter_(-1, j_minus, True)
        return keep

    @torch.no_grad()
    def _topk_mask_(self, A, lengths):
        B, T, _ = A.shape
        device = A.device
        if lengths is not None:
            L = self._as_long_lengths(lengths, device=device).view(B)
            L = L.clamp(min=1, max=T)
        else:
            L = torch.full((B,), T, device=device, dtype=torch.long)

        if self.k_ratio is not None:
            k_row = torch.clamp((self.k_ratio * L.float()).round().long(), min=self.min_k, max=L)  # [B]
        else:
            with torch.no_grad():
                row_ent_ratios = []
                for b in range(B):
                    vlen = L[b]
                    rows = A[b, :vlen, :vlen]  # [vlen,vlen]
                    re = self._row_entropy_k(rows, vlen, vlen)  # [vlen]
                    row_ent_ratios.append(re.mean())
                ent_ratio = torch.stack(row_ent_ratios)  # [B] in [0,1]
                k_row = (ent_ratio * L.float()).round().long()
                k_row = torch.max(k_row, torch.tensor(self.min_k, device=k_row.device, dtype=k_row.dtype))
                k_row = torch.min(k_row, L)

        keep_bool = torch.zeros_like(A, dtype=torch.bool)
        for b in range(B):
            vlen = L[b].item()
            if vlen <= 0:
                continue
            row_scores = A[b, :vlen, :vlen]  # [vlen,vlen]
            k = int(k_row[b].item())
            vals, idx = torch.topk(row_scores, k=k, dim=-1)  # [vlen,k]
            keep_bool[b, :vlen, :vlen] = False
            keep_bool[b, :vlen].scatter_(-1, idx, True)

            kb = self._ensure_local_time_neighbors(keep_bool[b:b + 1, :vlen, :vlen]).squeeze(0)
            keep_bool[b, :vlen, :vlen] = kb

        if self.topk_mode in ("either", "mutual"):
            keep_t = keep_bool.transpose(1, 2).contiguous()
            if self.topk_mode == "either":
                keep_bool = keep_bool | keep_t
            else:
                keep_bool = keep_bool & keep_t

        return keep_bool

    def _as_long_lengths(self, lengths, device):
        if isinstance(lengths, torch.Tensor):
            L = lengths.to(device=device, dtype=torch.long)
        else:
            L = torch.as_tensor(lengths, device=device, dtype=torch.long)
        return L

    def _length_mask(self, A, lengths):
        if lengths is None:
            return A
        B, T, _ = A.shape
        device = A.device

        L = self._as_long_lengths(lengths, device=device).view(B, 1, 1)
        L = L.clamp(min=1, max=T)

        row = torch.arange(T, device=device, dtype=torch.long).view(1, T, 1)
        col = torch.arange(T, device=device, dtype=torch.long).view(1, 1, T)
        valid = (row < L) & (col < L)  # [B,T,T] bool
        A = torch.where(valid, A, torch.full_like(A, float("-inf")))
        return A

    def forward(self, x, A0, lengths=None):
        B, T, D = x.shape
        device = x.device
        A = A0.clone()

        eye = torch.eye(T, device=device, dtype=x.dtype).unsqueeze(0).expand(B, -1, -1)

        H = torch.zeros(B, T, T, dtype=x.dtype, device=device)

        for _ in range(self.steps):
            q = self.proj_q(x)
            k = self.proj_k(x)
            sim = torch.matmul(q, k.transpose(1, 2))
            qn = q.norm(dim=-1, keepdim=True) + 1e-12
            kn = k.norm(dim=-1, keepdim=True) + 1e-12
            sim = sim / (qn * kn.transpose(1, 2))

            if self.use_gate:
                g = self.gate(x)  # [B,T,1]
                G = torch.matmul(g, g.transpose(1, 2))  # [B,T,T]
            else:
                G = 1.0

            if self.trace_mode == "ema":
                ctx = torch.matmul(A, x)
                z = self.W_h(ctx)
                z = z / (z.norm(dim=-1, keepdim=True) + 1e-12)
                H = self.lam_trace * H + (1.0 - self.lam_trace) * torch.matmul(z, z.transpose(1, 2))
                hebb_term = H
            else:
                h = self.W_h(x)
                hebb_term = torch.matmul(h, h.transpose(1, 2))
                hn = h.norm(dim=-1, keepdim=True) + 1e-12
                hebb_term = hebb_term / (hn * hn.transpose(1, 2))

            upd = sim + self.alpha * (G * hebb_term)

            upd = self._length_mask(upd, lengths)
            keep = self._topk_mask_(upd, lengths)
            upd = upd.masked_fill(~keep, float("-inf"))

            row_is_all_neg_inf = torch.isneginf(upd).all(dim=-1, keepdim=True)  # [B,T,1]
            if row_is_all_neg_inf.any():
                safe = torch.zeros_like(upd)
                safe = safe.masked_fill(~eye.bool(), float("-inf"))
                upd = torch.where(row_is_all_neg_inf, safe, upd)

            upd = torch.softmax(upd, dim=-1)

            A = (1.0 - self.tau) * A + self.tau * upd
            if self.sym:
                A = 0.5 * (A + A.transpose(1, 2))
            if self.use_norm:
                A = torch.softmax(A, dim=-1)

            A = A * (1.0 - eye)

        return A


class PlasticFusionResidual(nn.Module):
    def __init__(self, dim, eta=0.1, dropout=0.0, mode="fastweight", lam_init=2.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.key = nn.Linear(dim, dim, bias=False)
        self.val = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.write_gate = nn.Linear(dim, 1)
        self.lam = nn.Parameter(torch.tensor(float(lam_init)))
        self.eta = nn.Parameter(torch.tensor(float(eta)))
        self.gamma = nn.Parameter(torch.zeros(1))
        self.scale = dim ** -0.5
        self.mode = mode
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, lengths=None):
        B, T, D = x.shape
        h = self.norm(x)

        if self.mode == "attn":
            k = self.key(h)
            v = self.val(h)
            attn = torch.matmul(k, k.transpose(1, 2)) * self.scale  # [B,T,T]
            if lengths is not None:
                L = lengths if isinstance(lengths, torch.Tensor) else torch.as_tensor(lengths, device=x.device)
                L = L.to(device=x.device).view(B, 1, 1)
                valid = torch.arange(T, device=x.device).view(1, 1, T) < L
                attn = attn.masked_fill(~valid, float('-inf'))
            attn = torch.softmax(attn, dim=-1)
            attn = torch.nan_to_num(attn, nan=0.0)
            attn = self.dropout(attn)
            mem = self.proj(torch.matmul(attn, v))
            return x + self.gamma * self.eta * mem

        k = F.elu(self.key(h)) + 1.0
        v = self.val(h)
        g = torch.sigmoid(self.write_gate(h))
        if lengths is not None:
            L = lengths if isinstance(lengths, torch.Tensor) else torch.as_tensor(lengths, device=x.device)
            L = L.to(device=x.device).view(B, 1, 1)
            valid = (torch.arange(T, device=x.device).view(1, T, 1) < L).to(g.dtype)  # [B,T,1]
            g = g * valid
        lam = torch.sigmoid(self.lam)

        S = torch.matmul(k, k.transpose(1, 2))
        ar = torch.arange(T, device=x.device)
        delta = ar.view(T, 1) - ar.view(1, T)               # [T,T] = t - s
        decay = torch.where(
            delta >= 0,
            lam ** delta.clamp(min=0).to(x.dtype),
            torch.zeros((), device=x.device, dtype=x.dtype),
        )
        W = S * decay.unsqueeze(0) * g.transpose(1, 2)
        num = torch.matmul(W, v)                            # [B,T,D]
        den = W.sum(dim=-1, keepdim=True).clamp_min(1e-6)   # [B,T,1]
        y = num / den
        mem = self.proj(y)
        return x + self.gamma * self.eta * mem


class StaticAssocResidual(nn.Module):
    def __init__(self, dim, eta=0.1, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.key = nn.Linear(dim, dim, bias=False)
        self.val = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.eta = nn.Parameter(torch.tensor(float(eta)))
        self.gamma = nn.Parameter(torch.zeros(1))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, lengths=None):
        B, T, D = x.shape
        v = self.val(self.norm(x))
        if lengths is not None:
            L = lengths if isinstance(lengths, torch.Tensor) else torch.as_tensor(lengths, device=x.device)
            L = L.to(device=x.device).view(B, 1, 1)
            valid = (torch.arange(T, device=x.device).view(1, T, 1) < L).to(v.dtype)  # [B,T,1]
            mem = (v * valid).sum(dim=1, keepdim=True) / valid.sum(dim=1, keepdim=True).clamp(min=1.0)
            mem = self.dropout(self.proj(mem)).expand(B, T, D) * valid
        else:
            mem = v.mean(dim=1, keepdim=True)
            mem = self.dropout(self.proj(mem)).expand(B, T, D)
        return x + self.gamma * self.eta * mem


if __name__ == '__main__':
    d = DistanceAdj()
    dist = d(1, 256).squeeze(0)
    print(dist.softmax(dim=-1))
