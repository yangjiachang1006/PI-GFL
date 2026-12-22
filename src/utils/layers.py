from math import e, sqrt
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
            # self.residual = linear(in_features, out_features)
            self.residual = nn.Conv1d(in_channels=in_features, out_channels=out_features, kernel_size=5, padding=2)
    def reset_parameters(self):
        # stdv = 1. / sqrt(self.weight.size(1))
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

######################################################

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
        # stdv = 1. / sqrt(self.weight0.size(1))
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
        device = self.sigma.device
        dtype = self.sigma.dtype
        self.dist = torch.from_numpy(squareform(dist)).to(device=device, dtype=dtype)
        self.dist = torch.exp(-self.dist / e)
        self.dist = torch.unsqueeze(self.dist, 0).repeat(batch_size, 1, 1)
        return self.dist

# ===== NEW: Plastic Adjacency =====
class PlasticAdjacency(nn.Module):
    """
    学习式可塑性邻接：在给定初始邻接 A0（如相似度图）和特征 x 的基础上，
    按 Hebbian 风格 + 门控更新做 K 步迭代，得到 A*。
    形状：
      x: [B, T, D]
      A0: [B, T, T]
      lengths: Optional[List[int]] 真实长度
    返回：
      A_plastic: [B, T, T]（按行 softmax 归一化、支持对称化与Top-k稀疏）
    """
    def __init__(self,
                 feat_dim: int,
                 steps: int = 2,
                 k_top: int = 16,
                 tau: float = 0.5,     # 对初始图的“黏性/遗忘系数”
                 alpha: float = 0.2,   # Hebbian 增强强度
                 sym: bool = True,     # 是否对称化
                 use_gate: bool = True,# 节点自门控，抑制噪声节点
                 use_norm: bool = True, # 每步行归一化
                 # --- NEW 超参 ---
                 k_ratio: float = None,  # 自适应k：按比例 * T，若提供则覆盖固定k_top
                 min_k: int = 4,  # 自适应k的下界
                 local_keep: int = 1,  # 额外保留每行中心 i 的 ±local_keep 个局部邻居
                 topk_mode: str = "either",  # 稀疏对称性： "either"(并集) | "mutual"(交集) | "row"(仅行)
                 entropy_temp: float = 1.0,  # 计算行熵的softmax温度，越大越平
                 # --- NEW: synaptic trace（老师反馈 §1.1 的意思：跨迭代累积的共激活记忆）---
                 trace_mode: str = "ema",    # "ema": 累积 trace H；"off": 旧版单步 cosine（消融/复现）
                 lam_trace: float = 0.7,     # trace 遗忘系数 λ
                 ):
        super().__init__()
        self.steps = steps
        self.k_top = k_top
        self.tau = tau
        self.alpha = alpha
        self.sym = sym
        self.use_gate = use_gate
        self.use_norm = use_norm

        # __init__ 体内保存
        self.k_ratio = k_ratio
        self.min_k = min_k
        self.local_keep = local_keep
        self.topk_mode = topk_mode
        self.entropy_temp = entropy_temp

        # --- NEW: synaptic trace 超参（老师反馈 §1.1）---
        self.trace_mode = trace_mode
        self.lam_trace = lam_trace

        # Hebbian通道：xW_h  xW_h^T
        self.W_h = nn.Linear(feat_dim, feat_dim, bias=False)

        # 门控：基于节点特征产生 [B,T,1] 的门值，抑制不可靠节点的边
        if use_gate:
            self.gate = nn.Sequential(
                nn.LayerNorm(feat_dim),
                nn.Linear(feat_dim, feat_dim//4),
                nn.GELU(),
                nn.Linear(feat_dim//4, 1),
                nn.Sigmoid()
            )

        # 用于生成“当前步的相似度先验”
        self.proj_q = nn.Linear(feat_dim, feat_dim, bias=False)
        self.proj_k = nn.Linear(feat_dim, feat_dim, bias=False)

    @torch.no_grad()
    def _row_entropy_k(self, row_scores, T, valid_len):
        """
        基于行熵自适应决定 k：
          - 分布越平（熵大）→ 保留更多邻居
          - 分布越尖（熵小）→ 保留更少邻居
        """
        # 稳定softmax：减去行最大值
        row = row_scores.clone()
        row = row - row.max(dim=-1, keepdim=True).values
        p = torch.softmax(row / max(self.entropy_temp, 1e-6), dim=-1)  # [B,1,T] or [B,T]
        # 只统计有效长度
        if valid_len is not None:
            mask = torch.arange(T, device=row.device).view(1, -1) < valid_len  # [1,T]
            p = p * mask  # 无效位置概率为0
            Z = p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            p = p / Z
        entropy = -(p * (p.clamp_min(1e-12)).log()).sum(dim=-1)  # [B] or [B,1]
        # 归一化到 [0,1]
        H_max = (valid_len.float().log() if valid_len is not None else torch.tensor(float(T), device=row.device).log())
        H_max = torch.clamp(H_max, min=1.0)  # 防止极小
        ratio = torch.clamp(entropy / H_max, 0.0, 1.0)  # 平→1，尖→0
        return ratio  # [B] or [B,1]

    @torch.no_grad()
    def _ensure_local_time_neighbors(self, topk_mask_bool):
        """
        保留局部时间邻（i±local_keep），避免节点被完全孤立。
        输入/输出: bool mask [B,T,T]
        """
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
        """
        自适应 Top-k 稀疏化（行），带：
          - 自适应k：k_ratio 或 行熵自适应
          - 对称性：either/ mutual / row
          - 局部时邻保留
          - 长度感知
        返回：bool keep-mask（True=保留）。选择在 no_grad 下计算（非可微），
              置 -inf 的应用交给调用方在 no_grad 之外做，以保留被选中边的梯度。
        """
        B, T, _ = A.shape
        device = A.device
        # 先根据长度做有效位mask，避免在padding上取topk
        if lengths is not None:
            L = self._as_long_lengths(lengths, device=device).view(B)
            L = L.clamp(min=1, max=T)
        else:
            L = torch.full((B,), T, device=device, dtype=torch.long)

        # 计算每行的 k_i
        if self.k_ratio is not None:
            k_row = torch.clamp((self.k_ratio * L.float()).round().long(), min=self.min_k, max=L)  # [B]
        else:
            # 用行熵自适应：先粗略用每行分布的最大值对其，构造一份“行概率”
            # 这里按行处理，效率高且稳定
            # 构造一个 [B,T,T] → [B,T] 的“行尖锐度评分”：直接用每行的最大-次大差值近似
            # 更稳妥：调用行熵函数
            # 针对每个样本一组 k
            with torch.no_grad():
                # 用行熵（对每行单独计算，成本低）
                # 取每个样本的“平均行熵”作为该样本的 k 比例
                row_ent_ratios = []
                for b in range(B):
                    vlen = L[b]
                    rows = A[b, :vlen, :vlen]  # [vlen,vlen]
                    # 对每一行计算熵，再取平均
                    re = self._row_entropy_k(rows, vlen, vlen)  # [vlen]
                    row_ent_ratios.append(re.mean())
                ent_ratio = torch.stack(row_ent_ratios)  # [B] in [0,1]
                k_row = (ent_ratio * L.float()).round().long()
                k_row = torch.max(k_row, torch.tensor(self.min_k, device=k_row.device, dtype=k_row.dtype))
                k_row = torch.min(k_row, L)

        # 逐样本做行topk，构造布尔mask
        # 初始为False
        keep_bool = torch.zeros_like(A, dtype=torch.bool)
        for b in range(B):
            vlen = L[b].item()
            if vlen <= 0:
                continue
            row_scores = A[b, :vlen, :vlen]  # [vlen,vlen]
            k = int(k_row[b].item())
            # 行Top-k索引
            vals, idx = torch.topk(row_scores, k=k, dim=-1)  # [vlen,k]
            keep_bool[b, :vlen, :vlen] = False
            keep_bool[b, :vlen].scatter_(-1, idx, True)

            # 局部时邻并集
            kb = self._ensure_local_time_neighbors(keep_bool[b:b + 1, :vlen, :vlen]).squeeze(0)
            keep_bool[b, :vlen, :vlen] = kb

        # 对称性处理
        if self.topk_mode in ("either", "mutual"):
            keep_t = keep_bool.transpose(1, 2).contiguous()
            if self.topk_mode == "either":
                keep_bool = keep_bool | keep_t  # 并集：更连通
            else:
                keep_bool = keep_bool & keep_t  # 交集：更精确、稀疏

        # 只返回 keep-mask；置 -inf 的动作交给调用方在 no_grad 之外做，以保留梯度
        return keep_bool

    def _as_long_lengths(self, lengths, device):
        """
        将 lengths 转成 on-device 的 int64，且夹紧到 [1, T]
        支持 list/ndarray/tensor 三种输入。
        """
        if isinstance(lengths, torch.Tensor):
            L = lengths.to(device=device, dtype=torch.long)
        else:
            L = torch.as_tensor(lengths, device=device, dtype=torch.long)
        return L

    def _length_mask(self, A, lengths):
        """
        将 padding 的行列置 -inf，避免 softmax 出现非法值。
        关键修复：
        - 正确构造 on-device 的 int64 L
        - 夹紧 L，避免出现 0 或 >T 的越界
        """
        if lengths is None:
            return A
        B, T, _ = A.shape
        device = A.device

        L = self._as_long_lengths(lengths, device=device).view(B, 1, 1)
        # 夹紧：最小为1，最大为T（避免 0 或 超界）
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

        # 预计算一次对角单位阵，避免循环里重复创建
        eye = torch.eye(T, device=device, dtype=x.dtype).unsqueeze(0).expand(B, -1, -1)

        # H^(k)：跨迭代累积的突触 trace，H^(0)=0（老师反馈 §1.1）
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
                # 关键：用当前图把特征上下文化（A^(k) 逐步演化 → 每步共激活不同），
                # 再把归一化共激活 z z^T 累积进 trace；这样 H 是"跨步累积的共激活记忆"，
                # 而非冻结特征下退化为缩放的单步 cosine。
                ctx = torch.matmul(A, x)                       # [B,T,D] 当前图上下文化的特征
                z = self.W_h(ctx)
                z = z / (z.norm(dim=-1, keepdim=True) + 1e-12)
                H = self.lam_trace * H + (1.0 - self.lam_trace) * torch.matmul(z, z.transpose(1, 2))
                hebb_term = H
            else:
                # 旧版：单步 cosine（消融/复现用）
                h = self.W_h(x)
                hebb_term = torch.matmul(h, h.transpose(1, 2))
                hn = h.norm(dim=-1, keepdim=True) + 1e-12
                hebb_term = hebb_term / (hn * hn.transpose(1, 2))

            upd = sim + self.alpha * (G * hebb_term)

            # —— 关键：先做长度掩码，再做 Top-k，避免对无效列做 topk 造成极端情况
            upd = self._length_mask(upd, lengths)  # 仍保留，先裁掉padding区
            keep = self._topk_mask_(upd, lengths)  # bool keep-mask（no_grad，选择非可微）
            upd = upd.masked_fill(~keep, float("-inf"))  # 可微应用：被保留的边仍带梯度（修复原实现的梯度截断）

            # 对“整行都是 -inf”的极端情况做修复：用单位阵替换，避免 softmax NaN
            # （一般不会发生，保险起见）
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

            # 去自环（不要放在 softmax 前，以免整行全 0）
            A = A * (1.0 - eye)

        return A


# ===== NEW: Plastic Fusion Residual =====
class LegacyPlasticFusionResidual(nn.Module):
    """
    融合特征层的突触可塑性残差支路（快权重 / Hebbian 风格）。

    与图结构层的 PlasticAdjacency 互补，构成“双层可塑性”：
      - PlasticAdjacency：在邻接图上做突触可塑性（结构层）
      - PlasticFusionResidual：在融合后的时序特征上做快权重可塑性（特征层）

    采用 ReZero 零初始化门 γ：初始 γ=0 时 out == x 逐比特相等，
    因此挂在 attention(UCF) / gate(XD) 融合输出之后不改变已有指标；
    γ 为可学习参数，训练中可逐步注入可塑性，使该支路真正产生贡献。

      x:       [B, T, D]
      lengths: Optional，真实时序长度（list/ndarray/tensor），用于屏蔽 padding
    返回: [B, T, D]
    """
    def __init__(self, dim, eta=0.1, dropout=0.0, mode="fastweight", lam_init=2.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.key = nn.Linear(dim, dim, bias=False)          # query 复用 key（自关联），省一个 D×D 投影
        self.val = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.write_gate = nn.Linear(dim, 1)                 # 写入门 η_t=σ(·)：neuromodulation
        self.lam = nn.Parameter(torch.tensor(float(lam_init)))  # 衰减 λ=σ(lam)，初值≈0.88（长记忆）
        self.eta = nn.Parameter(torch.tensor(float(eta)))   # 可塑性强度（全局标量）
        self.gamma = nn.Parameter(torch.zeros(1))           # ReZero 门：初始 0 → 恒等
        self.scale = dim ** -0.5
        self.mode = mode                                    # "fastweight": 序列快权重记忆；"attn": 旧一次性自注意力（消融/复现）
        # dropout=0 时用 Identity，避免 γ=0（支路 dormant）时仍抽随机数扰动训练 RNG 流
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, lengths=None):
        B, T, D = x.shape
        h = self.norm(x)

        if self.mode == "attn":
            # 旧版：一次性（对称）自注意力残差，保留作消融/复现
            k = self.key(h)
            v = self.val(h)
            attn = torch.matmul(k, k.transpose(1, 2)) * self.scale  # [B,T,T]
            if lengths is not None:
                L = lengths if isinstance(lengths, torch.Tensor) else torch.as_tensor(lengths, device=x.device)
                L = L.to(device=x.device).view(B, 1, 1)
                valid = torch.arange(T, device=x.device).view(1, 1, T) < L  # [B,1,T] 按 key 屏蔽
                attn = attn.masked_fill(~valid, float('-inf'))
            attn = torch.softmax(attn, dim=-1)
            attn = torch.nan_to_num(attn, nan=0.0)          # padding query 行全屏蔽→置0
            attn = self.dropout(attn)
            mem = self.proj(torch.matmul(attn, v))
            return x + self.gamma * self.eta * mem

        # 新版（老师反馈 §1.4）：video-specific 快权重记忆
        #   定义： M_t = λ M_{t-1} + η_t (v_t k_tᵀ)，  读出 y_t = M_t k_t / (z_tᵀ k_t)
        # M_t 是 [D,D] 的临时记忆矩阵（非训练参数），在线累积、带衰减 λ 与写入门 η_t，
        # 与一次性 softmax 自注意力本质不同（有跨步演化的持久状态）。
        # —— 用等价的对偶(attention)形式计算，避免显式展开 T 个 [B,D,D] 记忆矩阵（否则反传显存爆）：
        #    y_t = Σ_{s≤t} λ^{t-s}·η_s·(k_s·k_t)·v_s / Σ_{s≤t} λ^{t-s}·η_s·(k_s·k_t)
        k = F.elu(self.key(h)) + 1.0                         # 保正特征映射（linear-attention 习惯）；query 复用 k
        v = self.val(h)
        g = torch.sigmoid(self.write_gate(h))               # [B,T,1] 写入门 η_s（neuromodulation）
        if lengths is not None:
            L = lengths if isinstance(lengths, torch.Tensor) else torch.as_tensor(lengths, device=x.device)
            L = L.to(device=x.device).view(B, 1, 1)
            valid = (torch.arange(T, device=x.device).view(1, T, 1) < L).to(g.dtype)  # [B,T,1]
            g = g * valid                                   # padding 不写入记忆
        lam = torch.sigmoid(self.lam)                       # 标量衰减 ∈(0,1)

        S = torch.matmul(k, k.transpose(1, 2))              # [B,T,T] 共激活 k_t·k_s
        ar = torch.arange(T, device=x.device)
        delta = ar.view(T, 1) - ar.view(1, T)               # [T,T] = t - s
        decay = torch.where(                                # 因果(t≥s) + 指数衰减 λ^{t-s}
            delta >= 0,
            lam ** delta.clamp(min=0).to(x.dtype),
            torch.zeros((), device=x.device, dtype=x.dtype),
        )
        W = S * decay.unsqueeze(0) * g.transpose(1, 2)      # [B,T,T]: λ^{t-s}·η_s·(k_s·k_t)
        num = torch.matmul(W, v)                            # [B,T,D]
        den = W.sum(dim=-1, keepdim=True).clamp_min(1e-6)   # [B,T,1]
        y = num / den
        mem = self.proj(y)
        return x + self.gamma * self.eta * mem


class PlasticFusionResidual(nn.Module):
    """Causal fast-weight residual with configurable, video-local resets.

    ``video_ids`` identifies chunks belonging to the same video. Valid tokens
    from those chunks are concatenated in batch order before the state update,
    which preserves context across test-time chunks without retaining any
    module-global state. Padding is removed before writes and can never alter
    the memory. Different video IDs are always processed independently.
    """

    def __init__(self, dim, eta=0.1, dropout=0.0, mode="fastweight",
                 lam_init=2.0, reset_interval="video"):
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
        if reset_interval != "video":
            reset_interval = int(reset_interval)
            if reset_interval < 1:
                raise ValueError("CFW reset_interval must be positive or 'video'")
        self.reset_interval = reset_interval

    def _attention_read(self, h):
        key = self.key(h)
        value = self.val(h)
        attention = torch.softmax(
            torch.matmul(key, key.transpose(0, 1)) * self.scale, dim=-1
        )
        return self.proj(torch.matmul(self.dropout(attention), value))

    def _fastweight_read(self, h):
        key = F.elu(self.key(h)) + 1.0
        value = self.val(h)
        gate = torch.sigmoid(self.write_gate(h))
        retention = torch.sigmoid(self.lam)

        steps = h.shape[0]
        positions = torch.arange(steps, device=h.device)
        delta = positions.view(steps, 1) - positions.view(1, steps)
        causal = delta >= 0
        if self.reset_interval == "video":
            same_state = torch.ones_like(causal)
        else:
            state_id = torch.div(positions, self.reset_interval, rounding_mode="floor")
            same_state = state_id.view(steps, 1) == state_id.view(1, steps)
        allowed = causal & same_state
        decay = torch.where(
            allowed,
            retention ** delta.clamp(min=0).to(h.dtype),
            torch.zeros((), device=h.device, dtype=h.dtype),
        )
        association = torch.matmul(key, key.transpose(0, 1))
        weights = association * decay * gate.transpose(0, 1)
        read = torch.matmul(weights, value)
        read = read / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return self.proj(read)

    def forward(self, x, lengths=None, video_ids=None):
        batch, steps, _ = x.shape
        lens = torch.full((batch,), steps, dtype=torch.long, device=x.device)
        if lengths is not None:
            lens = torch.as_tensor(lengths, dtype=torch.long, device=x.device)
            lens = lens.view(batch).clamp(0, steps)

        if video_ids is None:
            ids = torch.arange(batch, device=x.device)
        else:
            ids = torch.as_tensor(video_ids, dtype=torch.long, device=x.device).view(batch)

        h = self.norm(x)
        memory = torch.zeros_like(x)
        seen = []
        for video_id in ids.detach().cpu().tolist():
            if video_id not in seen:
                seen.append(video_id)
        for video_id in seen:
            chunk_indices = torch.nonzero(ids == video_id, as_tuple=False).flatten()
            sequences = []
            sizes = []
            for chunk_index in chunk_indices.detach().cpu().tolist():
                size = int(lens[chunk_index].item())
                sizes.append(size)
                if size:
                    sequences.append(h[chunk_index, :size])
            if not sequences:
                continue
            sequence = torch.cat(sequences, dim=0)
            if self.mode == "attn":
                read = self._attention_read(sequence)
            elif self.mode == "fastweight":
                read = self._fastweight_read(sequence)
            else:
                raise ValueError(f"Unknown CFW mode: {self.mode}")
            cursor = 0
            for chunk_index, size in zip(chunk_indices.detach().cpu().tolist(), sizes):
                if size:
                    memory[chunk_index, :size] = read[cursor:cursor + size]
                    cursor += size

        return x + self.gamma * self.eta * memory


class StaticAssocResidual(nn.Module):
    """CMP 内部消融变体：把 PFR 的 per-snippet 快权重 P=softmax(KK^T) 换成
    输入无关的等权平均关联（对有效帧做固定 global read）。

    保留 val/proj/eta/gamma（参数量与 PlasticFusionResidual 同量级），仅去掉
    content-dependence，用于隔离“内容依赖的快权重”与“单纯增加的容量”。
    接口与 PlasticFusionResidual 完全一致，可原地替换；γ=0 时严格恒等。

      x:       [B, T, D]
      lengths: Optional，真实时序长度，用于屏蔽 padding
    返回: [B, T, D]
    """
    def __init__(self, dim, eta=0.1, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.key = nn.Linear(dim, dim, bias=False)   # 为对齐参数量保留，不参与关联
        self.val = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.eta = nn.Parameter(torch.tensor(float(eta)))   # 可塑性强度
        self.gamma = nn.Parameter(torch.zeros(1))           # ReZero 门：初始 0 → 恒等
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, lengths=None):
        B, T, D = x.shape
        v = self.val(self.norm(x))
        if lengths is not None:
            L = lengths if isinstance(lengths, torch.Tensor) else torch.as_tensor(lengths, device=x.device)
            L = L.to(device=x.device).view(B, 1, 1)
            valid = (torch.arange(T, device=x.device).view(1, T, 1) < L).to(v.dtype)  # [B,T,1]
            mem = (v * valid).sum(dim=1, keepdim=True) / valid.sum(dim=1, keepdim=True).clamp(min=1.0)
            mem = self.dropout(self.proj(mem)).expand(B, T, D) * valid  # 屏蔽 padding query，与 PFR 一致
        else:
            mem = v.mean(dim=1, keepdim=True)
            mem = self.dropout(self.proj(mem)).expand(B, T, D)
        return x + self.gamma * self.eta * mem


if __name__ == '__main__':
    d = DistanceAdj()
    dist = d(1, 256).squeeze(0)
    print(dist.softmax(dim=-1))
