from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from clip import clip
from utils.layers import GraphConvolution, DistanceAdj, PlasticAdjacency, PlasticFusionResidual


class LayerNorm(nn.LayerNorm):

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor, padding_mask: torch.Tensor):
        padding_mask = padding_mask.to(dtype=bool, device=x.device) if padding_mask is not None else None
        self.attn_mask = self.attn_mask.to(device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, key_padding_mask=padding_mask, attn_mask=self.attn_mask)[0]

    def forward(self, x):
        x, padding_mask = x
        x = x + self.attention(self.ln_1(x), padding_mask)
        x = x + self.mlp(self.ln_2(x))
        return (x, padding_mask)


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)


class TemporalDifferenceAttention(nn.Module):
    def __init__(self, visual_width, dropout_rate=0.5):
        super().__init__()
        self.diff_proj = nn.Linear(visual_width, visual_width)
        self.attn_weights = nn.Sequential(
            nn.Linear(visual_width, visual_width // 4),
            QuickGELU(),
            nn.Linear(visual_width // 4, 1),
        )
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x):  # x: [B, T, D]
        B, T, D = x.shape
        # 计算帧间差分
        x_padded = F.pad(x, (0, 0, 1, 0), mode='replicate')  # [B, T+1, D]
        frame_diff = x_padded[:, 1:] - x_padded[:, :-1]  # [B, T, D]
        # 差分特征投影
        diff_features = self.diff_proj(frame_diff)
        # 基于差分计算注意力权重
        attention_weights = self.attn_weights(diff_features)  # [B, T, 1]
        attention_weights = self.dropout(attention_weights)
        attention_weights = self.sigmoid(attention_weights)
        # 加权融合原始特征和差分特征
        enhanced_features = x + attention_weights * diff_features
        return enhanced_features


class I3DProcessor(nn.Module):
    def __init__(self, i3d_input_dim, visual_width, num_heads=8):
        super().__init__()
        self.projection = nn.Linear(i3d_input_dim, visual_width)

        # 单层自注意力就足够了
        self.self_attention = nn.MultiheadAttention(
            visual_width, num_heads, dropout=0.1, batch_first=True
        )

        self.layer_norm = nn.LayerNorm(visual_width)
        self.feed_forward = nn.Sequential(
            nn.Linear(visual_width, visual_width * 2),
            nn.ReLU(),
            nn.Linear(visual_width * 2, visual_width)
        )

        self.classifier = nn.Linear(visual_width, 1)

    def forward(self, x, lengths):
        x = self.projection(x.float())

        # 自注意力 + 残差
        attn_out, _ = self.self_attention(x, x, x)
        x = self.layer_norm(x + attn_out)

        # 前馈 + 残差
        ff_out = self.feed_forward(x)
        x = self.layer_norm(x + ff_out)

        return x, self.classifier(x)


class CrossModalFusion(nn.Module):
    """跨模态特征融合模块"""

    def __init__(self, visual_width, fusion_type='attention'):
        super().__init__()
        self.fusion_type = fusion_type

        if fusion_type == 'attention':
            self.clip_attn = nn.MultiheadAttention(visual_width, num_heads=8)
            self.i3d_attn = nn.MultiheadAttention(visual_width, num_heads=8)
            self.cross_attn = nn.MultiheadAttention(visual_width, num_heads=8)
        elif fusion_type == 'gate':
            self.gate = nn.Sequential(
                nn.Linear(visual_width * 2, visual_width),
                nn.Sigmoid()
            )

        self.fusion_mlp = nn.Sequential(
            nn.Linear(visual_width * 2, visual_width),
            QuickGELU(),
            nn.Linear(visual_width, visual_width)
        )

        # 融合层突触可塑性支路（ReZero 零初始化，初始恒等，不改变已有指标）
        # 关键：保存/恢复 RNG 状态构造本模块，使其不消耗全局随机数，
        # 从而下游层（fused_classifier / embeddings 等）的初始化与基线逐比特一致，
        # 保证“加上它但 γ=0”时重训结果不被随机种子漂移污染。
        _cpu_rng = torch.get_rng_state()
        _cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        self.plastic_fusion = PlasticFusionResidual(visual_width)
        torch.set_rng_state(_cpu_rng)
        if _cuda_rng is not None:
            torch.cuda.set_rng_state_all(_cuda_rng)

    def forward(self, clip_features, i3d_features, lengths=None):
        """
        Args:
            clip_features: [B, T, D]
            i3d_features: [B, T, D]
        Returns:
            fused_features: [B, T, D]
        """
        if self.fusion_type == 'concat':
            # 简单拼接+MLP
            concat_feat = torch.cat([clip_features, i3d_features], dim=-1)
            fused = self.fusion_mlp(concat_feat)

        elif self.fusion_type == 'attention':
            # 交叉注意力融合
            clip_feat = clip_features.permute(1, 0, 2)  # [T, B, D]
            i3d_feat = i3d_features.permute(1, 0, 2)  # [T, B, D]

            # 自注意力
            clip_self, _ = self.clip_attn(clip_feat, clip_feat, clip_feat)
            i3d_self, _ = self.i3d_attn(i3d_feat, i3d_feat, i3d_feat)

            # 交叉注意力
            clip_cross, _ = self.cross_attn(clip_self, i3d_self, i3d_self)
            i3d_cross, _ = self.cross_attn(i3d_self, clip_self, clip_self)

            # 融合
            fused = (clip_cross + i3d_cross).permute(1, 0, 2)  # [B, T, D]

        elif self.fusion_type == 'gate':
            # 门控融合
            concat_feat = torch.cat([clip_features, i3d_features], dim=-1)
            gate_weight = self.gate(concat_feat)  # [B, T, D]
            fused = gate_weight * clip_features + (1 - gate_weight) * i3d_features

        else:  # 'add'
            fused = clip_features + i3d_features

        # 在两条融合路径（attention/gate）之后统一挂可塑性残差；γ=0 时严格恒等
        fused = self.plastic_fusion(fused, lengths)

        return fused


class CLIPVAD(nn.Module):
    def __init__(self,
                 num_class: int,
                 embed_dim: int,
                 visual_length: int,
                 visual_width: int,
                 visual_head: int,
                 visual_layers: int,
                 attn_window: int,
                 prompt_prefix: int,
                 prompt_postfix: int,
                 device,
                 i3d_input_dim: int,  # I3D特征维度
                 fusion_type: str  # 融合方式
                 ):
        super().__init__()

        self.num_class = num_class
        self.visual_length = visual_length
        self.visual_width = visual_width
        self.embed_dim = embed_dim
        self.attn_window = attn_window
        self.prompt_prefix = prompt_prefix
        self.prompt_postfix = prompt_postfix
        self.device = device

        # CLIP特征处理分支（原有）
        self.temporal = Transformer(
            width=visual_width,
            layers=visual_layers,
            heads=visual_head,
            attn_mask=self.build_attention_mask(self.attn_window)
        )

        self.diff = TemporalDifferenceAttention(visual_width)

        width = int(visual_width / 2)
        self.gc1 = GraphConvolution(visual_width, width, residual=True)
        self.gc2 = GraphConvolution(width, width, residual=True)
        self.gc3 = GraphConvolution(visual_width, width, residual=True)
        self.gc4 = GraphConvolution(width, width, residual=True)
        self.disAdj = DistanceAdj()
        self.linear = nn.Linear(visual_width, visual_width)
        self.gelu = QuickGELU()

        # ===== NEW: register plastic adjacency =====
        self.plastic_adj = PlasticAdjacency(feat_dim=visual_width)
        # 与时间先验融合的权重（可调参）
        self.beta_prior = nn.Parameter(torch.tensor(0.30))  # A_final = (1-β)A_plastic + β * disAdj_norm
        # ===== END NEW =====

        self.mlp1 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(visual_width, visual_width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(visual_width * 4, visual_width))
        ]))
        self.mlp2 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(visual_width, visual_width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(visual_width * 4, visual_width))
        ]))
        self.classifier = nn.Linear(visual_width, 1)

        # I3D特征处理分支（新增）
        self.i3d_processor = I3DProcessor(
            i3d_input_dim=i3d_input_dim,
            visual_width=visual_width,
        )

            # 跨模态融合模块
        self.cross_modal_fusion = CrossModalFusion(visual_width, fusion_type)

            # 融合后的分类器
        self.fused_classifier = nn.Linear(visual_width, 1)

        # CLIP模型
        self.clipmodel, _ = clip.load("ViT-B/16", device)
        for clip_param in self.clipmodel.parameters():
            clip_param.requires_grad = False

        self.frame_position_embeddings = nn.Embedding(visual_length, visual_width)
        self.text_prompt_embeddings = nn.Embedding(77, self.embed_dim)

        self.initialize_parameters()

    def initialize_parameters(self):
        nn.init.normal_(self.text_prompt_embeddings.weight, std=0.01)
        nn.init.normal_(self.frame_position_embeddings.weight, std=0.01)

    def set_plastic_trainable(self, trainable: bool):
        """冻结/解冻融合层可塑性支路。
        warmup 用法：前若干轮冻结（trainable=False），此时 γ=0 且整支路不更新，
        训练与基线逐数学一致；之后解冻让可塑性逐步生效。
        """
        for p in self.cross_modal_fusion.plastic_fusion.parameters():
            p.requires_grad = trainable

    def build_attention_mask(self, attn_window):
        mask = torch.empty(self.visual_length, self.visual_length)
        mask.fill_(float('-inf'))
        for i in range(int(self.visual_length / attn_window)):
            if (i + 1) * attn_window < self.visual_length:
                mask[i * attn_window: (i + 1) * attn_window, i * attn_window: (i + 1) * attn_window] = 0
            else:
                mask[i * attn_window: self.visual_length, i * attn_window: self.visual_length] = 0
        return mask

    def adj4(self, x, seq_len):
        soft = nn.Softmax(1)
        x2 = x.matmul(x.permute(0, 2, 1))
        x_norm = torch.norm(x, p=2, dim=2, keepdim=True)
        x_norm_x = x_norm.matmul(x_norm.permute(0, 2, 1))
        x2 = x2 / (x_norm_x + 1e-20)
        output = torch.zeros_like(x2)
        if seq_len is None:
            for i in range(x.shape[0]):
                tmp = x2[i]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = soft(adj2)
                output[i] = adj2
        else:
            for i in range(len(seq_len)):
                tmp = x2[i, :seq_len[i], :seq_len[i]]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = soft(adj2)
                output[i, :seq_len[i], :seq_len[i]] = adj2
        return output

    def encode_video(self, images, padding_mask, lengths):
        images = images.to(torch.float)
        position_ids = torch.arange(self.visual_length, device=self.device)
        position_ids = position_ids.unsqueeze(0).expand(images.shape[0], -1)
        frame_position_embeddings = self.frame_position_embeddings(position_ids)
        frame_position_embeddings = frame_position_embeddings.permute(1, 0, 2)
        images = images.permute(1, 0, 2) + frame_position_embeddings
        skip_connection = images.permute(1, 0, 2)

        x, _ = self.temporal((images, None))
        x = x.permute(1, 0, 2)

        adj = self.adj4(x, lengths)  # 相似度初始图
        disadj = self.disAdj(x.shape[0], x.shape[1])  # 时间先验图

        # ===== NEW: 神经可塑性更新（在相似度图上做K步可塑性迭代）=====
        A_plastic = self.plastic_adj(x, adj, lengths)  # [B,T,T]

        # 先把 disadj 行归一化，便于凸组合
        disadj_norm = torch.softmax(disadj, dim=-1)

        # 与时间先验做凸组合：A_final = (1-β)A_plastic + β*disadj_norm
        beta = torch.clamp(self.beta_prior, 0.0, 1.0)
        A_final = (1.0 - beta) * A_plastic + beta * disadj_norm
        # ===== END NEW =====

        # 后续GCN保持不变，但把相似度通路的adj换成 A_final
        x1_h = self.gelu(self.gc1(x, A_final))
        x2_h = self.gelu(self.gc3(x, disadj))
        x1 = self.gelu(self.gc2(x1_h, adj))
        x2 = self.gelu(self.gc4(x2_h, disadj))
        x = torch.cat((x1, x2), 2)
        x = self.linear(x)
        x = skip_connection + x
        x = self.diff(x)
        return x

    def encode_textprompt(self, text):
        word_tokens = clip.tokenize(text).to(self.device)
        word_embedding = self.clipmodel.encode_token(word_tokens)
        text_embeddings = self.text_prompt_embeddings(torch.arange(77).to(self.device)).unsqueeze(0).repeat(
            [len(text), 1, 1])
        text_tokens = torch.zeros(len(text), 77).to(self.device)

        for i in range(len(text)):
            ind = torch.argmax(word_tokens[i], -1)
            text_embeddings[i, 0] = word_embedding[i, 0]
            text_embeddings[i, self.prompt_prefix + 1: self.prompt_prefix + ind] = word_embedding[i, 1: ind]
            text_embeddings[i, self.prompt_prefix + ind + self.prompt_postfix] = word_embedding[i, ind]
            text_tokens[i, self.prompt_prefix + ind + self.prompt_postfix] = word_tokens[i, ind]

        text_features = self.clipmodel.encode_text(text_embeddings, text_tokens)
        return text_features

    def forward(self, visual, i3d_features, text, lengths, i3d_lengths):
        """
        Args:
            visual: CLIP特征 [B, T, D]
            i3d_features: I3D特征 [B, T, D_i3d] 或 None
            text: 文本提示
            lengths: CLIP特征长度
            i3d_lengths: I3D特征长度（可选）
        """
        # 编码CLIP特征
        visual_features = self.encode_video(visual, None, lengths)

        i3d_encoded, i3d_logits = self.i3d_processor(i3d_features, i3d_lengths)

            # 跨模态融合
        fused_features = self.cross_modal_fusion(visual_features, i3d_encoded, lengths)

            # 融合特征的异常分数
        logits1_clip = self.classifier(visual_features + self.mlp2(visual_features))
        logits1_fused = self.fused_classifier(fused_features)

            # 组合异常分数（可调权重）
        alpha_clip, alpha_i3d, alpha_fused = 0.4, 0.3, 0.3
        logits1 = alpha_clip * logits1_clip + alpha_i3d * i3d_logits + alpha_fused * logits1_fused

            # 使用融合特征进行后续处理
        final_features = fused_features

        # 语义异常分数计算（保持原有逻辑）
        center = final_features.mean(dim=1, keepdim=True)
        deviation = 1 - F.cosine_similarity(final_features, center.expand_as(final_features), dim=-1)
        alpha = 0.05
        logits1 = logits1.squeeze(-1) + alpha * deviation
        logits1 = logits1.unsqueeze(-1)

        # 文本特征编码（保持原有逻辑）
        text_features_ori = self.encode_textprompt(text)
        text_features_skip = text_features_ori
        text_features = text_features_ori

        logits_attn = logits1.permute(0, 2, 1)
        visual_attn = logits_attn @ final_features
        visual_attn = visual_attn / visual_attn.norm(dim=-1, keepdim=True)
        visual_attn = visual_attn.expand(visual_attn.shape[0], text_features_ori.shape[0], visual_attn.shape[2])
        text_features = text_features_ori.unsqueeze(0)
        text_features = text_features.expand(visual_attn.shape[0], text_features.shape[1], text_features.shape[2])

        text_features = text_features + visual_attn
        text_features = text_features + self.mlp1(text_features)

        text_features_skip_expanded = text_features_skip.unsqueeze(0).expand_as(text_features)
        beta = 0.21
        text_features = (1 - beta) * text_features + beta * text_features_skip_expanded

        visual_features_norm = final_features / final_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features_norm.permute(0, 2, 1)
        logits2 = visual_features_norm @ text_features_norm.type(visual_features_norm.dtype) / 0.07

        return text_features_ori, logits1, logits2