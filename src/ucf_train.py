import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
import numpy as np
import random
import os

from model import CLIPVAD
from ucf_test import test
from utils.test_dataset import UCFDataset
from utils.tools import get_prompt_text, get_batch_label
import ucf_option as ucf_option


def CLASM(logits, labels, lengths, device):
    instance_logits = torch.zeros(0).to(device)
    labels = labels / torch.sum(labels, dim=1, keepdim=True)
    labels = labels.to(device)

    for i in range(logits.shape[0]):
        tmp, _ = torch.topk(logits[i, 0:lengths[i]], k=int(lengths[i] / 16 + 1), largest=True, dim=0)
        instance_logits = torch.cat([instance_logits, torch.mean(tmp, 0, keepdim=True)], dim=0)

    milloss = -torch.mean(torch.sum(labels * F.log_softmax(instance_logits, dim=1), dim=1), dim=0)
    return milloss


def CLAS2(logits, labels, lengths, device):
    instance_logits = torch.zeros(0).to(device)
    labels = 1 - labels[:, 0].reshape(labels.shape[0])
    labels = labels.to(device)
    logits = torch.sigmoid(logits).reshape(logits.shape[0], logits.shape[1])

    for i in range(logits.shape[0]):
        tmp, _ = torch.topk(logits[i, 0:lengths[i]], k=int(lengths[i] / 16 + 1), largest=True)
        tmp = torch.mean(tmp).view(1)
        instance_logits = torch.cat([instance_logits, tmp], dim=0)

    clsloss = F.binary_cross_entropy(instance_logits, labels)
    return clsloss


def clip_contrastive_loss(anchor_feats, positive_feats, temperature=0.1):
    """
    anchor_feats: [B, D]
    positive_feats: [B, D]
    返回 NT-Xent loss
    """
    B = anchor_feats.size(0)
    anchor_norm = F.normalize(anchor_feats, dim=1)
    positive_norm = F.normalize(positive_feats, dim=1)

    # 拼接正样本（anchor+positive），构建相似度矩阵
    all_feats = torch.cat([anchor_norm, positive_norm], dim=0)  # [2B, D]
    sim_matrix = torch.matmul(all_feats, all_feats.T) / temperature  # [2B, 2B]

    # 构建 label: 正样本 i 与 i+B 为一对
    labels = torch.arange(B, device=anchor_feats.device)
    labels = torch.cat([labels + B, labels], dim=0)

    mask = torch.eye(2 * B, device=anchor_feats.device).bool()
    sim_matrix = sim_matrix.masked_fill(mask, -1e9)  # 去除自己和自己匹配

    loss = F.cross_entropy(sim_matrix, labels)
    return loss


def generate_adaptive_pseudo_labels(logits, lengths, alpha=1.0):
    """
    logits: [B, T, 1]
    lengths: [B]
    返回: [B, T] 的伪标签张量（根据 mean + alpha*std 设阈值）
    """
    B, T = logits.shape[0], logits.shape[1]
    pseudo_labels = torch.zeros(B, T, device=logits.device)

    for i in range(B):
        valid_len = lengths[i]
        scores = logits[i, :valid_len, 0]  # shape: [T]
        mean = torch.mean(scores)
        std = torch.std(scores)
        threshold = mean + alpha * std
        pseudo_labels[i, :valid_len][scores > threshold] = 1.0  # 异常帧为1

    return pseudo_labels  # [B, T]


def train(model, normal_loader, anomaly_loader, testloader, args, label_map, device,
          contrastive_weight=2.0, frame_weight=0.1,  # ⬅ 新增两个可控超参
          plastic_warmup_epochs=2):  # ⬅ 前 N 轮冻结可塑性支路（与基线一致），之后解冻

    model.to(device)
    gt = np.load(args.gt_path)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = MultiStepLR(optimizer, args.scheduler_milestones, args.scheduler_rate)
    prompt_text = get_prompt_text(label_map)
    ap_best = -1.0
    epoch = 0

    if args.use_checkpoint == True:
        checkpoint = torch.load(args.checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        ap_best = checkpoint['ap']
        print("checkpoint info:")
        print("epoch:", epoch + 1, " ap:", ap_best)

    batches = min(len(normal_loader), len(anomaly_loader))
    if not batches:
        raise ValueError("No training batches. Check labels and reduce --batch-size.")
    for e in range(args.max_epoch):
        model.train()
        # 可塑性支路 warmup：前 plastic_warmup_epochs 轮冻结（γ=0，与基线一致），之后解冻
        freeze_plastic = e < plastic_warmup_epochs
        model.set_plastic_trainable(not freeze_plastic)
        if e == 0 or e == plastic_warmup_epochs:
            print(f'[plastic] epoch {e + 1}: branch {"FROZEN" if freeze_plastic else "TRAINABLE"}')
        evaluated = False
        loss_total1 = 0
        loss_total2 = 0
        normal_iter = iter(normal_loader)
        anomaly_iter = iter(anomaly_loader)
        for i in range(min(len(normal_loader), len(anomaly_loader))):
            step = 0
            # 修改：现在返回5个值
            normal_clip, normal_i3d, normal_label, normal_lengths, normal_i3d_lengths = next(normal_iter)
            anomaly_clip, anomaly_i3d, anomaly_label, anomaly_lengths, anomaly_i3d_lengths = next(anomaly_iter)

            # 处理CLIP特征（原始逻辑）
            visual_features = torch.cat([normal_clip, anomaly_clip], dim=0).to(device)
            text_labels = list(normal_label) + list(anomaly_label)
            feat_lengths = torch.cat([normal_lengths, anomaly_lengths], dim=0).to(device)
            text_labels = get_batch_label(text_labels, prompt_text, label_map).to(device)

            # 处理I3D特征
            i3d_features = torch.cat([normal_i3d, anomaly_i3d], dim=0).to(device)
            i3d_lengths = torch.cat([normal_i3d_lengths, anomaly_i3d_lengths], dim=0).to(device)

            # 模型前向传播 - 这里需要根据你的模型决定如何使用I3D特征
            text_features, logits1, logits2 = model(visual_features, i3d_features, prompt_text, feat_lengths, i3d_lengths)

            # ====== 帧级伪标签监督（保留 logits1 的梯度）======
            with torch.no_grad():
                pseudo_labels = generate_adaptive_pseudo_labels(logits1, feat_lengths, alpha=1.0)
            logits1_flat = logits1.squeeze(-1)  # [B, T]
            frame_loss = F.binary_cross_entropy_with_logits(logits1_flat, pseudo_labels)

            # ====== 生成对比特征（不保留梯度）======
            with torch.no_grad():
                # 构造增强版本（打乱）: 仅对 anomaly batch 做增强
                shuffled_clip = anomaly_clip.clone()
                shuffled_i3d = anomaly_i3d.clone()
                for b in range(shuffled_clip.size(0)):
                    idx = torch.randperm(anomaly_lengths[b])
                    shuffled_clip[b, :anomaly_lengths[b]] = shuffled_clip[b, idx]
                    # 对I3D特征也进行相同的增强
                    idx_i3d = torch.randperm(anomaly_i3d_lengths[b])
                    shuffled_i3d[b, :anomaly_i3d_lengths[b]] = shuffled_i3d[b, idx_i3d]

                # 原始与增强版编码
                feat_orig = model.encode_video(anomaly_clip.to(device), None, anomaly_lengths)
                feat_aug = model.encode_video(shuffled_clip.to(device), None, anomaly_lengths)

                # 如果模型支持I3D特征，也可以对I3D特征进行编码
                # i3d_feat_orig = model.encode_i3d(anomaly_i3d.to(device), anomaly_i3d_lengths)
                # i3d_feat_aug = model.encode_i3d(shuffled_i3d.to(device), anomaly_i3d_lengths)

                # Clip-level 平均池化
                clip_feat_orig = []
                clip_feat_aug = []
                for j in range(feat_orig.size(0)):
                    clip_feat_orig.append(torch.mean(feat_orig[j, :anomaly_lengths[j]], dim=0))
                    clip_feat_aug.append(torch.mean(feat_aug[j, :anomaly_lengths[j]], dim=0))
                clip_feat_orig = torch.stack(clip_feat_orig, dim=0)
                clip_feat_aug = torch.stack(clip_feat_aug, dim=0)

            # 对比损失（不反向）
            contrastive_loss = clip_contrastive_loss(clip_feat_orig, clip_feat_aug)

            # loss1
            loss1 = CLAS2(logits1, text_labels, feat_lengths, device)
            loss_total1 += loss1.item()
            # loss2
            loss2 = CLASM(logits2, text_labels, feat_lengths, device)
            loss_total2 += loss2.item()
            # loss3
            loss3 = torch.zeros(1).to(device)
            text_feature_normal = text_features[0] / text_features[0].norm(dim=-1, keepdim=True)
            for j in range(1, text_features.shape[0]):
                text_feature_abr = text_features[j] / text_features[j].norm(dim=-1, keepdim=True)
                loss3 += torch.abs(text_feature_normal @ text_feature_abr)
            loss3 = loss3 / 13 * 1e-1

            loss = loss1 + loss2 + loss3 + contrastive_weight * contrastive_loss + frame_weight * frame_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += i * normal_loader.batch_size * 2
            # Short runs may end before the first scheduled evaluation.
            if (step % 1280 == 0 and step != 0) or (i + 1 == batches and not evaluated):
                print(f'epoch: {e + 1} | step: {step} | loss1: {loss_total1 / (i + 1):.4f} | loss2: {loss_total2 / (i + 1):.4f} | loss3: {loss3.item():.4f} | contrastive_loss: {contrastive_loss.item():.4f} | frame_loss: {frame_loss.item():.4f}')
                AUC, AP = test(model, testloader, args.visual_length, prompt_text, gt, device)
                AP = AUC

                evaluated = True
                if AP > ap_best:
                    ap_best = float(AP)
                    checkpoint = {
                        'epoch': e,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'ap': ap_best}
                    torch.save(checkpoint, args.checkpoint_path)

        scheduler.step()

        checkpoint = torch.load(args.checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])

    checkpoint = torch.load(args.checkpoint_path, map_location=device, weights_only=True)
    torch.save(checkpoint['model_state_dict'], args.model_path)


def setup_seed(seed, deterministic=False):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(deterministic, warn_only=True)
    except TypeError:
        if deterministic:
            torch.use_deterministic_algorithms(True)


if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = ucf_option.parser.parse_args()
    setup_seed(args.seed)
    for path in (args.model_path, args.checkpoint_path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    label_map = dict({'Normal': 'normal',
                      'Abuse': 'abuse',
                      'Arrest': 'arrest',
                      'Arson': 'arson',
                      'Assault': 'assault',
                      'Burglary': 'burglary',
                      'Explosion': 'explosion',
                      'Fighting': 'fighting',
                      'RoadAccidents': 'roadAccidents',
                      'Robbery': 'robbery',
                      'Shooting': 'shooting',
                      'Shoplifting': 'shoplifting',
                      'Stealing': 'stealing',
                      'Vandalism': 'vandalism'})

    normal_dataset = UCFDataset(args.visual_length, args.train_list, False, label_map, True)
    normal_loader = DataLoader(normal_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    anomaly_dataset = UCFDataset(args.visual_length, args.train_list, False, label_map, False)
    anomaly_loader = DataLoader(anomaly_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    test_dataset = UCFDataset(args.visual_length, args.test_list, True, label_map)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model = CLIPVAD(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head,
                    args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, device,
                    i3d_input_dim=1024,  # I3D特征维度，根据实际情况调整
                    fusion_type='attention')  # 方案A：Hebbian 可塑融合门

    train(model, normal_loader, anomaly_loader, test_loader, args, label_map, device)
