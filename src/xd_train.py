import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
import numpy as np
import random
import os

from model import CLIPVAD
from xd_test import test
from utils.test_dataset import XDDataset
from utils.tools import get_prompt_text, get_batch_label
import xd_option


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
        instance_logits = torch.cat((instance_logits, tmp))

    clsloss = F.binary_cross_entropy(instance_logits, labels)
    return clsloss


def generate_adaptive_pseudo_labels(logits, lengths, alpha=1.0):
    B, T = logits.shape[0], logits.shape[1]
    pseudo_labels = torch.zeros(B, T, device=logits.device)

    for i in range(B):
        valid_len = lengths[i]
        scores = logits[i, :valid_len, 0]
        mean = torch.mean(scores)
        std = torch.std(scores)
        threshold = mean + alpha * std
        pseudo_labels[i, :valid_len][scores > threshold] = 1.0
    return pseudo_labels


def clip_contrastive_loss(anchor_feats, positive_feats, temperature=0.1):
    B = anchor_feats.size(0)
    anchor_norm = F.normalize(anchor_feats, dim=1)
    positive_norm = F.normalize(positive_feats, dim=1)

    all_feats = torch.cat([anchor_norm, positive_norm], dim=0)
    sim_matrix = torch.matmul(all_feats, all_feats.T) / temperature

    labels = torch.arange(B, device=anchor_feats.device)
    labels = torch.cat([labels + B, labels], dim=0)

    mask = torch.eye(2 * B, device=anchor_feats.device).bool()
    sim_matrix = sim_matrix.masked_fill(mask, -1e9)

    loss = F.cross_entropy(sim_matrix, labels)
    return loss


def train(model, train_loader, test_loader, args, label_map: dict, device,
          contrastive_weight=1.0, frame_weight=0.1,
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

    batches = len(train_loader)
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
        for i, item in enumerate(train_loader):
            step = 0
            visual_feat, I3D_features, text_labels, feat_lengths, I3D_lengths = item
            visual_feat = visual_feat.to(device)
            feat_lengths = feat_lengths.to(device)
            text_labels = get_batch_label(text_labels, prompt_text, label_map).to(device)
            I3D_features = I3D_features.to(device)
            I3D_lengths = I3D_lengths.to(device)


            # 传递I3D特征给模型
            text_features, logits1, logits2 = model(visual_feat, I3D_features, prompt_text, feat_lengths, I3D_lengths)

            loss1 = CLAS2(logits1, text_labels, feat_lengths, device)
            loss_total1 += loss1.item()

            loss2 = CLASM(logits2, text_labels, feat_lengths, device)
            loss_total2 += loss2.item()

            loss3 = torch.zeros(1).to(device)
            text_feature_normal = text_features[0] / text_features[0].norm(dim=-1, keepdim=True)
            for j in range(1, text_features.shape[0]):
                text_feature_abr = text_features[j] / text_features[j].norm(dim=-1, keepdim=True)
                loss3 += torch.abs(text_feature_normal @ text_feature_abr)
            loss3 = loss3 / 6

            # === 帧级伪标签损失 ===
            with torch.no_grad():
                pseudo_labels = generate_adaptive_pseudo_labels(logits1, feat_lengths, alpha=1.0)
            logits1_flat = logits1.squeeze(-1)
            frame_loss = F.binary_cross_entropy_with_logits(logits1_flat, pseudo_labels)

            # === 对比损失（基于增强）===
            with torch.no_grad():
                shuffled = visual_feat.clone()
                for b in range(shuffled.size(0)):
                    idx = torch.randperm(feat_lengths[b])
                    shuffled[b, :feat_lengths[b]] = shuffled[b, idx]

                feat_orig = model.encode_video(visual_feat.to(device), None, feat_lengths)
                feat_aug = model.encode_video(shuffled.to(device), None, feat_lengths)

                clip_feat_orig = []
                clip_feat_aug = []
                for j in range(feat_orig.size(0)):
                    clip_feat_orig.append(torch.mean(feat_orig[j, :feat_lengths[j]], dim=0))
                    clip_feat_aug.append(torch.mean(feat_aug[j, :feat_lengths[j]], dim=0))
                clip_feat_orig = torch.stack(clip_feat_orig, dim=0)
                clip_feat_aug = torch.stack(clip_feat_aug, dim=0)

            contrastive_loss = clip_contrastive_loss(clip_feat_orig, clip_feat_aug)

            loss = loss1 + loss2 + loss3 * 1e-4 + contrastive_weight * contrastive_loss + frame_weight * frame_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += i * train_loader.batch_size
            # Short runs may end before the first scheduled evaluation.
            if (step % 4800 == 0 and step != 0) or (i + 1 == batches and not evaluated):
                print(f'epoch: {e + 1} | step: {step} | '
                      f'loss1: {loss_total1 / (i + 1):.4f} | '
                      f'loss2: {loss_total2 / (i + 1):.4f} | '
                      f'loss3: {loss3.item():.4f} | '
                      f'contrastive_loss: {contrastive_loss.item():.4f} | '
                      f'frame_loss: {frame_loss.item():.4f}')
                AUC, AP, mAP = test(model, test_loader, args.visual_length, prompt_text, gt,
                                    device)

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
    args = xd_option.parser.parse_args()
    setup_seed(args.seed)
    for path in (args.model_path, args.checkpoint_path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    label_map = dict(
        {'A': 'normal',
         'B1': 'fighting',
         'B2': 'shooting',
         'B4': 'riot',
         'B5': 'abuse',
         'B6': 'car accident',
         'G': 'explosion'})

    train_dataset = XDDataset(args.visual_length, args.train_list, False, label_map)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    test_dataset = XDDataset(args.visual_length, args.test_list, True, label_map)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # 创建模型时添加I3D相关参数
    model = CLIPVAD(
        num_class=args.classes_num,
        embed_dim=args.embed_dim,
        visual_length=args.visual_length,
        visual_width=args.visual_width,
        visual_head=args.visual_head,
        visual_layers=args.visual_layers,
        attn_window=args.attn_window,
        prompt_prefix=args.prompt_prefix,
        prompt_postfix=args.prompt_postfix,
        device=device,
        i3d_input_dim=1024,  # 默认I3D特征维度
        fusion_type='attention'  # 方案A：Hebbian 可塑融合门
    )

    train(model, train_loader, test_loader, args, label_map, device)
