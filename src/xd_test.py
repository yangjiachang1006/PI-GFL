import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from model import CLIPVAD
from utils.test_dataset import XDDataset
from utils.tools import get_batch_mask, get_prompt_text
import xd_option


def test(model, testdataloader, maxlen, prompt_text, gt, device):
    model.to(device)
    model.eval()

    with torch.no_grad():
        for i, item in enumerate(testdataloader):
            visual = item[0].squeeze(0)
            I3D_features = item[1].squeeze(0)
            length = item[3]
            I3D_length = item[4]

            length = int(length)
            len_cur = length
            if len_cur < maxlen:
                visual = visual.unsqueeze(0)
                I3D_features = I3D_features.unsqueeze(0)

            visual = visual.to(device)
            I3D_features = I3D_features.to(device)

            lengths = torch.zeros(int(length / maxlen) + 1)
            for j in range(int(length / maxlen) + 1):
                if j == 0 and length < maxlen:
                    lengths[j] = length
                elif j == 0 and length > maxlen:
                    lengths[j] = maxlen
                    length -= maxlen
                elif length > maxlen:
                    lengths[j] = maxlen
                    length -= maxlen
                else:
                    lengths[j] = length
            lengths = lengths.to(int)

            I3D_length = int(I3D_length)
            I3D_lengths = torch.zeros(int(I3D_length / maxlen) + 1)
            temp_length = I3D_length
            for j in range(int(I3D_length / maxlen) + 1):
                if j == 0 and temp_length < maxlen:
                    I3D_lengths[j] = temp_length
                elif j == 0 and temp_length > maxlen:
                    I3D_lengths[j] = maxlen
                    temp_length -= maxlen
                elif temp_length > maxlen:
                    I3D_lengths[j] = maxlen
                    temp_length -= maxlen
                else:
                    I3D_lengths[j] = temp_length
            I3D_lengths = I3D_lengths.to(int)

            # 传递I3D特征给模型
            _, logits1, logits2 = model(visual, I3D_features, prompt_text, lengths, I3D_lengths)

            logits1 = logits1.reshape(logits1.shape[0] * logits1.shape[1], logits1.shape[2])
            logits2 = logits2.reshape(logits2.shape[0] * logits2.shape[1], logits2.shape[2])
            prob2 = (1 - logits2[0:len_cur].softmax(dim=-1)[:, 0].squeeze(-1))
            prob1 = torch.sigmoid(logits1[0:len_cur].squeeze(-1))

            if i == 0:
                ap1 = prob1
                ap2 = prob2
            else:
                ap1 = torch.cat([ap1, prob1], dim=0)
                ap2 = torch.cat([ap2, prob2], dim=0)


    ap1 = ap1.cpu().numpy()
    ap2 = ap2.cpu().numpy()
    ap1 = ap1.tolist()
    ap2 = ap2.tolist()

    ROC1 = roc_auc_score(gt, np.repeat(ap1, 16))
    AP1 = average_precision_score(gt, np.repeat(ap1, 16))
    ROC2 = roc_auc_score(gt, np.repeat(ap2, 16))
    AP2 = average_precision_score(gt, np.repeat(ap2, 16))

    print("AUC1: ", ROC1, " AP1:", AP1)
    print("AUC2: ", ROC2, " AP2:", AP2)

    return ROC1, AP2, 0  # , averageMAP


if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = xd_option.parser.parse_args()

    label_map = dict(
        {'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot', 'B5': 'abuse', 'B6': 'car accident',
         'G': 'explosion'})

    test_dataset = XDDataset(args.visual_length, args.test_list, True, label_map)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    prompt_text = get_prompt_text(label_map)
    gt = np.load(args.gt_path)

    # 创建模型时需要添加I3D相关参数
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

    model_param = torch.load(args.model_path, map_location=device, weights_only=True)
    model.load_state_dict(model_param)

    test(model, test_loader, args.visual_length, prompt_text, gt, device)
