import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from model import CLIPVAD  # 修改：使用更新后的模型
from utils.test_dataset import UCFDataset
from utils.tools import get_batch_mask, get_prompt_text
import ucf_option as ucf_option


def test(model, testdataloader, maxlen, prompt_text, gt, device, use_i3d=True):
    model.to(device)
    model.eval()

    with torch.no_grad():
        for i, item in enumerate(testdataloader):
            # 修改：处理双特征数据加载
            if use_i3d:
                # 返回5个值：clip_feature, I3D_feature, clip_label, clip_length, I3D_length
                visual = item[0].squeeze(0)  # CLIP特征
                i3d_visual = item[1].squeeze(0)  # I3D特征
                length = item[3]  # CLIP长度
                i3d_length = item[4]  # I3D长度
            else:
                # 兼容原有3个值的情况
                visual = item[0].squeeze(0)
                i3d_visual = None
                length = item[2]
                i3d_length = None

            length = int(length)
            len_cur = length
            if len_cur < maxlen:
                visual = visual.unsqueeze(0)
                if use_i3d and i3d_visual is not None:
                    i3d_visual = i3d_visual.unsqueeze(0)

            visual = visual.to(device)
            if use_i3d and i3d_visual is not None:
                i3d_visual = i3d_visual.to(device)

            # 处理CLIP特征长度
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

            # 处理I3D特征长度（如果使用I3D）
            if use_i3d and i3d_length is not None:
                i3d_length = int(i3d_length)
                i3d_lengths = torch.zeros(int(i3d_length / maxlen) + 1)
                temp_length = i3d_length
                for j in range(int(i3d_length / maxlen) + 1):
                    if j == 0 and temp_length < maxlen:
                        i3d_lengths[j] = temp_length
                    elif j == 0 and temp_length > maxlen:
                        i3d_lengths[j] = maxlen
                        temp_length -= maxlen
                    elif temp_length > maxlen:
                        i3d_lengths[j] = maxlen
                        temp_length -= maxlen
                    else:
                        i3d_lengths[j] = temp_length
                i3d_lengths = i3d_lengths.to(int)
            else:
                i3d_lengths = lengths  # 使用相同长度

            padding_mask = get_batch_mask(lengths, maxlen).to(device)

            # 修改：模型前向传播支持I3D特征
            if use_i3d and i3d_visual is not None:
                _, logits1, logits2 = model(visual, i3d_visual, prompt_text, lengths, i3d_lengths)
            else:
                _, logits1, logits2 = model(visual, None, prompt_text, lengths)

            # 后续处理保持不变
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

    return ROC1, AP1


if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = ucf_option.parser.parse_args()

    label_map = dict({'Normal': 'Normal', 'Abuse': 'Abuse', 'Arrest': 'Arrest', 'Arson': 'Arson', 'Assault': 'Assault',
                      'Burglary': 'Burglary', 'Explosion': 'Explosion', 'Fighting': 'Fighting',
                      'RoadAccidents': 'RoadAccidents', 'Robbery': 'Robbery', 'Shooting': 'Shooting',
                      'Shoplifting': 'Shoplifting', 'Stealing': 'Stealing', 'Vandalism': 'Vandalism'})

    testdataset = UCFDataset(args.visual_length, args.test_list, True, label_map)
    testdataloader = DataLoader(testdataset, batch_size=1, shuffle=False)

    prompt_text = get_prompt_text(label_map)
    gt = np.load(args.gt_path)

    # 修改：使用更新后的模型初始化
    model = CLIPVAD(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head,
                    args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, device,
                    i3d_input_dim=1024,  # I3D特征维度，根据实际情况调整
                    fusion_type='attention')  # 融合方式

    model_param = torch.load(args.model_path, map_location=device, weights_only=True)
    model.load_state_dict(model_param)

    # 修改：传入use_i3d参数
    test(model, testdataloader, args.visual_length, prompt_text, gt, device, use_i3d=True)
