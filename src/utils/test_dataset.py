import numpy as np
import torch
import torch.utils.data as data
import pandas as pd
from . import tools


class UCFDataset(data.Dataset):
    def __init__(self, clip_dim: int, file_path: str, test_mode: bool, label_map: dict, normal: bool = False):
        self.df = pd.read_csv(file_path)
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        self.label_map = label_map
        self.normal = normal
        if normal == True and test_mode == False:
            self.df = self.df.loc[self.df['label'] == 'Normal']
            self.df = self.df.reset_index()
        elif test_mode == False:
            self.df = self.df.loc[self.df['label'] != 'Normal']
            self.df = self.df.reset_index()

    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        # 加载原始特征
        clip_feature = np.load(self.df.loc[index]['path_clip'])
        if self.test_mode == False:
            clip_feature, clip_length = tools.process_feat(clip_feature, self.clip_dim)
        else:
            clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)

        # 加载I3D特征
        I3D_feature = np.load(self.df.loc[index]['path_I3D'])
        if self.test_mode == False:
            I3D_feature, I3D_length = tools.process_feat(I3D_feature, self.clip_dim)
        else:
            I3D_feature, I3D_length = tools.process_split(I3D_feature, self.clip_dim)

        clip_feature = torch.tensor(clip_feature)
        I3D_feature = torch.tensor(I3D_feature)
        clip_label = self.df.loc[index]['label']

        return clip_feature, I3D_feature, clip_label, clip_length, I3D_length


class XDDataset(data.Dataset):
    def __init__(self, clip_dim: int, file_path: str, test_mode: bool, label_map: dict):
        self.df = pd.read_csv(file_path)
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        self.label_map = label_map

    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        # 加载原始特征
        clip_feature = np.load(self.df.loc[index]['path_clip'])
        if self.test_mode == False:
            clip_feature, clip_length = tools.process_feat(clip_feature, self.clip_dim)
        else:
            clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)

        # 加载I3D特征
        I3D_feature = np.load(self.df.loc[index]['path_I3D'])
        if self.test_mode == False:
            I3D_feature, I3D_length = tools.process_feat(I3D_feature, self.clip_dim)
        else:
            I3D_feature, I3D_length = tools.process_split(I3D_feature, self.clip_dim)

        clip_feature = torch.tensor(clip_feature)
        I3D_feature = torch.tensor(I3D_feature)
        clip_label = self.df.loc[index]['label']

        return clip_feature, I3D_feature, clip_label, clip_length, I3D_length