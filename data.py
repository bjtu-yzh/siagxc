import torch
import torch.nn as nn
from torch.nn.parameter import Parameter
import torch.nn.functional as F
import torch.utils.data

import numpy as np
import math
import time
import os
import pickle
import random
import nmslib
import sys
from scipy.sparse import csr_matrix, lil_matrix, load_npz, hstack, vstack

from torch.utils.data import IterableDataset, DataLoader


class Graph():
    def __init__(self, feat_data, adj_lists, random_shuffle_nbrs):
        self.feat_data = feat_data
        self.adj_lists = adj_lists
        self.random_shuffle_nbrs = random_shuffle_nbrs

    # 取样邻居，如果不足取样数量则用邻居节点乘以数倍再取前count个
    def sample_neighbors(
            self,
            nodes: np.array,  # 为node_index序列构成的array数组
            count: int = 10,
            default_node: int = -1,
            default_weight: float = 0.0,
            default_node_type: int = -1,
    ) -> (np.array, np.array, np.array, np.array):
        res = np.empty((len(nodes), count), dtype=np.int64)
        for i in range(len(nodes)):  # 遍历256个点 i为当前点
            universe = np.array(self.adj_lists[nodes[i]], dtype=np.int64)  # 当前节点的邻居节点index组成的array数组

            if (self.random_shuffle_nbrs == 1):
                np.random.shuffle(universe)

            # If there are no neighbors, fill results with a dummy value.
            if len(universe) == 0:
                res[i] = np.full(count, -1, dtype=np.int64)
            else:
                repetitions = int(count / len(universe)) + 1
                res[i] = np.resize(np.tile(universe, repetitions), count)

        return (
            res,
            np.full((len(nodes), count), 0.0, dtype=np.float32),
            np.full((len(nodes), count), -1, dtype=np.int32),
            np.full((len(nodes)), 0, dtype=np.int32),
        )

    def node_features(self, nodes: np.array) -> np.array:
        return torch.Tensor(self.feat_data[nodes])

    def sample_neighbors_attention(self, nodes: np.array, count: int = 10, attention_block=None):
        pass


class DatasetGraph(torch.utils.data.Dataset):
    def __init__(self, X_Y, hard_negs):
        self.X_Y = X_Y
        # 每个样本点对应的标签index
        self.res_dict = [self.X_Y.indices[self.X_Y.indptr[i]: self.X_Y.indptr[i + 1]]
                         for i in range(len(self.X_Y.indptr) - 1)]
        self.hard_negs = [list(set(hard_negs[i]) - set(self.res_dict[i]))
                          for i in range(self.X_Y.shape[0])]

        print(
            "Shape of X_Y = ", self.X_Y.shape, len(
                self.res_dict), len(
                hard_negs[1]), len(
                self.hard_negs[1]), self.res_dict[1])

    def __getitem__(self, index):
        return (index, self.res_dict[index], self.hard_negs[index])

    def update_hard_negs(self, hard_negs):
        self.hard_negs = [list(set(hard_negs[i]) - set(self.res_dict[i]))
                          for i in range(self.X_Y.shape[0])]

    def __len__(self):
        return self.X_Y.shape[0]


class GraphCollator():
    def __init__(self, model, num_labels, num_random=0,
                 train=1, num_hard_neg=10):
        self.model = model
        self.train = train
        self.num_hard_neg = num_hard_neg
        self.num_labels = num_labels
        self.num_random = num_random

    # batch [(doc_index, neigh_list)]
    def __call__(self, batch):
        context = {}
        # 作为输入的节点index
        context["inputs"] = np.array([b[0] for b in batch], dtype=np.int64)
        # self.model.query(context)

        if (self.train):
            # 采样的样本点对应的所有标签集合
            all_labels_pos = [b[1] for b in batch]
            # hard_neg = np.array([b[2][:self.num_hard_neg] for b in batch], dtype=np.int64)
            # 创建总标签长度的数组
            label_ids = np.zeros((self.num_labels,), dtype=np.bool)
            # 将batch中对应的标签节点全部置为1
            label_ids[[x for subl in all_labels_pos for x in subl]] = 1
            label_ids[[x for b in batch for x in b[2]]] = 1
            # label_ids[np.ravel(hard_neg)] = 1
            # 等概率取样30000个未出现的标签点加入到图中
            random_neg = np.random.choice(
                np.where(
                    label_ids == 0)[0],
                self.num_random,
                replace=False)
            label_ids[random_neg] = 1

            label_map = {
                x: i for i, x in enumerate(
                    np.where(
                        label_ids == 1)[0])}  # 将取样的点与label原index对应上，key为label_index，value为从0到label总数

            batch_Y = np.zeros((len(batch), len(label_map)), dtype=np.float32)
            # 将256个结点与30000+的label对应起来生成Y向量
            for i, labels in enumerate(all_labels_pos):
                for l in labels:
                    batch_Y[i][label_map[l]] = 1.0  # [256,30615]

            context["Y"] = torch.from_numpy(batch_Y)  # batch中的[256,30615] 对应y矩阵
            context["label_ids"] = torch.tensor(label_ids)  # 131k个label里有哪些在batch训练中被采用
        else:
            if (not (batch[0][1] is None)):  # prediction 如果还存在点
                if (len(batch[0]) == 2):  # shortlist per point
                    context["label_ids"] = torch.LongTensor(
                        [b[1] for b in batch])
                elif (len(batch[0]) == 3):  # OvA, one vs all
                    context["label_ids"] = None
            else:  # embeddings calc
                context["indices"] = np.array(
                    [b[2] for b in batch], dtype=np.int64)
        context['batch_size'] = len(batch)
        return context


class DatasetGraphPrediction(torch.utils.data.Dataset):
    def __init__(self, start, end, prediction_shortlist):
        self.start = start
        self.end = end
        self.prediction_shortlist = prediction_shortlist

    def __getitem__(self, index):
        if (self.prediction_shortlist is None):
            return (index + self.start, "dummy", "dummy")
        return (index + self.start, self.prediction_shortlist[index])

    def __len__(self):
        return self.end - self.start


class DatasetGraphPredictionEncode(torch.utils.data.Dataset):
    def __init__(self, nodes):
        self.nodes = nodes

    def __getitem__(self, index):
        return (self.nodes[index], None, index)

    def __len__(self):
        return len(self.nodes)


class node_info():
    def __init__(self):
        self.node_feature = list()  # 节点特征, 本身特征， 一阶特征， 二阶特征..
        self.neighbour_list = None  # 邻居节点信息列表
        self.e = None   # attention层在本节点计算出的e
        self.neigh_att = None   # 所有邻居节点的注意力tensor
        self.neigh_att_feature = None   # 经过attention聚合后的邻居节点特征
