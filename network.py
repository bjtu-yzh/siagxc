import time

import nmslib
from typing import Callable
import logging
import torch
import numpy as np
import math
from scipy.sparse import csr_matrix, lil_matrix

import torch.nn as nn
from torch.nn.parameter import Parameter
import torch.nn.functional as F
import torch.utils.data

from data import node_info


class SumAggregator(nn.Module):
    """Aggregates a node's embeddings using mean of neighbors' embeddings."""

    def __init__(self):
        super(SumAggregator, self).__init__()

    def forward(self, neigh_feats, node_count):
        nb_count = int(neigh_feats.shape[0] / node_count)
        fv_by_node = neigh_feats.view(
            node_count, nb_count, neigh_feats.shape[-1])
        return fv_by_node.sum(1)


class GINEncoder_1(nn.Module):
    """Encode a node's using 'convolutional' GIN approach."""

    def __init__(
        self,
        features,
        device_name,
        aggregator: nn.Module,
        num_sample: int,
        activation_fn: callable = F.relu,
        base_model=None,
    ):
        super(GINEncoder_1, self).__init__()

        self.device_name = device_name
        if base_model:
            self.base_model = base_model
        self.features = features
        self.aggregator = aggregator
        self.num_sample = num_sample
        self.activation_fn = activation_fn
        self.eps = nn.Parameter(torch.rand(1))

    def forward(self, self_context, neigh_context):
        """Generate embeddings for a batch of nodes."""

        neigh_feats = self.aggregator.forward(
            neigh_context['nodes_feature'], self_context['node_count']
        )

        combined = torch.add(neigh_feats, (1.0 + self.eps) * self_context['nodes_feature'])
        return combined

class GINEncoder_2(nn.Module):
    """Encode a node's using 'convolutional' GIN approach."""

    def __init__(
        self,
        features,
        device_name,
        aggregator: nn.Module,
        num_sample: int,
        activation_fn: callable = F.relu,
    ):
        super(GINEncoder_2, self).__init__()

        self.device_name = device_name
        self.features = features
        self.aggregator = aggregator
        self.num_sample = num_sample
        self.activation_fn = activation_fn
        self.eps = nn.Parameter(torch.rand(1))

    def forward(self, self_feats, neigh_feats):
        """Generate embeddings for a batch of nodes."""

        neigh_feats = self.aggregator.forward(
            neigh_feats, self_feats.shape[0]
        )

        combined = torch.add(neigh_feats, (1.0 + self.eps) * self_feats)
        return combined

class GINEncoder_3(nn.Module):
    """Encode a node's using 'convolutional' GIN approach."""

    def __init__(
        self,
        features,
        device_name,
        aggregator: nn.Module,
        num_sample: int,
        activation_fn: callable = F.relu,
    ):
        super(GINEncoder_3, self).__init__()

        self.device_name = device_name
        self.features = features
        self.aggregator = aggregator
        self.num_sample = num_sample
        self.activation_fn = activation_fn
        self.eps = nn.Parameter(torch.rand(1))

    def forward(self, self_feats, neigh_feats):
        """Generate embeddings for a batch of nodes."""

        neigh_feats = self.aggregator.forward(
            neigh_feats, self_feats.shape[0]
        )

        combined = torch.add(neigh_feats, (1.0 + self.eps) * self_feats)
        return combined

class LinearChunk(nn.Module):
    """One part for distributed fully connected layer"""

    def __init__(self, input_size, output_size, device_embeddings, bias=True):
        super(LinearChunk, self).__init__()
        self.device_embeddings = device_embeddings
        self.input_size = input_size
        self.output_size = output_size
        self.weight = Parameter(
            torch.Tensor(
                self.output_size,
                self.input_size))
        if bias:
            self.bias = Parameter(torch.Tensor(self.output_size, ))
        else:
            self.register_parameter('bias', None)
        self.attention_weights = Parameter(torch.Tensor(self.output_size, 2))

        self.sparse = False
        self.reset_parameters()
        self.act = torch.nn.Softmax(dim=1)

    def forward(self, input):
        if(input[1] is None):
            w = self.weight.unsqueeze(1) * (self.act(self.attention_weights).unsqueeze(2))
            x = input[0].mm(w.view((-1, input[0].shape[-1])).t()
                            ) + self.bias.view(-1)
            return x
        else:
            if len(input[1].shape) == 1:
                # 350K X 1 X 300                                  350K X 3 X 1
                # .permute(0, 2, 1).reshape(-1, 900)
                w = (self.weight[input[1]].unsqueeze(
                    1)) * (self.act(self.attention_weights[input[1]])).unsqueeze(2)
                x = input[0].mm(w.view((-1, input[0].shape[-1])).t()
                                ) + self.bias[input[1]].view(-1)
                return x
            elif len(input[1].shape) == 2:
                short_weights = F.embedding(input[1].to(self.device_embeddings),
                                            self.weight,
                                            sparse=self.sparse).view(input[1].shape[0] * input[1].shape[1], -1)

                short_bias = F.embedding(input[1].to(self.device_embeddings),
                                         self.bias.view(-1, 1),
                                         sparse=self.sparse)

                short_att = F.embedding(input[1].to(self.device_embeddings),
                                        self.attention_weights,
                                        sparse=self.sparse).view(input[1].shape[0] * input[1].shape[1], -1)

                w = short_weights.unsqueeze(
                    1) * (self.act(short_att).unsqueeze(2))
                x = input[0].unsqueeze(1).repeat(1,
                                                 input[1].shape[1],
                                                 1) * w.view((input[1].shape[0],
                                                              input[1].shape[1],
                                                              input[0].shape[-1]))

                x = x.sum(axis=2) + short_bias.squeeze()
                return x

    def move_to_devices(self):
        super().to(self.device_embeddings)

    def reset_parameters(self):
        nn.init.normal_(self.attention_weights)
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

class LinearDistributed(nn.Module):
    """Distributed fully connected layer"""

    def __init__(self, input_size, output_size, device_embeddings):
        super(LinearDistributed, self).__init__()
        self.num_partitions = len(device_embeddings)
        self.device_embeddings = device_embeddings
        self.input_size = input_size
        self.output_size = output_size

        self.partition_size = math.ceil(output_size / self.num_partitions)
        self.partition_indices = []
        for i in range(self.num_partitions):
            _start = i * self.partition_size
            _end = min(_start + self.partition_size, output_size)
            self.partition_indices.append((_start, _end))

        print(self.partition_indices)

        self.classifiers = nn.ModuleList()
        for i in range(len(self.device_embeddings)):
            output_size = self.partition_indices[i][1] - \
                self.partition_indices[i][0]
            self.classifiers.append(
                LinearChunk(
                    input_size,
                    output_size,
                    self.device_embeddings[i]))

        self.reset_parameters()

    def forward(self, input):  # (encoded, batch_data["label_ids"])
        if(input[1] is None):
            total_x = []
            for i in range(len(self.device_embeddings)):
                embed = input[0].to(self.device_embeddings[i])
                x = self.classifiers[i]((embed, None))
                total_x.append(x.to(self.device_embeddings[0]))
            total_x = torch.cat(total_x, dim=1)
            return total_x
        else:
            if len(input[1].shape) == 1:
                total_x = []
                for i in range(len(self.device_embeddings)):
                    _start = self.partition_indices[i][0]
                    _end = self.partition_indices[i][1]
                    embed = input[0].to(self.device_embeddings[i])
                    indices = input[1][_start: _end]

                    x = self.classifiers[i]((embed, indices))
                    total_x.append(x.to(self.device_embeddings[0]))
                total_x = torch.cat(total_x, dim=1)
                return total_x
            elif len(input[1].shape) == 2:
                partition_length = input[1].shape[1] // len(
                    self.partition_indices)
                total_x = []
                for i in range(len(self.device_embeddings)):
                    embed = input[0].to(self.device_embeddings[i])
                    short = input[1][:, i *
                                     partition_length: (i + 1) * partition_length]
                    x = self.classifiers[i]((embed, short))
                    total_x.append(x.to(self.device_embeddings[0]))
                total_x = torch.cat(total_x, dim=1)
                return total_x

    def move_to_devices(self):
        print("Moving to different devices...")
        for i in range(len(self.device_embeddings)):
            self.classifiers[i].move_to_devices()

    def reset_parameters(self):
        for i in range(len(self.device_embeddings)):
            self.classifiers[i].reset_parameters()

class Residual(nn.Module):
    """Residual layer implementation"""

    def __init__(self, input_size, output_size, dropout, init='eye'):
        super(Residual, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.init = init
        self.dropout = dropout
        self.padding_size = self.output_size - self.input_size
        self.hidden_layer = nn.Sequential(nn.Linear(self.input_size,
                                          self.output_size),
                                          nn.BatchNorm1d(self.output_size),
                                          nn.ReLU(),
                                          nn.Dropout(self.dropout))
        self.initialize(self.init)

    def forward(self, embed):
        temp = F.pad(embed, (0, self.padding_size), 'constant', 0)
        embed = self.hidden_layer(embed) + temp
        return embed

    def initialize(self, init_type):
        if init_type == 'random':
            nn.init.xavier_uniform_(
                self.hidden_layer[0].weight,
                gain=nn.init.calculate_gain('relu'))
            nn.init.constant_(self.hidden_layer[0].bias, 0.0)
        else:
            print("Using eye to initialize!")
            nn.init.eye_(self.hidden_layer[0].weight)
            nn.init.constant_(self.hidden_layer[0].bias, 0.0)

class GalaXCBase(nn.Module):
    """Base class for GalaXC"""

    def __init__(self, num_labels, hidden_dims, device_names,
                 feature_dim: int,
                 fanouts: list,
                 graph1,
                 graph2,
                 embed_dim: int,
                 dropout=0.5, num_clf_partitions=1, padding_idx=0, max_layer=3):
        super(GalaXCBase, self).__init__()

        # only 1 or 2 hops are allowed.
        assert len(fanouts) in [1, 2, 3]

        self.graph = graph2
        self.graph1 = graph1
        self.graph2 = graph2
        self.fanouts = fanouts
        self.num_labels = num_labels
        self.feature_dim = feature_dim
        self.hidden_dims = hidden_dims
        self.embed_dim = embed_dim
        self.max_layer = max_layer
        self.device_names = device_names
        self.device_name = self.device_names[0]
        self.device_embeddings = torch.device(self.device_name)

        self.dropout = dropout
        self.padding_idx = padding_idx
        self.num_clf_partitions = num_clf_partitions

        self.classifier = self._construct_classifier()
        self.attention_block = self._construct_attention_block()
        self._construct_embeddings()
        self.transform1 = self._construct_transform()
        self.transform2 = self._construct_transform()
        self.transform3 = self._construct_transform()

    def _construct_transform(self):
        return nn.Sequential(nn.ReLU(), nn.Dropout(self.dropout), Residual(
            self.embed_dim, self.hidden_dims, self.dropout))

    def _construct_classifier(self):
        return LinearDistributed(
            self.hidden_dims, self.num_labels, self.device_names)

    def _construct_attention_block(self):
        return GraphAttentionLayer(self.feature_dim * 2, dropout=0,
                                   out_features=150, alpha=0.01)

    def _construct_embeddings(self):
        """
        Some calculation is repeated. Optimizing doesn't help much, keeping for simplicity.
        """
        def feature_func(features): return features.squeeze(0)

        self.first_layer_enc = GINEncoder_1(
            features=feature_func,
            aggregator=SumAggregator(),
            num_sample=self.fanouts[0],
            device_name=self.device_name
        )

        self.second_layer_enc = GINEncoder_2(
            features=lambda context: self.first_layer_enc(context),
            aggregator=SumAggregator(),
            num_sample=self.fanouts[1],
            device_name=self.device_name
        )

        self.third_layer_enc = GINEncoder_3(
            features=lambda context: self.second_layer_enc(context),
            aggregator=SumAggregator(),
            num_sample=self.fanouts[2],
            device_name=self.device_name
        )

    def collect_neighbours(self, nodes, count):
        res = np.empty((len(nodes), count), dtype=np.int64)
        for i, v in enumerate(nodes):
            universe = np.array(self.graph.adj_lists[v], dtype=np.int64)  # 当前节点的邻居节点index组成的array数组
            np.random.shuffle(universe)
            length = len(universe)
            if length == 0:
                res[i] = np.full(count, -1, dtype=np.int64)
            else:
                repetitions = int(count / len(universe)) + 1
                res[i] = np.resize(np.tile(universe, repetitions), count)
        context = {}
        neigh = res.flatten()
        context["nodes"] = neigh
        context["nodes_feature"] = self.query_feature(neigh).to(self.device_embeddings)
        context["node_count"] = len(neigh)
        return context

    def generate_neigh(self, nodes):
        context = {}
        context["1"] = dict()
        context["1"]["nodes"] = nodes
        context["1"]["nodes_feature"] = self.query_feature(nodes).to(self.device_embeddings)
        context["1"]["node_count"] = len(nodes)
        context["2"] = self.collect_neighbours(nodes, count=self.fanouts[0])  # 4
        context["3"] = self.collect_neighbours(nodes, count=self.fanouts[1])  # 3
        context["4"] = self.collect_neighbours(context['3']['nodes'], count=self.fanouts[0])  # 3, 4
        context["5"] = self.collect_neighbours(nodes, count=self.fanouts[2])  # 2
        context["6"] = self.collect_neighbours(context['5']['nodes'], count=self.fanouts[0])  # 2, 4
        context["7"] = self.collect_neighbours(context['5']['nodes'], count=self.fanouts[1])  # 2, 3
        context["8"] = self.collect_neighbours(context['7']['nodes'], count=self.fanouts[0])  # 2, 3, 4

        return context

    def query_feature(self,nodes: np.array):
        features = self.graph.node_features(
            nodes
        )
        return features

    def encode(self, context):  # batch_data
        context["encoder"] = self.generate_neigh(context["inputs"])
        embed1 = self.first_layer_enc(context["encoder"]["1"], context["encoder"]["2"])
        embed2 = self.second_layer_enc(self.first_layer_enc(context["encoder"]["1"], context["encoder"]["2"]), self.first_layer_enc(context["encoder"]["3"], context["encoder"]["4"]))
        # embed3 = self.third_layer_enc(self.second_layer_enc(self.first_layer_enc(context["encoder"]["1"], context["encoder"]["2"]), self.first_layer_enc(context["encoder"]["3"], context["encoder"]["4"])),
        #                               self.second_layer_enc(self.first_layer_enc(context["encoder"]["5"], context["encoder"]["6"]), self.first_layer_enc(context["encoder"]["7"], context["encoder"]["8"])))


        embed = torch.cat(
            (self.transform1(
                embed1), self.transform2(
                embed2)), dim=1)
        return embed

    def forward(self, batch_data):
        encoded = self.encode(batch_data)

        return self.classifier((encoded, batch_data["label_ids"])), encoded

    def initialize_embeddings(self, word_embeddings):
        self.embeddings.weight.data.copy_(torch.from_numpy(word_embeddings))

    def initialize_classifier(self, clf_weights):
        self.classifier.weight.data.copy_(torch.from_numpy(clf_weights[:, -1]))
        self.classifier.bias.data.copy_(
            torch.from_numpy(clf_weights[:, -1]).view(-1, 1))

    def move_to_devices(self):
        # self.third_layer_enc.to(self.device_embeddings)
        self.attention_block.to(self.device_embeddings)
        self.transform1.to(self.device_embeddings)
        self.transform2.to(self.device_embeddings)
        self.transform3.to(self.device_embeddings)
        self.classifier.move_to_devices()


class HNSW(object):
    """HNSW ANNS implementation"""

    def __init__(self, M, efC, efS, num_threads):
        self.index = nmslib.init(method='hnsw', space='cosinesimil')
        self.M = M
        self.num_threads = num_threads
        self.efC = efC
        self.efS = efS

    def fit(self, data, print_progress=True):
        self.index.addDataPointBatch(data)
        self.index.createIndex(
            {'M': self.M,
             'indexThreadQty': self.num_threads,
             'efConstruction': self.efC},
            print_progress=print_progress
        )

    def _filter(self, output, num_search):
        indices = np.zeros((len(output), num_search), dtype=np.int32)
        distances = np.zeros((len(output), num_search), dtype=np.float32)
        for idx, item in enumerate(output):
            indices[idx] = item[0]
            distances[idx] = item[1]
        return indices, distances

    def predict(self, data, num_search):
        self.index.setQueryTimeParams({'efSearch': self.efS})
        output = self.index.knnQueryBatch(
            data, k=num_search, num_threads=self.num_threads
        )
        indices, distances = self._filter(output, num_search)
        return indices, distances

    def save(self, fname):
        nmslib.saveIndex(self.index, fname)

    def load(self, fname):
        nmslib.loadIndex(self.index, fname)

class GraphAttentionLayer(nn.Module):
    """
    Simple GAT layer, similar to https://arxiv.org/abs/1710.10903
    图注意力层
    """

    def __init__(self, in_features, out_features, dropout=0.2, alpha=0.01):
        super(GraphAttentionLayer, self).__init__()
        self.in_features = in_features  # 节点表示向量的输入特征维度
        self.out_features = out_features  # 节点表示向量的输出特征维度
        self.dropout = nn.Dropout(p=dropout)  # dropout参数
        self.alpha = alpha  # leakyrelu激活的参数

        # 定义可训练参数，即论文中的W和a
        self.W = nn.Parameter(torch.zeros(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)  # xavier初始化
        self.a = nn.Parameter(torch.zeros(size=(out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)  # xavier初始化

        # 定义leakyrelu激活函数
        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, node_feature):
        h_node = torch.matmul(node_feature, self.W)
        h_node = self.dropout(h_node)
        e = torch.matmul(self.leakyrelu(h_node).squeeze(), self.a)
        e = F.softmax(e, dim=0)
        return e

    def __repr__(self):
        return self.__class__.__name__ + ' (' + str(self.in_features) + ' -> ' + str(self.out_features) + ')'