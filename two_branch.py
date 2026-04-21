import numpy as np
import copy
import torch
import torch.nn as nn

class BGRL_1(torch.nn.Module):
    r"""BGRL architecture for Graph representation learning.

    Args:
        encoder (torch.nn.Module): Encoder network to be duplicated and used in both online and target networks.
        predictor (torch.nn.Module): Predictor network used to predict the target projection from the online projection.

    .. note::
        `encoder` must have a `reset_parameters` method, as the weights of the target network will be initialized
        differently from the online network.
    """
    def __init__(self, encoder, input_dim, label_num, dropout, fusion_mode="adaptive", fixed_weight=0.5, branch_mode="dual"):
        super().__init__()
        # online network
        self.encoder = encoder
        self.dropout = dropout
        self.input_dim = input_dim
        self.fusion_mode = fusion_mode
        self.fixed_weight = float(max(0.0, min(1.0, fixed_weight)))
        self.branch_mode = str(branch_mode).lower()
        self.weight = nn.Parameter(torch.rand(label_num))
        self.transformer = self._construct_transformer()


    def _construct_transformer(self):
        return nn.Sequential(nn.ReLU(), nn.Dropout(self.dropout), nn.Linear(self.input_dim*4, 1), nn.BatchNorm1d(1), nn.Sigmoid())

    def forward(self, batch_data):
        if self.train:
            if self.branch_mode == "ori_only":
                self.encoder.graph = self.encoder.graph1
                output1, emb1 = self.encoder(batch_data)
                return output1, output1, output1

            if self.branch_mode == "pred_only":
                self.encoder.graph = self.encoder.graph2
                output2, emb2 = self.encoder(batch_data)
                return output2, output2, output2

            self.encoder.graph = self.encoder.graph1
            output1, emb1 = self.encoder(batch_data)
            self.encoder.graph = self.encoder.graph2
            output2, emb2 = self.encoder(batch_data)
            emb = torch.concat([emb1, emb2], dim=1)
            if self.fusion_mode == "fixed":
                weight = output1.new_full((output1.shape[0], 1), self.fixed_weight)
            else:
                weight = self.transformer(emb)
            output = output1 * weight + output2 * (1 - weight)

            return output1, output2, output



class BGRL_2(torch.nn.Module):
    r"""BGRL architecture for Graph representation learning.

    Args:
        encoder (torch.nn.Module): Encoder network to be duplicated and used in both online and target networks.
        predictor (torch.nn.Module): Predictor network used to predict the target projection from the online projection.

    .. note::
        `encoder` must have a `reset_parameters` method, as the weights of the target network will be initialized
        differently from the online network.
    """

    def __init__(self, encoder, input_dim, label_num, dropout, fusion_mode="adaptive", fixed_weight=0.5, branch_mode="dual"):
        super().__init__()
        self.dropout = dropout
        self.encoder = encoder
        self.input_dim = input_dim
        self.fusion_mode = fusion_mode
        self.fixed_weight = float(max(0.0, min(1.0, fixed_weight)))
        self.branch_mode = str(branch_mode).lower()
        self.transformer = self._construct_transformer()
        self.weight = nn.Parameter(torch.rand(label_num))
        self.encoder.graph = self.encoder.graph1
        self.encoder_2 = copy.deepcopy(encoder)
        self.encoder_2.graph = self.encoder.graph2

    def _construct_transformer(self):
        return nn.Sequential(nn.ReLU(), nn.Dropout(self.dropout), nn.Linear(self.input_dim*6, 1), nn.BatchNorm1d(1), nn.Sigmoid())

    def forward(self, batch_data):
        output1, emb1 = self.encoder(batch_data)
        output2, emb2 = self.encoder_2(batch_data)
        if self.branch_mode == "ori_only":
            return output1, output1, output1
        if self.branch_mode == "pred_only":
            return output2, output2, output2
        if self.fusion_mode == "fixed":
            weight = output1.new_full(output1.shape, self.fixed_weight)
        else:
            weight = self.weight[batch_data["label_ids"]].clamp(0, 1)
        torch.save(weight, "weight.pt")
        output = output1 * weight + output2 * (1 - weight)
        return output1, output2, output

