from __future__ import print_function
from __future__ import division

import torch
import torch.nn as nn
import json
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
import argparse
import warnings
import logging
from scipy.spatial import distance
from scipy.sparse import csr_matrix, lil_matrix, load_npz, hstack, vstack, save_npz

from xclib.data import data_utils
from xclib.utils.sparse import normalize
import xclib.evaluation.xc_metrics as xc_metrics

from collections import defaultdict, Counter
from network import *
from data import *
from predict_main import *
from two_branch import BGRL_1, BGRL_2
from utils import *

torch.manual_seed(22)
torch.cuda.manual_seed_all(22)
np.random.seed(22)


def append_adaptive_log(msg):
    log_path = os.path.join(DATASET, "Adaptive_log.txt")
    with open(log_path, mode='a', encoding='utf-8') as f:
        print(msg, file=f)


def test():

    if train_BGRL1:
        if(RUN_TYPE == "NR"): #PR(Partial Reveal)/NR(No Reveal)
            # introduce the tst points into the graph, assume all tst points known
            # at once. For larger graphs, doing ANNS on trn_points, labels work
            # equally well.

            adj_list_tmp = [P_tst.indices[P_tst.indptr[i]: P_tst.indptr[i + 1]]
                            for i in range(len(P_tst.indptr) - 1)]
            num_trn = trn_X_Y.shape[0]
            val_adj_list_trn = list()
            for subl in adj_list_tmp:
                l_tmp = list()
                for x in subl:
                    if x < num_trn:
                        l_tmp.append(x)
                    else:
                        l_tmp.append(label_remapping[x - num_trn])
                val_adj_list_trn.append(l_tmp)

            for i, l in enumerate(val_adj_list_trn):
                for x in l:
                    adjecency_lists[i + NUM_TRN_POINTS].append(x)  # 在测试集点的邻接矩阵中加入ANNS得到的邻居节点

            for i, l in enumerate(val_adj_list_trn):
                for x in l:
                    adjecency_lists_2[i + NUM_TRN_POINTS].append(x)  # 在测试集点的邻接矩阵中加入ANNS得到的邻居节点

            new_graph_1 = Graph(
                node_features,
                adjecency_lists,
                args.random_shuffle_nbrs)  # 创建新图
            new_graph_2 = Graph(
                node_features,
                adjecency_lists_2,
                args.random_shuffle_nbrs)  # 创建新图

            BGRL1.encoder.graph1 = new_graph_1
            BGRL1.encoder.graph2 = new_graph_2

        t1 = time.time()
        validate(BGRL1, params, partition_indices, label_remapping,
                 label_features, valid_tst_point_features, tst_X_Y_val, tst_exact_remove, tst_X_Y_trn, True, 100, train_BGRL1)
        print("Prediction time Per point(ms): ",
              ((time.time() - t1) / valid_tst_point_features.shape[0]) * 1000)

    else:
        if (RUN_TYPE == "NR"):  # PR(Partial Reveal)/NR(No Reveal)
            # introduce the tst points into the graph, assume all tst points known
            # at once. For larger graphs, doing ANNS on trn_points, labels work
            # equally well.

            adj_list_tmp = [P_tst.indices[P_tst.indptr[i]: P_tst.indptr[i + 1]]
                            for i in range(len(P_tst.indptr) - 1)]
            num_trn = trn_X_Y.shape[0]
            val_adj_list_trn = list()
            for subl in adj_list_tmp:
                l_tmp = list()
                for x in subl:
                    if x < num_trn:
                        l_tmp.append(x)
                    else:
                        l_tmp.append(label_remapping[x - num_trn])
                val_adj_list_trn.append(l_tmp)

            for i, l in enumerate(val_adj_list_trn):
                for x in l:
                    adjecency_lists[i + NUM_TRN_POINTS].append(x)  # 在测试集点的邻接矩阵中加入ANNS得到的邻居节点

            for i, l in enumerate(val_adj_list_trn):
                for x in l:
                    adjecency_lists_2[i + NUM_TRN_POINTS].append(x)  # 在测试集点的邻接矩阵中加入ANNS得到的邻居节点

            new_graph_1 = Graph(
                node_features,
                adjecency_lists,
                args.random_shuffle_nbrs)  # 创建新图
            new_graph_2 = Graph(
                node_features,
                adjecency_lists_2,
                args.random_shuffle_nbrs)  # 创建新图

            BGRL2.graph1 = new_graph_1
            BGRL2.graph2 = new_graph_2

        t1 = time.time()
        validate(BGRL2, params, partition_indices, label_remapping,
                 label_features, valid_tst_point_features, tst_X_Y_val, tst_exact_remove, tst_X_Y_trn, True, 100, train_BGRL1)
        print("Prediction time Per point(ms): ",
              ((time.time() - t1) / valid_tst_point_features.shape[0]) * 1000)


def train():
    if(args.mpt == 1): #mixed precision training
        scaler = torch.cuda.amp.GradScaler()

    if train_BGRL1:

        for epoch in range(params["num_epochs"]):

            epoch_train_start_time = time.time()

            BGRL1.train()
            torch.set_grad_enabled(True)
            mean_loss = 0
            for batch_idx, batch_data in enumerate(head_train_loader):
                t1 = time.time()
                BGRL1.zero_grad()
                batch_size = batch_data['batch_size']

                if(args.mpt == 1):
                    with torch.cuda.amp.autocast():
                        output1, output2, output = BGRL1.forward(batch_data)
                        loss = head_criterion(
                            output, batch_data["Y"].to(
                                output.get_device()))
                elif(args.mpt == 0):
                    output1, output2, output = BGRL1.forward(batch_data)
                    loss = head_criterion(
                        output, batch_data["Y"].to(
                            output.get_device()))

                if params["batch_div"]:
                    loss = loss / batch_size
                mean_loss += loss.item() * batch_size

                if(args.mpt == 1):
                    scaler.scale(loss).backward()  # loss.backward()
                    scaler.step(head_optimizer_1)  # head_optimizer3.step()
                    scaler.update()
                elif(args.mpt == 0):
                    loss.backward()
                    head_optimizer_1.step()
                del batch_data
                t2 = time.time()
                append_adaptive_log("batch_idx: {}\ntime: {}\nbatch_loss: {}".format(batch_idx, t2 - t1, loss.item()))
                print("batch_idx: ", batch_idx, "\ntime: ", t2 - t1, "\nbatch_loss: ", loss.item())

            epoch_train_end_time = time.time()
            mean_loss /= len(head_train_loader.dataset)
            append_adaptive_log("Epoch: {}, loss: {}, time: {} sec".format(
                epoch,
                mean_loss,
                epoch_train_end_time -
                epoch_train_start_time))
            print(
                "Epoch: {}, loss: {}, time: {} sec".format(
                    epoch,
                    mean_loss,
                    epoch_train_end_time -
                    epoch_train_start_time))
            logging.info(
                "Epoch: {}, loss: {}, time: {} sec".format(
                    epoch,
                    mean_loss,
                    epoch_train_end_time -
                    epoch_train_start_time))

            if(epoch in params["adjust_lr_epochs"]):
                for param_group in head_optimizer_1.param_groups:
                    param_group['lr'] = param_group['lr'] * params["dlr_factor"]

    else:

        for epoch in range(params["num_epochs"]):

            epoch_train_start_time = time.time()

            BGRL2.train()
            torch.set_grad_enabled(True)
            mean_loss = 0
            for batch_idx, batch_data in enumerate(head_train_loader):
                t1 = time.time()
                BGRL2.zero_grad()
                batch_size = batch_data['batch_size']

                if(args.mpt == 1):
                    with torch.cuda.amp.autocast():
                        output1, output2, output = BGRL2.forward(batch_data)
                        loss = head_criterion(
                            output, batch_data["Y"].to(
                                output.get_device()))
                elif(args.mpt == 0):
                    output1, output2, output = BGRL2.forward(batch_data)
                    loss = head_criterion(output, batch_data["Y"].to(output.get_device()))

                if params["batch_div"]:
                    loss = loss / batch_size
                mean_loss += loss.item() * batch_size

                if(args.mpt == 1):
                    scaler.scale(loss).backward()  # loss.backward()
                    scaler.step(head_optimizer_2)  # head_optimizer3.step()
                    scaler.update()
                elif(args.mpt == 0):
                    loss.backward()
                    head_optimizer_2.step()
                del batch_data
                t2 = time.time()
                append_adaptive_log("batch_idx: {}\ntime: {}\nbatch_loss: {}".format(batch_idx, t2 - t1, loss.item()))
                print("batch_idx: ", batch_idx, "\ntime: ", t2 - t1, "\nbatch_loss: ", loss.item())

            epoch_train_end_time = time.time()
            mean_loss /= len(head_train_loader.dataset)
            append_adaptive_log("Epoch: {}, loss: {}, time: {} sec".format(
                epoch,
                mean_loss,
                epoch_train_end_time -
                epoch_train_start_time))
            print(
                "Epoch: {}, loss: {}, time: {} sec".format(
                    epoch,
                    mean_loss,
                    epoch_train_end_time -
                    epoch_train_start_time))
            logging.info(
                "Epoch: {}, loss: {}, time: {} sec".format(
                    epoch,
                    mean_loss,
                    epoch_train_end_time -
                    epoch_train_start_time))

            if(epoch in params["adjust_lr_epochs"]):
                for param_group in head_optimizer_2.param_groups:
                    param_group['lr'] = param_group['lr'] * params["dlr_factor"]



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="commandline_args.txt")
    train_BGRL1 = True

    # args = parser.parse_args()
    cli_args, _ = parser.parse_known_args()

    #记录args方便debug
    # with open('commandline_args.txt', 'w') as f:
    #     json.dump(args.__dict__, f, indent=2)
    with open(cli_args.config, 'r') as f:
        args = argparse.Namespace(**json.load(f))

    print("***config_path=", cli_args.config)
    print("***args=", args)

    DATASET = args.dataset  #数据集名称
    NUM_PARTITIONS = len(args.devices.strip().split(","))   #显卡数量
    EMB_TYPE = args.embedding_type  #词嵌入种类
    RUN_TYPE = args.run_type
    TST_TAKE = args.num_validation
    NUM_TRN_POINTS = -1

    #########################   Data load   #########################
    trn_point_titles = [
        line.strip() for line in open(
            "{}/trn_X.txt".format(DATASET),
            "r",
            encoding="latin").readlines()]
    tst_point_titles = [
        line.strip() for line in open(
            "{}/tst_X.txt".format(DATASET),
            "r",
            encoding="latin").readlines()]
    label_titles = [
        line.strip() for line in open(
            "{}/Y.txt".format(DATASET),
            "r",
            encoding="latin").readlines()]
    print("len(trn_point_titles), len(tst_point_titles), len(label_titles) = ", len(
        trn_point_titles), len(tst_point_titles), len(label_titles))

    trn_point_features = np.load(
        "{}/{}CondensedData/trn_point_embs.npy".format(DATASET, EMB_TYPE))
    label_features = np.load(
        "{}/{}CondensedData/label_embs.npy".format(DATASET, EMB_TYPE))
    tst_point_features = np.load(
        "{}/{}CondensedData/tst_point_embs.npy".format(DATASET, EMB_TYPE))
    print(
        "trn_point_features.shape, tst_point_features.shape, label_features.shape",
        trn_point_features.shape,
        tst_point_features.shape,
        label_features.shape)

    #均为csr_matrix矩阵
    trn_X_Y = data_utils.read_sparse_file(
        "{}/trn_X_Y.txt".format(DATASET), force_header=True)
    tst_X_Y = data_utils.read_sparse_file(
        "{}/tst_X_Y.txt".format(DATASET), force_header=True)

    import scipy.sparse as smat

    P_trn = smat.load_npz("{}/P.4.trn.npz".format(DATASET))
    P_tst = smat.load_npz("{}/P.4.tst.npz".format(DATASET))

    tst_valid_inds, trn_X_Y, tst_X_Y_trn, tst_X_Y_val, node_features, valid_tst_point_features, label_remapping, adjecency_lists, adjecency_lists_2, NUM_TRN_POINTS = prepare_data(
        trn_X_Y, P_trn, tst_X_Y, P_tst, trn_point_features, tst_point_features, label_features,
        trn_point_titles, tst_point_titles, label_titles, args)

    hard_negs = [[] for i in range(node_features.shape[0])]

    print("trn_X_Y.shape, tst_X_Y_trn.shape, tst_X_Y_val.shape",
          trn_X_Y.shape, tst_X_Y_trn.shape, tst_X_Y_val.shape)
    # filter labels where label and test documents are same
    temp = [
        line.strip().split() for line in open(
            "{}/filter_labels_test.txt".format(DATASET),
            "r").readlines()]
    removed = defaultdict(list)
    for x in temp:
        removed[int(float(x[0]))].append(int(float(x[1])))
    removed = dict(removed)
    del(temp)
    # 目标是生成一个长度为测试集大小的字典，key为index，value为一个列表，如果测试集中的点在标签中出现则列表中元素为对应相似标签index，否则列表为空
    # remove from prediciton where label == point exactly text wise because
    # that is already removed from gt
    tst_exact_remove = {
        i: removed.get(tst_valid_inds[i], []) for i in range(len(tst_valid_inds))}
    print("len(tst_exact_remove)", len(tst_exact_remove))

    print("node_features.shape, len(adjecency_lists)",
          node_features.shape, len(adjecency_lists))
    graph = Graph(node_features, adjecency_lists, args.random_shuffle_nbrs)
    graph2 = Graph(node_features, adjecency_lists_2, args.random_shuffle_nbrs)

    params = create_params_dict(
        args,
        node_features,
        trn_X_Y,
        graph,
        NUM_PARTITIONS,
        NUM_TRN_POINTS)
    print("***params=", params)

    #########################   M1/Phase1 Training(with random negatives)   ##
    head_net = GalaXCBase(params["num_labels"], params["hidden_dims"], params["devices"],
                          params["feature_dim"], params["fanouts"], params["graph"], graph2, params["embed_dims"])
    fusion_mode = getattr(args, "fusion_mode", "adaptive")
    branch_mode = getattr(args, "branch_mode", "dual")
    fixed_weight = float(getattr(args, "fixed_fusion_weight", 0.5))
    print("Fusion mode: {}, branch_mode: {}, fixed_fusion_weight: {}".format(fusion_mode, branch_mode, fixed_weight))
    if train_BGRL1:
        BGRL1 = BGRL_1(head_net, params["embed_dims"], params["num_labels"], dropout=0.5,
                       fusion_mode=fusion_mode, fixed_weight=fixed_weight, branch_mode=branch_mode)
    else:
        BGRL2 = BGRL_2(head_net, params["embed_dims"], params["num_labels"], dropout=0.5,
                       fusion_mode=fusion_mode, fixed_weight=fixed_weight, branch_mode=branch_mode)
    if train_BGRL1:
        head_optimizer_1 = torch.optim.Adam(
        [{'params': [BGRL1.encoder.classifier.classifiers[0].attention_weights], 'lr': params["attention_lr"]},
         {"params": [param for name, param in BGRL1.named_parameters() if
                     name != "encoder.classifier.classifiers.0.attention_weights"], "lr": params["lr"]}], lr=params["lr"])
    else:
        head_optimizer_2 = torch.optim.Adam([{'params': [BGRL2.encoder.classifier.classifiers[0].attention_weights], 'lr': params["attention_lr"]},
                                         {'params': [BGRL2.encoder_2.classifier.classifiers[0].attention_weights],
                                          'lr': params["attention_lr"]},
                                      {"params": [param for name, param in BGRL2.named_parameters() if ((name != "encoder.classifier.classifiers.0.attention_weights") and
                                      (name != "encoder_2.classifier.classifiers.0.attention_weights"))],
                                       "lr": params["lr"]}], lr=params["lr"])

    # required to split classification layer onto multiple GPUs
    partition_size = math.ceil(trn_X_Y.shape[1] / NUM_PARTITIONS)
    partition_indices = []
    for i in range(NUM_PARTITIONS):
        _start = i * partition_size
        _end = min(_start + partition_size, trn_X_Y.shape[1])
        partition_indices.append((_start, _end))

    print(partition_indices)
    # 创建验证集
    val_data = create_validation_data(valid_tst_point_features, label_features, tst_X_Y_val,
                                      args, params, TST_TAKE, NUM_PARTITIONS)

    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(
        filename="{}/GraphXML_log_{}.txt".format(DATASET, RUN_TYPE), level=logging.INFO)

    # training loop
    warnings.simplefilter('ignore')

    head_criterion = torch.nn.BCEWithLogitsLoss(reduction=params["reduction"])

    head_train_dataset = DatasetGraph(trn_X_Y, hard_negs)
    print('Dataset Loaded')
    # 整理数据
    hc = GraphCollator(
        head_net,
        params["num_labels"],
        params["num_random_samples"],
        num_hard_neg=0)
    print('Collator created')

    head_train_loader = torch.utils.data.DataLoader(
        head_train_dataset,
        batch_size=params["batch_size"],
        num_workers=0,
        collate_fn=hc,
        shuffle=True,
        pin_memory=False
    )

    inv_prop = xc_metrics.compute_inv_propesity(trn_X_Y, args.A, args.B)
    if train_BGRL1:
        BGRL1.to(device=params["devices"][0])
    else:
        BGRL2.to(device=params["devices"][0])

    # 混合精度训练 在不降低精度的前提下加速训练
    if(args.mpt == 1):
        scaler = torch.cuda.amp.GradScaler()

    train()

    # should be kept as how many we want to test on
    params["num_tst"] = tst_X_Y_val.shape[0]

    if(args.save_model == 1):
        model_dir = "{}/GraphXMLModel{}".format(DATASET, RUN_TYPE)
        if not os.path.exists(model_dir):
            print("Making model dir...")
            os.makedirs(model_dir)
        if train_BGRL1:
            torch.save(
            BGRL1.state_dict(),
            os.path.join(
                model_dir,
                "BGRL_1_model_state_dict.pt"))
        else:
            torch.save(
            BGRL2.state_dict(),
            os.path.join(
                model_dir,
                "BGRL_2_model_state_dict.pt"))

        # hard negative
    if (params["num_HN_epochs"] <= 0):
        print("Accuracies with graph embeddings to shortlist:")
        test()
        sys.exit(
                "You have chosen not to fine tune classifiers using hard negatives by providing num_HN_epochs <= 0")
