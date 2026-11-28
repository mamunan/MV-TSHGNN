from __future__ import absolute_import
from __future__ import division
import sys
import os.path as osp
import time
import random
from HGNN import HGNN_conv
from HGNN import generate_G_from_H, hyperedge_concat
from json2data import json2data, get_packed_data
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score,f1_score, confusion_matrix
import matplotlib.pyplot as plt
from model.ctrgcn import CombineModel
from graph import police

# __all__ = ['MV_TSHL']
from torchreid.utils.logger import Logger
import numpy as np
import torch
from torch import nn
import math
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
# from construct_hypergraph import construct_st_H, construct_spatial_H, construct_temporal_H

device = "cpu"

class argparse():
    pass


args = argparse()
args.epochs, args.learning_rate, args.patience = [100, 0.05, 4]
args.device, = [torch.device("cuda:1" if torch.cuda.is_available() else "cpu"), ]
root = '/home/mn/8T/code/CTR-GCN/data/data/'
multi_data, multi_lbl = json2data(root)
import warnings
warnings.filterwarnings("ignore")

class MyDataSet(Dataset):
    def __init__(self, flag='train', mode = 'spatial'):

        frame_st = 0
        frame_end = 8
        duration = (frame_end - frame_st) * 5
        self.data, self.label = get_packed_data(multi_data, multi_lbl, frame_st, frame_end)
        for i in range(duration):
            self.data.pop()
            self.label.pop()
        train_data, valid_data, train_lbl, valid_lbl = train_test_split(self.data, self.label, test_size=0.2, random_state=42)
        if flag == 'train':
            self.data = train_data
            self.label = train_lbl
        else:
            self.data = valid_data
            self.label = valid_lbl

        self.length = len(self.data)


    def __getitem__(self, index):

        data = self.data[index]
        label = self.label[index]
        # n_frame * 3_view * 18 * xy ---->> n * c
        data = data.view(-1, 2)
        data = (data - data.min(0)[0])/(data.max(0)[0] - data.min(0)[0])

        return data, label

    def __len__(self):
        return self.length

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# 显示混淆矩阵
def plot_confuse_data(truelabel, predictions):
    classes = range(0,60)
    confusion = confusion_matrix(y_true=truelabel, y_pred=predictions)
    #颜色风格为绿。。。。
    plt.imshow(confusion, cmap=plt.cm.Greens)
# ticks 坐标轴的坐标点
# label 坐标轴标签说明
    indices = range(len(confusion))
# 第一个是迭代对象，表示坐标的显示顺序，第二个参数是坐标轴显示列表
    plt.xticks(indices, classes)
    plt.yticks(indices, classes)
    plt.colorbar()
    plt.xlabel('Predicted label')
    plt.ylabel('True label')
    plt.title('Confusion matrix')


def train_it():
    train_dataset = MyDataSet(flag='train', mode = '')
    train_dataloader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
    valid_dataset = MyDataSet(flag='valid', mode = '')
    valid_dataloader = DataLoader(dataset=valid_dataset, batch_size=64, shuffle=True)

    sys.stdout = Logger(osp.join('/home/mn/8T/code/CTR-GCN/work_dir/police/', 'log_{}.txt'.format(time.strftime('-%Y-%m-%d-%H-%M-%S'))))

    train_loss = []
    train_epochs_loss = []
    best_acc = 0
    best_acc_epoch = 0

    net = CombineModel(num_class=8, num_point=18, num_person=2, graph=police.Graph(labeling_mode='spatial'), graph_args=dict(), in_channels=2,
                 drop_out=0, adaptive=True).to(args.device)

    criterion = nn.CrossEntropyLoss().to(args.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.learning_rate)
    for epoch in range(args.epochs):
        net.train()
        train_epoch_loss = []
        train_pred_list = []
        lbl_list = []
        for idx, (data_x, data_y, G) in enumerate(train_dataloader, 0):
            data = data_x.to(torch.float32).to(args.device)
            lbl = data_y.long().to(args.device)   #torch.int64
            lbl = lbl.view(lbl.size(0))

            optimizer.zero_grad()

            # compute output
            outputs = net(data)  #torch.float32
            loss = criterion(outputs, lbl)

            #backward
            loss.backward()
            optimizer.step()
            train_epoch_loss.append(loss.item())
            train_loss.append(loss.item())

            #measure accuracy and record loss
            train_pred = outputs.argmax(dim=1)
            train_pred_list.extend(train_pred.cpu().numpy().tolist())
            lbl_list.extend(lbl.cpu().numpy().tolist())

        train_pred_result = np.array(train_pred_list)
        lbl_result = np.array(lbl_list)
        acc = np.mean(train_pred_result == lbl_result)
        pre_score = precision_score(lbl_result, train_pred_result, average = 'weighted')
        rec_score = recall_score(lbl_result, train_pred_result, average = 'weighted')
        f_score = f1_score(lbl_result, train_pred_result, average='weighted')

        print(f'Model total number of params: {count_params(net)}')
        print(f'epoch={epoch}/{args.epochs}, loss = {loss.item():.4f}, training: acc {acc * 100:.3f}%, '
              f'precision {pre_score * 100:.3f}%, recall {rec_score:.5f}, f1 {f_score:.5f}')

        train_epochs_loss.append(np.average(train_epoch_loss))

        # =====================valid============================
        net.eval()
        valid_pred_list = []
        lbl_valid_list = []
        with torch.no_grad():
            for idx, (data_x, data_y, G) in enumerate(valid_dataloader, 0):
                data_valid = data_x.to(torch.float32).to(args.device)
                lbl_valid = data_y.long().to(args.device)  # torch.int64
                lbl_valid = lbl_valid.view(lbl_valid.size(0))

                outputs = net(data_valid)

                valid_pred = outputs.argmax(dim=1)
                valid_pred_list.extend(valid_pred.cpu().numpy().tolist())
                lbl_valid_list.extend(lbl_valid.cpu().numpy().tolist())

        valid_pred_result = np.array(valid_pred_list)
        lbl_valid_result = np.array(lbl_valid_list)
        valid_acc = np.mean(valid_pred_result == lbl_valid_result)
        pre_valid_score = precision_score(lbl_valid_result, valid_pred_result, average='weighted')
        rec_valid_score = recall_score(lbl_valid_result, valid_pred_result, average='weighted')
        f_valid_score = f1_score(lbl_valid_result, valid_pred_result, average='weighted')
        # plot_confuse_data(lbl_valid_result, valid_pred_result)
        # plt.savefig('confusion_matrix' + str(epoch) + '.jpg')
        # plt.show()


        if valid_acc > best_acc:
            best_acc = valid_acc
            best_acc_epoch = epoch + 1

        print(f"epoch={epoch}/{args.epochs}, validing: acc {valid_acc * 100:.3f}%, "
              f"precision {pre_valid_score * 100:.3f}%, recall {rec_valid_score:.5f}, f1 {f_valid_score:.5f}")
        print(f"Best accuracy: {best_acc * 100:.3f}%, Epoch number: {best_acc_epoch}")
    plt.clf()



if __name__ == '__main__':
    train_it()