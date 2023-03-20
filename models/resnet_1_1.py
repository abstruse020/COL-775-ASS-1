import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

from tqdm.notebook import tqdm

from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

from torchmetrics.classification import MulticlassF1Score

class ResnetBlock(nn.Module):
    def __init__(self, ip_feature, op_feature, kernel_size):
        super().__init__()
        op_feature = ip_feature
        self.block = nn.Sequential(
            nn.Conv2d(ip_feature, op_feature, kernel_size, padding=1), 
            nn.BatchNorm2d(op_feature),
            nn.ReLU(),
            nn.Conv2d(op_feature, op_feature, kernel_size, padding=1),
            nn.BatchNorm2d(op_feature)
        )
        self.activation = nn.ReLU()
    def forward(self, x):
        x = self.activation(self.block(x) + x)
        return x

class Resnet(nn.Module):
    def __init__(self, n, r):
        super().__init__()
        self.n = n
        self.r = r
        n_filters1 = 16
        n_filters2 = 32
        n_filters3 = 64
        kernel_size = 3
        layer_1s = []
        layer_2s = []
        layer_3s = []
        layer_1s.append(nn.Conv2d(3, n_filters1, kernel_size=3, padding=1))
        ## Add batch norm and relu layer as well?
        
        ## n blocks
        for i in range(n):
            layer_1s.append(ResnetBlock(n_filters1, n_filters1, kernel_size=3))
        ## Down-sampling
        layer_1s.append(nn.Conv2d(n_filters1, n_filters2, kernel_size=3, stride=2, padding=1))
        
        # n blocks
        for i in range(n):
            layer_2s.append(ResnetBlock(n_filters2, n_filters2, kernel_size=3))
        ## Down-sampling
        layer_2s.append(nn.Conv2d(n_filters2, n_filters3, kernel_size=3, stride=2, padding=1))
        
        ## n blocks
        for i in range(n):
            layer_3s.append(ResnetBlock(n_filters3, n_filters3, kernel_size=3))
        
        self.layer_1s = nn.Sequential(*layer_1s)
        self.layer_2s = nn.Sequential(*layer_2s)
        self.layer_3s = nn.Sequential(*layer_3s)
        
        self.avg_pool = nn.AvgPool2d(8)
        self.op_layer = nn.Linear(n_filters3, r)
        
    def forward(self, x):
        # print(f'Initial x shape:{x.shape}')
        for i, layer in enumerate(self.layer_1s):
            x = layer(x)
        # print(f'after 1st layer x shape:{x.shape}')
        for i, layer in enumerate(self.layer_2s):
            x = layer(x)
        # print(f'after 2nd layer x shape:{x.shape}')
        for i, layer in enumerate(self.layer_3s):
            x = layer(x)
        # print(f'after 3rd layer x shape:{x.shape}')
        x = self.avg_pool(x)
        x = x.view(x.shape[0],-1 )
        op = self.op_layer(x)
        # print(f'after op layer x shape:{op.shape}')
        
        return op
    
