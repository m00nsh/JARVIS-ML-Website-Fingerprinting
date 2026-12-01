"""The two CNN architectures used in this project.

DFNet   - Deep Fingerprinting (Sirinam et al., CCS'18): stacked plain CNN.
VarCNN  - Var-CNN (Bhat et al., PETS'19): dilated ResNet-18 + metadata.

These definitions must stay in sync with the saved checkpoints, so change
them only together with a full retrain.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import N_CLASSES


class DFNet(nn.Module):
    """Four conv blocks (kernel 8, filters 32/64/128/256) + 2 dense layers."""

    def __init__(self, length, c_in=1, n_classes=N_CLASSES):
        super().__init__()
        filters = [32, 64, 128, 256]
        acts = [nn.ELU, nn.ReLU, nn.ReLU, nn.ReLU]
        layers = []
        c_prev = c_in
        for f, act in zip(filters, acts):
            layers += [
                nn.Conv1d(c_prev, f, 8, padding='same'), nn.BatchNorm1d(f), act(),
                nn.Conv1d(f, f, 8, padding='same'), nn.BatchNorm1d(f), act(),
                nn.MaxPool1d(8, stride=4, padding=2), nn.Dropout(0.1)]
            c_prev = f
        self.features = nn.Sequential(*layers)
        with torch.no_grad():
            flat = self.features(torch.zeros(1, c_in, length)).numel()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.7),
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


class _ResBlock(nn.Module):
    """Residual block with dilated convolutions."""

    def __init__(self, c_in, c_out, stride, dilation):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, 3, stride=stride,
                               padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, 3, padding=dilation,
                               dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.down = None
        if stride != 1 or c_in != c_out:
            self.down = nn.Sequential(
                nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm1d(c_out))

    def forward(self, x):
        identity = x if self.down is None else self.down(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)


class VarCNN(nn.Module):
    """ResNet-18 backbone with dilation 1/2/4/8, fused with 7 metadata feats.

    The dilated convolutions widen the receptive field exponentially without
    adding parameters, which is what makes this architecture work well when
    each class has only a few hundred training traces.
    """

    def __init__(self, n_classes=N_CLASSES, n_meta=7):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(3, 2, 1))
        blocks = []
        c_prev = 64
        for c, dil in zip([64, 128, 256, 512], [1, 2, 4, 8]):
            stride = 1 if c == 64 else 2
            blocks += [_ResBlock(c_prev, c, stride, dil),
                       _ResBlock(c, c, 1, dil)]
            c_prev = c
        self.layers = nn.Sequential(*blocks)
        self.meta = nn.Sequential(nn.Linear(n_meta, 32), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(512 + 32, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(512, n_classes))

    def forward(self, x, m):
        h = self.layers(self.stem(x)).mean(dim=2)   # global average pooling
        return self.head(torch.cat([h, self.meta(m)], dim=1))

    def embed(self, x, m):
        """544-dim representation the classifier head sees (512 GAP + 32 meta).

        Used to hand the learned features to the classical models from
        slide 16 (random forest, k-NN, logistic regression).
        """
        h = self.layers(self.stem(x)).mean(dim=2)
        return torch.cat([h, self.meta(m)], dim=1)


class VarCNNFusion(nn.Module):
    """The full Var-CNN of the paper: direction and timing ResNets fused
    end-to-end with the metadata, instead of averaging two separately
    trained models after the fact. The joint head can learn when to trust
    which stream per trace - something post-hoc averaging cannot.
    """

    def __init__(self, n_classes=N_CLASSES, n_meta=7):
        super().__init__()

        def branch():
            stem = nn.Sequential(
                nn.Conv1d(1, 64, 7, stride=2, padding=3, bias=False),
                nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(3, 2, 1))
            blocks = []
            c_prev = 64
            for c, dil in zip([64, 128, 256, 512], [1, 2, 4, 8]):
                stride = 1 if c == 64 else 2
                blocks += [_ResBlock(c_prev, c, stride, dil),
                           _ResBlock(c, c, 1, dil)]
                c_prev = c
            return nn.Sequential(stem, *blocks)

        self.dir_branch = branch()
        self.time_branch = branch()
        self.meta = nn.Sequential(nn.Linear(n_meta, 32), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(512 + 512 + 32, 1024), nn.BatchNorm1d(1024), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(1024, n_classes))

    def forward(self, x, m):
        hd = self.dir_branch(x[:, 0:1]).mean(dim=2)
        ht = self.time_branch(x[:, 1:2]).mean(dim=2)
        return self.head(torch.cat([hd, ht, self.meta(m)], dim=1))


def build_model(arch, input_kind, length, n_classes=N_CLASSES):
    """Instantiate the architecture matching a candidate specification."""
    if arch == 'df':
        c_in = 2 if input_kind == 'both' else 1
        return DFNet(length, c_in, n_classes)
    if arch == 'varcnn':
        return (VarCNNFusion(n_classes) if input_kind == 'fuse'
                else VarCNN(n_classes))
    raise ValueError(f'unknown arch {arch}')
