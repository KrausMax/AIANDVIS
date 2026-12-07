"""Export the Phase 1 model's test-set predictions to CSV, so the whole team works with one model.

Model:  ResNet18 from github.com/kefth/fashion-mnist (`model.resnet18()`, 3 stages, 1-channel conv1)
Weights: kefth_resnet18_fmnist_e15_s42.pth (15 epochs, seed 42, AdamW + cosine, flip + 2-px crop)
Input:  raw pixels x in [0, 1], normalised as (x - 0.2860) / 0.3530   <- NOT (x - 0.5) / 0.5

Expected result: 94.53 % accuracy, 547 errors, 142 camouflaged errors (GPU; a CPU run gives 94.52 % / 548).

Usage (from the repo root):
    python shared_model/export_phase1_predictions.py
    python shared_model/export_phase1_predictions.py --data path/to/data --out my.csv
"""
import argparse
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from torchvision import datasets

HERE = os.path.dirname(os.path.abspath(__file__))
MEAN, STD = 0.2860, 0.3530
CLASS_NAMES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
PROB_COLS = ['prob_T-shirt', 'prob_Trouser', 'prob_Pullover', 'prob_Dress', 'prob_Coat',
             'prob_Sandal', 'prob_Shirt', 'prob_Sneaker', 'prob_Bag', 'prob_Ankle_boot']


# Model: identical to kefth's model.resnet18(), so state_dict keys match ---------------
def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)


class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=10):
        self.inplanes = 64
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.avgpool = nn.AvgPool2d(7)
        self.fc = nn.Linear(256 * block.expansion, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer3(self.layer2(self.layer1(x)))
        x = self.avgpool(x)
        return self.fc(x.view(x.size(0), -1))


def resnet18(**kwargs):
    return ResNet(BasicBlock, [2, 2, 2, 2], **kwargs)


def load_model(weights_path, device='cpu'):
    net = resnet18(num_classes=10)
    net.load_state_dict(torch.load(weights_path, map_location=device))
    return net.to(device).eval()


@torch.no_grad()
def predict_proba(net, X, device, bs=2000):
    """X: raw images in [0, 1], shape (N, 28, 28). Returns (N, 10) softmax probabilities."""
    out = []
    for k in range(0, len(X), bs):
        xb = torch.as_tensor(X[k:k + bs], dtype=torch.float32, device=device).unsqueeze(1)
        out.append(F.softmax(net((xb - MEAN) / STD), dim=1).float().cpu().numpy())
    return np.concatenate(out)


def camouflage(probs, preds, correct, k=10, threshold=0.8):
    """Phase 1 definition: an error is 'camouflaged' if >= 80 % of its 10 nearest neighbours in the
    output space (log-probabilities) are correct predictions of the class the model predicted."""
    F_out = np.log(np.clip(probs, 1e-7, 1.0))
    err_idx = np.where(~correct)[0]
    _, ind = NearestNeighbors(n_neighbors=k + 1).fit(F_out).kneighbors(F_out[err_idx])
    ind = ind[:, 1:]  # drop the image itself
    share = np.full(len(preds), np.nan)
    share[err_idx] = ((preds[ind] == preds[err_idx][:, None]) & correct[ind]).mean(1)
    return share >= threshold, share


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', default=os.path.join(HERE, 'kefth_resnet18_fmnist_e15_s42.pth'))
    ap.add_argument('--data', default=os.path.join(HERE, 'data'), help='torchvision FashionMNIST root (downloads if missing)')
    ap.add_argument('--out', default=os.path.join(HERE, 'phase1_predictions.csv'))
    ap.add_argument('--cpu', action='store_true', help='force CPU (gives 94.52 %% / 548 errors instead of 94.53 %% / 547)')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    test_set = datasets.FashionMNIST(root=args.data, train=False, download=True)
    X = test_set.data.numpy().astype(np.float32) / 255.0
    y = test_set.targets.numpy()

    net = load_model(args.weights, device)
    probs = predict_proba(net, X, device)
    preds = probs.argmax(1)
    correct = preds == y
    order = np.argsort(-probs, axis=1)
    n = np.arange(len(y))
    conf, second = probs[n, preds], order[:, 1]
    camo, camo_share = camouflage(probs, preds, correct)

    df = pd.DataFrame({
        # same five columns as the Phase 1 CSV in GroupAngelinaAdina/Vis4AI.ipynb
        'image_idx': n,
        'true_label': [CLASS_NAMES[i] for i in y],
        'pred_label': [CLASS_NAMES[i] for i in preds],
        'is_correct': correct,
        'max_confidence': conf,
        # extras
        'true_idx': y,
        'pred_idx': preds,
        'second_label': [CLASS_NAMES[i] for i in second],
        'second_confidence': probs[n, second],
        'margin': conf - probs[n, second],
        'camouflaged': camo,
        'camouflage_share': camo_share,
    })
    df = pd.concat([df, pd.DataFrame(probs, columns=PROB_COLS)], axis=1)
    df.to_csv(args.out, index=False, float_format='%.8g')

    print(f'device {device} | accuracy {correct.mean():.2%} | {(~correct).sum()} errors | '
          f'{camo.sum()} camouflaged ({camo.sum() / (~correct).sum():.1%} of errors) | '
          f'median confidence of camouflaged errors {np.median(conf[camo]):.1%}')
    print('saved', args.out)


if __name__ == '__main__':
    main()
