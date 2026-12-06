"""Phase I follow-up after the midpoint feedback (black-box only).

Recomputes everything the reworked Phase I slides of the AI-aided pair show, from the cached
model and the raw images. The model is only used as a function images -> class probabilities:
no weights, activations or gradients are read.

Questions:
  1. Camouflaged errors (V10 definition): how many, and how robust is the definition?
  2. Can an output-based check separate them from correct predictions?
  3. Do their nearest training images (PCA-50 pixel space, V22/V23 setup) carry the predicted label
     rather than the true label, and is that more frequent than for the other errors?
  4. Occlusion (V27): single-patch flip rates of the top confusions, compared with the same test on
     correct predictions (the baseline the midpoint slides were missing).
  5. Numbers and 2-D embeddings for the error-flow, output-space and pixel-space slides.

Usage (GPU env, as in the notebook):
  python phase1_followup_compute.py <GroupMaxFabian dir> <out dir>
Writes <out dir>/phase1_followup.npz and <out dir>/phase1_followup_numbers.json.
"""
import json, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import fisher_exact
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import NearestNeighbors

root, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
SEED = 42
MEAN, STD = 0.2860, 0.3530
SHORT = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Boot']
UPPER = [0, 2, 4, 6]
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
NUM = {}


def read_idx(path, offset):
    return np.frombuffer(open(path, 'rb').read(), dtype=np.uint8, offset=offset)


raw = f'{root}/data/FashionMNIST/raw'
X_train = read_idx(f'{raw}/train-images-idx3-ubyte', 16).reshape(-1, 28, 28).astype(np.float32) / 255.0
y_train = read_idx(f'{raw}/train-labels-idx1-ubyte', 8).astype(np.int64)
X_test = read_idx(f'{raw}/t10k-images-idx3-ubyte', 16).reshape(-1, 28, 28).astype(np.float32) / 255.0
y_test = read_idx(f'{raw}/t10k-labels-idx1-ubyte', 8).astype(np.int64)


# Model (identical to the notebook), loaded once and then only queried for probabilities ---------
def conv3x3(i, o, s=1):
    return nn.Conv2d(i, o, kernel_size=3, stride=s, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride); self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes); self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        r = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            r = self.downsample(x)
        out += r
        return self.relu(out)


class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=10):
        self.inplanes = 64
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64); self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.avgpool = nn.AvgPool2d(7)
        self.fc = nn.Linear(256 * block.expansion, num_classes)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                                       nn.BatchNorm2d(planes))
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.fc(self.avgpool(x).view(x.size(0), -1))


_net = ResNet(BasicBlock, [2, 2, 2, 2]).to(device)
_net.load_state_dict(torch.load(f'{root}/cache/kefth_resnet18_fmnist_e15_s42.pt', map_location=device))
_net.eval()


@torch.no_grad()
def predict_proba(X, bs=2048):
    """The only access to the model: raw images in [0, 1] -> 10 class probabilities."""
    out = []
    for k in range(0, len(X), bs):
        xb = torch.as_tensor(X[k:k + bs], dtype=torch.float32, device=device)
        if xb.dim() == 3:
            xb = xb.unsqueeze(1)
        out.append(F.softmax(_net((xb - MEAN) / STD), dim=1).float().cpu().numpy())
    return np.concatenate(out)


probs = predict_proba(X_test)
preds = probs.argmax(1)
conf = probs.max(1)
correct = preds == y_test
err_idx = np.where(~correct)[0]
NUM['device'] = str(device)
NUM['accuracy'] = float(correct.mean())
NUM['n_errors'] = int((~correct).sum())
print(f"[{device}] accuracy {correct.mean():.2%} | errors {(~correct).sum()}")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


# 1. Error-flow numbers (V3) ------------------------------------------------------------------
E = np.zeros((10, 10), int)
for t, p in zip(y_test[~correct], preds[~correct]):
    E[t, p] += 1
flows = sorted([(int(E[i, j]), SHORT[i], SHORT[j]) for i in range(10) for j in range(10) if i != j], reverse=True)
NUM['errors_per_true_class'] = {SHORT[c]: int(E[c].sum()) for c in range(10)}
NUM['top5_flows'] = flows[:5]
NUM['top5_share'] = float(sum(f[0] for f in flows[:5]) / E.sum())
NUM['shirt_error_share'] = float(E[6].sum() / E.sum())
NUM['footwear_cross_errors'] = int(sum(E[i, j] for i in [5, 7, 9] for j in range(10) if j not in [5, 7, 9]))
print('top flows', flows[:5], f"top-5 share {NUM['top5_share']:.1%}")

# 2. Camouflaged errors in the 10-d log-probability output space (V10) ---------------------------
F_out = np.log(np.clip(probs, 1e-7, 1.0))


def camo_mask(feats, k=10, thr=0.8):
    _, ind = NearestNeighbors(n_neighbors=k + 1).fit(feats).kneighbors(feats[err_idx])
    ind = ind[:, 1:]
    share = ((preds[ind] == preds[err_idx][:, None]) & correct[ind]).mean(1)
    m = np.zeros(len(y_test), bool)
    m[err_idx[share >= thr]] = True
    return m


camo = camo_mask(F_out)
other = ~correct & ~camo
NUM['n_camo'] = int(camo.sum())
NUM['camo_share_of_errors'] = float(camo.sum() / (~correct).sum())
NUM['median_conf'] = {'correct': float(np.median(conf[correct])), 'camo': float(np.median(conf[camo])),
                      'other_errors': float(np.median(conf[other]))}
NUM['share_conf_ge90'] = {'camo': float((conf[camo] >= 0.9).mean()), 'other_errors': float((conf[other] >= 0.9).mean()),
                          'all_errors': float((conf[~correct] >= 0.9).mean())}
NUM['n_errors_conf_ge90'] = int((conf[~correct] >= 0.9).sum())
NUM['camo_among_conf_ge90_errors'] = float(camo[~correct & (conf >= 0.9)].mean())
pairs = {}
for i in np.where(camo)[0]:
    key = f'{SHORT[y_test[i]]}->{SHORT[preds[i]]}'
    pairs[key] = pairs.get(key, 0) + 1
NUM['camo_pairs'] = sorted(pairs.items(), key=lambda kv: -kv[1])[:8]
print(f"camouflaged {camo.sum()} ({NUM['camo_share_of_errors']:.1%}) | median conf {NUM['median_conf']}")

# 2b. Sensitivity of the definition (k neighbours, threshold, log vs. plain probabilities)
sens = {}
for k in (5, 10, 20):
    for thr in (0.7, 0.8, 0.9):
        sens[f'log k={k} thr={thr}'] = float(camo_mask(F_out, k, thr).sum() / (~correct).sum())
sens['prob k=10 thr=0.8'] = float(camo_mask(probs, 10, 0.8).sum() / (~correct).sum())
NUM['camo_sensitivity'] = sens
print('sensitivity', {k: f'{v:.1%}' for k, v in sens.items()})

# 2c. Output-based error detection: can anything computed from the output vector flag them?
#     (i) confidence, (ii) a logistic regression on the 10-d log-probabilities (5-fold CV).
lr_score = cross_val_predict(LogisticRegression(max_iter=2000), F_out, (~correct).astype(int), cv=5,
                             method='predict_proba')[:, 1]
auc = {}
for name, grp in (('camo', camo), ('other_errors', other)):
    sel = correct | grp
    lab = grp[sel].astype(int)
    auc[name] = {'confidence': float(roc_auc_score(lab, 1 - conf[sel])),
                 'logreg_on_logprobs': float(roc_auc_score(lab, lr_score[sel]))}
NUM['error_detection_auroc'] = auc
print('AUROC', auc)

# 3. Training neighbours in PCA-50 pixel space (V12/V22/V23 setup; the model is not involved) -----
pca = PCA(n_components=50, random_state=SEED).fit(X_train.reshape(len(X_train), -1))
Z_train = pca.transform(X_train.reshape(len(X_train), -1)).astype(np.float32)
Z_test = pca.transform(X_test.reshape(len(X_test), -1)).astype(np.float32)
NUM['pca50_variance'] = float(pca.explained_variance_ratio_.sum())
_, ind_tr = NearestNeighbors(n_neighbors=10, algorithm='brute', n_jobs=-1).fit(Z_train).kneighbors(Z_test)
nb_lab = y_train[ind_tr]
agree = (nb_lab == y_test[:, None]).sum(1)                 # neighbours carrying the true label
n_pred = (nb_lab == preds[:, None]).sum(1)                 # neighbours carrying the predicted label
maj = np.array([np.bincount(r, minlength=10).argmax() for r in nb_lab])
NUM['knn10_vote_accuracy'] = float((maj == y_test).mean())
susp = ~correct & (agree <= 2) & (maj == preds)            # V23 criterion
NUM['n_v23_candidates'] = int(susp.sum())

grp_stats = {}
for name, g in (('correct', correct), ('camo', camo), ('other_errors', other), ('all_errors', ~correct)):
    n = int(g.sum())
    k_maj = int((maj[g] == preds[g]).sum())
    k_susp = int((agree[g] <= 2).sum() if name == 'correct' else susp[g].sum())
    grp_stats[name] = {
        'n': n,
        'maj_equals_pred': k_maj / n, 'maj_equals_pred_ci': wilson(k_maj, n),
        'mean_neighbours_with_pred_label': float(n_pred[g].mean()),
        'mean_neighbours_with_true_label': float(agree[g].mean()),
        'v23_criterion': k_susp / n, 'v23_criterion_ci': wilson(k_susp, n),
        'maj_equals_true': float((maj[g] == y_test[g]).mean()),
    }
NUM['train_neighbours'] = grp_stats
tab = [[int((maj[camo] == preds[camo]).sum()), int((maj[camo] != preds[camo]).sum())],
       [int((maj[other] == preds[other]).sum()), int((maj[other] != preds[other]).sum())]]
odds, pval = fisher_exact(tab)
NUM['fisher_camo_vs_other_maj_eq_pred'] = {'table': tab, 'odds_ratio': float(odds), 'p_value': float(pval)}
tab2 = [[int(susp[camo].sum()), int((~susp[camo]).sum())], [int(susp[other].sum()), int((~susp[other]).sum())]]
odds2, pval2 = fisher_exact(tab2)
NUM['fisher_camo_vs_other_v23'] = {'table': tab2, 'odds_ratio': float(odds2), 'p_value': float(pval2)}
# Does the effect depend on the camouflage parameters? Repeat the comparison for all 9 definitions.
rob = {}
for k in (5, 10, 20):
    for thr in (0.7, 0.8, 0.9):
        cm = camo_mask(F_out, k, thr)
        ot = ~correct & ~cm
        a, b = maj[cm] == preds[cm], maj[ot] == preds[ot]
        o, p = fisher_exact([[int(a.sum()), int((~a).sum())], [int(b.sum()), int((~b).sum())]])
        rob[f'k={k} thr={thr}'] = {'n_camo': int(cm.sum()), 'camo': float(a.mean()), 'other': float(b.mean()),
                                   'odds_ratio': float(o), 'p_value': float(p)}
NUM['train_neighbour_effect_robustness'] = rob
# Operating point of a confidence threshold at 0.90 (share of each group that would be rejected)
NUM['reject_below_conf90'] = {name: float((conf[g] < 0.9).mean())
                              for name, g in (('camo', camo), ('other_errors', other), ('correct', correct))}
NUM['camo_among_conf_ge90_errors_n'] = [int((camo & (conf >= 0.9)).sum()), int((~correct & (conf >= 0.9)).sum())]
NUM['camo_with_majority_true_label'] = int((camo & (maj == y_test)).sum())
NUM['camo_in_v23'] = int((camo & susp).sum())
NUM['v23_that_are_camo'] = float((camo & susp).sum() / max(susp.sum(), 1))
print('train-neighbour stats', json.dumps(grp_stats, indent=1))
print('fisher maj==pred', tab, odds, pval, '| fisher v23', tab2, odds2, pval2)

# Pixel-space neighbourhood purity among test images (V12)
_, ind_t = NearestNeighbors(n_neighbors=16).fit(Z_test).kneighbors(Z_test)
purity = (y_test[ind_t[:, 1:]] == y_test[:, None]).mean(1)
ub = np.isin(y_test, UPPER)
NUM['purity_upper'] = float(purity[ub].mean())
NUM['purity_rest'] = float(purity[~ub].mean())
NUM['upper_share_of_errors'] = float(ub[~correct].mean())

# Examples for the slide: the 4 V10 examples plus the most confident camouflaged errors with maj == pred
v10_examples = [2985, 5672, 5806, 68]
NUM['v10_examples'] = {int(i): {'label': SHORT[y_test[i]], 'pred': SHORT[preds[i]], 'conf': float(conf[i]),
                                'camo': bool(camo[i]), 'neighbours_with_pred': int(n_pred[i]),
                                'neighbours_with_true': int(agree[i])} for i in v10_examples}
print('V10 examples', NUM['v10_examples'])

# 4. Occlusion (V27), same rng sequence as the notebook --------------------------------------------
PATCH, STRIDE = 6, 2
_pos = [(r, c) for r in range(0, 28 - PATCH + 1, STRIDE) for c in range(0, 28 - PATCH + 1, STRIDE)]
OCC = np.ones((len(_pos), 28, 28), np.float32)
for k, (r, c) in enumerate(_pos):
    OCC[k, r:r + PATCH, c:c + PATCH] = 0                   # set to background (pixel value 0)
COVER = 1 - OCC
COUNT = COVER.sum(0)
NUM['occlusion_n_patches'] = len(_pos)


def occlusion(img, target):
    base = predict_proba(img[None])[0]
    P = predict_proba(img[None] * OCC)
    delta = base[target] - P[:, target]
    return (delta[:, None, None] * COVER).sum(0) / COUNT, P, base


rng = np.random.default_rng(SEED)
for c in range(10):                                         # consumes the rng exactly like the notebook
    pool = np.where((y_test == c) & correct & (conf > 0.9))[0]
    rng.choice(pool, min(60, len(pool)), replace=False)
dir_pairs = sorted([(E[i, j], i, j) for i in range(10) for j in range(10) if i != j], reverse=True)[:3]
occ = {}
occ_maps = {}
for n, a, b in dir_pairs:
    items = rng.choice(np.where((y_test == a) & (preds == b))[0], min(40, int(n)), replace=False)
    sup, hide, fixed, changed = [], [], [], []
    for i in items:
        m_b, P, _ = occlusion(X_test[i], b)
        m_a, _, _ = occlusion(X_test[i], a)
        sup.append(m_b); hide.append(-m_a)
        fixed.append((P.argmax(1) == a).any())
        changed.append((P.argmax(1) != b).any())
    key = f'{SHORT[a]}_to_{SHORT[b]}'
    occ[key] ={'n_errors': int(len(items)), 'flip_to_true': float(np.mean(fixed)), 'any_change': float(np.mean(changed))}
    occ_maps[key] = (X_test[items].mean(0), np.mean(sup, 0), np.mean(hide, 0))

# Baseline: the same single-patch test on correct predictions of the source class
rng_b = np.random.default_rng(SEED + 1)
for a in sorted({a for _, a, _ in dir_pairs}):
    for label, pool in (('all correct', np.where((y_test == a) & correct)[0]),
                        ('correct, conf>0.9', np.where((y_test == a) & correct & (conf > 0.9))[0])):
        items = rng_b.choice(pool, min(200, len(pool)), replace=False)
        changed = [(occlusion(X_test[i], a)[1].argmax(1) != a).any() for i in items]
        occ[f'baseline {SHORT[a]} ({label})'] = {'n': int(len(items)), 'any_change': float(np.mean(changed)),
                                                 'any_change_ci': wilson(int(np.sum(changed)), len(items))}
NUM['occlusion'] = occ
print('occlusion', json.dumps(occ, indent=1))

# 5. 2-D embeddings for the slides --------------------------------------------------------------
t0 = time.time()
emb_out = TSNE(n_components=2, perplexity=30, init='pca', learning_rate='auto', random_state=SEED,
               n_jobs=-1).fit_transform(F_out)
emb_pix = TSNE(n_components=2, perplexity=30, init='pca', learning_rate='auto', random_state=SEED,
               n_jobs=-1).fit_transform(Z_test)
print(f't-SNE x2 {time.time() - t0:.0f}s')

np.savez_compressed(f'{out_dir}/phase1_followup.npz', probs=probs, y_test=y_test, X_test=X_test, camo=camo,
                    emb_out=emb_out, emb_pix=emb_pix, ind_tr=ind_tr, n_pred=n_pred, agree=agree, maj=maj,
                    susp=susp, E=E, purity=purity,
                    **{f'occ_{k}_{j}': v[j_i] for k, v in occ_maps.items() for j_i, j in enumerate(['mean', 'sup', 'hide'])})
json.dump(NUM, open(f'{out_dir}/phase1_followup_numbers.json', 'w'), indent=1)
print('saved')
