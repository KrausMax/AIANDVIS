"""Technical Phase I slides of the AI-aided pair (Fabian's part), 1920x1080 PNGs.

Every slide: finding as the title, figure on the left, caption block on the right
(data -> representation -> method -> encoding -> finding -> next question).
Reads the results of phase1_followup_compute.py; no model access here.

Usage: python fabian_phase1_slides.py <GroupMaxFabian dir> <followup dir> <out dir>
"""
import json, os, sys, textwrap
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

root, fdir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out_dir, exist_ok=True)
d = np.load(f'{fdir}/phase1_followup.npz')
N = json.load(open(f'{fdir}/phase1_followup_numbers.json'))

SHORT = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Boot']
GROUPS = {'Upper body': [0, 2, 4, 6], 'Lower & full body': [1, 3], 'Footwear': [5, 7, 9], 'Bags': [8]}
GROUP_COLORS = {'Upper body': '#257de0', 'Lower & full body': '#f47230', 'Footwear': '#00b894', 'Bags': '#f2a600'}
IDX_TO_GROUP = {i: g for g, idxs in GROUPS.items() for i in idxs}
INK, INK2, MUTED, SURFACE, RULE = '#191919', '#666666', '#8a8a8a', '#fcfcfb', '#e3e3e0'
C_CTX, C_ERR, C_CAMO, C_OK = '#cfcec9', '#d03b3b', '#6250d6', '#257de0'
ORANGES = mpl.colors.LinearSegmentedColormap.from_list('o', ['#fcfcfb', '#f9c7a8', '#f47230', '#a83a0a'])
BLUES = mpl.colors.LinearSegmentedColormap.from_list('b', ['#fcfcfb', '#b6d5f8', '#519ced', '#0f4a96'])

mpl.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'sans-serif', 'font.sans-serif': ['Segoe UI', 'Arial', 'DejaVu Sans'],
    'text.color': INK, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'image.interpolation': 'nearest',
})

probs, y = d['probs'], d['y_test']
X_test = d['X_test']
preds, conf = probs.argmax(1), probs.max(1)
correct = preds == y
camo = d['camo']
other = ~correct & ~camo
emb_out, emb_pix = d['emb_out'], d['emb_pix']


def read_idx(path, offset):
    return np.frombuffer(open(path, 'rb').read(), dtype=np.uint8, offset=offset)


raw = f'{root}/data/FashionMNIST/raw'
X_train = read_idx(f'{raw}/train-images-idx3-ubyte', 16).reshape(-1, 28, 28).astype(np.float32) / 255.0
y_train = read_idx(f'{raw}/train-labels-idx1-ubyte', 8).astype(np.int64)
ind_tr = d['ind_tr']


def pct(x, nd=1):
    return f'{100 * x:.{nd}f} %'


# Slide frame -----------------------------------------------------------------------------------
def new_slide(title, kicker='AI-aided pair  ·  Phase I (black box)'):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.text(0.03, 0.955, kicker.upper(), fontsize=13, color=INK2, fontweight='semibold', va='top')
    fig.text(0.03, 0.915, '\n'.join(textwrap.wrap(title, 88, break_on_hyphens=False)), fontsize=27, fontweight='semibold', va='top',
             linespacing=1.15)
    fig.add_artist(Line2D([0.03, 0.97], [0.80, 0.80], color=RULE, lw=1.2, transform=fig.transFigure))
    return fig


def caption(fig, rows, x=0.655, y0=0.775, width=60, fs=13.6):
    """Draw labelled caption rows top-down, measuring each block so nothing overlaps."""
    r = fig.canvas.get_renderer()
    yy = y0
    H = fig.get_figheight() * fig.dpi
    for label, text in rows:
        t = fig.text(x, yy, label.upper(), fontsize=11, fontweight='bold', color=INK2, va='top')
        yy -= t.get_window_extent(r).height / H + 0.006
        body = '\n'.join(sum((textwrap.wrap(p, width, break_on_hyphens=False) or [''] for p in text.split('\n')), []))
        t = fig.text(x, yy, body, fontsize=fs, color=INK, va='top', linespacing=1.32)
        yy -= t.get_window_extent(r).height / H + 0.022
    if yy < 0.02:
        print(f'  WARNING: caption overflows the slide (bottom at {yy:.3f})')
    return yy


def map_axes(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def label_clusters(ax, emb, lab, fs=13):
    for c in range(10):
        m = lab == c
        if m.sum() < 20:
            continue
        cx, cy = np.median(emb[m], 0)
        ax.text(cx, cy, SHORT[c], ha='center', va='center', fontsize=fs, fontweight='semibold', color=INK,
                bbox=dict(boxstyle='round,pad=0.18', fc=SURFACE, ec='none', alpha=0.75), zorder=10)


def group_legend(ax, loc='lower left'):
    h = [Line2D([], [], marker='o', ls='', color=c, ms=10, label=g) for g, c in GROUP_COLORS.items()]
    ax.legend(handles=h, loc=loc, frameon=False, fontsize=12, handletextpad=0.2, borderaxespad=0.2)


def error_legend(ax, loc='lower left'):
    h = [Line2D([], [], marker='o', ls='', color=C_CTX, ms=9, label=f'correct prediction (n = {correct.sum():,})'),
         Line2D([], [], marker='o', ls='', color=C_ERR, ms=10, label=f'boundary error (n = {other.sum()})'),
         Line2D([], [], marker='o', ls='', color=C_CAMO, ms=10, label=f'camouflaged error (n = {camo.sum()})')]
    ax.legend(handles=h, loc=loc, frameon=False, fontsize=12, handletextpad=0.2, borderaxespad=0.2)


def scatter_errors(ax, emb):
    ax.scatter(*emb[correct].T, s=4, color=C_CTX, lw=0, alpha=0.7, rasterized=True)
    ax.scatter(*emb[other].T, s=22, color=C_ERR, lw=0.6, edgecolor=SURFACE, alpha=0.95, zorder=3)
    ax.scatter(*emb[camo].T, s=30, color=C_CAMO, lw=0.6, edgecolor=SURFACE, alpha=0.95, zorder=4)


def save(fig, name):
    p = os.path.join(out_dir, name)
    fig.savefig(p)
    plt.close(fig)
    print('saved', p)


ACC, NERR, NCAMO = N['accuracy'], N['n_errors'], N['n_camo']
MC = N['median_conf']
sens = list(N['camo_sensitivity'].values())
sens_log = [v for k, v in N['camo_sensitivity'].items() if k.startswith('log')]
REJ = N['reject_below_conf90']
TN = N['train_neighbours']
FIS = N['fisher_camo_vs_other_maj_eq_pred']
ROB = N['train_neighbour_effect_robustness']
or_lo, or_hi = min(v['odds_ratio'] for v in ROB.values()), max(v['odds_ratio'] for v in ROB.values())
p_hi = max(v['p_value'] for v in ROB.values())

DATA_OUT = (f'10,000 images of the official Fashion-MNIST test split. ResNet-18, the AI-aided pair\'s checkpoint '
            f'({pct(ACC, 2)} accuracy, {NERR} errors).')
REPR_OUT = ('For each image, the model\'s output vector of 10 log-probabilities, log p(class | image). '
            'Model output only: no internal activations, weights or gradients (Phase I black box).')
METH_TSNE = ('t-SNE to 2-D (scikit-learn; perplexity 30, PCA initialisation, seed 42). Only local neighbourhoods are '
             'interpretable; distances between clusters and cluster sizes are not.')

# 1a · Output space, coloured by group -------------------------------------------------------------
fig = new_slide('Output space: footwear, bags and trousers form separate clusters; '
                'the four upper-body classes and dress form one connected region')
ax = fig.add_axes([0.02, 0.03, 0.61, 0.75])
for g, idxs in GROUPS.items():
    m = np.isin(y, idxs)
    ax.scatter(*emb_out[m].T, s=5, color=GROUP_COLORS[g], lw=0, alpha=0.75, rasterized=True)
label_clusters(ax, emb_out, preds)
group_legend(ax)
map_axes(ax)
caption(fig, [
    ('Data', DATA_OUT),
    ('Representation', REPR_OUT),
    ('Method', METH_TSNE),
    ('Encoding', 'Position = t-SNE coordinates. Colour = true structural group of the garment. '
                 'Text = predicted class, placed at the median of its points.'),
    ('Finding', f'Footwear, bags and trousers are isolated. T-shirt, Shirt, Pullover, Coat and Dress are connected. '
                f'{pct(N["upper_share_of_errors"])} of all errors have an upper-body true class.'),
    ('Next question', f'Where inside the connected region do the {NERR} errors sit?'),
])
save(fig, 'fabian_01a_output_space_classes.png')

# 1b · Output space, two error types ----------------------------------------------------------------
fig = new_slide(f'{pct(N["camo_share_of_errors"])} of the errors lie inside another class\'s output cluster, '
                f'with a median confidence of {pct(MC["camo"])}')
ax = fig.add_axes([0.02, 0.17, 0.61, 0.61])
scatter_errors(ax, emb_out)
label_clusters(ax, emb_out, preds, fs=12)
error_legend(ax)
map_axes(ax)
ex = [2985, 5672, 5806, 68]
for k, i in enumerate(ex):
    axi = fig.add_axes([0.05 + k * 0.15, 0.025, 0.055, 0.098])
    axi.imshow(X_test[i], cmap='gray_r', vmin=0, vmax=1)
    map_axes(axi)
    for s in axi.spines.values():
        s.set_visible(True); s.set_color(C_CAMO); s.set_linewidth(2)
    fig.text(0.11 + k * 0.15, 0.10, f'#{i}', fontsize=12, fontweight='bold', color=C_CAMO, va='top')
    fig.text(0.11 + k * 0.15, 0.075, f'label {SHORT[y[i]]}\nmodel {SHORT[preds[i]]} {pct(conf[i])}',
             fontsize=11.5, color=INK, va='top', linespacing=1.25)
    ax.annotate(f'#{i}', emb_out[i], xytext=(18, 18), textcoords='offset points', fontsize=11, fontweight='bold',
                color=C_CAMO, arrowprops=dict(arrowstyle='-', color=C_CAMO, lw=1.2), zorder=6)
caption(fig, [
    ('Data', f'The {NERR} misclassified test images ({pct(1 - ACC, 2)}), on the map from the previous slide.'),
    ('Definition', 'For each error: its 10 nearest neighbours in the 10-d log-probability space (Euclidean). '
                   'Camouflaged = at least 8 of the 10 are correct predictions of the class the model predicted '
                   'for the error. Boundary error = fewer than 8. Computed in 10-d, not in the 2-D map.'),
    ('Encoding', 'Grey = correct prediction, red = boundary error, violet = camouflaged error. '
                 'Thumbnails: four camouflaged examples, label vs. model prediction.'),
    ('Finding', f'{NCAMO} of {NERR} errors are camouflaged. Median confidence {pct(MC["camo"])} vs. '
                f'{pct(MC["other_errors"])} for boundary errors. A 0.90 confidence threshold rejects '
                f'{pct(REJ["camo"])} of camouflaged vs. {pct(REJ["other_errors"])} of boundary errors. '
                f'The share depends on the definition: {pct(min(sens_log), 0)}–{pct(max(sens_log), 0)} '
                f'for k = 5, 10, 20 and thresholds 0.7–0.9.'),
    ('Next question', 'Do camouflaged images resemble training images of the predicted class? (input space)'),
], fs=13.2)
save(fig, 'fabian_01b_output_space_errors.png')

# 2 · Pixel space ------------------------------------------------------------------------------------
fig = new_slide('Pixel space (no model involved): the upper-body classes already overlap in the raw images, '
                'and the errors are concentrated there')
ax1 = fig.add_axes([0.01, 0.04, 0.31, 0.70])
for g, idxs in GROUPS.items():
    m = np.isin(y, idxs)
    ax1.scatter(*emb_pix[m].T, s=4, color=GROUP_COLORS[g], lw=0, alpha=0.7, rasterized=True)
label_clusters(ax1, emb_pix, y, fs=11.5)
group_legend(ax1)
map_axes(ax1)
ax1.set_title('colour = true structural group', fontsize=13, color=INK2, loc='left')
ax2 = fig.add_axes([0.33, 0.04, 0.31, 0.70])
scatter_errors(ax2, emb_pix)
error_legend(ax2)
map_axes(ax2)
ax2.set_title('same map, errors highlighted', fontsize=13, color=INK2, loc='left')
caption(fig, [
    ('Data', 'The same 10,000 test images. PCA fitted on the 60,000 training images.'),
    ('Representation', f'Raw pixel intensities (28 × 28 = 784 values in [0, 1]) reduced to 50 principal components '
                       f'({pct(N["pca50_variance"])} of the pixel variance). The model is not used for the coordinates.'),
    ('Method', 't-SNE of the 50 components (perplexity 30, PCA initialisation, seed 42).'),
    ('Encoding', 'Left: colour = true structural group, text = true class. Right: grey = correct, red = boundary '
                 'error, violet = camouflaged error (definition from the output-space slide).'),
    ('Finding', f'Neighbourhood purity (share of the 15 nearest test images in PCA-50 space with the same label): '
                f'{pct(N["purity_upper"])} for upper-body garments vs. {pct(N["purity_rest"])} for all other classes. '
                f'{pct(N["upper_share_of_errors"])} of the errors come from upper-body classes.'),
    ('Next question', 'Which training images does each error resemble?'),
])
save(fig, 'fabian_02_pixel_space.png')

# 3 · Camouflaged errors and their training neighbours ---------------------------------------------
fig = new_slide('Camouflaged errors resemble training images of the predicted class more often '
                'than the other errors do')
ax = fig.add_axes([0.15, 0.51, 0.45, 0.25])
rows = [('correct predictions', TN['correct'], C_OK), ('camouflaged errors', TN['camo'], C_CAMO),
        ('boundary errors', TN['other_errors'], C_ERR)]
for k, (name, st, col) in enumerate(rows):
    yk = 2 - k
    lo, hi = st['maj_equals_pred_ci']
    ax.plot([100 * lo, 100 * hi], [yk, yk], color=col, lw=3, solid_capstyle='round')
    ax.plot(100 * st['maj_equals_pred'], yk, 'o', ms=12, color=col, mec=SURFACE, mew=2)
    ax.text(100 * hi + 1.5, yk, f"{pct(st['maj_equals_pred'])}  (n = {st['n']:,})", va='center', fontsize=13, color=INK)
ax.set_yticks([2, 1, 0], [r[0] for r in rows], fontsize=13)
ax.set_xlim(30, 110)
ax.set_xticks(range(30, 101, 10))
ax.set_xlabel('share whose 10 nearest training images have the model\'s prediction as majority label (%)',
              fontsize=12.5)
ax.grid(axis='x', color=RULE, lw=0.8)
ax.set_axisbelow(True)
for s in ['top', 'right', 'left']:
    ax.spines[s].set_visible(False)
ax.tick_params(axis='y', length=0)
# example rows: test image + 5 nearest training images
ex = [(2985, 'look-alike'), (5806, 'look-alike'), (68, 'look-alike'), (5672, 'not explained by pixels')]
w, h, gap = 0.043, 0.077, 0.006
for r, (i, tag) in enumerate(ex):
    col_x0 = 0.035 + (r % 2) * 0.305
    row_y = 0.215 - (r // 2) * 0.19
    a = fig.add_axes([col_x0, row_y, w, h])
    a.imshow(X_test[i], cmap='gray_r', vmin=0, vmax=1); map_axes(a)
    for s in a.spines.values():
        s.set_visible(True); s.set_color(C_CAMO); s.set_linewidth(2)
    fig.text(col_x0, row_y + h + 0.032, f'#{i}  label {SHORT[y[i]]} → model {SHORT[preds[i]]} ({pct(conf[i])})',
             fontsize=11.5, fontweight='semibold', color=INK, va='bottom')
    n_pred = int((y_train[ind_tr[i]] == preds[i]).sum())
    fig.text(col_x0, row_y + h + 0.008, f'{n_pred} of 10 training neighbours labelled {SHORT[preds[i]]} · {tag}',
             fontsize=11, color=INK2, va='bottom')
    for k in range(5):
        j = ind_tr[i, k]
        b = fig.add_axes([col_x0 + (k + 1) * (w + gap) + 0.006, row_y, w, h])
        b.imshow(X_train[j], cmap='gray_r', vmin=0, vmax=1); map_axes(b)
        b.text(0.5, -0.04, SHORT[y_train[j]], transform=b.transAxes, ha='center', va='top', fontsize=10,
               color=C_CAMO if y_train[j] == preds[i] else INK2,
               fontweight='bold' if y_train[j] == preds[i] else 'normal')
caption(fig, [
    ('Data', f'{NERR} errors and {correct.sum():,} correct test predictions; 60,000 training images with their labels.'),
    ('Representation', 'PCA-50 of the raw pixels (fitted on the training images), as on the previous slide. '
                       'The model only provides the prediction.'),
    ('Method', 'The 10 nearest training images per test image (Euclidean distance in PCA-50 space) and their majority '
               'label. Camouflaged vs. boundary errors compared with Fisher\'s exact test.'),
    ('Encoding', 'Dot = share, line = 95 % Wilson interval. Thumbnails: test image (violet frame) and its 5 nearest '
                 'training images; violet label = same as the model\'s prediction.'),
    ('Finding', f'{pct(TN["camo"]["maj_equals_pred"])} of camouflaged vs. {pct(TN["other_errors"]["maj_equals_pred"])} '
                f'of boundary errors (odds ratio {FIS["odds_ratio"]:.2f}, p = {FIS["p_value"]:.4f}). Holds for all 9 '
                f'camouflage definitions (odds ratio {or_lo:.1f}–{or_hi:.1f}, p ≤ {p_hi:.3f}). '
                f'{N["camo_with_majority_true_label"]} of {NCAMO} camouflaged errors are not explained this way '
                f'(majority = true label, e.g. #5672).'),
    ('Next question', 'Label noise or ambiguous garment? This needs a manual check of the images. '
                      'Phase II: where do the unexplained errors sit in the model\'s internal features?'),
], fs=13.0)
save(fig, 'fabian_03_camouflaged_training_neighbours.png')

# 4 · Error-flow network -----------------------------------------------------------------------------
E = d['E']
S = E + E.T
D = 1 - S / S.max()
np.fill_diagonal(D, 0)
ORDER = leaves_list(linkage(squareform(D, checks=False), method='average'))
flows = sorted([(E[i, j], i, j) for i in range(10) for j in range(10) if i != j and E[i, j] > 0], reverse=True)
min_n = max(5, int(0.01 * E.sum()))
shown = [f for f in flows if f[0] >= min_n]
nmax = shown[0][0]
out_err = E.sum(1)
fig = new_slide(f'Shirt causes {pct(N["shirt_error_share"])} of all errors; the five largest error flows '
                f'are all between upper-body classes ({pct(N["top5_share"])} of the errors)')
ax = fig.add_axes([0.06, 0.02, 0.54, 0.77])
theta = np.pi / 2 - 2 * np.pi * np.arange(10) / 10
pos = {c: np.array([np.cos(t), np.sin(t)]) for c, t in zip(ORDER, theta)}
RAD = 0.2
for rank, (n, i, j) in enumerate(shown[::-1]):
    top = rank >= len(shown) - 3
    ax.add_patch(FancyArrowPatch(pos[i], pos[j], connectionstyle=f'arc3,rad={RAD}', arrowstyle='-|>',
                                 mutation_scale=11 + 12 * n / nmax, lw=0.8 + 8 * n / nmax,
                                 color=C_ERR if top else INK2, alpha=0.95 if top else 0.22 + 0.4 * n / nmax,
                                 shrinkA=24, shrinkB=24, zorder=2))
    if top:
        p0, p1 = pos[i], pos[j]
        dd = p1 - p0
        lab = (p0 + p1) / 2 + 0.5 * RAD * np.array([dd[1], -dd[0]])
        lab = lab + 0.11 * np.array([dd[1], -dd[0]]) / np.linalg.norm(dd)
        ax.text(*lab, str(n), ha='center', va='center', fontsize=16, fontweight='bold', color=C_ERR, zorder=5,
                bbox=dict(boxstyle='round,pad=0.15', fc=SURFACE, ec='none', alpha=0.9))
for c in range(10):
    x0, y0 = pos[c]
    ax.scatter(x0, y0, s=220 + 2400 * out_err[c] / out_err.max(), color=GROUP_COLORS[IDX_TO_GROUP[c]],
               edgecolor=SURFACE, linewidth=2.5, zorder=3)
    ax.text(1.3 * x0, 1.3 * y0, SHORT[c], ha='center', va='bottom', fontsize=15, fontweight='semibold', color=INK)
    ax.text(1.3 * x0, 1.3 * y0, f'{out_err[c]} errors', ha='center', va='top', fontsize=12.5, color=INK2)
ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.55, 1.55); ax.set_aspect('equal'); ax.axis('off')
h = [Line2D([], [], marker='o', ls='', color=col, ms=10, label=g) for g, col in GROUP_COLORS.items()]
h.append(Line2D([], [], color=C_ERR, lw=4, label='3 largest flows'))
ax.legend(handles=h, loc='lower center', bbox_to_anchor=(0.5, -0.02), ncol=5, frameon=False, fontsize=12,
          handletextpad=0.3, columnspacing=1.1)
tf = N['top5_flows']
caption(fig, [
    ('Data', f'The {NERR} misclassified images of the test split.'),
    ('Representation', 'Directed confusion counts E[true class, predicted class] (10 × 10, diagonal removed).'),
    ('Method', 'Node-link diagram. Classes on a circle, ordered by hierarchical clustering (average linkage) of the '
               'symmetrised confusion counts, so frequently confused classes are neighbours. '
               f'Flows below 1 % of the errors (< {min_n}) are hidden.'),
    ('Encoding', 'Arrow = true → predicted class, width proportional to the number of errors, red = 3 largest flows. '
                 'Node area proportional to the errors of images with that true class; node colour = structural group.'),
    ('Finding', ', '.join(f'{a} → {b} {n}' for n, a, b in tf) +
     f' ({pct(N["top5_share"])} of all errors). Only {N["footwear_cross_errors"]} footwear image is predicted '
     f'as a non-footwear class; Trouser {N["errors_per_true_class"]["Trouser"]} and Bag '
     f'{N["errors_per_true_class"]["Bag"]} errors.'),
    ('Next question', 'Which image regions drive the three largest flows?'),
])
save(fig, 'fabian_04_error_flow.png')

# 5 · Occlusion ----------------------------------------------------------------------------------------
OCC = N['occlusion']
pairs = [('Shirt', 'T-shirt'), ('T-shirt', 'Shirt'), ('Shirt', 'Coat')]
fig = new_slide('Erasing a single 6×6 patch flips most top-confusion errors back, '
                'but Shirt predictions react to single patches in general')
for r, (a, b) in enumerate(pairs):
    key = f'{a}_to_{b}'
    mean, sup, hide = d[f'occ_{key}_mean'], d[f'occ_{key}_sup'], d[f'occ_{key}_hide']
    yb = 0.555 - r * 0.255
    cols = [(mean, 'gray_r', f'{a} → {b}\nmean of 40 errors', C_ERR),
            (np.clip(sup, 0, None), ORANGES, f'supports "{b}"', INK2),
            (np.clip(hide, 0, None), BLUES, f'hides "{a}"', INK2)]
    for k, (img, cm, ttl, tc) in enumerate(cols):
        axk = fig.add_axes([0.025 + k * 0.105, yb, 0.095, 0.19])
        axk.imshow(img, cmap=cm, vmin=0, vmax=1 if k == 0 else max(img.max(), 1e-6))
        if k:
            axk.contour(mean, levels=[0.15], colors=INK2, linewidths=0.8)
        map_axes(axk)
        axk.set_title(ttl, fontsize=11.5, color=tc, loc='left', pad=4, linespacing=1.15)
# bar comparison: single patch changes the prediction
axb = fig.add_axes([0.455, 0.10, 0.165, 0.62])
bars = [('Shirt → T-shirt errors', OCC['Shirt_to_T-shirt']['any_change'], C_ERR, 40),
        ('Shirt → Coat errors', OCC['Shirt_to_Coat']['any_change'], C_ERR, 40),
        ('correct Shirt', OCC['baseline Shirt (all correct)']['any_change'], C_OK, 200),
        ('T-shirt → Shirt errors', OCC['T-shirt_to_Shirt']['any_change'], C_ERR, 40),
        ('correct T-shirt', OCC['baseline T-shirt (all correct)']['any_change'], C_OK, 200)]
yy = np.array([4.6, 3.6, 2.6, 1.0, 0.0])
for (name, v, col, n), yk in zip(bars, yy):
    axb.barh(yk, 100 * v, height=0.62, color=col)
    axb.text(100 * v + 2, yk, f'{pct(v, 0)}', va='center', fontsize=12.5, color=INK)
axb.set_yticks(yy, [f'{b[0]}\n(n = {b[3]})' for b in bars], fontsize=11.5)
axb.set_xlim(0, 125)
axb.set_xticks([0, 50, 100])
axb.set_xlabel('a single patch changes the prediction (%)', fontsize=11.5)
for s in ['top', 'right', 'left']:
    axb.spines[s].set_visible(False)
axb.tick_params(axis='y', length=0)
caption(fig, [
    ('Data', '40 randomly sampled errors for each of the three largest flows. Baseline: 200 random correct '
             'predictions of the true class (Shirt, T-shirt).'),
    ('Representation', 'Model output probabilities for perturbed copies of each image (black-box perturbation).'),
    ('Method', 'Occlusion: a 6 × 6 patch is set to 0 (background) at stride 2, giving 144 positions per image. '
               'Per pixel: mean probability change over all patches covering it, averaged over the 40 images.'),
    ('Encoding', 'Orange = P(predicted class) drops when this region is erased (supports the wrong class). '
                 'Blue = P(true class) rises when it is erased (hides the true class). Outline = mean silhouette.'),
    ('Finding', f'One patch flips the prediction back to the true class for '
                f'{pct(OCC["Shirt_to_T-shirt"]["flip_to_true"], 1)} (Shirt → T-shirt), '
                f'{pct(OCC["T-shirt_to_Shirt"]["flip_to_true"], 1)} (T-shirt → Shirt) and '
                f'{pct(OCC["Shirt_to_Coat"]["flip_to_true"], 1)} (Shirt → Coat) of the errors. But one patch also '
                f'changes {pct(OCC["baseline Shirt (all correct)"]["any_change"], 0)} of correct Shirt predictions '
                f'(T-shirt: {pct(OCC["baseline T-shirt (all correct)"]["any_change"], 0)}). Specific to the errors only '
                f'for T-shirt → Shirt.'),
    ('Next question', 'Phase II: do gradient-based saliency maps from inside the model mark the same regions?'),
], fs=13.0)
save(fig, 'fabian_05_occlusion.png')
