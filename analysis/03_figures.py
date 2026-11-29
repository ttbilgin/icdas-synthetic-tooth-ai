"""03_figures.py  Manuscript figures (PDF + 300 dpi PNG) from the anonymized tables and 02_analysis.py outputs.
Usage: python 03_figures.py --data DATA_DIR --tables TABLE_DIR --figures FIG_DIR --images IMAGE_ROOT [--gradcam DIR]"""
import shutil
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.image import imread
from sklearn.metrics import roc_curve, roc_auc_score

import argparse
ROOT = Path(__file__).resolve().parents[1]; PROJ = ROOT.parent
ap = argparse.ArgumentParser(); ap.add_argument('--data', default=ROOT/'veri'); ap.add_argument('--tables', default=ROOT/'tablolar')
ap.add_argument('--figures', default=ROOT/'sekiller'); ap.add_argument('--images', default=PROJ/'01_GIRDILER'/'goruntuler_162')
ap.add_argument('--gradcam', default=None, help='optional folder with grad_cam_ornek1.png and grad_cam_ornek2_new.png')
args = ap.parse_args(); D, T, F, IMG_DIR = Path(args.data), Path(args.tables), Path(args.figures), Path(args.images); F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
MM = 1/25.4; W2 = 174*MM; W1 = 84*MM
COL = {'model': '#000000', 'specialist': '#0072B2', 'general_dentist': '#E69F00', 'student': '#009E73'}
LAB = {'model': 'Model', 'specialist': 'Specialists', 'general_dentist': 'General dentists', 'student': 'Students'}
GROUPS = ['specialist', 'general_dentist', 'student']
def save(fig, name): fig.savefig(F/f'{name}.pdf', bbox_inches='tight'); fig.savefig(F/f'{name}.png', bbox_inches='tight'); plt.close(fig)

img = pd.read_csv(D/'images.csv'); ev = img[img.reader_evaluated].sort_values('item')
resp = pd.read_csv(D/'responses_long.csv'); part = pd.read_csv(D/'participants.csv')
ind = pd.read_csv(T/'T_readers_individual.csv'); mp = pd.read_csv(T/'T_model_performance.csv')

# Fig. 1  example image per ICDAS class (evaluation set; unmasked where available)
fig, ax = plt.subplots(1, 7, figsize=(W2, W2/7*1.05))
for k in range(7):
    c = ev[ev.true_icdas == k].sort_values(['text_label_masked', 'item']).iloc[0]
    ax[k].imshow(imread(IMG_DIR/f'icdas{k}'/c.image)); ax[k].set_title(f'ICDAS {k}', fontsize=8); ax[k].axis('off')
save(fig, 'Fig1_examples')

# Fig. 2  row-normalized confusion matrices (127 evaluation images)
fig, ax = plt.subplots(1, 4, figsize=(W2, W2/4*1.08))
for a, nm in zip(ax, ['model'] + GROUPS):
    cm = pd.read_csv(T/f'CM_{nm}.csv', index_col=0).values; p = cm/cm.sum(1, keepdims=True)
    a.imshow(p, cmap='Blues', vmin=0, vmax=1)
    for i in range(7):
        for j in range(7):
            if p[i, j] >= 0.005: a.text(j, i, f'{100*p[i, j]:.0f}', ha='center', va='center', fontsize=5.5, color='white' if p[i, j] > 0.55 else 'black')
    a.set_xticks(range(7)); a.set_yticks(range(7)); a.set_title(LAB[nm] + (' (CV)' if nm == 'model' else ' (pooled)'), fontsize=8)
    a.set_xlabel('Predicted ICDAS'); a.set_ylabel('Reference ICDAS' if nm == 'model' else '')
    a.spines[:].set_visible(True)
save(fig, 'Fig2_confusion')

# Fig. 3  accuracy per reader (95% CI) with model, all items and unmasked items
y = ev.true_icdas.values; m = ev.cv_pred.values; msk = ev.text_label_masked.values
R = resp.pivot(index='participant', columns='item', values='reader_icdas')[ev.item]
grp = part.set_index('participant').group
fig, ax = plt.subplots(1, 2, figsize=(W2, 62*MM), sharey=True)
for a, sel, title in [(ax[0], np.ones(len(y), bool), f'All evaluation images (n={len(y)})'), (ax[1], ~msk, f'Images without masked text labels (n={(~msk).sum()})')]:
    x = 0
    for g in GROUPS:
        ps = [p for p in R.index if grp[p] == g]
        for p in ps:
            v = (R.loc[p].values[sel] == y[sel]).mean(); a.plot(x, v, 'o', ms=4, color=COL[g], label=LAB[g] if p == ps[0] else None)
            if sel.all():
                lo, hi = map(float, ind.set_index('participant').loc[p, 'accuracy'].split('(')[1].rstrip(')').split('-'))
                a.vlines(x, lo, hi, color=COL[g], lw=0.8)
            x += 1
        x += 0.6
    ma = (m[sel] == y[sel]).mean(); a.axhline(ma, color='k', lw=1, ls='--', label=f'Model ({ma:.3f})')
    if sel.all():
        lo, hi = map(float, mp.iloc[1]['accuracy'].split('(')[1].rstrip(')').split('-')); a.axhspan(lo, hi, color='0.85', zorder=0)
    a.set_xticks([]); a.set_title(title, fontsize=8); a.set_ylim(0.4, 1.0)
ax[0].set_ylabel('Accuracy'); ax[0].legend(frameon=False, fontsize=7, loc='lower left'); ax[1].legend(frameon=False, fontsize=7, loc='lower left')
save(fig, 'Fig3_reader_accuracy')

# Fig. 4  per-class sensitivity
pc = pd.read_csv(T/'T_per_class.csv')
fig, a = plt.subplots(figsize=(W2, 55*MM)); wdt = 0.2
for j, r in enumerate(['model'] + GROUPS):
    d = pc[pc.rater == r]; a.bar(np.arange(7)+(j-1.5)*wdt, d.sensitivity, wdt, color=COL[r], label=LAB[r])
a.set_xticks(range(7)); a.set_xticklabels([f'ICDAS {k}' for k in range(7)]); a.set_ylabel('Sensitivity'); a.set_ylim(0, 1.05)
a.legend(frameon=False, ncol=4, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, 1.12))
save(fig, 'Fig4_per_class_sensitivity')

# Fig. 5  ROC curves (cross-validated out-of-fold probabilities, all 162 images)
fig, a = plt.subplots(figsize=(W1, W1))
cols = plt.cm.viridis(np.linspace(0, 0.9, 7))
for k in range(7):
    fpr, tpr, _ = roc_curve(img.true_icdas == k, img[f'cv_p{k}']); a.plot(fpr, tpr, color=cols[k], lw=1, label=f'ICDAS {k} (AUC {roc_auc_score(img.true_icdas == k, img[f"cv_p{k}"]):.3f})')
a.plot([0, 1], [0, 1], color='0.6', lw=0.6, ls=':'); a.set_xlabel('1 - specificity'); a.set_ylabel('Sensitivity'); a.legend(frameon=False, fontsize=6, loc='lower right')
save(fig, 'Fig5_roc_cv')



# Fig. (manuscript 1)  study flow diagram (images and readers); boxes are sized from the rendered text so that no text overflows
from matplotlib.patches import FancyBboxPatch
fig, a = plt.subplots(figsize=(W2, 135*MM)); a.set_xlim(0, 100); a.set_ylim(0, 100); a.axis('off')
R_ = fig.canvas.get_renderer(); FS = 6.0; PX, PY = 1.6, 1.3
def measure(txt, fs=FS):
    t = a.text(0, 0, txt, fontsize=fs, linespacing=1.3, ha='center', va='center'); bb = t.get_window_extent(R_).transformed(a.transData.inverted()); t.remove()
    return bb.width + 2*PX, bb.height + 2*PY
def tbox(cx, top, txt, w=None, fc='white', ec='0.35', fs=FS, bold=False):
    tw, th = measure(txt, fs); w = max(w or 0, tw); y0 = top - th
    a.add_patch(FancyBboxPatch((cx-w/2, y0), w, th, boxstyle='round,pad=0,rounding_size=0.8', fc=fc, ec=ec, lw=0.7, zorder=2))
    a.text(cx, y0+th/2, txt, fontsize=fs, linespacing=1.3, ha='center', va='center', zorder=3, fontweight='bold' if bold else 'normal')
    return dict(x0=cx-w/2, x1=cx+w/2, y0=y0, y1=top, cx=cx)
def arrow(x0, y0, x1, y1): a.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', lw=0.7, color='0.3', shrinkA=0, shrinkB=0))
def column(cx, w, items, scx, sw, top):
    """items: list of (main_text, side_text_or_None, style); returns list of main boxes"""
    boxes = []; y = top
    for txt, side, sty in items:
        bx = tbox(cx, y, txt, w=w, **sty)
        if boxes: arrow(cx, boxes[-1]['y0'], cx, bx['y1'])
        boxes.append(bx); y = bx['y0']
        if side:
            sh = measure(side, 5.6)[1]; gap = max(6.0, sh + 3.0); sy = y - gap/2 + sh/2
            sb = tbox(scx, sy, side, w=sw, fc='#F4F4F4', fs=5.6); a.plot([cx, sb['x0']], [y - gap/2]*2, color='0.3', lw=0.7)
            y -= gap
        else:
            y -= 5.0
    return boxes, y
ev_n = int(img.reader_evaluated.sum()); s1n = int((img.reader_section == 'session1').sum()); s2n = int((img.reader_section == 'session2').sum())
masked_n = int(img.text_label_masked.sum()); regen_n = int(img.regenerated_oct2026.sum())
BLUE = dict(fc='#EEF3F8', ec='#0072B2'); W_ = {}
a.text(19, 99, 'Images', ha='center', va='top', fontsize=7.5, fontweight='bold'); a.text(66.5, 99, 'Readers', ha='center', va='top', fontsize=7.5, fontweight='bold')
img_boxes, yi = column(19, 30, [
    ('168 artificial primary tooth\nspecimens (24 per ICDAS category);\none occlusal photograph each', None, {}),
    ('168 images generated with ChatGPT\n(one session per photograph;\nfirst output kept)', 'Excluded: 6 images\n(3 pairs of identical\noutputs)', {}),
    (f'{len(img)} images in the final dataset\nICDAS 0, 5, 6: 22 each; ICDAS 1-4: 24 each\n{regen_n} ICDAS 3 images regenerated\n{masked_n} images with masked text labels', None, BLUE)], 39.5, 17, 95)
rd_boxes, yr = column(66.5, 30, [
    ('43 individuals completed the\nproficiency test (26 students,\n9 general dentists, 8 specialists)', '26 below the pass\nmark (13 of 21)', {}),
    ('17 passed', '2 not enrolled\n(group complete)', {}),
    ('15 readers enrolled:\n5 specialists, 5 general dentists,\n5 final-year students', '3 repeated session 1\non the final form\n(outdated form\nversion)', {}),
    (f'15 readers x {ev_n} evaluation images\nanalyzed (no missing classifications)', None, dict(fc='#E8F5EF', ec='#009E73'))], 90, 17, 95)
top2 = img_boxes[-1]['y0'] - 6
mb = tbox(10, top2, f'Model: stratified\nfive-fold cross-\nvalidation on all {len(img)}\nimages (out-of-fold\npredictions)', w=18, **BLUE)
sb = tbox(31, top2, f'Reader study sets:\ntraining 14,\nproficiency 21,\nevaluation {ev_n}\n(session 1: {s1n};\nsession 2: {s2n})', w=20, **BLUE)
a.plot([19, 19], [img_boxes[-1]['y0'], img_boxes[-1]['y0']-3], color='0.3', lw=0.7); a.plot([10, 31], [img_boxes[-1]['y0']-3]*2, color='0.3', lw=0.7)
arrow(10, img_boxes[-1]['y0']-3, 10, mb['y1']); arrow(31, img_boxes[-1]['y0']-3, 31, sb['y1'])
low = min(mb['y0'], sb['y0'], rd_boxes[-1]['y0']) - 8
fb = tbox(50, low, f'Comparison on the {ev_n} evaluation images:\nmodel (out-of-fold predictions) versus 15 readers', w=56, fc='#FFF4E5', ec='#E69F00', fs=6.4)
arrow(10, mb['y0'], 28, fb['y1']); arrow(31, sb['y0'], 40, fb['y1'])
arrow(66.5, rd_boxes[-1]['y0'], 62, fb['y1'])
assert fb['y0'] > 0, 'flow diagram does not fit; increase figure height'
save(fig, 'Fig_flow')

# Fig. S3  network architecture (schematic; layer sizes from the model code)
from matplotlib.patches import FancyBboxPatch
fig, a = plt.subplots(figsize=(W2, 62*MM)); a.set_xlim(0, 100); a.set_ylim(0, 40); a.axis('off')
def box(x, y, w, h, txt, fc='#EEF3F8', ec='#0072B2', fs=6):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4', fc=fc, ec=ec, lw=0.8)); a.text(x+w/2, y+h/2, txt, ha='center', va='center', fontsize=fs, linespacing=1.3)
def arr(x0, y0, x1, y1): a.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', lw=0.8, color='0.3'))
Y1, Y2, H = 25, 4, 10
box(1, Y1, 14, H, 'Input image\n224 x 224 x 3\nImageNet\nnormalization', fc='white', ec='0.4')
box(19, Y1, 19, H, 'DenseNet121\nfeature extractor\n(ImageNet-pretrained,\nfine-tuned)')
box(42, Y1, 34, H, 'Channel attention (CBAM-type)\nAvgPool and MaxPool, shared MLP\n(1x1 conv 1024-512-1024, ReLU), sum,\nsigmoid, channel re-weighting', fc='#FFF4E5', ec='#E69F00')
box(80, Y1, 19, H, 'ReLU and global\naverage pooling\n(1024 features)')
for x0, x1 in [(15.6, 18.4), (38.6, 41.4), (76.6, 79.4)]: arr(x0, Y1+H/2, x1, Y1+H/2)
a.text(40, Y1+H+2.2, '1024 x 7 x 7', fontsize=5.5, ha='center', color='0.35'); a.text(78, Y1+H+2.2, '1024 x 7 x 7', fontsize=5.5, ha='center', color='0.35')
box(6, Y2, 19, H, 'Fully connected\n1024 -> 512\nPReLU, dropout 0.2', fc='#E8F5EF', ec='#009E73')
box(30, Y2, 19, H, 'Fully connected\n512 -> 64\nPReLU, dropout 0.2', fc='#E8F5EF', ec='#009E73')
box(54, Y2, 19, H, 'Fully connected\n64 -> 7\nclass scores', fc='#E8F5EF', ec='#009E73')
box(78, Y2, 19, H, 'Softmax\nICDAS 0-6\nprobabilities', fc='white', ec='0.4')
for x0, x1 in [(25.6, 29.4), (49.6, 53.4), (73.6, 77.4)]: arr(x0, Y2+H/2, x1, Y2+H/2)
a.plot([89.5, 89.5, 15.5, 15.5], [Y1-0.6, 19.5, 19.5, 18.0], color='0.3', lw=0.8); arr(15.5, 18.2, 15.5, Y2+H+0.6)
save(fig, 'FigS3_architecture')

# Fig. 6  Grad-CAM panels produced by the model code (copied unchanged)
if args.gradcam:
    shutil.copy(Path(args.gradcam)/'grad_cam_ornek1.png', F/'Fig6a_gradcam_correct.png')
    shutil.copy(Path(args.gradcam)/'grad_cam_ornek2_new.png', F/'Fig6b_gradcam_incorrect.png')

# Fig. 4 (manuscript)  Grad-CAM composite with English labels, cropped from the hold-out notebook outputs (Turkish titles removed)
if args.gradcam:
    from scipy import ndimage
    def panels(path):
        a_ = imread(path)[..., :3]; dark = a_.mean(2) < 0.9
        lab, k = ndimage.label(ndimage.binary_opening(dark, iterations=3)); objs = ndimage.find_objects(lab)
        boxes = [o for o in objs if (o[0].stop-o[0].start) > 500 and (o[1].stop-o[1].start) > 500]
        boxes = sorted(boxes, key=lambda o: (round(o[0].start/300), o[1].start)); assert len(boxes) == 7, len(boxes)
        return [a_[b] for b in boxes]
    corr = panels(Path(args.gradcam)/'grad_cam_ornek1.png'); wrong = panels(Path(args.gradcam)/'grad_cam_ornek2_new.png')
    # panel identities as printed in the notebook outputs; checked against the hold-out predictions in images.csv
    c_files = ['3-MU-0.png', '1-PA-1.png', '4-PA-2.png', '5-MU-3.png', '4-MA-4.png', '1-MA-5.png', '5-MA-6.png']
    w_files = ['5-PU-0.png', '5-PA-1.png', '4-MA-2.png', '3-MU-3.png', '2-PA-4.png', '4-PU-5.png', '1-MA-6.png']
    st = img.set_index('image')
    assert all(st.loc[f, 'std_test'] and st.loc[f, 'std_pred'] == st.loc[f, 'true_icdas'] for f in c_files)
    assert all(st.loc[f, 'std_test'] and st.loc[f, 'std_pred'] != st.loc[f, 'true_icdas'] for f in w_files)
    fig, ax = plt.subplots(2, 7, figsize=(W2, W2*2/7*1.12))
    for k in range(7):
        ax[0, k].imshow(corr[k]); ax[0, k].set_title(f'ICDAS {k}', fontsize=7)
        r = st.loc[w_files[k]]; ax[1, k].imshow(wrong[k]); ax[1, k].set_title(f'Ref. {int(r.true_icdas)}, pred. {int(r.std_pred)}', fontsize=7)
        ax[0, k].axis('off'); ax[1, k].axis('off')
    fig.text(0.003, 0.93, 'a', fontweight='bold', fontsize=9); fig.text(0.003, 0.46, 'b', fontweight='bold', fontsize=9)
    plt.subplots_adjust(wspace=0.04, hspace=0.18); save(fig, 'Fig_gradcam_composite')
print(sorted(p.name for p in F.iterdir()))
