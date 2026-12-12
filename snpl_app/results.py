"""Results: sorting piles, confusion matrix (when labels exist), and the download zip.

The model's three folders are shown to staff as:
    non_empty -> "Bird"     check -> "Unsure"     empty -> "Empty"
"Predicted bird" means Bird or Unsure, as in notebooks 09-11.
"""
from __future__ import annotations

import io
import math
import os
import zipfile

import numpy as np
import pandas as pd

PILES = {'non_empty': 'Bird', 'check': 'Unsure', 'empty': 'Empty'}
PILE_FOLDERS = {'Bird': '1_bird', 'Unsure': '2_unsure_please_check', 'Empty': '3_empty'}
GROUPS = ['TP', 'TN', 'FP', 'FN']
GROUP_NAMES = {
    'TP': 'Birds found',
    'TN': 'Correctly empty',
    'FP': 'False alarms',
    'FN': 'Missed birds',
}
GROUP_MEANING = {
    'TP': 'has a bird, and the model flagged it',
    'TN': 'is empty, and the model said empty',
    'FP': 'is empty, but the model flagged it',
    'FN': 'has a bird, but the model said empty',
}


def add_outcomes(df, training_md5=None):
    """Pile, accuracy group (TP/TN/FP/FN) and whether the model was trained on the file."""
    df = df.copy()
    md5s = training_md5 or set()
    df['seen_in_training'] = df['md5'].isin(md5s) if 'md5' in df.columns else False
    df['pile'] = df['folder'].map(PILES).fillna('')
    df.loc[df['error'] != '', 'pile'] = 'Could not read'
    labeled = df['truth'].notna() & (df['error'] == '')
    flagged = df['folder'].isin(['check', 'non_empty'])
    truth = df['truth'].fillna(-1).astype(int)
    df['group'] = ''
    df.loc[labeled & (truth == 1) & flagged, 'group'] = 'TP'
    df.loc[labeled & (truth == 1) & ~flagged, 'group'] = 'FN'
    df.loc[labeled & (truth == 0) & flagged, 'group'] = 'FP'
    df.loc[labeled & (truth == 0) & ~flagged, 'group'] = 'TN'
    df['true_label'] = np.where(truth == 1, 'bird', np.where(truth == 0, 'empty', ''))
    return df


def confusion(df):
    """2 x 2 counts: rows actual (empty, bird), columns predicted (empty, bird)."""
    g = df['group'].value_counts()
    return np.array([[g.get('TN', 0), g.get('FP', 0)], [g.get('FN', 0), g.get('TP', 0)]], dtype=int)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def counts_of(groups):
    """(tp, fn, tn, fp) from a Series of accuracy groups."""
    g = groups.value_counts()
    return int(g.get('TP', 0)), int(g.get('FN', 0)), int(g.get('TN', 0)), int(g.get('FP', 0))


def summary_sentences(cm):
    """Plain-language accuracy lines."""
    (tn, fp), (fn, tp) = cm
    out = []
    if tp + fn:
        out.append(('Birds found', tp, tp + fn, 'of the photos/videos that really have a bird were flagged by the model.'))
    if tn + fp:
        out.append(('Empties cleared', tn, tn + fp, 'of the empty photos/videos were correctly put in Empty.'))
    if tp + fp:
        out.append(('Flags that were right', tp, tp + fp, 'of everything the model flagged really had a bird.'))
    return out


def metrics_table(cm):
    (tn, fp), (fn, tp) = cm
    rows = []
    for name, k, n in (('Recall (birds found)', tp, tp + fn), ('Specificity (empties cleared)', tn, tn + fp),
                       ('Precision (flags that were right)', tp, tp + fp), ('Accuracy', tp + tn, tp + tn + fp + fn)):
        lo, hi = wilson(k, n)
        rows.append({'measure': name, 'value': f'{k}/{n} = {k / n:.1%}' if n else 'n/a',
                     '95% range': f'{lo:.0%} – {hi:.0%}' if n else ''})
    return pd.DataFrame(rows)


def confusion_figure(cm):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    share = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    names = [['Correctly empty\n(TN)', 'False alarms\n(FP)'], ['Missed birds\n(FN)', 'Birds found\n(TP)']]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.imshow(share, cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{names[i][j]}\n{cm[i, j]}  ({share[i, j]:.0%})', ha='center', va='center',
                    fontsize=12, color='white' if share[i, j] > 0.5 else 'black')
    ax.set_xticks([0, 1], ['Empty', 'Bird or Unsure'])
    ax.set_yticks([0, 1], ['Empty', 'Bird'])
    ax.set_xlabel('What the model said')
    ax.set_ylabel('The real answer')
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------------
def _unique(name, used):
    base, ext = os.path.splitext(name)
    out, i = name, 2
    while out.lower() in used:
        out, i = f'{base}_{i}{ext}', i + 1
    used.add(out.lower())
    return out


def build_zip(df, include_empty=True, top='sorted_photos'):
    """Zip bytes: the photos sorted into Bird / Unsure / Empty, and when labels exist also into
    TP / TN / FP / FN, plus results.csv. Photos are stored, not recompressed (JPEGs are already compressed)."""
    buf = io.BytesIO()
    used = {}
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        z.writestr(f'{top}/results.csv', results_csv(df))
        for _, r in df[df['error'] == ''].iterrows():
            if r['pile'] == 'Empty' and not include_empty:
                continue
            folder = f"{top}/{PILE_FOLDERS[r['pile']]}"
            name = _unique(r['name'], used.setdefault(folder, set()))
            z.write(r['path'], f'{folder}/{name}')
            if r['group']:
                gfolder = f"{top}/accuracy_check/{r['group']}"
                z.write(r['path'], f"{gfolder}/{_unique(r['name'], used.setdefault(gfolder, set()))}")
        z.writestr(f'{top}/README.txt', ZIP_README)
    return buf.getvalue()


ZIP_README = """Snowy Plover photo sorter results

1_bird                  the model is confident there is a bird
2_unsure_please_check   the model thinks there may be a bird: please look at these
3_empty                 the model found no bird
accuracy_check/         only when your photos already had true labels:
    TP  has a bird, and the model flagged it (birds found)
    TN  is empty, and the model said empty (correctly empty)
    FP  is empty, but the model flagged it (false alarm)
    FN  has a bird, but the model said empty (missed bird)
results.csv             one row per file with the model's score and pile
"""


def results_csv(df):
    cols = ['rel', 'media', 'pile', 'score', 'zoom', 'frames', 'best_frame_sec', 'true_label', 'group',
            'seen_in_training', 'error'] + (['box_link'] if 'box_link' in df.columns else [])
    df = df.assign(seen_in_training=df['seen_in_training'] if 'seen_in_training' in df.columns else False)
    out = df[cols].rename(columns={'rel': 'file', 'pile': 'model_says', 'score': 'bird_score',
                                   'zoom': 'zoom_score', 'best_frame_sec': 'video_second_used',
                                   'group': 'accuracy_group'})
    return out.to_csv(index=False).encode()
