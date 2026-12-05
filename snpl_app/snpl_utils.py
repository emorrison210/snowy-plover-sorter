"""Shared code for the Snowy Plover empty/non-empty classifier (CMPT 401, Fall 2026).

Both notebooks import this file, so training and sorting load, crop and resize
images in exactly the same way. Keep it in the same Drive folder as the notebooks.
"""
import hashlib
import json
import math
import os
import re
import shutil
import time
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

# ----------------------------------------------------------------------------
# Folders
# ----------------------------------------------------------------------------
PROJECT_DIR = '/content/drive/MyDrive/SNPL_26FA'
LABELED_DIR = os.path.join(PROJECT_DIR, 'images')        # Liang's labeled set: read only
WORK_DIR = os.path.join(PROJECT_DIR, 'Revised Code')
NEW_IMAGES_DIR = os.path.join(WORK_DIR, 'images')        # new deployments to sort, e.g. images/LC_40
MODELS_DIR = os.path.join(WORK_DIR, 'models')            # one subfolder per training run
OUTPUTS_DIR = os.path.join(WORK_DIR, 'outputs')          # sorted copies, e.g. outputs/LC_40/empty
LOCAL_DIR = '/content/local'                             # fast Colab disk, wiped every session

CLASS_NAMES = ['empty', 'non_empty']                     # label 0, label 1
OUTPUT_FOLDERS = ['empty', 'check', 'non_empty']         # sorted output: confident empty / unsure / bird
IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.ppm', '.tif', '.tiff')
VIDEO_EXTS = ('.mp4', '.mov', '.avi', '.mpg', '.mpeg', '.webm')
PRETRAINED_WEIGHTS = 'imagenet'

FRAME_RE = re.compile(r'(RCNX\d+)_frame_\d+', re.IGNORECASE)   # Julian's video frames
STILL_RE = re.compile(r'^RCNX(\d+)\.[a-z]+$', re.IGNORECASE)    # camera photos, e.g. RCNX0391.JPG


# ----------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------
def list_files(folder, exts):
    """Sorted names of files in folder whose extension is in exts (case-insensitive)."""
    return sorted(f for f in os.listdir(folder)
                  if f.lower().endswith(exts) and not f.startswith('.')
                  and os.path.isfile(os.path.join(folder, f)))


def copy_if_needed(src, dst):
    """Copy src to dst unless dst already exists with the same size. Returns True if it copied."""
    if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + '.part'
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)          # only a complete copy ever gets the real name
    return True


def copy_files(pairs, what='files', every=200):
    """Copy a list of (src, dst) pairs with copy_if_needed, printing progress."""
    copied = 0
    for i, (src, dst) in enumerate(pairs, 1):
        copied += copy_if_needed(src, dst)
        if i % every == 0:
            print(f'  {what}: {i}/{len(pairs)}')
    print(f'{what}: {len(pairs)} files ready locally ({copied} copied this time)')
    return copied


def file_md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def exif_datetime(path):
    """Capture time from the photo's EXIF data, or None if it has none."""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            value = exif.get_ifd(0x8769).get(0x9003) or exif.get(0x0132)
        if value:
            return datetime.strptime(str(value).strip('\x00 '), '%Y:%m:%d %H:%M:%S')
    except Exception:
        pass
    return None


# ----------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------
def _check_crop(crop_top, crop_bottom):
    if not (0 <= crop_top < 0.5 and 0 <= crop_bottom < 0.5 and crop_top + crop_bottom < 0.5):
        raise ValueError('crop_top and crop_bottom must be fractions >= 0 that add up to less than 0.5')


def enhance_contrast(arr, clip_limit=2.0, tiles=8):
    """Brighten dark areas and even out contrast (CLAHE on the lightness channel only).

    Colours are kept, black-and-white night photos stay black and white. Works on a
    uint8 RGB array and returns one of the same shape.
    """
    import cv2
    lab = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def prepare_image(img, size, crop_top=0.0, crop_bottom=0.0, enhance=False):
    """PIL image -> uint8 array of shape (H, W, 3).

    Crops crop_top / crop_bottom (fractions of the height) off the top and bottom,
    then shrinks the image to fit inside size=(H, W) without distorting it and pads
    the rest with black. enhance=True brightens and evens out contrast first
    (enhance_contrast), on the photo only, not the black padding.
    """
    _check_crop(crop_top, crop_bottom)
    target_h, target_w = size
    img = ImageOps.exif_transpose(img).convert('RGB')
    w, h = img.size
    top, bottom = int(round(h * crop_top)), h - int(round(h * crop_bottom))
    if top > 0 or bottom < h:
        img = img.crop((0, top, w, bottom))
    scale = min(target_w / img.width, target_h / img.height)
    new_w, new_h = max(1, round(img.width * scale)), max(1, round(img.height * scale))
    img = img.resize((new_w, new_h), Image.BILINEAR)
    if enhance:
        img = Image.fromarray(enhance_contrast(np.asarray(img, dtype=np.uint8)))
    canvas = Image.new('RGB', (target_w, target_h))
    canvas.paste(img, ((target_w - new_w) // 2, (target_h - new_h) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def load_image(path, size, crop_top=0.0, crop_bottom=0.0, enhance=False):
    """Open an image file and run prepare_image on it."""
    with Image.open(path) as img:
        if img.format == 'JPEG':
            img.draft('RGB', (size[1] * 2, size[0] * 2))   # fast decode of big JPEGs, still >= 2x target
        return prepare_image(img, size, crop_top, crop_bottom, enhance)


def load_arrays(paths, size, crop_top=0.0, crop_bottom=0.0, every=200, enhance=False):
    """Load many images. Returns (array of shape (N_ok, H, W, 3), list of (index, error) for failures)."""
    arrays, ok, failed = [], [], []
    for i, p in enumerate(paths):
        try:
            arrays.append(load_image(p, size, crop_top, crop_bottom, enhance))
            ok.append(i)
        except Exception as e:
            failed.append((i, f'{type(e).__name__}: {e}'))
        if (i + 1) % every == 0:
            print(f'  loaded {i + 1}/{len(paths)}')
    X = np.stack(arrays) if arrays else np.zeros((0, size[0], size[1], 3), np.uint8)
    return X, ok, failed


def is_grayscale(arr, tol=3.0):
    """True for black-and-white frames (night infrared). Ignores black padding."""
    a = arr.astype(np.int16)
    mask = a.max(axis=-1) > 10
    if mask.sum() < 100:
        return True
    diff = np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2])
    return bool(diff[mask].mean() < tol)


def video_frames(path, every_sec=1.0, max_frames=120):
    """Read one frame every `every_sec` seconds. Returns a list of (seconds, PIL image)."""
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError('could not open video')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    step = max(1, int(round(fps * every_sec)))
    frames, i = [], 0
    try:
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                frames.append((i / fps, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
            i += 1
    finally:
        cap.release()
    return frames


# ----------------------------------------------------------------------------
# Labeled data: index, duplicates, groups, split
# ----------------------------------------------------------------------------
def index_labeled_images(labeled_dir=LABELED_DIR, local_root=os.path.join(LOCAL_DIR, 'labeled')):
    """One row per labeled image, with its Drive path and a local copy path."""
    rows = []
    for label, cls in enumerate(CLASS_NAMES):
        folder = os.path.join(labeled_dir, cls)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f'Missing folder: {folder}')
        for name in list_files(folder, IMAGE_EXTS):
            rows.append({'name': name, 'class_name': cls, 'label': label,
                         'drive_path': os.path.join(folder, name),
                         'local_path': os.path.join(local_root, cls, name)})
    df = pd.DataFrame(rows)
    if df.empty or df['label'].nunique() < 2:
        raise RuntimeError(f'Need images in both {CLASS_NAMES} folders under {labeled_dir}')
    df['source'] = np.where(df['name'].str.contains('_frame_', case=False), 'video_frame', 'still')
    return df


def drop_duplicates(df):
    """Find byte-identical files.

    Copies inside one class: keep the first. A file whose bytes appear in BOTH classes
    has contradictory labels, so every copy of it is dropped.
    Returns (kept, conflicting rows, extra copies removed).
    """
    df = df.copy()
    df['md5'] = [file_md5(p) for p in df['local_path']]
    n_labels = df.groupby('md5')['label'].nunique()
    bad = set(n_labels[n_labels > 1].index)
    conflicts = df[df['md5'].isin(bad)]
    kept = df[~df['md5'].isin(bad)]
    extra = kept[kept.duplicated('md5', keep='first')]
    kept = kept.drop_duplicates('md5', keep='first').reset_index(drop=True)
    return kept, conflicts, extra


def assign_groups(df, burst_gap_sec=30):
    """Group near-identical images so a group never straddles train/val/test.

    1. Frames cut from the same video are one group.
    2. A video RCNX####'s frames join the 3 photos numbered just before it
       (the camera takes 3 photos and then a video on each trigger).
    3. Photos whose EXIF capture times are within burst_gap_sec of each other join.
    Returns an integer group id per row.
    """
    n = len(df)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    names = df['name'].tolist()
    by_video, by_number = {}, {}
    for i, name in enumerate(names):
        m = FRAME_RE.search(name)
        if m:
            by_video.setdefault(m.group(1).upper(), []).append(i)
        m = STILL_RE.match(name)
        if m:
            by_number.setdefault(int(m.group(1)), []).append(i)
    for vid, idx in by_video.items():
        for j in idx[1:]:
            union(idx[0], j)
        num = int(vid[4:])
        for k in range(num - 3, num):
            for j in by_number.get(k, []):
                union(idx[0], j)
    if 'exif_time' in df.columns:
        times = df['exif_time'].tolist()
        timed = sorted((pd.Timestamp(t), i) for i, t in enumerate(times) if pd.notna(t))
        for (t1, i1), (t2, i2) in zip(timed, timed[1:]):
            if (t2 - t1).total_seconds() <= burst_gap_sec:
                union(i1, i2)
    return pd.factorize(pd.Series([find(i) for i in range(n)]))[0]


def split_by_group(df, test_frac=0.2, val_frac=0.2, seed=42):
    """Stratified train/val/test split that keeps every group in one split."""
    from sklearn.model_selection import StratifiedGroupKFold
    df = df.reset_index(drop=True).copy()
    outer = StratifiedGroupKFold(n_splits=int(round(1 / test_frac)), shuffle=True, random_state=seed)
    trainval, test = next(outer.split(df, df['label'], df['group']))
    rest = df.iloc[trainval]
    inner = StratifiedGroupKFold(n_splits=int(round((1 - test_frac) / val_frac)), shuffle=True, random_state=seed)
    tr, va = next(inner.split(rest, rest['label'], rest['group']))
    df['split'] = 'train'
    df.loc[trainval[va], 'split'] = 'val'
    df.loc[test, 'split'] = 'test'
    assert df.groupby('group')['split'].nunique().max() == 1, 'a group ended up in two splits'
    return df


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def set_precision(mixed):
    import keras
    keras.mixed_precision.set_global_policy('mixed_float16' if mixed else 'float32')


def class_weights(y):
    """Balanced class weights, like Julian's compute_class_weight('balanced')."""
    y = np.asarray(y).astype(int)
    counts = np.bincount(y, minlength=2)
    if (counts == 0).any():
        raise ValueError(f'training data has a class with no images: {counts}')
    return {c: float(len(y) / (2 * counts[c])) for c in (0, 1)}


def build_model(img_size, dropout=0.3, weights='default'):
    """EfficientNetV2-S pretrained on ImageNet + one sigmoid output (probability of a bird).

    Takes raw RGB pixels 0-255; EfficientNetV2 does its own scaling inside.
    """
    import keras
    if weights == 'default':
        weights = PRETRAINED_WEIGHTS
    h, w = img_size
    inputs = keras.Input(shape=(h, w, 3), name='image')
    base = keras.applications.EfficientNetV2S(include_top=False, weights=weights,
                                              input_shape=(h, w, 3), include_preprocessing=True)
    x = base(inputs, training=False)   # BatchNorm stays in inference mode, even while fine-tuning
    x = keras.layers.GlobalAveragePooling2D(name='pool')(x)
    x = keras.layers.Dropout(dropout, name='dropout')(x)
    outputs = keras.layers.Dense(1, activation='sigmoid', dtype='float32', name='bird_prob')(x)
    return keras.Model(inputs, outputs, name='plover_effnetv2s'), base


def _augment_layers(seed):
    import keras
    return [
        keras.layers.RandomFlip('horizontal', seed=seed),
        keras.layers.RandomTranslation(0.05, 0.05, fill_mode='constant', seed=seed),
        keras.layers.RandomZoom((-0.15, 0.05), fill_mode='constant', seed=seed),
        keras.layers.RandomBrightness(0.15, value_range=(0, 255), seed=seed),
        keras.layers.RandomContrast(0.15, seed=seed),
    ]


def make_dataset(X, y, batch_size, training, seed=42):
    """tf.data pipeline over an in-memory uint8 array. Augments only when training=True."""
    import tensorflow as tf
    n, h, w = X.shape[0], X.shape[1], X.shape[2]
    y = np.asarray(y, dtype='float32').reshape(-1, 1)
    ds = tf.data.Dataset.from_tensor_slices((np.arange(n), y))
    if training:
        ds = ds.shuffle(n, seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    layers = _augment_layers(seed) if training else []

    def load(idx, labels):
        imgs = tf.numpy_function(lambda i: X[i], [idx], tf.uint8)
        imgs = tf.cast(tf.ensure_shape(imgs, [None, h, w, 3]), tf.float32)
        for layer in layers:
            imgs = layer(imgs, training=True)
        return imgs, labels

    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def _history_df(*histories):
    frames, offset = [], 0
    for stage, h in enumerate(histories, 1):
        d = pd.DataFrame(h.history)
        d.insert(0, 'stage', stage)
        d.insert(0, 'epoch', np.arange(offset + 1, offset + 1 + len(d)))
        offset += len(d)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def train_improved(X_tr, y_tr, X_va, y_va, img_size, batch_size=8, head_epochs=5,
                   finetune_epochs=25, head_lr=1e-3, finetune_lr=3e-5, patience=6,
                   seed=42, mixed_precision=True, weights='default', verbose=1):
    """Two-stage transfer learning. Returns a float32 copy of the best model and the history.

    Stage 1 trains only the new output layer with the pretrained network frozen.
    Stage 2 unfreezes everything and fine-tunes with a small, decaying learning rate,
    keeping the epoch with the best validation PR-AUC.
    """
    import keras
    keras.utils.set_random_seed(seed)
    set_precision(mixed_precision)
    model, base = build_model(img_size, weights=weights)
    cw = class_weights(y_tr)
    train_ds = make_dataset(X_tr, y_tr, batch_size, training=True, seed=seed)
    val_ds = make_dataset(X_va, y_va, batch_size, training=False)

    def metrics():
        return [keras.metrics.AUC(curve='PR', name='pr_auc'),
                keras.metrics.Recall(name='recall'), keras.metrics.Precision(name='precision')]

    base.trainable = False
    model.compile(optimizer=keras.optimizers.AdamW(head_lr, weight_decay=1e-4),
                  loss='binary_crossentropy', metrics=metrics(), jit_compile=False)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=head_epochs, class_weight=cw,
                   shuffle=False, verbose=verbose)   # the dataset already shuffles

    base.trainable = True
    steps = math.ceil(len(X_tr) / batch_size) * finetune_epochs
    schedule = keras.optimizers.schedules.CosineDecay(finetune_lr, decay_steps=steps, alpha=0.05)
    model.compile(optimizer=keras.optimizers.AdamW(schedule, weight_decay=1e-4),
                  loss='binary_crossentropy', metrics=metrics(), jit_compile=False)
    stop = keras.callbacks.EarlyStopping(monitor='val_pr_auc', mode='max', patience=patience,
                                         restore_best_weights=True, verbose=1)
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=finetune_epochs, class_weight=cw,
                   callbacks=[stop], shuffle=False, verbose=verbose)

    # Plain float32 copy: same weights, loads and runs anywhere (GPU or CPU).
    set_precision(False)
    final, _ = build_model(img_size, weights=None)
    final.set_weights(model.get_weights())
    return final, _history_df(h1, h2)


def train_julian_baseline(df_train, epochs=20, seed=42, weights='default', verbose=1):
    """Julian's model and training settings, unchanged, trained on our training split.

    ResNet50, 224x224 squashed images scaled to 0-1, his augmentation, last 15
    layers unfrozen, Adam 1e-5, balanced class weights, 20 epochs.
    """
    import keras
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    if weights == 'default':
        weights = PRETRAINED_WEIGHTS
    keras.utils.set_random_seed(seed)
    set_precision(False)
    gen = ImageDataGenerator(rescale=1. / 255, brightness_range=[0.8, 1.2], horizontal_flip=True,
                             rotation_range=20, zoom_range=0.2, height_shift_range=20)
    flow = gen.flow_from_dataframe(df_train, x_col='local_path', y_col='class_name',
                                   target_size=(224, 224), class_mode='binary', classes=CLASS_NAMES,
                                   batch_size=32, shuffle=True, seed=seed)
    if flow.n != len(df_train):
        raise RuntimeError(f'baseline loader found {flow.n} of {len(df_train)} training images')
    base = keras.applications.ResNet50(weights=weights, include_top=False, input_shape=(224, 224, 3))
    base.trainable = True
    for layer in base.layers[:-15]:
        layer.trainable = False
    x = keras.layers.GlobalAveragePooling2D()(base.output)
    out = keras.layers.Dense(1, activation='sigmoid')(x)
    model = keras.Model(base.input, out, name='julian_resnet50')
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-5), loss='binary_crossentropy',
                  metrics=[keras.metrics.Recall(name='recall')])
    model.fit(flow, epochs=epochs, class_weight=class_weights(df_train['label']), verbose=verbose)
    return model


def predict_julian_baseline(model, paths):
    """Scores from the baseline, preprocessed exactly as Julian did but without augmentation."""
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    flow = ImageDataGenerator(rescale=1. / 255).flow_from_dataframe(
        pd.DataFrame({'path': list(paths)}), x_col='path', y_col=None, target_size=(224, 224),
        class_mode=None, batch_size=32, shuffle=False)
    if flow.n != len(paths):
        raise RuntimeError(f'baseline loader found {flow.n} of {len(paths)} images')
    return model.predict(flow, verbose=0).ravel().astype('float64')


def predict_arrays(model, X, batch_size=32, tta=True):
    """Bird probability for each image in X (uint8, N x H x W x 3).

    tta=True averages the score of the image and its mirror image.
    """
    if len(X) == 0:
        return np.zeros(0)
    n = len(X)
    pad = (-n) % batch_size            # pad to whole batches so the model is traced only once
    xf = X.astype('float32')
    if pad:
        xf = np.concatenate([xf, np.zeros((pad,) + xf.shape[1:], dtype='float32')])
    scores = model.predict(xf, batch_size=batch_size, verbose=0).ravel()[:n]
    if tta:
        flipped = np.ascontiguousarray(xf[:, :, ::-1, :])
        scores = (scores + model.predict(flipped, batch_size=batch_size, verbose=0).ravel()[:n]) / 2
    return scores.astype('float64')


# ----------------------------------------------------------------------------
# Thresholds and metrics
# ----------------------------------------------------------------------------
def threshold_for_recall(y_true, scores, recall_target=1.0):
    """Highest threshold that still flags at least recall_target of the birds.

    An image counts as non_empty when score >= threshold.
    """
    y_true, scores = np.asarray(y_true).astype(int), np.asarray(scores, dtype=float)
    pos = np.sort(scores[y_true == 1])
    if len(pos) == 0:
        raise ValueError('no bird images to set a threshold on')
    allowed_misses = min(int(math.floor((1 - recall_target) * len(pos) + 1e-9)), len(pos) - 1)
    return float(pos[allowed_misses])


def safety_cutoff(threshold, factor):
    """Lower a cutoff by a safety factor on the odds scale.

    factor=1 keeps it; factor=2 means a photo is still flagged if the model rates it
    half as likely to hold a bird (in odds) as the hardest bird it was tuned on.
    """
    if factor < 1:
        raise ValueError('the safety factor must be at least 1')
    p = min(max(float(threshold), 1e-12), 1 - 1e-12)
    odds = p / (1 - p) / factor
    return odds / (1 + odds)


def three_way(scores, empty_cut, bird_cut):
    """'empty' below empty_cut, 'non_empty' at or above bird_cut, 'check' in between."""
    s = np.asarray(scores, dtype=float)
    bird_cut = max(bird_cut, empty_cut)
    return np.where(s >= bird_cut, 'non_empty', np.where(s >= empty_cut, 'check', 'empty'))


def three_way_table(y_true, scores, empty_cut, bird_cut):
    """Rows: actual Empty / Bird. Columns: how many went to empty, check, non_empty."""
    labels = three_way(scores, empty_cut, bird_cut)
    actual = np.where(np.asarray(y_true).astype(int) == 1, 'Bird', 'Empty')
    t = pd.crosstab(pd.Series(actual, name='actual'), pd.Series(labels, name='sorted into'))
    return t.reindex(index=['Empty', 'Bird'], columns=OUTPUT_FOLDERS, fill_value=0)


def wilson_ci(k, n, z=1.96):
    """95% confidence interval for a proportion k/n."""
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def evaluate(y_true, scores, threshold):
    """Metrics at a threshold. 'empty_flagged_rate' is the false-positive problem:
    the share of empty images the model would send to non_empty."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    pred = (s >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    both = len(set(y)) == 2
    return {
        'threshold': float(threshold), 'n_images': int(len(y)), 'n_birds': tp + fn, 'n_empty': fp + tn,
        'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn,
        'recall': tp / (tp + fn) if tp + fn else float('nan'),
        'recall_ci95': wilson_ci(tp, tp + fn),
        'empty_flagged_rate': fp / (fp + tn) if fp + tn else float('nan'),
        'empty_flagged_ci95': wilson_ci(fp, fp + tn),
        'precision': tp / (tp + fp) if tp + fp else float('nan'),
        'images_removed_as_empty': (tn + fn) / len(y) if len(y) else float('nan'),
        'pr_auc': float(average_precision_score(y, s)) if both else float('nan'),
        'roc_auc': float(roc_auc_score(y, s)) if both else float('nan'),
    }


def metrics_table(results):
    """results: {model name: evaluate(...) dict} -> readable DataFrame."""
    rows = {}
    for name, m in results.items():
        rows[name] = {
            'threshold': f"{m['threshold']:.4f}",
            'birds caught (recall)': f"{m['tp']}/{m['n_birds']} = {m['recall']:.1%}  "
                                     f"(95% CI {m['recall_ci95'][0]:.0%}-{m['recall_ci95'][1]:.0%})",
            'empties flagged as bird': f"{m['fp']}/{m['n_empty']} = {m['empty_flagged_rate']:.1%}  "
                                       f"(95% CI {m['empty_flagged_ci95'][0]:.0%}-{m['empty_flagged_ci95'][1]:.0%})",
            'precision': f"{m['precision']:.1%}",
            'images removed as empty': f"{m['images_removed_as_empty']:.1%}",
            'PR-AUC': f"{m['pr_auc']:.3f}",
            'ROC-AUC': f"{m['roc_auc']:.3f}",
        }
    return pd.DataFrame(rows)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def save_json(obj, path):
    with open(path, 'w') as f:
        json.dump(to_jsonable(obj), f, indent=2)


# ----------------------------------------------------------------------------
# Saved runs
# ----------------------------------------------------------------------------
def find_run(models_dir=MODELS_DIR, run='latest'):
    """Folder of a saved training run. 'latest' = most recently saved complete run."""
    if run != 'latest':
        path = os.path.join(models_dir, run)
        if not os.path.isfile(os.path.join(path, 'config.json')):
            raise FileNotFoundError(f'No config.json in {path}')
        return path
    runs = [os.path.join(models_dir, d) for d in os.listdir(models_dir)] if os.path.isdir(models_dir) else []
    runs = [r for r in runs if os.path.isfile(os.path.join(r, 'config.json'))
            and os.path.isfile(os.path.join(r, 'model.keras'))]
    if not runs:
        raise FileNotFoundError(f'No trained model in {models_dir}. Run 01_train_and_evaluate.ipynb first.')
    return max(runs, key=lambda r: os.path.getmtime(os.path.join(r, 'config.json')))


def load_run(run_dir, local_root=os.path.join(LOCAL_DIR, 'models')):
    """(model, config) from a run folder. The model is copied to local disk before loading."""
    import keras
    with open(os.path.join(run_dir, 'config.json')) as f:
        cfg = json.load(f)
    local = os.path.join(local_root, os.path.basename(run_dir.rstrip('/')), 'model.keras')
    copy_if_needed(os.path.join(run_dir, 'model.keras'), local)
    set_precision(False)
    model = keras.saving.load_model(local, compile=False)
    return model, cfg


# ----------------------------------------------------------------------------
# Sorting a new deployment
# ----------------------------------------------------------------------------
def index_deployment(input_dir, local_root):
    """Photos and videos in input_dir (top level only), with local copy paths."""
    rows = []
    for name in list_files(input_dir, IMAGE_EXTS + VIDEO_EXTS):
        media = 'image' if name.lower().endswith(IMAGE_EXTS) else 'video'
        rows.append({'filename': name, 'media': media, 'drive_path': os.path.join(input_dir, name),
                     'local_path': os.path.join(local_root, name)})
    return pd.DataFrame(rows, columns=['filename', 'media', 'drive_path', 'local_path'])


def find_listing_csv(input_dir):
    """A CSV in input_dir with a 'filename' column (e.g. LC_40_DATABASE_READY.csv), or None."""
    for name in list_files(input_dir, ('.csv',)):
        try:
            meta = pd.read_csv(os.path.join(input_dir, name))
        except Exception:
            continue
        if 'filename' in meta.columns:
            return name, meta
    return None, None


def score_deployment(model, cfg, files, batch_size=16, every_sec=1.0, max_video_frames=120, chunk=64):
    """Bird score for every row of `files` (from index_deployment).

    Photos: one score each. Videos: one frame every `every_sec` seconds is scored and
    the video gets its highest frame score (one bird in one frame is enough).
    """
    size = tuple(cfg['img_size'])
    ct, cb, tta = cfg['crop_top'], cfg['crop_bottom'], cfg['tta']
    enhance = bool(cfg.get('enhance', False))   # runs saved before this setting existed: off
    out = [{'bird_score': np.nan, 'night_ir': None, 'frames_checked': 0,
            'best_frame_sec': np.nan, 'error': ''} for _ in range(len(files))]
    paths, media = files['local_path'].tolist(), files['media'].tolist()

    photo_idx = [i for i, m in enumerate(media) if m == 'image']
    for start in range(0, len(photo_idx), chunk):
        part = photo_idx[start:start + chunk]
        X, ok, failed = load_arrays([paths[i] for i in part], size, ct, cb, every=10 ** 9, enhance=enhance)
        for j, err in failed:
            out[part[j]]['error'] = err
        scores = predict_arrays(model, X, batch_size, tta)
        for j, x, s in zip(ok, X, scores):
            out[part[j]].update(bird_score=float(s), night_ir=is_grayscale(x), frames_checked=1)
        print(f'  photos scored: {min(start + chunk, len(photo_idx))}/{len(photo_idx)}')

    video_idx = [i for i, m in enumerate(media) if m == 'video']
    for n, i in enumerate(video_idx, 1):
        try:
            frames = video_frames(paths[i], every_sec, max_video_frames)
            if not frames:
                raise ValueError('no frames could be read')
            X = np.stack([prepare_image(img, size, ct, cb, enhance) for _, img in frames])
            scores = predict_arrays(model, X, batch_size, tta)
            k = int(np.argmax(scores))
            out[i].update(bird_score=float(scores[k]), best_frame_sec=round(frames[k][0], 1),
                          frames_checked=len(frames),
                          night_ir=bool(np.mean([is_grayscale(x) for x in X]) > 0.5))
        except Exception as e:
            out[i]['error'] = f'{type(e).__name__}: {e}'
        if n % 10 == 0 or n == len(video_idx):
            print(f'  videos scored: {n}/{len(video_idx)}')

    scored = pd.concat([files.reset_index(drop=True), pd.DataFrame(out)], axis=1)
    return scored


def sort_into_folders(pred, out_dir, folders=OUTPUT_FOLDERS):
    """Copy every classified file into its folder under out_dir (empty / check / non_empty).

    If an earlier run put a file in a different folder (e.g. before a threshold change),
    that stale copy is deleted, so each file is in exactly one folder.
    Only touches files inside out_dir; the originals are never changed.
    """
    for cls in folders:
        os.makedirs(os.path.join(out_dir, cls), exist_ok=True)
    rows = pred[pred['label'].isin(folders)]
    copied = removed = 0
    for n, (_, r) in enumerate(rows.iterrows(), 1):
        copied += copy_if_needed(r['local_path'], os.path.join(out_dir, r['label'], r['filename']))
        for other in folders:
            stale = os.path.join(out_dir, other, r['filename'])
            if other != r['label'] and os.path.exists(stale):
                os.remove(stale)
                removed += 1
        if n % 200 == 0:
            print(f'  sorted {n}/{len(rows)}')
    print(f'Copied {copied} files, removed {removed} stale copies from the other folder.')
    return check_folders(pred, out_dir, folders)


def check_folders(pred, out_dir, folders=OUTPUT_FOLDERS):
    """Confirm the folders match the predictions exactly. Returns files found that this run did not sort."""
    rows = pred[pred['label'].isin(folders)]
    expected = {cls: set(rows.loc[rows['label'] == cls, 'filename']) for cls in folders}
    actual = {cls: set(list_files(os.path.join(out_dir, cls), IMAGE_EXTS + VIDEO_EXTS))
              if os.path.isdir(os.path.join(out_dir, cls)) else set() for cls in folders}
    for cls in folders:
        missing = expected[cls] - actual[cls]
        if missing:
            raise RuntimeError(f'{len(missing)} files missing from {cls}/, e.g. {sorted(missing)[:3]}')
    for i, a in enumerate(folders):
        for b in folders[i + 1:]:
            both = actual[a] & actual[b]
            if both:
                raise RuntimeError(f'{len(both)} files are in both {a}/ and {b}/, e.g. {sorted(both)[:3]}')
    extra = {cls: sorted(actual[cls] - expected[cls]) for cls in folders}
    print('Folder check passed: ' + ', '.join(f'{cls}/ has {len(expected[cls])} files from this run'
                                               for cls in folders))
    if any(extra.values()):
        print('Note: files in the output folders that are not in this run: '
              + ', '.join(f'{cls}/: {len(v)}' for cls, v in extra.items()))
    return extra


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def show_images(paths, titles=None, ncols=3, width=6, title_colors=None):
    """Show images from disk in a grid."""
    import matplotlib.pyplot as plt
    paths = list(paths)
    if not paths:
        print('(nothing to show)')
        return
    nrows = math.ceil(len(paths) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, width * 0.75 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis('off')
    for k, p in enumerate(paths):
        ax = axes.ravel()[k]
        try:
            with Image.open(p) as img:
                ax.imshow(ImageOps.exif_transpose(img).convert('RGB'))
        except Exception as e:
            ax.text(0.5, 0.5, f'could not open\n{e}', ha='center', va='center')
        if titles is not None:
            ax.set_title(titles[k], fontsize=10, color=(title_colors[k] if title_colors else 'black'))
    plt.tight_layout()
    plt.show()


def show_crop_check(paths, crop_top, crop_bottom, ncols=2, width=8):
    """Full images with red lines where the crop would cut. Everything outside the lines is removed."""
    import matplotlib.pyplot as plt
    _check_crop(crop_top, crop_bottom)
    paths = list(paths)
    nrows = math.ceil(len(paths) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, width * 0.7 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis('off')
    for k, p in enumerate(paths):
        ax = axes.ravel()[k]
        try:
            with Image.open(p) as img:
                img = ImageOps.exif_transpose(img).convert('RGB')
        except Exception as e:
            ax.text(0.5, 0.5, f'could not open {os.path.basename(p)}\n{e}', ha='center', va='center')
            continue
        ax.imshow(img)
        h = img.height
        for frac in (crop_top, 1 - crop_bottom):
            ax.axhline(h * frac, color='red', linewidth=2)
        ax.set_title(f'{os.path.basename(p)}  ({img.width}x{img.height})', fontsize=10)
    plt.tight_layout()
    plt.show()


def plot_scores(y_true, scores, threshold, title):
    """Histogram of bird scores for empty vs bird images, with the threshold."""
    import matplotlib.pyplot as plt
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    bins = np.linspace(0, 1, 41)
    plt.figure(figsize=(9, 4))
    plt.hist(s[y == 0], bins=bins, alpha=0.6, label='empty', color='#4C72B0')
    plt.hist(s[y == 1], bins=bins, alpha=0.6, label='bird', color='#DD8452')
    plt.axvline(threshold, color='black', linestyle='--', label=f'threshold {threshold:.3f}')
    plt.xlabel('bird score')
    plt.ylabel('images')
    plt.title(title)
    plt.legend()
    plt.show()


def plot_pr_curves(y_true, scores_by_model, title='Precision-recall on the test set'):
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, average_precision_score
    plt.figure(figsize=(6.5, 5))
    for name, s in scores_by_model.items():
        p, r, _ = precision_recall_curve(y_true, s)
        plt.plot(r, p, label=f'{name} (PR-AUC {average_precision_score(y_true, s):.3f})')
    plt.xlabel('recall (share of birds caught)')
    plt.ylabel('precision (share of flagged images that have a bird)')
    plt.title(title)
    plt.legend(loc='lower left')
    plt.grid(alpha=0.3)
    plt.show()
