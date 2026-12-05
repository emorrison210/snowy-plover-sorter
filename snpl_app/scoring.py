"""Score photos and videos exactly as the final model does (notebooks 04, 05, 09, 10, 11).

  * full score: the mean over the 5 fold models of each model's score, where a model's
    score is the average of the photo and its mirror image (TTA);
  * zoom score: the photo is cut into 2 x 2 overlapping tiles; each fold model scores each
    tile (with TTA), its zoom score is its best tile, and the zoom score is the mean over
    the 5 models. Only needed when the full score falls in the rule's zoom band;
  * folder: rule.json's rule -> 'empty', 'check' or 'non_empty'.

A photo counts as "predicted bird" when it lands in check or non_empty.
A video is scored one frame per second; it takes the most bird-like folder of its frames.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading

import numpy as np
from PIL import Image, ImageOps

from . import snpl_utils as su

FOLDER_RANK = {'empty': 0, 'check': 1, 'non_empty': 2}


# ----------------------------------------------------------------------------
# The rule (copied from notebook 09 / 10)
# ----------------------------------------------------------------------------
def apply_rule(full, zoom, rule):
    """Folder for each photo: 'empty', 'check' or 'non_empty'."""
    full, zoom = np.asarray(full, dtype=float), np.asarray(zoom, dtype=float)
    out = np.where(full >= rule['bird_cutoff'], 'non_empty', np.where(full >= rule['cutoff'], 'check', 'empty')).astype(object)
    if rule.get('zoom_cutoff') is not None:
        band = (full >= rule['floor']) & (full < rule['cutoff'])
        out[band & (np.nan_to_num(zoom, nan=-1.0) >= rule['zoom_cutoff'])] = 'check'
    return out.astype(str)


def needs_zoom(full, rule):
    return rule.get('zoom_cutoff') is not None and rule['floor'] <= full < rule['cutoff']


# ----------------------------------------------------------------------------
# Image preparation (same as training)
# ----------------------------------------------------------------------------
def open_full(path):
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert('RGB')


def zoom_tiles(img, cfg):
    """Notebook 04's zoom_tiles, from an already opened PIL image."""
    size, grid, overlap = tuple(cfg['img_size']), int(cfg.get('zoom_grid', 2)), float(cfg.get('zoom_overlap', 0.2))
    ct, cb, enh = cfg.get('crop_top', 0.0), cfg.get('crop_bottom', 0.0), bool(cfg.get('enhance', False))
    w, h = img.size
    img = img.crop((0, int(round(h * ct)), w, h - int(round(h * cb))))
    w, h = img.size
    tw, th = w / (grid - (grid - 1) * overlap), h / (grid - (grid - 1) * overlap)
    tiles = []
    for r in range(grid):
        for c in range(grid):
            x0, y0 = c * tw * (1 - overlap), r * th * (1 - overlap)
            box = (int(round(x0)), int(round(y0)), int(round(min(w, x0 + tw))), int(round(min(h, y0 + th))))
            tiles.append(su.prepare_image(img.crop(box), size, 0.0, 0.0, enh))
    return np.stack(tiles)


# ----------------------------------------------------------------------------
# The 5-model ensemble
# ----------------------------------------------------------------------------
class Ensemble:
    """Mean of several models. `predict_fns` take float32 (N, H, W, 3) and return (N,) bird probabilities."""

    def __init__(self, predict_fns, cfg):
        self.fns = list(predict_fns)
        self.cfg = cfg
        self.tta = bool(cfg.get('tta', True))
        self.lock = threading.Lock()   # one TensorFlow job at a time if two people use the app

    @classmethod
    def from_files(cls, model_files, cfg):
        import tensorflow as tf
        import keras
        keras.mixed_precision.set_global_policy('float32')   # CPU: run in float32 even if trained in mixed precision
        h, w = cfg['img_size']
        fns = []
        def compiled(model):
            @tf.function(input_signature=[tf.TensorSpec([None, h, w, 3], tf.float32)], autograph=False)
            def f(x):
                return model(x, training=False)
            return lambda x: f(x).numpy().ravel()

        for path in model_files:
            fns.append(compiled(load_fold_model(path, (h, w))))
        return cls(fns, cfg)

    def per_model(self, X):
        """(n_models, N) scores, each the TTA average for that model."""
        X = np.asarray(X, dtype=np.float32)
        if len(X) == 0:
            return np.zeros((len(self.fns), 0))
        batch = np.concatenate([X, X[:, :, ::-1, :]]) if self.tta else X
        out = []
        with self.lock:
            for fn in self.fns:
                s = np.asarray(fn(batch), dtype=np.float64)
                out.append((s[:len(X)] + s[len(X):]) / 2 if self.tta else s)
        return np.stack(out)

    def full_scores(self, X):
        return self.per_model(X).mean(axis=0)

    def zoom_score(self, tiles):
        """Each model's best tile, averaged over models."""
        return float(self.per_model(tiles).max(axis=1).mean())


def load_fold_model(path, img_size):
    """Load a saved fold model exactly as notebook 05 saved it (a float32 copy of the trained model).

    Falls back to rebuilding the training architecture and loading only the weights. Either way the model
    must take photos of the size in rule.json, or loading stops with an error.
    """
    import keras
    try:
        model = keras.models.load_model(path, compile=False)
    except Exception:
        model, _ = su.build_model(img_size, weights=None)
        model.load_weights(path)
    shape = tuple(model.input_shape[1:3])
    if shape != tuple(img_size):
        raise ValueError(f'{os.path.basename(path)} takes {shape[0]}x{shape[1]} photos, but rule.json says '
                         f'{img_size[0]}x{img_size[1]}. The model files and rule.json are from different runs.')
    return model


# ----------------------------------------------------------------------------
# Score one file
# ----------------------------------------------------------------------------
def score_photo(ens, path, rule):
    cfg = ens.cfg
    size, ct, cb, enh = tuple(cfg['img_size']), cfg.get('crop_top', 0.0), cfg.get('crop_bottom', 0.0), bool(cfg.get('enhance', False))
    x = su.load_image(path, size, ct, cb, enh)          # same loader as training
    full = float(ens.full_scores(x[None])[0])
    zoom = np.nan
    if needs_zoom(full, rule):
        zoom = ens.zoom_score(zoom_tiles(open_full(path), cfg))
    folder = str(apply_rule([full], [zoom], rule)[0])
    return {'score': full, 'zoom': zoom, 'folder': folder, 'frames': 1, 'best_frame_sec': np.nan,
            'night_ir': su.is_grayscale(x)}


def score_video(ens, path, rule, every_sec=1.0, max_frames=120):
    cfg = ens.cfg
    size, ct, cb, enh = tuple(cfg['img_size']), cfg.get('crop_top', 0.0), cfg.get('crop_bottom', 0.0), bool(cfg.get('enhance', False))
    frames = su.video_frames(path, every_sec, max_frames)
    if not frames:
        raise ValueError('no frames could be read from this video')
    X = np.stack([su.prepare_image(img, size, ct, cb, enh) for _, img in frames])
    full = np.concatenate([ens.full_scores(X[i:i + 8]) for i in range(0, len(X), 8)])
    zoom = np.full(len(frames), np.nan)
    for i, (_, img) in enumerate(frames):
        if needs_zoom(full[i], rule):
            zoom[i] = ens.zoom_score(zoom_tiles(img, cfg))
    folders = apply_rule(full, zoom, rule)
    worst = max(range(len(frames)), key=lambda i: (FOLDER_RANK[folders[i]], full[i]))
    return {'score': float(full.max()), 'zoom': float(np.nanmax(zoom)) if np.isfinite(zoom).any() else np.nan,
            'folder': str(folders[worst]), 'frames': len(frames), 'best_frame_sec': round(frames[worst][0], 1),
            'night_ir': bool(np.mean([su.is_grayscale(x) for x in X]) > 0.5)}


# ----------------------------------------------------------------------------
# Score cache: a rerun of the same folder (or a dropped connection) skips finished files
# ----------------------------------------------------------------------------
def model_signature(rule_json: dict, extra=''):
    blob = json.dumps({'rule': rule_json.get('rule'), 'settings': rule_json.get('settings'),
                       'models': rule_json.get('models'), 'run': rule_json.get('model_run'), 'x': extra}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


class ScoreCache:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        try:
            with open(path) as f:
                self.data = json.load(f)
        except Exception:
            self.data = {}

    @staticmethod
    def key(sig, file_id, md5, media, video_opts=''):
        return f'{sig}:{file_id}:{md5}:{media}:{video_opts}'

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        with self.lock:
            self.data[key] = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in value.items()}
            os.makedirs(os.path.dirname(self.path) or '.', exist_ok=True)
            tmp = self.path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(self.data, f)
            os.replace(tmp, self.path)
