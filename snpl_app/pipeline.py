"""Run the model on every file of the chosen folder and make a thumbnail of each."""
from __future__ import annotations

import hashlib
import os
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .scoring import ScoreCache, score_photo, score_video

THUMB_PX = 480


def file_md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def make_thumb(path, media, dest, at_sec=None):
    """Small JPEG of a photo, or of the video frame the decision was based on."""
    try:
        if media == 'image':
            with Image.open(path) as img:
                img.draft('RGB', (THUMB_PX * 2, THUMB_PX * 2))
                img = ImageOps.exif_transpose(img).convert('RGB')
        else:
            import cv2
            cap = cv2.VideoCapture(path)
            if at_sec and np.isfinite(at_sec):
                cap.set(cv2.CAP_PROP_POS_MSEC, float(at_sec) * 1000)
            ok, frame = cap.read()
            cap.release()
            if not ok:
                return ''
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        img.thumbnail((THUMB_PX, THUMB_PX))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        img.save(dest, quality=85)
        return dest
    except Exception:
        return ''


def estimate_seconds(files, sec_per_photo=2.0, sec_per_video=30.0):
    n_img = sum(f.media == 'image' for f in files)
    return n_img * sec_per_photo + (len(files) - n_img) * sec_per_video


def run_folder(ens, rule, files, cache: ScoreCache, sig, thumbs_dir, every_sec=1.0, max_frames=120, progress=None,
               fetch=None, release=None, on_row=None, prefetch=3):
    """Score every MediaFile with `rule` (the "rule" dict of rule.json).

    progress(done, total, name, seconds_left) is called after every file.
    For files that live elsewhere (Box): fetch(f) puts the file at f.path before it is scored, on_row(row) is
    called with each finished row (it may raise to stop the run), and release(f) frees the local copy after.
    fetch runs in the background for the next `prefetch` files, so downloading overlaps with scoring.
    """
    from concurrent.futures import ThreadPoolExecutor
    rows, t0 = [], time.time()
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='fetch') if fetch else None
    pending = {}

    def ahead(i):
        for j in range(i, min(i + prefetch + 1, len(files))):
            if j not in pending:
                pending[j] = pool.submit(fetch, files[j])
    try:
        return _run(ens, rule, files, cache, sig, thumbs_dir, every_sec, max_frames, progress, release, on_row,
                    pool, pending, ahead, rows, t0)
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
            if release:                      # files downloaded ahead but never scored (run stopped early)
                for j in pending:
                    if j >= len(rows):
                        release(files[j])


def _run(ens, rule, files, cache, sig, thumbs_dir, every_sec, max_frames, progress, release, on_row,
         pool, pending, ahead, rows, t0):
    for n, f in enumerate(files, 1):
        err, res, md5 = '', None, ''
        try:
            if pool:
                ahead(n - 1)
                pending[n - 1].result()      # this file is on the server now (or its download failed)
            md5 = file_md5(f.path)
            vopts = f'{every_sec}:{max_frames}' if f.media == 'video' else ''
            key = cache.key(sig, md5, '', f.media, vopts)
            res = cache.get(key)
            if res is None:
                res = score_photo(ens, f.path, rule) if f.media == 'image' else \
                    score_video(ens, f.path, rule, every_sec, max_frames)
                cache.put(key, res)
        except Exception as e:
            err = _friendly_error(e)
            res = None
        res = res or {}
        thumb = make_thumb(f.path, f.media, os.path.join(thumbs_dir, f'{n:06d}.jpg'), _f(res.get('best_frame_sec')))
        rows.append({'name': f.name, 'rel': f.rel, 'media': f.media, 'truth': f.truth, 'md5': md5,
                     'score': _f(res.get('score')), 'zoom': _f(res.get('zoom')), 'folder': res.get('folder', ''),
                     'frames': res.get('frames', 0), 'best_frame_sec': _f(res.get('best_frame_sec')),
                     'error': err, 'path': f.path, 'thumb': thumb})
        if on_row:
            on_row(rows[-1])
        if release:
            release(f)
        if progress:
            progress(n, len(files), f.name, (time.time() - t0) / n * (len(files) - n))
    return pd.DataFrame(rows)


def _friendly_error(e):
    msg = str(e)
    if 'cannot identify image' in msg or 'truncated' in msg.lower():
        return 'The file is damaged or not a real photo.'
    if 'video' in msg.lower() or 'frames' in msg.lower():
        return 'The video could not be read.'
    return f'{type(e).__name__}: {msg[:200]}'


def _f(v):
    return float('nan') if v is None else float(v)
