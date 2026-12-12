"""Find the photos and videos in a folder, and their true labels if the folder has them.

  * subfolders: the folder holds an "empty" and a "non_empty" (or "bird") subfolder;
  * spreadsheet: a .csv in the folder with a file-name column and a label column;
  * none: just photos, which the model sorts (no accuracy check possible).
"""
from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass

import pandas as pd

from .snpl_utils import IMAGE_EXTS, VIDEO_EXTS
from .uploads import SKIP_NAMES

EMPTY_WORDS = {'empty', 'empties', 'no_bird', 'nobird', 'no_birds', 'negative', 'neg', 'none', 'nothing', '0',
               'false', 'no', 'n'}
BIRD_WORDS = {'non_empty', 'nonempty', 'non-empty', 'not_empty', 'bird', 'birds', 'positive', 'pos', 'yes',
              'y', '1', 'true', 'keep', 'animal', 'plover', 'plovers', 'present'}
OUTPUT_FOLDER_RE = re.compile(r'^(sorted_|confusion_|plover_sorted_)', re.IGNORECASE)   # earlier results, never re-sorted


@dataclass
class MediaFile:
    path: str          # on the server
    rel: str           # inside the tested folder, e.g. "non_empty/RCNX0101.JPG"
    name: str
    media: str         # 'image' or 'video'
    truth: int | None  # 1 = bird, 0 = empty, None = not labeled


def media_kind(name):
    low = name.lower()
    if low.endswith(IMAGE_EXTS):
        return 'image'
    if low.endswith(VIDEO_EXTS):
        return 'video'
    return None


def _norm(s):
    return re.sub(r'[\s\-]+', '_', str(s).strip().lower())


def _walk(folder):
    """(path, rel) of every photo/video under folder, nested folders included."""
    out = []
    for dirpath, dirnames, filenames in os.walk(folder):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith('.') and d.lower() not in SKIP_NAMES
                             and not OUTPUT_FOLDER_RE.match(d))
        for fn in sorted(filenames):
            if media_kind(fn) and not fn.startswith('._'):
                p = os.path.join(dirpath, fn)
                out.append((p, os.path.relpath(p, folder)))
    return out


def subfolder_names(folder):
    return sorted(d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))
                  and not d.startswith('.') and d.lower() not in SKIP_NAMES and not OUTPUT_FOLDER_RE.match(d))


def csv_files(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith('.csv') and not f.startswith('.'))


def guess_subfolders(names):
    """(empty_name, bird_name) among subfolder names; None where nothing matches."""
    empty = next((n for n in names if _norm(n) in EMPTY_WORDS), None)
    bird = next((n for n in names if _norm(n) in BIRD_WORDS), None)
    return empty, bird


def all_files(folder):
    return [MediaFile(p, r, os.path.basename(p), media_kind(p), None) for p, r in _walk(folder)]


def files_from_subfolders(folder, empty_name, bird_name):
    """Every file under the folder. Files in the empty / bird subfolders get that label, others none."""
    out = []
    for p, r in _walk(folder):
        top = r.split(os.sep)[0] if os.sep in r else None
        truth = 0 if top == empty_name else 1 if top == bird_name else None
        out.append(MediaFile(p, r, os.path.basename(p), media_kind(p), truth))
    return out


# ----------------------------------------------------------------------------
# Spreadsheet labels
# ----------------------------------------------------------------------------
def read_csv(path_or_bytes):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        path_or_bytes = io.BytesIO(path_or_bytes)
    return pd.read_csv(path_or_bytes, dtype=str, keep_default_na=False, encoding_errors='replace')


def guess_filename_column(df):
    for c in df.columns:
        if _norm(c) in {'filename', 'file', 'file_name', 'name', 'image', 'photo', 'path', 'image_name'}:
            return c
    for c in df.columns:
        vals = df[c].astype(str).head(50)
        if len(vals) and vals.map(lambda v: media_kind(os.path.basename(v)) is not None).mean() > 0.5:
            return c
    return None


def guess_label_column(df, filename_col=None):
    pref = {'label', 'labels', 'class', 'class_name', 'truth', 'true_label', 'actual', 'category', 'bird',
            'has_bird', 'status', 'empty'}
    for c in df.columns:
        if c != filename_col and _norm(c) in pref:
            return c
    for c in df.columns:
        if c == filename_col:
            continue
        vals = {_norm(v) for v in df[c].unique() if str(v).strip()}
        if 1 < len(vals) <= 2 and vals <= EMPTY_WORDS | BIRD_WORDS:
            return c
    return None


def guess_values(values):
    """(bird_values, empty_values) among a label column's values."""
    bird = [v for v in values if _norm(v) in BIRD_WORDS]
    empty = [v for v in values if _norm(v) in EMPTY_WORDS and v not in bird]
    return bird, empty


def detect_csv_labels(folder):
    """The first spreadsheet in the folder that has a file-name column and a usable label column, or None."""
    for name in csv_files(folder):
        try:
            df = read_csv(os.path.join(folder, name))
        except Exception:
            continue
        fc = guess_filename_column(df)
        lc = guess_label_column(df, fc) if fc else None
        if fc and lc:
            vals = sorted(v for v in df[lc].astype(str).unique() if v.strip())
            bird, empty = guess_values(vals)
            if bird and empty:
                return {'csv': name, 'df': df, 'name_col': fc, 'label_col': lc, 'bird': bird, 'empty': empty}
    return None


def files_from_csv(folder, df, name_col, label_col, bird_values, empty_values):
    """Every file under the folder, labeled from the spreadsheet by file name (case-insensitive).

    Returns (files, names_in_sheet_without_a_file).
    """
    bird_values, empty_values = {str(v) for v in bird_values}, {str(v) for v in empty_values}
    truth_of = {}
    for name, lab in zip(df[name_col].astype(str), df[label_col].astype(str)):
        key = os.path.basename(name.replace('\\', '/')).strip().lower()
        if lab in bird_values:
            truth_of[key] = 1
        elif lab in empty_values:
            truth_of[key] = 0
    files, seen = [], set()
    for p, r in _walk(folder):
        key = os.path.basename(p).lower()
        files.append(MediaFile(p, r, os.path.basename(p), media_kind(p), truth_of.get(key)))
        seen.add(key)
    return files, sorted(set(truth_of) - seen)
