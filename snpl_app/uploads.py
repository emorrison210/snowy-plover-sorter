"""Uploaded files: save them safely, unpack zips, show them as a folder tree, clean up old uploads."""
from __future__ import annotations

import os
import re
import shutil
import time
import zipfile
from dataclasses import dataclass, field

from .snpl_utils import IMAGE_EXTS, VIDEO_EXTS

SKIP_NAMES = {'__macosx', '.ds_store', 'thumbs.db', 'desktop.ini'}


def safe_relpath(name):
    """A browser-supplied path made safe to write under our own folder ('' if nothing usable is left)."""
    parts = []
    for p in re.split(r'[\\/]+', name):
        p = p.strip()
        if p in ('', '.', '..'):
            continue
        p = re.sub(r'[\x00-\x1f<>:"|?*]', '_', p)
        parts.append(p[:150])
    if not parts or any(p.lower() in SKIP_NAMES or p.startswith('._') for p in parts):
        return ''
    return os.path.join(*parts)


def save_upload(name, data: bytes, dest_root):
    """Write one uploaded file under dest_root. Zips are unpacked. Returns the number of files written."""
    rel = safe_relpath(name)
    if not rel:
        return 0
    if rel.lower().endswith('.zip'):
        import io
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            tops = {safe_relpath(i.filename).split(os.sep)[0] for i in z.infolist()
                    if not i.is_dir() and safe_relpath(i.filename)}
            nested = all(os.sep in safe_relpath(i.filename) for i in z.infolist()
                         if not i.is_dir() and safe_relpath(i.filename))
        # a zip of one folder unpacks as that folder; otherwise into a folder named after the zip
        target = os.path.join(os.path.dirname(os.path.join(dest_root, rel)), '') if len(tops) == 1 and nested \
            else os.path.join(dest_root, os.path.splitext(rel)[0])
        return extract_zip(io.BytesIO(data), target)
    path = os.path.join(dest_root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)
    return 1


def extract_zip(fileobj, target):
    n = 0
    with zipfile.ZipFile(fileobj) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            rel = safe_relpath(info.filename)
            if not rel:
                continue
            path = os.path.join(target, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with z.open(info) as src, open(path, 'wb') as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            n += 1
    return n


def collapse_single_folder(root):
    """If everything sits in one top folder (typical for a folder or zip upload), return that folder."""
    cur = root
    while True:
        entries = [e for e in os.listdir(cur) if not e.startswith('.')]
        if len(entries) == 1 and os.path.isdir(os.path.join(cur, entries[0])):
            cur = os.path.join(cur, entries[0])
        else:
            return cur


def cleanup_old(session_root, hours):
    """Delete visitors' upload folders older than `hours` (photos of nests should not linger)."""
    if not os.path.isdir(session_root):
        return
    cutoff = time.time() - hours * 3600
    for d in os.listdir(session_root):
        p = os.path.join(session_root, d)
        try:
            if os.path.getmtime(p) < cutoff:
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass


# ----------------------------------------------------------------------------
# Folder tree of the upload
# ----------------------------------------------------------------------------
@dataclass
class Node:
    path: str          # absolute path on the server
    rel: str           # path shown to the user
    name: str
    n_images: int = 0
    n_videos: int = 0
    n_csv: int = 0
    n_other: int = 0
    children: list = field(default_factory=list)

    @property
    def total_media(self):
        return self.n_images + self.n_videos + sum(c.total_media for c in self.children)


def build_tree(root, name=None, skip=lambda n: False):
    node = Node(root, name or os.path.basename(root), name or os.path.basename(root))

    def walk(n):
        for e in sorted(os.listdir(n.path), key=str.lower):
            if e.startswith('.') or e.lower() in SKIP_NAMES:
                continue
            p = os.path.join(n.path, e)
            if os.path.isdir(p):
                if not skip(e):
                    c = Node(p, f'{n.rel}/{e}', e)
                    walk(c)
                    n.children.append(c)
            elif e.lower().endswith(IMAGE_EXTS):
                n.n_images += 1
            elif e.lower().endswith(VIDEO_EXTS):
                n.n_videos += 1
            elif e.lower().endswith('.csv'):
                n.n_csv += 1
            else:
                n.n_other += 1
    walk(node)
    return node


def flatten(node):
    out = [node]
    for c in node.children:
        out += flatten(c)
    return out


def _counts(node):
    bits = []
    if node.n_images:
        bits.append(f'{node.n_images} photo' + ('s' if node.n_images != 1 else ''))
    if node.n_videos:
        bits.append(f'{node.n_videos} video' + ('s' if node.n_videos != 1 else ''))
    if node.n_csv:
        bits.append(f'{node.n_csv} spreadsheet' + ('s' if node.n_csv != 1 else ''))
    return bits


def render_tree(node, prefix='', last=True, root=True):
    """ASCII folder tree with photo / video counts."""
    bits = _counts(node)
    label = f'📁 {node.name}' + (f'   ({", ".join(bits)})' if bits else '')
    lines = [label] if root else [prefix + ('└── ' if last else '├── ') + label]
    child_prefix = '' if root else prefix + ('    ' if last else '│   ')
    for i, c in enumerate(node.children):
        lines += render_tree(c, child_prefix, i == len(node.children) - 1, root=False)
    return '\n'.join(lines) if root else lines
