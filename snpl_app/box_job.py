"""Sorting a Box folder.

1. mirror_folder: the Box folder's layout is copied to the server as empty placeholder files (plus any
   spreadsheets, which are small), so the site's usual folder tree and label detection work unchanged.
2. BoxJob (a background thread, so it keeps going if the page is closed): each photo or video is downloaded
   from Box, scored, copied inside Box into its pile, and the local copy deleted again. At the end the
   results spreadsheet (and, with true labels, the accuracy summary) is uploaded to the results folder:

    <chosen folder>/plover_sorted_2026-12-11_2105/
        1_bird/  2_unsure_please_check/  3_empty/
        accuracy_check/TP  TN  FP  FN        (only when the photos have true labels)
        results.csv  README.txt  accuracy.txt  confusion_matrix.png
"""
from __future__ import annotations

import io
import os
import threading
from concurrent.futures import ThreadPoolExecutor, wait
import time
import traceback
from datetime import datetime

from .box import FILE_LINK, FOLDER_LINK, BoxError, friendly
from .labels import OUTPUT_FOLDER_RE, media_kind
from .pipeline import run_folder
from .results import (GROUP_MEANING, GROUP_NAMES, PILE_FOLDERS, PILES, ZIP_README, add_outcomes, confusion,
                      confusion_figure, metrics_table, results_csv)
from .uploads import safe_relpath

MAX_SHEET_BYTES = 20 * 1024 * 1024


def mirror_folder(client, folder_id, dest_root):
    """Placeholders for every photo/video under a Box folder; spreadsheets are downloaded for real.

    Returns {'root': local folder, 'name': Box folder name, 'files': {local path: Box file id},
             'folders': {local folder: Box folder id}, 'n_media': int}.
    """
    info = client.folder(folder_id)
    root = os.path.join(dest_root, safe_relpath(info['name']) or f'folder_{folder_id}')
    files, folders = client.walk(folder_id, skip=lambda n: bool(OUTPUT_FOLDER_RE.match(n)) or n.startswith('.'))
    os.makedirs(root, exist_ok=True)
    out = {'root': root, 'name': info['name'], 'files': {}, 'folders': {}, 'n_media': 0, 'id': str(folder_id)}
    for rel, fid in folders:
        local = os.path.join(root, safe_relpath(rel)) if rel else root
        os.makedirs(local, exist_ok=True)
        out['folders'][os.path.normpath(local)] = str(fid)
    for rel, item in files:
        safe = safe_relpath(rel)
        if not safe:
            continue
        local = os.path.join(root, safe)
        os.makedirs(os.path.dirname(local), exist_ok=True)
        if media_kind(item['name']):
            open(local, 'wb').close()
            out['files'][local] = str(item['id'])
            out['n_media'] += 1
        elif item['name'].lower().endswith('.csv') and int(item.get('size') or 0) <= MAX_SHEET_BYTES:
            client.download(item['id'], local)
    return out


def _unique(name, used):
    base, ext = os.path.splitext(name)
    out, i = name, 2
    while out.lower() in used:
        out, i = f'{base}_{i}{ext}', i + 1
    used.add(out.lower())
    return out


BOX_README = ZIP_README.replace('Snowy Plover photo sorter results', 'Snowy Plover photo sorter results (made in Box)') \
    .replace('results.csv             one row per file with the model\'s score and pile',
             'results.csv             one row per file with the model\'s score, pile and a link to the original') + \
    '\nThe photos here are copies. The originals were not moved or changed.\n'


class BoxJob:
    """Sort one Box folder in the background. Read .status, .done, .total, .message, .df, .error from the page."""

    def __init__(self, client, ens, rule_json, files, box_ids, target_folder_id, target_name, cache, sig, thumbs_dir,
                 train_md5=None, every_sec=1.0, max_frames=120, now=None, tz='America/Denver'):
        self.client, self.ens, self.rule_json = client, ens, rule_json
        self.files, self.box_ids = list(files), dict(box_ids)
        self.target_id, self.target_name = str(target_folder_id), target_name
        self.cache, self.sig, self.thumbs = cache, sig, thumbs_dir
        self.train_md5, self.every_sec, self.max_frames = train_md5 or set(), every_sec, max_frames
        self.labeled = any(f.truth is not None for f in self.files)
        try:
            from zoneinfo import ZoneInfo
            stamp = (now or datetime.now(ZoneInfo(tz))).strftime('%Y-%m-%d_%H%M')
        except Exception:
            stamp = (now or datetime.now()).strftime('%Y-%m-%d_%H%M')
        self.results_name = f'plover_sorted_{stamp}'
        self.status, self.done, self.total, self.message = 'waiting', 0, len(self.files), 'Starting…'
        self.seconds_left, self.current = None, ''
        self.results_id, self.df, self.error = None, None, None
        self.copy_problems = []
        self.cancel = False
        self.started = time.time()
        self.thread = None
        self._dest, self._used = {}, {}
        self._copies, self._fatal = [], None
        self._copy_pool = None

    # -- page side -----------------------------------------------------------
    def start(self):
        self.thread = threading.Thread(target=self._run, name=f'box-job-{self.target_id}', daemon=True)
        self.status = 'running'
        self.thread.start()
        return self

    @property
    def results_url(self):
        return FOLDER_LINK.format(self.results_id) if self.results_id else ''

    # -- work ----------------------------------------------------------------
    def _folder(self, key, parent, name):
        if key not in self._dest:
            self._dest[key] = self.client.create_folder(parent, name)
            self._used[key] = set()
        return self._dest[key]

    def _fetch(self, f):
        self.current = f.rel
        self.client.download(self.box_ids[f.path], f.path)

    def _release(self, f):
        try:
            if os.path.exists(f.path):
                os.truncate(f.path, 0)       # keep the placeholder, free the space
        except OSError:
            pass

    def _copy(self, row):
        if row['error'] or not row['folder']:
            return
        fid = self.box_ids[row['path']]
        pile = PILE_FOLDERS[PILES[row['folder']]]
        targets = [(pile, self._folder(pile, self.results_id, pile))]
        if row['truth'] is not None and row['truth'] == row['truth']:
            flagged = row['folder'] != 'empty'
            group = ('TP' if flagged else 'FN') if int(row['truth']) == 1 else ('FP' if flagged else 'TN')
            acc = self._folder('accuracy_check', self.results_id, 'accuracy_check')
            targets.append((f'acc/{group}', self._folder(f'acc/{group}', acc, group)))
        for key, folder_id in targets:
            name = _unique(row['name'], self._used[key])          # names are chosen here, in order
            self._copies.append(self._copy_pool.submit(self._copy_one, fid, folder_id, name, row['rel']))

    def _copy_one(self, fid, folder_id, name, rel):
        """Runs in the background (several at a time), so copying overlaps with scoring."""
        if self._fatal:
            return
        try:
            self.client.copy(fid, folder_id, name)
        except BoxError as e:
            if e.status in (401, 403) or e.code == 'storage_limit_exceeded':
                self._fatal = self._fatal or e
            else:
                self.copy_problems.append(f'{rel}: {friendly(e)}')

    def _progress(self, done, total, name, left):
        self.done, self.seconds_left = done, left
        if self._fatal:
            raise self._fatal
        if self.cancel:
            raise _Cancelled()

    def _run(self):
        try:
            self.message = 'Making the results folder in Box…'
            self.results_id = self.client.create_folder(self.target_id, self.results_name)
            for pile in PILE_FOLDERS.values():
                self._folder(pile, self.results_id, pile)
            if self.labeled:
                acc = self._folder('accuracy_check', self.results_id, 'accuracy_check')
                for g in ('TP', 'TN', 'FP', 'FN'):
                    self._folder(f'acc/{g}', acc, g)
            self.message = 'Sorting…'
            self._copy_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix='box-copy')
            df = run_folder(self.ens, self.rule_json['rule'], self.files, self.cache, self.sig, self.thumbs,
                            self.every_sec, self.max_frames, self._progress,
                            fetch=self._fetch, release=self._release, on_row=self._copy)
            self.message = 'Finishing the copies in Box…'
            wait(self._copies)
            if self._fatal:
                raise self._fatal
            df = add_outcomes(df, self.train_md5)
            df['box_link'] = [FILE_LINK.format(self.box_ids[p]) for p in df['path']]
            self.message = 'Saving the results spreadsheet to Box…'
            self.client.upload(self.results_id, 'results.csv', results_csv(df))
            self.client.upload(self.results_id, 'README.txt', BOX_README.encode())
            labeled = df[df['group'] != '']
            if len(labeled):
                cm = confusion(labeled)
                self.client.upload(self.results_id, 'accuracy.txt', accuracy_text(cm, len(labeled), labeled).encode())
                fig = confusion_figure(cm)
                buf = io.BytesIO()
                fig.savefig(buf, format='png', dpi=130, bbox_inches='tight')
                import matplotlib.pyplot as plt
                plt.close(fig)
                self.client.upload(self.results_id, 'confusion_matrix.png', buf.getvalue())
            self.df = df
            self.status, self.message = 'done', 'Done'
        except _Cancelled:
            self.status, self.message = 'cancelled', 'Stopped. The photos sorted so far are in the results folder in Box.'
        except BoxError as e:
            self.status, self.error = 'error', friendly(e)
        except Exception as e:
            traceback.print_exc()
            self.status, self.error = 'error', f'{type(e).__name__}: {e}'
        finally:
            if self._copy_pool:
                self._copy_pool.shutdown(wait=True, cancel_futures=self.status != 'running')
            for f in self.files:
                self._release(f)


class _Cancelled(Exception):
    pass


def accuracy_text(cm, n, labeled):
    (tn, fp), (fn, tp) = cm
    lines = [f'Accuracy check: the model compared with the true labels of {n} files.',
             '"Flagged" means the model put the file in Bird or Unsure.', '',
             f'                      model said Empty   model said Bird/Unsure',
             f'  really empty        {tn:>8}  (TN)        {fp:>8}  (FP)',
             f'  really a bird       {fn:>8}  (FN)        {tp:>8}  (TP)', '']
    for _, r in metrics_table(cm).iterrows():
        lines.append(f"  {r['measure']:<36} {r['value']:<22} 95% range {r['95% range']}")
    lines.append('')
    for g in ('TP', 'TN', 'FP', 'FN'):
        lines.append(f'  {g} = {GROUP_NAMES[g]}: the file {GROUP_MEANING[g]}.')
    seen = int(labeled['seen_in_training'].sum()) if 'seen_in_training' in labeled else 0
    if seen:
        lines += ['', f'Note: {seen} of these files were used to train the model, so these numbers look better than '
                      'they will on new photos.']
    return '\n'.join(lines) + '\n'
