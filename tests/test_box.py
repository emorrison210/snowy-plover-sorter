"""Box: sign-in, the API client, mirroring a folder and the background sorting job, against tests/fake_box.py."""
import csv
import io
import os
import sys
import time

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fake_box import FakeBox  # noqa: E402
from test_app import CFG, RULE, brightness_fn  # noqa: E402

from snpl_app.box import (BoxClient, BoxError, authorize_url, check_state, folder_id_from_text, friendly,  # noqa: E402
                          make_state)
from snpl_app.box_job import BoxJob, mirror_folder  # noqa: E402
from snpl_app.labels import files_from_subfolders, all_files  # noqa: E402
from snpl_app.scoring import Ensemble, ScoreCache  # noqa: E402

RULE_JSON = {'rule': RULE, 'settings': CFG, 'models': ['a', 'b'], 'model_run': 'final_v1', 'safety_factor': 1.3}


def jpg(bird, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(40, 90, (200, 300, 3), dtype=np.uint8)
    if bird:
        a[60:140, 100:200] = 230
    b = io.BytesIO()
    Image.fromarray(a).save(b, 'JPEG', quality=90)
    return b.getvalue()


def avi(bird_from=None, n=30):
    import cv2
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), 'v.avi')
    vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*'MJPG'), 10, (160, 120))
    for i in range(n):
        f = np.full((120, 160, 3), 60, np.uint8)
        if bird_from is not None and i >= bird_from:
            f[40:80, 50:110] = 230
        vw.write(f)
    vw.release()
    return open(p, 'rb').read()


def labeled_box():
    """Box tree: Plover 2026/LC_34/{empty,non_empty} + an old results folder + a camera folder with duplicate names."""
    fb = FakeBox()
    top = fb.add_folder('0', 'Plover 2026')
    lc = fb.add_folder(top, 'LC_34')
    e, b = fb.add_folder(lc, 'empty'), fb.add_folder(lc, 'non_empty')
    for i in range(4):
        fb.add_file(e, f'RCNX{i:04d}.JPG', jpg(False, i))
        fb.add_file(b, f'RCNX{100 + i:04d}.JPG', jpg(True, 100 + i))
    fb.add_file(b, 'RCNX0150.JPG', jpg(False, 150))            # a "bird" the fake model misses
    fb.add_file(e, 'RCNX0100.JPG', jpg(False, 7))              # same name as a bird photo (different pile)
    fb.add_file(fb.add_folder(e, 'day2'), 'RCNX0000.JPG', jpg(False, 8))   # same name, same pile: must not clash
    fb.add_file(b, 'RCNX0900.AVI', avi(bird_from=12))
    fb.add_file(lc, 'notes.txt', b'hello')
    old = fb.add_folder(lc, 'plover_sorted_2026-01-01_0900')   # earlier results: never re-sorted
    fb.add_file(old, 'RCNX9999.JPG', jpg(True, 9))
    return fb, top, lc


def client_for(fb):
    c = BoxClient('cid', 'secret', session=fb, sleep=lambda s: None)
    c.sign_in(fb.new_code())
    return c


# ---------------------------------------------------------------------------
def test_state_and_links():
    s = make_state('secret', '12345', now=1000)
    assert check_state('secret', s, now=1100) == '12345'
    with pytest.raises(BoxError, match='not valid'):
        check_state('other-secret', s, now=1100)
    with pytest.raises(BoxError, match='not valid'):
        check_state('secret', s[:-3] + ('A' if s[-3] != 'A' else 'B') + s[-2:], now=1100)
    with pytest.raises(BoxError, match='expired'):
        check_state('secret', s, now=1000 + 901)
    u = authorize_url('cid', 'https://site.example', s)
    assert u.startswith('https://account.box.com/api/oauth2/authorize?') and 'client_id=cid' in u and 'state=' in u
    assert 'redirect_uri=https%3A%2F%2Fsite.example' in u
    assert folder_id_from_text('https://app.box.com/folder/362118842211?s=abc') == '362118842211'
    assert folder_id_from_text('https://audubon.app.box.com/folder/42') == '42'
    assert folder_id_from_text(' 987 ') == '987'
    assert folder_id_from_text('https://app.box.com/file/5') == ''


def test_sign_in_paging_retries_and_refresh():
    fb, top, lc = labeled_box()
    c = BoxClient('cid', 'secret', session=fb, sleep=lambda s: None)
    code = fb.new_code()
    assert c.sign_in(code)['id'] == '777'
    with pytest.raises(BoxError) as e:                       # a code works only once (and only for 30 s at Box)
        BoxClient('cid', 'secret', session=fb).sign_in(code)
    assert e.value.code == 'invalid_grant'
    with pytest.raises(BoxError, match='client ID or secret'):
        BoxClient('cid', 'wrong', session=fb).sign_in(fb.new_code())
    names = [i['name'] for i in c.items(fb.path(lc, 'empty')['id'])]
    assert len(names) == 6                                    # 2 pages of 3
    fb.fail_next = [429, 500, 503]                            # rate limit and server errors are retried
    assert len(c.items(lc)) == 4
    fb.token_calls = 2                                        # tokens now expire quickly: 401 -> refresh -> retry
    c2 = client_for(fb)
    old_refresh = c2.tokens['refresh']
    for _ in range(4):
        c2.folder(lc)
    assert c2.tokens['refresh'] != old_refresh and old_refresh not in fb.refresh   # single-use refresh tokens
    fb.fail_next = [404]
    with pytest.raises(BoxError) as e:
        c2.folder(lc)
    assert e.value.status == 404 and 'could not find' in friendly(e.value)


def test_create_copy_upload_conflicts():
    fb, top, lc = labeled_box()
    c = client_for(fb)
    a = c.create_folder(lc, 'results')
    assert c.create_folder(lc, 'Results') == a                # existing folder (names are case-insensitive)
    src = fb.path(lc, 'empty/RCNX0000.JPG')['id']
    assert c.copy(src, a, 'x.jpg') and c.copy(src, a, 'x.jpg') is None
    f1 = c.upload(a, 'results.csv', b'one')
    assert c.upload(a, 'results.csv', b'two') == f1 and fb.content[f1] == b'two'   # new version, same file
    fb.readonly.add(top)
    with pytest.raises(BoxError) as e:
        c.create_folder(lc, 'denied') if False else c.create_folder(top, 'denied')
    assert e.value.status == 403 and 'permission' in friendly(e.value)


def test_mirror_folder(tmp_path):
    fb, top, lc = labeled_box()
    c = client_for(fb)
    fb.add_file(lc, 'labels.csv', b'filename,label\nRCNX0000.JPG,empty\n')
    m = mirror_folder(c, lc, str(tmp_path))
    root = m['root']
    assert m['name'] == 'LC_34' and m['n_media'] == 12 and os.path.basename(root) == 'LC_34'
    assert all(os.path.getsize(p) == 0 for p in m['files'])            # placeholders only
    assert open(os.path.join(root, 'labels.csv')).read().startswith('filename,label')
    assert not os.path.exists(os.path.join(root, 'notes.txt'))
    assert not any('plover_sorted_' in p for p in m['files'])
    assert m['folders'][os.path.normpath(root)] == lc
    assert m['folders'][os.path.normpath(os.path.join(root, 'empty'))] == fb.path(lc, 'empty')['id']


def run_job(fb, c, folder_id, tmp_path, labeled=True, **kw):
    m = mirror_folder(c, folder_id, str(tmp_path / 'mirror'))
    files = files_from_subfolders(m['root'], 'empty', 'non_empty') if labeled else all_files(m['root'])
    job = BoxJob(c, Ensemble([brightness_fn, brightness_fn], CFG), RULE_JSON, files, m['files'], folder_id, m['name'],
                 ScoreCache(str(tmp_path / 'c.json')), 'sig', str(tmp_path / 'thumbs'), **kw)
    job.start()
    job.thread.join(120)
    return job, m


def test_job_sorts_into_box(tmp_path):
    fb, top, lc = labeled_box()
    c = client_for(fb)
    from datetime import datetime
    job, m = run_job(fb, c, lc, tmp_path, now=datetime(2026, 12, 11, 21, 5), train_md5=set())
    assert job.status == 'done', job.error
    res = fb.path(lc, 'plover_sorted_2026-12-11_2105')
    assert res and job.results_url == f'https://app.box.com/folder/{res["id"]}'
    df = job.df
    assert len(df) == 12 and (df['error'] == '').all()
    names = lambda p: sorted(i['name'] for i in fb.children(fb.path(res['id'], p)['id']))
    want = lambda pile: sorted(df.loc[df['pile'] == pile, 'name'])
    bird, unsure, empty = names('1_bird'), names('2_unsure_please_check'), names('3_empty')
    assert len(bird) + len(unsure) + len(empty) == 12
    assert 'RCNX0100.JPG' in bird and 'RCNX0100.JPG' in empty
    assert 'RCNX0000.JPG' in empty and 'RCNX0000_2.JPG' in empty          # same name, same pile: both kept
    assert len(bird) == len(want('Bird')) and len(empty) == len(want('Empty'))
    groups = {g: names(f'accuracy_check/{g}') for g in ('TP', 'TN', 'FP', 'FN')}
    assert groups['FN'] == ['RCNX0150.JPG'] and len(groups['TP']) == 5 and len(groups['TN']) == 6
    # copies have the same bytes as the originals; originals untouched
    orig = fb.path(lc, 'non_empty/RCNX0900.AVI')['id']
    copy = next(i for i in fb.children(fb.path(res['id'], '1_bird')['id']) if i['name'] == 'RCNX0900.AVI')
    assert fb.content[copy['id']] == fb.content[orig]
    assert len(fb.children(fb.path(lc, 'empty')['id'])) == 6
    rows = list(csv.DictReader(io.StringIO(fb.content[fb.path(res['id'], 'results.csv')['id']].decode())))
    assert len(rows) == 12 and all(r['box_link'].startswith('https://app.box.com/file/') for r in rows)
    acc = fb.content[fb.path(res['id'], 'accuracy.txt')['id']].decode()
    assert '(FN)' in acc and 'Recall' in acc
    assert fb.content[fb.path(res['id'], 'confusion_matrix.png')['id']][:4] == b'\x89PNG'
    assert fb.path(res['id'], 'README.txt')
    assert all(os.path.getsize(p) == 0 for p in m['files'])                # local copies freed
    assert df['thumb'].map(os.path.exists).all()


def test_job_unlabeled_and_rerun(tmp_path):
    fb, top, lc = labeled_box()
    c = client_for(fb)
    job, _ = run_job(fb, c, fb.path(lc, 'non_empty')['id'], tmp_path, labeled=False)
    assert job.status == 'done'
    res = fb.path(fb.path(lc, 'non_empty')['id'], job.results_name)
    assert not fb.path(res['id'], 'accuracy_check') and not fb.path(res['id'], 'accuracy.txt')
    # a second sort of the same folder skips the earlier results folder and reuses the score cache
    n_calls = len(fb.calls)
    job2, m2 = run_job(fb, c, fb.path(lc, 'non_empty')['id'], tmp_path, labeled=False)
    assert job2.status == 'done' and len(job2.df) == len(job.df)


def test_job_permission_error_and_cancel(tmp_path):
    fb, top, lc = labeled_box()
    c = client_for(fb)
    fb.readonly.add(lc)
    job, _ = run_job(fb, c, lc, tmp_path)
    assert job.status == 'error' and 'permission' in job.error
    fb.readonly.clear()
    m = mirror_folder(c, lc, str(tmp_path / 'm2'))
    files = files_from_subfolders(m['root'], 'empty', 'non_empty')
    slow = lambda x: (time.sleep(0.05), brightness_fn(x))[1]
    job = BoxJob(c, Ensemble([slow], CFG), RULE_JSON, files, m['files'], lc, 'LC_34', ScoreCache(str(tmp_path / 'c2.json')),
                 'sig', str(tmp_path / 't2'))
    job.start()
    while job.done < 2 and job.thread.is_alive():
        time.sleep(0.02)
    job.cancel = True
    job.thread.join(60)
    assert job.status == 'cancelled' and job.done < len(files)
    assert all(os.path.getsize(p) == 0 for p in m['files'])


def test_box_waiting_overlaps_with_scoring(tmp_path):
    """Downloads run ahead and copies run in parallel, so Box's waiting hides behind the model's work."""
    fb, top, lc = labeled_box()
    c = client_for(fb)
    m = mirror_folder(c, lc, str(tmp_path / 'mirror'))
    files = files_from_subfolders(m['root'], 'empty', 'non_empty')
    calls = {'n': 0}

    def slow_model(x):
        calls['n'] += 1
        time.sleep(0.1)
        return brightness_fn(x)
    fb.latency = 0.15
    n0 = len(fb.calls)
    job = BoxJob(c, Ensemble([slow_model, slow_model], CFG), RULE_JSON, files, m['files'], lc, 'LC_34',
                 ScoreCache(str(tmp_path / 'c.json')), 'sig', str(tmp_path / 'th'))
    t0 = time.time()
    job.start()
    job.thread.join(300)
    elapsed = time.time() - t0
    assert job.status == 'done', job.error
    one_at_a_time = (len(fb.calls) - n0) * fb.latency + calls['n'] * 0.1
    print(f'{elapsed:.1f} s with overlap vs at least {one_at_a_time:.1f} s one step at a time')
    assert elapsed < 0.75 * one_at_a_time
    res = fb.path(lc, job.results_name)
    copied = sum(len(fb.children(fb.path(res['id'], p)['id'])) for p in ('1_bird', '2_unsure_please_check', '3_empty'))
    assert copied == len(files)                                   # every copy finished before "done"


def test_copy_permission_error_stops_the_job(tmp_path):
    fb, top, lc = labeled_box()
    c = client_for(fb)
    fb.deny_copy = True
    job, m = run_job(fb, c, lc, tmp_path)
    assert job.status == 'error' and 'permission' in job.error
    assert job.done < len(m['files'])                             # stopped early, not after every file
    assert all(os.path.getsize(p) == 0 for p in m['files'])       # no photos left on the server
