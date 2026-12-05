"""Tests with fake and tiny models. Run: python -m pytest -q tests"""
import io
import json
import os
import sys
import zipfile

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from snpl_app.labels import (all_files, detect_csv_labels, files_from_csv, files_from_subfolders, guess_subfolders,
                             subfolder_names)
from snpl_app.models import load_rule, model_paths
from snpl_app.pipeline import run_folder
from snpl_app.results import add_outcomes, build_zip, confusion, metrics_table, results_csv, summary_sentences
from snpl_app.scoring import Ensemble, ScoreCache, apply_rule, needs_zoom, open_full, score_photo, score_video, zoom_tiles
from snpl_app.uploads import build_tree, collapse_single_folder, extract_zip, flatten, render_tree, safe_relpath, save_upload

RULE = {'floor': 0.029960520864479374, 'cutoff': 0.07363422960042951,
        'zoom_cutoff': 0.07494914969117537, 'bird_cutoff': 0.5}
CFG = {'img_size': [48, 72], 'crop_top': 0.0, 'crop_bottom': 0.0, 'enhance': True, 'tta': True,
       'zoom_grid': 2, 'zoom_overlap': 0.2}


def make_photo(path, bird, size=(300, 200)):
    rng = np.random.default_rng(abs(hash(path)) % 2 ** 32)
    a = rng.integers(40, 90, (size[1], size[0], 3), dtype=np.uint8)
    if bird:
        a[60:140, 100:200] = 230
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(a).save(path, quality=92)


def make_video(path, bird_from_frame=None, n=40, fps=10):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), fps, (160, 120))
    for i in range(n):
        f = np.full((120, 160, 3), 60, np.uint8)
        if bird_from_frame is not None and i >= bird_from_frame:
            f[40:80, 50:110] = 230
        vw.write(f)
    vw.release()


def brightness_fn(x):
    """Fake model: a near-white patch = bird."""
    frac = (x.reshape(len(x), -1, 3).min(axis=2) > 200).mean(axis=1)
    return np.where(frac > 0.02, 0.95, 0.01)


def make_labeled(root):
    for sub, bird in (('empty', False), ('non_empty', True)):
        for i in range(4):
            make_photo(os.path.join(root, sub, f'RCNX{100 * bird + i:04d}.JPG'), bird)
    make_photo(os.path.join(root, 'non_empty', 'RCNX0150.JPG'), False)     # a "bird" the fake model misses
    make_video(os.path.join(root, 'non_empty', 'RCNX0900.AVI'), bird_from_frame=25)
    make_video(os.path.join(root, 'empty', 'RCNX0901.AVI'))


# ---------------------------------------------------------------------------
def test_safe_paths_and_zip(tmp_path):
    assert safe_relpath('../../etc/passwd') == os.path.join('etc', 'passwd')
    assert safe_relpath('LC_40/RCNX0001.JPG') == os.path.join('LC_40', 'RCNX0001.JPG')
    assert safe_relpath('__MACOSX/LC_40/._RCNX0001.JPG') == ''
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        z.writestr('LC_40/empty/a.jpg', b'x')
        z.writestr('../evil.jpg', b'x')
        z.writestr('__MACOSX/LC_40/._a.jpg', b'x')
    n = save_upload('LC_40.zip', buf.getvalue(), str(tmp_path / 'up'))
    assert n == 2
    assert os.path.exists(tmp_path / 'up' / 'LC_40' / 'LC_40' / 'empty' / 'a.jpg')
    assert os.path.exists(tmp_path / 'up' / 'LC_40' / 'evil.jpg')     # kept inside the upload folder
    buf2 = io.BytesIO()
    with zipfile.ZipFile(buf2, 'w') as z:
        z.writestr('LC_41/empty/a.jpg', b'x')
        z.writestr('LC_41/non_empty/b.jpg', b'x')
    assert save_upload('LC_41.zip', buf2.getvalue(), str(tmp_path / 'up2')) == 2
    assert os.path.exists(tmp_path / 'up2' / 'LC_41' / 'non_empty' / 'b.jpg')     # no LC_41/LC_41
    # up/ holds one folder, LC_40, which holds two things: the tree starts at up/LC_40
    assert collapse_single_folder(str(tmp_path / 'up')).endswith(os.path.join('up', 'LC_40'))


def test_tree(tmp_path):
    make_labeled(str(tmp_path / 'LC_34'))
    tree = build_tree(str(tmp_path / 'LC_34'))
    txt = render_tree(tree)
    assert '📁 empty   (4 photos, 1 video)' in txt and '📁 non_empty   (5 photos, 1 video)' in txt
    assert tree.total_media == 11 and len(flatten(tree)) == 3


def test_subfolder_labels(tmp_path):
    make_labeled(str(tmp_path / 'f'))
    names = subfolder_names(str(tmp_path / 'f'))
    assert guess_subfolders(names) == ('empty', 'non_empty')
    assert guess_subfolders(['Bird', 'No Bird']) == ('No Bird', 'Bird')
    files = files_from_subfolders(str(tmp_path / 'f'), 'empty', 'non_empty')
    assert len(files) == 11 and sum(f.truth for f in files) == 6
    os.makedirs(tmp_path / 'f' / 'sorted_old')   # earlier output is ignored
    assert 'sorted_old' not in subfolder_names(str(tmp_path / 'f'))


def test_csv_labels(tmp_path):
    root = tmp_path / 'LC_40'
    for i in range(3):
        make_photo(str(root / f'RCNX{i:04d}.JPG'), i == 2)
    make_photo(str(root / 'RCNX0003.JPG'), False)
    pd.DataFrame({'filename': ['RCNX0001.JPG', 'RCNX0000.JPG', 'RCNX0002.JPG', 'RCNX9999.JPG'],
                  'Date': ['7/27/2026'] * 4}).to_csv(root / 'A_listing.csv', index=False)   # no labels: skipped
    pd.DataFrame({'File Name': ['rcnx0000.jpg', 'RCNX0001.JPG', 'RCNX0002.JPG', 'RCNX9999.JPG'],
                  'Bird?': ['no', 'no', 'yes', 'no']}).to_csv(root / 'labels.csv', index=False)
    g = detect_csv_labels(str(root))
    assert g and g['csv'] == 'labels.csv' and g['name_col'] == 'File Name' and g['label_col'] == 'Bird?'
    assert g['bird'] == ['yes'] and g['empty'] == ['no']
    files, missing = files_from_csv(str(root), g['df'], g['name_col'], g['label_col'], g['bird'], g['empty'])
    assert {f.name: f.truth for f in files} == {'RCNX0000.JPG': 0, 'RCNX0001.JPG': 0, 'RCNX0002.JPG': 1, 'RCNX0003.JPG': None}
    assert missing == ['rcnx9999.jpg']


def test_rule_reproduces_saved_result():
    p = os.path.join(os.path.dirname(__file__), 'fixtures', 'final_scores.csv')
    d = pd.read_csv(p)
    folders = apply_rule(d['score'], d['zoom'], RULE)
    assert (folders == d['folder: final (margin 1.3x)']).all()
    t, y = d['set'] == 'test', d['label']
    assert ((y == 1) & (folders == 'empty') & t).sum() == 0
    assert ((y == 0) & (folders != 'empty') & t).sum() == 18
    band_only = np.where([needs_zoom(s, RULE) for s in d['score']], d['zoom'], np.nan)
    assert (apply_rule(d['score'], band_only, RULE) == folders).all()


def test_ensemble_means_and_zoom(tmp_path):
    ens = Ensemble([lambda x: np.full(len(x), 0.2), lambda x: np.full(len(x), 0.4)], CFG)
    assert np.allclose(ens.full_scores(np.zeros((3, 48, 72, 3), np.uint8)), 0.3)
    ens2 = Ensemble([lambda x: np.array([0.1, 0.9, 0.2, 0.3] * 2)[:len(x)],
                     lambda x: np.array([0.5, 0.1, 0.1, 0.1] * 2)[:len(x)]], CFG)
    assert abs(ens2.zoom_score(np.zeros((4, 48, 72, 3), np.uint8)) - 0.7) < 1e-9
    p = str(tmp_path / 'a.jpg')
    make_photo(p, True, size=(576, 384))
    assert zoom_tiles(open_full(p), CFG).shape == (4, 48, 72, 3)


def test_labeled_run_matrix_and_zip(tmp_path):
    make_labeled(str(tmp_path / 'f'))
    files = files_from_subfolders(str(tmp_path / 'f'), 'empty', 'non_empty')
    ens = Ensemble([brightness_fn, brightness_fn], CFG)
    calls = []
    df = run_folder(ens, RULE, files, ScoreCache(str(tmp_path / 'c.json')), 'sig', str(tmp_path / 'th'),
                    progress=lambda *a: calls.append(a[0]))
    assert calls[-1] == 11 and (df['error'] == '').all() and df['thumb'].map(os.path.exists).all()
    df = add_outcomes(df)
    assert confusion(df).tolist() == [[5, 0], [1, 5]]
    vid = df[df['name'] == 'RCNX0900.AVI'].iloc[0]
    assert vid['pile'] == 'Bird' and vid['frames'] == 4 and vid['best_frame_sec'] >= 2.5
    assert [s[0] for s in summary_sentences(confusion(df))] == ['Birds found', 'Empties cleared', 'Flags that were right']
    assert len(metrics_table(confusion(df))) == 4
    z = zipfile.ZipFile(io.BytesIO(build_zip(df)))
    names = z.namelist()
    assert sum(n.startswith('sorted_photos/1_bird/') for n in names) == 5
    assert sum(n.startswith('sorted_photos/3_empty/') for n in names) == 6
    assert 'sorted_photos/accuracy_check/FN/RCNX0150.JPG' in names
    assert sum('/accuracy_check/' in n for n in names) == 11
    z2 = zipfile.ZipFile(io.BytesIO(build_zip(df, include_empty=False)))
    assert not any('/3_empty/' in n for n in z2.namelist())
    assert b'model_says' in results_csv(df)


def test_unlabeled_run(tmp_path):
    for i in range(3):
        make_photo(str(tmp_path / 'cam' / f'IMG_{i}.JPG'), i == 0)
    with open(tmp_path / 'cam' / 'broken.JPG', 'w') as f:
        f.write('not a photo')
    files = all_files(str(tmp_path / 'cam'))
    df = add_outcomes(run_folder(Ensemble([brightness_fn], CFG), RULE, files, ScoreCache(str(tmp_path / 'c.json')),
                                 'sig', str(tmp_path / 'th')))
    assert df['pile'].value_counts().to_dict() == {'Empty': 2, 'Bird': 1, 'Could not read': 1}
    assert (df['group'] == '').all() and confusion(df).sum() == 0
    assert 'damaged' in df.loc[df['name'] == 'broken.JPG', 'error'].iloc[0]
    names = zipfile.ZipFile(io.BytesIO(build_zip(df))).namelist()
    assert not any('accuracy_check' in n for n in names) and len([n for n in names if n.endswith('.JPG')]) == 3


def test_score_cache_skips_work(tmp_path):
    make_photo(str(tmp_path / 'p' / 'a.jpg'), True)
    files = all_files(str(tmp_path / 'p'))
    n = {'calls': 0}

    def counting(x):
        n['calls'] += 1
        return brightness_fn(x)
    cache_path = str(tmp_path / 'c.json')
    run_folder(Ensemble([counting], CFG), RULE, files, ScoreCache(cache_path), 'sig', str(tmp_path / 't1'))
    first = n['calls']
    run_folder(Ensemble([counting], CFG), RULE, files, ScoreCache(cache_path), 'sig', str(tmp_path / 't2'))
    assert first > 0 and n['calls'] == first


def test_model_folder_and_real_keras(tmp_path):
    """Tiny EfficientNetV2-S fold models in the Drive layout, loaded the way the site loads the real ones."""
    import keras
    from snpl_app import snpl_utils as su
    mdir = tmp_path / 'models'
    rule_json = {'model_run': 'final_v1', 'models': ['folds/fold_1/model.keras', 'folds/fold_2/model.keras'],
                 'settings': CFG, 'rule': RULE, 'safety_factor': 1.3}
    os.makedirs(mdir)
    (mdir / 'rule.json').write_text(json.dumps(rule_json))
    built = []
    for i, rel in enumerate(rule_json['models']):
        keras.utils.set_random_seed(i)
        m, _ = su.build_model((48, 72), weights=None)
        os.makedirs(os.path.dirname(mdir / rel), exist_ok=True)
        m.save(str(mdir / rel))
        built.append(m)
    rj, rdir = load_rule(str(mdir))
    paths = model_paths(str(mdir), rj, rdir)
    assert [os.path.relpath(p, mdir) for p in paths] == rule_json['models']
    ens = Ensemble.from_files(paths, rj['settings'])
    img = str(tmp_path / 'x.jpg')
    make_photo(img, True, size=(576, 384))
    x = su.load_image(img, (48, 72), 0, 0, True)[None].astype('float32')
    want = np.mean([(m.predict(x, verbose=0) + m.predict(x[:, :, ::-1], verbose=0)).ravel()[0] / 2 for m in built])
    assert abs(score_photo(ens, img, RULE)['score'] - want) < 1e-4
    vid = str(tmp_path / 'v.avi')
    make_video(vid, bird_from_frame=5)
    assert score_video(ens, vid, RULE)['frames'] == 4
    # files uploaded flat (no fold folders) are still found
    flat = tmp_path / 'flat'
    os.makedirs(flat)
    (flat / 'rule.json').write_text(json.dumps(rule_json))
    for i, p in enumerate(paths):
        os.link(p, flat / f'fold_{i + 1}.keras')
    rj2, rdir2 = load_rule(str(flat))
    assert len(model_paths(str(flat), rj2, rdir2)) == 2


def test_model_check(tmp_path):
    """The site refuses model files or a rule that notebook 13 did not check."""
    from snpl_app.models import WrongModelError, load_check, sha256, training_photo_md5s, verify_model
    files = []
    for i in range(3):
        p = tmp_path / f'fold_{i + 1}.keras'
        p.write_bytes(bytes([i]) * 1000)
        files.append(str(p))
    rule_json = {'rule': RULE, 'settings': CFG}
    assert load_check(str(tmp_path)) is None
    assert not verify_model(rule_json, files, None)['verified']
    check = {'model_sha256': [sha256(p) for p in reversed(files)], 'rule': RULE,
             'settings': {k: CFG[k] for k in ('img_size', 'enhance', 'tta')}, 'training_md5': ['abc']}
    (tmp_path / 'model_check.json').write_text(json.dumps(check))
    assert verify_model(rule_json, files, load_check(str(tmp_path)))['verified']      # order does not matter
    assert training_photo_md5s(check) == {'abc'}
    wrong = tmp_path / 'other.keras'
    wrong.write_bytes(b'x' * 1000)
    with pytest.raises(WrongModelError, match='2 of the 3'):
        verify_model(rule_json, files[:2] + [str(wrong)], check)
    with pytest.raises(WrongModelError, match='cutoff'):
        verify_model({'rule': {**RULE, 'cutoff': 0.0119}, 'settings': CFG}, files, check)
    with pytest.raises(WrongModelError, match='img_size'):
        verify_model({'rule': RULE, 'settings': {**CFG, 'img_size': [576, 864]}}, files, check)


def test_old_rule_json_is_refused(tmp_path):
    """final_v1's own rule.json (safety margin 2x, no safety_factor entry) must not be used by mistake."""
    (tmp_path / 'rule.json').write_text(json.dumps({'rule': RULE, 'settings': CFG, 'models': ['a.keras']}))
    with pytest.raises(KeyError, match='safety_factor'):
        load_rule(str(tmp_path))


def test_wrong_image_size_is_refused(tmp_path):
    import keras
    from snpl_app import snpl_utils as su
    from snpl_app.scoring import load_fold_model
    m, _ = su.build_model((48, 72), weights=None)
    m.save(str(tmp_path / 'm.keras'))
    assert load_fold_model(str(tmp_path / 'm.keras'), (48, 72)).input_shape[1:3] == (48, 72)
    with pytest.raises(ValueError, match='different runs'):
        load_fold_model(str(tmp_path / 'm.keras'), (384, 576))


def test_training_photos_are_marked(tmp_path):
    make_labeled(str(tmp_path / 'f'))
    files = files_from_subfolders(str(tmp_path / 'f'), 'empty', 'non_empty')
    df = run_folder(Ensemble([brightness_fn], CFG), RULE, files, ScoreCache(str(tmp_path / 'c.json')), 'sig',
                    str(tmp_path / 'th'))
    from snpl_app.pipeline import file_md5
    seen = {file_md5(str(tmp_path / 'f' / 'empty' / 'RCNX0000.JPG'))}
    out = add_outcomes(df, seen)
    assert out['seen_in_training'].sum() == 1 and out.loc[out['seen_in_training'], 'name'].iloc[0] == 'RCNX0000.JPG'
    assert b'seen_in_training' in results_csv(out)
    assert not add_outcomes(df)['seen_in_training'].any()
