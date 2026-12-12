"""Click through the site with Streamlit's AppTest (fake model). Uploads are placed on disk directly,
because AppTest cannot drive the browser's file picker."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_app import make_labeled, make_photo  # noqa: E402

from streamlit.testing.v1 import AppTest  # noqa: E402

HARNESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ui_harness.py')


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv('SESSION_DIR', str(tmp_path / 'sessions'))
    monkeypatch.setenv('CACHE_DIR', str(tmp_path / 'cache'))
    return tmp_path / 'sessions' / 'visitor' / 'upload'


def start(upload_dir=None):
    import streamlit as st
    st.cache_resource.clear()          # the model loader is cached; each test loads its own fake model
    at = AppTest.from_file(HARNESS, default_timeout=180)
    at.session_state['sid'] = 'visitor'
    at.session_state['uploader'] = 0
    at.run()
    assert not at.exception, at.exception
    return at


def button(at, start_text):
    return [b for b in at.button if b.label.startswith(start_text)][0]


def test_empty_page_shows_uploader(env):
    at = start()
    assert any('1. Choose your photos' in h.value for h in at.header)
    assert not any('2. Choose' in h.value for h in at.header)


def test_labeled_folder(env):
    make_labeled(str(env / 'LC_34'))
    make_photo(str(env / 'LC_34' / 'extra' / 'IMG_1.JPG'), True)   # not in empty / non_empty: sorted, not graded
    at = start()
    assert 'Uploaded 10 photos and 2 videos' in at.success[0].value
    assert '📁 empty   (4 photos, 1 video)' in at.code[0].value
    assert at.selectbox[0].value == 'LC_34'
    assert any('already sorted by a person' in i.value for i in at.info)
    assert any('1 file have no true label' in w.value or '1 file has no true label' in w.value for w in at.warning)
    button(at, '🔍').click().run()
    assert not at.exception, at.exception
    df = at.session_state['result']['df']
    assert df['pile'].value_counts().to_dict() == {'Bird': 6, 'Empty': 6}
    assert df['group'].value_counts().to_dict() == {'TN': 5, 'TP': 5, 'FN': 1, '': 1}
    assert any('4. How accurate was the model?' in h.value for h in at.header)
    assert any('Birds found: 5 of 6' in m.value for m in at.markdown)
    assert [m.value for m in at.metric][:3] == ['6', '0', '6']
    assert not any('used to train the model' in w.value for w in at.warning)   # nothing is a training photo here
    admin = [e for e in at.expander if e.label.startswith('About the model')][0]
    assert any('No model_check.json' in w.value for w in admin.warning)
    # choose a subfolder only: no labels inside it, so no accuracy section
    at.selectbox[0].set_value('LC_34/non_empty').run()
    assert any('have not been sorted by a person' in i.value for i in at.info)
    button(at, '🔍').click().run()
    assert not any('4. How accurate' in h.value for h in at.header)
    # delete everything
    button(at, '🗑️').click().run()
    assert not env.exists() and any('1. Choose' in h.value for h in at.header)


def test_spreadsheet_labels(env):
    root = env / 'LC_40'
    for i in range(3):
        make_photo(str(root / f'RCNX{i:04d}.JPG'), i == 2)
    pd.DataFrame({'filename': ['RCNX0000.JPG', 'RCNX0001.JPG', 'RCNX0002.JPG'], 'label': ['empty', 'empty', 'non_empty']}) \
        .to_csv(root / 'labels.csv', index=False)
    at = start()
    assert any('spreadsheet **labels.csv**' in i.value for i in at.info)
    button(at, '🔍').click().run()
    assert not at.exception, at.exception
    assert at.session_state['result']['df']['group'].value_counts().to_dict() == {'TN': 2, 'TP': 1}


def test_training_photos_warning(env, monkeypatch):
    from snpl_app.pipeline import file_md5
    make_labeled(str(env / 'LC_34'))
    monkeypatch.setenv('TEST_TRAIN_MD5', ','.join(file_md5(str(env / 'LC_34' / 'empty' / f'RCNX000{i}.JPG')) for i in range(4)))
    at = start()
    button(at, '🔍').click().run()
    assert not at.exception, at.exception
    w = [x.value for x in at.warning if 'used to train the model' in x.value]
    assert w and '4 of these files were used to train the model' in w[0]
    assert 'On only the 7 files the model never saw: birds found 5 of 6, empties cleared 1 of 1.' in w[0]
    admin = [e for e in at.expander if e.label.startswith('About the model')][0]
    assert any('checked' in x.value for x in admin.success)


def test_wrong_model_is_refused(env, monkeypatch):
    monkeypatch.setenv('TEST_WRONG_MODEL', '1')
    make_labeled(str(env / 'LC_34'))
    at = start()
    button(at, '🔍').click().run()
    assert not at.exception, at.exception
    assert any('wrong model files' in e.value for e in at.error), ([e.value[:120] for e in at.error], [s.value[:80] for s in at.success])
    assert not any(h.value.startswith('3. Results') for h in at.header)


# ---------------------------------------------------------------------------- Box
@pytest.fixture
def box(env, monkeypatch):
    import fake_box
    from test_box import labeled_box
    monkeypatch.setenv('BOX_CLIENT_ID', 'cid')
    monkeypatch.setenv('BOX_CLIENT_SECRET', 'secret')
    monkeypatch.setenv('BOX_REDIRECT_URI', 'https://plover.example')
    fb, top, lc = labeled_box()
    fake_box.SHARED = fb
    return fb, top, lc


def wait_for_results(at, timeout=120):
    import time
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(0.5)
        at.run()
        assert not at.exception, at.exception
        if any(h.value.startswith('3. Results') for h in at.header):
            return at
    raise AssertionError('the Box job did not finish')


def test_box_right_click_entry(box):
    """Box -> Integrations opens the site with auth_code and the folder id: sort it and save the results in Box."""
    fb, top, lc = box
    at = AppTest.from_file(HARNESS, default_timeout=180)
    import streamlit as st
    st.cache_resource.clear()
    at.query_params['auth_code'] = fb.new_code()
    at.query_params['box_item'] = lc
    at.run()
    assert not at.exception, at.exception
    assert any('Box folder **LC_34**' in x.value for x in at.success), [x.value for x in at.success]
    assert '📁 empty' in at.code[0].value and 'plover_sorted_' not in at.code[0].value
    assert any('already sorted by a person' in i.value for i in at.info)
    button(at, '🔍 Sort this Box folder').click().run()
    assert not at.exception, at.exception
    wait_for_results(at)
    res = at.session_state['result']
    assert res['box_url'].startswith('https://app.box.com/folder/') and res['box_name'].startswith('plover_sorted_')
    out = fb.path(lc, res['box_name'])
    assert out and fb.path(out['id'], '1_bird') and fb.path(out['id'], 'accuracy_check/FN/RCNX0150.JPG')
    assert any('4. How accurate' in h.value for h in at.header)
    assert any(b.label.startswith('📦 Open plover_sorted_') for b in at.get('link_button'))
    assert not any(b.label.startswith('⬇️ Download all photos') for b in at.get('download_button'))
    assert at.query_params.get('auth_code') in (None, [], '')          # the one-time code is removed from the address


def test_box_expired_link_then_sign_in(box):
    """The link from Box expired (site was asleep): the site asks to sign in, and the sign-in returns to that folder."""
    from snpl_app.box import make_state
    fb, top, lc = box
    import streamlit as st
    st.cache_resource.clear()
    at = AppTest.from_file(HARNESS, default_timeout=180)
    at.query_params['auth_code'] = 'expired-code'
    at.query_params['box_item'] = lc
    at.run()
    assert not at.exception, at.exception
    assert any('expired before the site was ready' in w.value for w in at.warning)
    links = [b for b in at.get('link_button') if 'Sign in with Box' in b.label]
    assert links and 'client_id=cid' in links[0].proto.url and 'redirect_uri=https%3A%2F%2Fplover.example' in links[0].proto.url
    # Box sends the person back with ?code=...&state=... (state carries the folder)
    at2 = AppTest.from_file(HARNESS, default_timeout=180)
    at2.query_params['code'] = fb.new_code()
    at2.query_params['state'] = make_state('secret', lc)
    at2.run()
    assert not at2.exception, at2.exception
    assert any('Box folder **LC_34**' in x.value for x in at2.success)


def test_box_sign_in_and_pick_folder(box):
    from snpl_app.box import make_state
    fb, top, lc = box
    import streamlit as st
    st.cache_resource.clear()
    at = AppTest.from_file(HARNESS, default_timeout=180)
    at.query_params['code'] = fb.new_code()
    at.query_params['state'] = make_state('secret', '')
    at.run()
    assert not at.exception, at.exception
    assert any('Signed in to Box as **Staff Member**' in c.value for c in at.caption)
    at.selectbox[0].set_value(top).run()                     # browse: All Files -> Plover 2026
    button(at, 'Open').click().run()
    assert any('Plover 2026' in c.value for c in at.caption)
    at.text_input[0].set_value(f'https://app.box.com/folder/{fb.path(lc, "non_empty")["id"]}').run()
    button(at, '📂 Use this folder').click().run()
    assert not at.exception, at.exception
    assert any('Box folder **non_empty**' in x.value for x in at.success)
    assert any('have not been sorted by a person' in i.value for i in at.info)
    # a forged state is refused
    at3 = AppTest.from_file(HARNESS, default_timeout=180)
    at3.query_params['code'] = fb.new_code()
    at3.query_params['state'] = 'forged'
    at3.run()
    assert any('not valid' in w.value for w in at3.warning)


def test_upload_only_without_box(env):
    at = start()
    assert not any('Box' in t.label for t in at.tabs)
