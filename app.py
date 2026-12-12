"""Snowy Plover photo sorter: a website for staff.

1. Open a Box folder (from Box's Integrations menu or by signing in with Box here), or upload photos and
   videos (a folder or a zip), and see them as a folder tree.
2. Choose one folder to check.
3. The model sorts every file into Bird / Unsure / Empty. If the folder already has true labels
   (empty / non_empty subfolders or a spreadsheet), it also shows the confusion matrix.
4. Box: the sorted copies and a results spreadsheet are saved in a new folder in Box.
   Upload: download everything sorted into folders (and into TP / TN / FP / FN when labels exist).
"""
import os
import shutil
import threading
import uuid

import pandas as pd
import streamlit as st

from snpl_app import config
from snpl_app.box import (FOLDER_LINK, BoxClient, BoxError, authorize_url, check_state, folder_id_from_text, friendly,
                          make_state)
from snpl_app.box_job import BoxJob, mirror_folder
from snpl_app.labels import (_norm, all_files, csv_files, detect_csv_labels, files_from_csv, files_from_subfolders,
                             guess_filename_column, guess_label_column, guess_subfolders, guess_values, read_csv,
                             subfolder_names)
from snpl_app.models import (WrongModelError, fetch_model_dir, load_check, load_rule, model_paths, training_photo_md5s,
                             verify_model)
from snpl_app.pipeline import estimate_seconds, run_folder
from snpl_app.results import (GROUP_MEANING, GROUP_NAMES, add_outcomes, build_zip, confusion, confusion_figure,
                              counts_of, metrics_table, results_csv, summary_sentences)
from snpl_app.scoring import Ensemble, ScoreCache, model_signature
from snpl_app.uploads import build_tree, cleanup_old, collapse_single_folder, flatten, render_tree, save_upload

st.set_page_config(page_title='Snowy Plover photo sorter', page_icon='🐦', layout='wide')

CACHE_DIR = config.get('CACHE_DIR')
SESSION_ROOT = config.get('SESSION_DIR')
MAX_MB = int(config.get('MAX_UPLOAD_MB'))
PHOTO_TYPES = ['jpg', 'jpeg', 'png', 'tif', 'tiff', 'bmp']
VIDEO_TYPES = ['avi', 'mp4', 'mov', 'mpg', 'mpeg', 'webm']
PILE_ICON = {'Bird': '🐦', 'Unsure': '❓', 'Empty': '⬜', 'Could not read': '⚠️'}


# ----------------------------------------------------------------------------
# The model loads in the background as soon as the site wakes up
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def model_loader():
    holder = {'ens': None, 'rule': None, 'error': None, 'check': None, 'train_md5': set(), 'done': threading.Event()}

    def load():
        try:
            model_dir = fetch_model_dir(config.get('MODEL_REPO'), config.get('HF_TOKEN'), config.get('MODEL_DIR'), CACHE_DIR)
            rule_json, rule_dir = load_rule(model_dir)
            paths = model_paths(model_dir, rule_json, rule_dir)
            check = load_check(model_dir)
            holder['check'] = verify_model(rule_json, paths, check)     # stops here if the files are wrong
            holder['train_md5'] = training_photo_md5s(check)
            holder['ens'] = Ensemble.from_files(paths, rule_json['settings'])
            holder['rule'] = rule_json
        except Exception as e:
            holder['error'] = e
        finally:
            holder['done'].set()

    threading.Thread(target=load, daemon=True).start()
    return holder


@st.cache_resource(show_spinner=False)
def score_cache():
    return ScoreCache(os.path.join(CACHE_DIR, 'scores.json'))


loader = model_loader()

BOX_ID, BOX_SECRET = config.get('BOX_CLIENT_ID'), config.get('BOX_CLIENT_SECRET')
BOX_ON = bool(BOX_ID and BOX_SECRET)


@st.cache_resource(show_spinner=False)
def box_jobs():
    """Box sorting jobs of everyone using the site, so a job keeps going (and can be found again) after its page closes."""
    return {}


# ----------------------------------------------------------------------------
# This visitor's own folder on the server
# ----------------------------------------------------------------------------
ss = st.session_state
if 'sid' not in ss:
    ss.sid = uuid.uuid4().hex
    ss.uploader = 0
    cleanup_old(SESSION_ROOT, float(config.get('DELETE_AFTER_HOURS')))
SESSION = os.path.join(SESSION_ROOT, ss.sid)
UPLOAD = os.path.join(SESSION, 'upload')


def has_upload():
    return os.path.isdir(UPLOAD) and any(os.scandir(UPLOAD))


def forget_everything():
    shutil.rmtree(SESSION, ignore_errors=True)
    for k in ('result', 'chosen', 'source', 'box_job', 'box_pending'):
        ss.pop(k, None)
    ss.uploader += 1


def job_key(folder_id):
    user = (ss.get('box').user or {}).get('id', '?') if ss.get('box') else '?'
    return f'{user}:{folder_id}'


def open_box_folder(folder_id):
    """Read a Box folder's layout onto the server and make it the folder to sort."""
    shutil.rmtree(os.path.join(SESSION, 'box'), ignore_errors=True)
    for k in ('result', 'box_job'):
        ss.pop(k, None)
    with st.spinner('Reading the folder from Box…'):
        src = mirror_folder(ss.box, folder_id, os.path.join(SESSION, 'box'))
    ss.source = {'kind': 'box', **src}


def plural(n, word, many=None):
    return f'{n} {word if n == 1 else (many or word + "s")}'


def fmt_time(sec):
    sec = max(0, int(round(sec)))
    if sec < 60:
        return 'less than a minute'
    if sec < 5400:
        m = round(sec / 60)
        return plural(m, 'minute')
    return f'{sec / 3600:.1f} hours'


def describe(n_img, n_vid):
    bits = []
    if n_img:
        bits.append(plural(n_img, 'photo'))
    if n_vid:
        bits.append(plural(n_vid, 'video'))
    return ' and '.join(bits) or 'no photos or videos'


def caption(r):
    if r['error']:
        return f"**{r['name']}**  \n{r['error']}"
    bits = [f"**{r['name']}**"]
    if r['media'] == 'video':
        sec = r['best_frame_sec']
        bits.append(f'🎞️ video · frame at {int(sec)} s' if pd.notna(sec) else '🎞️ video')
    if pd.notna(r['score']):
        bits.append(f"bird score {r['score']:.2f}")
    return '  \n'.join(bits)


def gallery(rows, key, per_page=24, ncols=4):
    if rows.empty:
        st.caption('Nothing here.')
        return
    rows = rows.sort_values('score', ascending=False, na_position='last')
    pages = (len(rows) - 1) // per_page + 1
    page = 1
    if pages > 1:
        page = st.number_input(f'Page (1–{pages})', min_value=1, max_value=pages, value=1, key=f'{key}_page')
    chunk = rows.iloc[(page - 1) * per_page: page * per_page]
    for i in range(0, len(chunk), ncols):
        cols = st.columns(ncols)
        for col, (_, r) in zip(cols, chunk.iloc[i:i + ncols].iterrows()):
            with col:
                if r['thumb']:
                    st.image(r['thumb'], width='stretch')
                else:
                    st.markdown('🖼️ *no preview*')
                st.caption(caption(r))


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.title('🐦 Snowy Plover photo sorter')
st.markdown(('Choose a folder of trail-camera photos and videos in Box, or upload them from your computer. '
             if BOX_ON else 'Upload photos and videos from a trail camera. ') +
            'A computer model checks each one for birds and sorts them into **Bird**, **Unsure** and **Empty**, so you '
            'only need to look at the ones that might have a bird.')
with st.expander('How does it work?'):
    st.markdown(
        '- The model was trained on labeled Snowy Plover trail-camera photos from the Great Salt Lake.\n'
        '- **Bird**: the model is confident there is a bird.  \n'
        '  **Unsure**: the model thinks there might be a bird. It is set to be cautious, so look through these.  \n'
        '  **Empty**: the model found no bird.\n'
        '- Videos are checked one frame per second. If any frame might have a bird, the video goes to Bird or Unsure. '
        'The model learned from photos and from frames of videos that had birds, but never from an empty video, so '
        'empty videos often end up in Unsure.\n'
        '- If your photos are already sorted by a person (folders named **empty** and **non_empty**, or a '
        'spreadsheet with labels), the site also shows how often the model agreed with that person.\n'
        '- Your files are only used for sorting. They are deleted from the server within '
        f"{config.get('DELETE_AFTER_HOURS')} hours, or right away when you click **Delete my files**."
        + ('\n- **Box:** the site uses your own Box permissions. It reads the photos from Box and saves sorted '
           '*copies* in a new folder **plover_sorted_…** inside the folder you chose; the originals are never moved '
           'or changed. Each photo is deleted from the server as soon as it has been checked.' if BOX_ON else ''))

# ---------------------------------------------------------------- Coming back from Box
qp = st.query_params
if BOX_ON and (qp.get('auth_code') or (qp.get('code') and qp.get('state'))):
    code = qp.get('auth_code') or qp.get('code')
    pending = qp.get('box_item', '')
    state = qp.get('state', '')
    st.query_params.clear()                    # a code works once; never reuse it on a rerun
    try:
        if state:
            pending = check_state(BOX_SECRET, state)
        client = BoxClient(BOX_ID, BOX_SECRET)
        client.sign_in(code)
        ss.box = client
        forget_everything()
        ss.box_pending = pending
    except BoxError as e:
        ss.box_signin_error = friendly(e)
        if e.code == 'invalid_grant':
            ss.box_signin_error = ('The link from Box expired before the site was ready (this happens when the site '
                                   'has been asleep). Please click **Sign in with Box** below.')
        ss.box_pending = pending

# ---------------------------------------------------------------- 1. Photos
st.header('1. Choose your photos')
source = ss.get('source')
if source is None and has_upload():
    source = ss.source = {'kind': 'upload'}
if source is None and BOX_ON and ss.get('box') and ss.get('box_pending'):
    pending = ss.pop('box_pending')
    try:
        open_box_folder(pending)
        st.rerun()
    except BoxError as e:
        st.error(friendly(e))
if source is None:
    if BOX_ON:
        tab_box, tab_folder, tab_files = st.tabs(['📦 A folder in Box', '📁 Upload a folder from my computer',
                                                  '🗜️ Upload a zip file or single files'])
        with tab_box:
            if ss.get('box_signin_error'):
                st.warning(ss.pop('box_signin_error'))
            if not ss.get('box'):
                st.markdown('Sort photos that are already in Box. Nothing is downloaded to your computer: the site '
                            'reads the photos from Box and saves the sorted copies in a new folder next to them.')
                redirect = config.get('BOX_REDIRECT_URI')
                st.link_button('🔑 Sign in with Box', authorize_url(BOX_ID, redirect, make_state(BOX_SECRET, ss.get('box_pending', ''))),
                               type='primary')
                st.caption('Opens Box in a new tab; after you allow access you come back to this site there. '
                           'Or, in Box itself, click **⋯** next to a folder → **Integrations** → **Sort plover photos**.')
            else:
                me = ss.box.user or {}
                c1, c2 = st.columns([3, 1])
                c1.caption(f"Signed in to Box as **{me.get('name', '?')}** ({me.get('login', '')})")
                if c2.button('Sign out of Box', width='stretch'):
                    ss.box = None
                    st.rerun()
                link = st.text_input('Paste a link to a Box folder', placeholder='https://app.box.com/folder/123456789',
                                     help='Open the folder in Box and copy the address from the browser.')
                if link:
                    fid = folder_id_from_text(link)
                    if not fid:
                        st.error('That does not look like a Box folder link (it should contain /folder/ and a number).')
                    elif st.button('📂 Use this folder', type='primary'):
                        try:
                            open_box_folder(fid)
                            st.rerun()
                        except BoxError as e:
                            st.error(friendly(e))
                st.markdown('**Or find the folder:**')
                cur = ss.setdefault('box_browse', ['0'])
                try:
                    here = ss.box.folder(cur[-1])
                    subs_box = ss.box.subfolders(cur[-1])
                except BoxError as e:
                    st.error(friendly(e))
                    here, subs_box = {'name': '?', 'path_collection': {'entries': []}}, []
                path = ' / '.join([p['name'] for p in here.get('path_collection', {}).get('entries', [])] + [here['name']])
                st.caption(f'📂 {path}')
                c1, c2, c3 = st.columns([3, 1, 1])
                names = {e['id']: e['name'] for e in subs_box}
                pick = c1.selectbox('Folders here', [''] + list(names), format_func=lambda i: names.get(i, '— choose a folder —'),
                                    label_visibility='collapsed')
                if c2.button('Open', disabled=not pick, width='stretch'):
                    cur.append(pick)
                    st.rerun()
                if c3.button('⬆️ Up', disabled=len(cur) == 1, width='stretch'):
                    cur.pop()
                    st.rerun()
                if cur[-1] != '0' and st.button(f"📂 Sort the folder “{here['name']}”", type='primary'):
                    try:
                        open_box_folder(cur[-1])
                        st.rerun()
                    except BoxError as e:
                        st.error(friendly(e))
    else:
        tab_folder, tab_files = st.tabs(['📁 Upload a folder', '🗜️ Upload a zip file or single files'])
    with tab_folder:
        picked_dir = st.file_uploader('Choose the folder with your photos (subfolders are included)',
                                      type=PHOTO_TYPES + VIDEO_TYPES + ['csv'], accept_multiple_files='directory',
                                      key=f'dir_{ss.uploader}', max_upload_size=MAX_MB)
    with tab_files:
        picked_files = st.file_uploader('Choose a .zip file, or select photos and videos',
                                        type=PHOTO_TYPES + VIDEO_TYPES + ['csv', 'zip'], accept_multiple_files=True,
                                        key=f'files_{ss.uploader}', max_upload_size=MAX_MB)
    picked = (picked_dir or []) + (picked_files or [])
    if picked:
        with st.spinner(f'Saving {plural(len(picked), "file")}…'):
            n = 0
            for f in picked:
                try:
                    n += save_upload(f.name, f.getvalue(), UPLOAD)
                except Exception as e:
                    st.warning(f'Could not open {f.name}: {e}')
        ss.uploader += 1          # empties the upload box, which frees the server's memory
        ss.pop('result', None)
        ss.source = {'kind': 'upload'}
        st.rerun()
    for t in (tab_folder, tab_files):
        t.caption('Tip: uploading a folder keeps its subfolders. A zip file works too. Supported: '
                  'JPG/PNG/TIFF photos, AVI/MP4/MOV videos, and CSV spreadsheets.')
    st.stop()

IN_BOX = source['kind'] == 'box'
if IN_BOX:
    root = source['root']
    tree = build_tree(root, source['name'])
    c1, c2 = st.columns([3, 1])
    c1.success(f"📦 Box folder **{source['name']}**: "
               f"{describe(sum(n.n_images for n in flatten(tree)), sum(n.n_videos for n in flatten(tree)))}. "
               f"[Open it in Box]({FOLDER_LINK.format(source['id'])})")
    if c2.button('📂 Choose a different folder', width='stretch'):
        forget_everything()
        st.rerun()
    if tree.total_media == 0:
        st.error('No photos or videos were found in this Box folder.')
        st.stop()
else:
    root = collapse_single_folder(UPLOAD)
    tree = build_tree(root, os.path.basename(root) if root != UPLOAD else 'Your upload')
    c1, c2 = st.columns([3, 1])
    c1.success(f'✅ Uploaded {describe(sum(n.n_images for n in flatten(tree)), sum(n.n_videos for n in flatten(tree)))}.')
    if c2.button('🗑️ Delete my files and start over', width='stretch'):
        forget_everything()
        st.rerun()
    if tree.total_media == 0:
        st.error('No photos or videos were found in what you uploaded. Please try again.')
        st.stop()

# ---------------------------------------------------------------- 2. Choose a folder
st.header('2. Choose which folder to check')
tree_text = render_tree(tree)
with st.container(height=min(420, 70 + 22 * tree_text.count('\n')), border=True):
    st.code(tree_text, language=None)

nodes = [n for n in flatten(tree) if n.total_media > 0]
labels = {n.rel: f"📁 {n.rel}   ({describe(sum(x.n_images for x in flatten(n)), sum(x.n_videos for x in flatten(n)))})"
          for n in nodes}
if len(nodes) == 1:
    node = nodes[0]
else:
    rels = [n.rel for n in nodes]
    chosen = st.selectbox('Folder to check (everything inside it, including its subfolders)', rels,
                          format_func=labels.get, index=0)
    node = next(n for n in nodes if n.rel == chosen)
folder = node.path

# How the true labels are read
subs = subfolder_names(folder)
g_empty, g_bird = guess_subfolders(subs)
csv_guess = None if (g_empty and g_bird) else detect_csv_labels(folder)
auto = 'subfolders' if (g_empty and g_bird) else 'csv' if csv_guess else 'none'
mode_names = {'auto': 'Automatic (recommended)', 'none': 'Just sort the photos (no accuracy check)',
              'subfolders': 'True labels are in subfolders', 'csv': 'True labels are in a spreadsheet'}
mode = 'auto'
with st.expander('Change how the true labels are read (optional)'):
    mode = st.radio('True labels', list(mode_names), format_func=mode_names.get, horizontal=False, key='mode')
use = auto if mode == 'auto' else mode

files, notes = [], []
if use == 'subfolders':
    if len(subs) < 2:
        st.error('This folder needs two subfolders, one with empty photos and one with bird photos.')
        st.stop()
    e_name, b_name = g_empty or subs[0], g_bird or subs[min(1, len(subs) - 1)]
    if mode == 'subfolders':
        c1, c2 = st.columns(2)
        e_name = c1.selectbox('Subfolder with EMPTY photos', subs, index=subs.index(e_name))
        b_name = c2.selectbox('Subfolder with BIRD photos', subs, index=subs.index(b_name))
        if e_name == b_name:
            st.error('Pick two different subfolders.')
            st.stop()
    files = files_from_subfolders(folder, e_name, b_name)
    st.info(f'🔎 This folder is already sorted by a person into **{e_name}** (empty) and **{b_name}** (bird). '
            'After sorting, the site will show how often the model agreed with the person.')
elif use == 'csv':
    sheets = csv_files(folder)
    if not sheets:
        st.error('There is no spreadsheet (.csv) directly in this folder.')
        st.stop()
    g = csv_guess or {}
    sheet = g.get('csv', sheets[0])
    if mode == 'csv':
        sheet = st.selectbox('Spreadsheet', sheets, index=sheets.index(sheet) if sheet in sheets else 0)
    df_csv = g['df'] if g and g.get('csv') == sheet else read_csv(os.path.join(folder, sheet))
    cols = list(df_csv.columns)
    name_col = g.get('name_col') if g.get('csv') == sheet else guess_filename_column(df_csv)
    label_col = g.get('label_col') if g.get('csv') == sheet else guess_label_column(df_csv, name_col)
    if mode == 'csv':
        c1, c2 = st.columns(2)
        name_col = c1.selectbox('Column with the file name', cols, index=cols.index(name_col) if name_col in cols else 0)
        others = [c for c in cols if c != name_col] or cols
        label_col = c2.selectbox('Column with the label', others,
                                 index=others.index(label_col) if label_col in others else 0)
    if not name_col or not label_col:
        st.error(f'Could not find a file-name column and a label column in {sheet}. '
                 'Open "Change how the true labels are read" to pick them.')
        st.stop()
    values = sorted(v for v in df_csv[label_col].astype(str).unique() if v.strip())[:50]
    bird_vals, empty_vals = guess_values(values)
    if mode == 'csv':
        c1, c2 = st.columns(2)
        bird_vals = c1.multiselect('Labels that mean BIRD', values, default=bird_vals)
        empty_vals = c2.multiselect('Labels that mean EMPTY', [v for v in values if v not in bird_vals],
                                    default=[v for v in empty_vals if v not in bird_vals])
    if not bird_vals or not empty_vals:
        st.error('Choose which labels mean bird and which mean empty (under "Change how the true labels are read").')
        st.stop()
    files, missing = files_from_csv(folder, df_csv, name_col, label_col, bird_vals, empty_vals)
    st.info(f'🔎 Found true labels in the spreadsheet **{sheet}** (column "{label_col}": '
            f'{", ".join(bird_vals)} = bird, {", ".join(empty_vals)} = empty). After sorting, the site will show '
            'how often the model agreed.')
    if missing:
        notes.append(f'{plural(len(missing), "file")} listed in the spreadsheet are not in this folder '
                     f'(for example {", ".join(missing[:3])}).')
else:
    files = all_files(folder)
    st.info('These photos have not been sorted by a person, so the site will just sort them. '
            '(To also check the model\'s accuracy, put photos in two folders named **empty** and **non_empty** '
            + ('and choose the folder that holds them.)' if IN_BOX else 'and upload the parent folder.)'))

n_unlabeled = sum(f.truth is None for f in files)
if use != 'none' and n_unlabeled:
    notes.append(f'{plural(n_unlabeled, "file")} have no true label. They will be sorted but left out of the accuracy check.')
include_videos = st.checkbox('Include videos', value=True,
                             help='Videos take longer: one frame per second is checked.')
if not include_videos:
    files = [f for f in files if f.media == 'image']
for n in notes:
    st.warning(n)
if not files:
    st.error('There is nothing to check in this folder.')
    st.stop()

n_img = sum(f.media == 'image' for f in files)
wait = estimate_seconds(files) + (0 if loader['done'].is_set() else 90)
run_key = (folder, use, tuple((f.rel, f.truth) for f in files))


def model_or_stop(status):
    if not loader['done'].is_set():
        status.write('Getting the model ready (only needed once after the site wakes up)…')
        loader['done'].wait()
    if loader['error']:
        status.update(label='The model could not be loaded', state='error')
        if isinstance(loader['error'], WrongModelError):
            st.error('The site is set up with the wrong model files, so it will not sort photos. '
                     'Please tell the site administrator.\n\n' f"Details: {loader['error']}")
        else:
            st.error('Sorry, the sorting model could not be loaded. Please tell the site administrator.\n\n'
                     f"`{type(loader['error']).__name__}: {loader['error']}`")
        st.stop()
    return loader['rule']


if IN_BOX:
    target_id = source['folders'][os.path.normpath(folder)]
    jobs = box_jobs()
    key = job_key(target_id)
    if 'box_job' not in ss and key in jobs and jobs[key].status == 'running':
        ss.box_job = key                       # a sort of this folder is already running (page reopened)
    st.markdown(f'Ready to check **{describe(n_img, len(files) - n_img)}**. This takes about **{fmt_time(wait)}**. '
                'It runs on the server and saves the results in a new folder **plover_sorted_…** inside this Box folder, '
                'so you can close this page and come back later.')
    start = st.button('🔍 Sort this Box folder', type='primary', width='stretch', disabled='box_job' in ss)
    if start:
        with st.status('Starting…', expanded=False) as status:
            rule_json = model_or_stop(status)
            job = BoxJob(ss.box, loader['ens'], rule_json, files, source['files'], target_id, node.name, score_cache(),
                         model_signature(rule_json), os.path.join(SESSION, 'thumbs', uuid.uuid4().hex[:8]),
                         loader['train_md5'], float(config.get('VIDEO_EVERY_SEC')), int(config.get('VIDEO_MAX_FRAMES')),
                         tz=config.get('TIMEZONE')).start()
            jobs[key] = job
            ss.box_job = key
            ss.pop('result', None)

    if 'box_job' in ss:
        @st.fragment(run_every=2)
        def box_progress():
            job = box_jobs().get(ss.get('box_job'))
            if job is None:
                ss.pop('box_job', None)
                return
            if job.status == 'running':
                frac = job.done / max(job.total, 1)
                left = f' · about {fmt_time(job.seconds_left)} left' if job.seconds_left is not None else ''
                st.progress(frac, text=f'{job.message} Checked {job.done} of {job.total}{left} · {job.current}')
                if job.results_id:
                    st.caption(f'Sorted copies are appearing in Box as they are made: '
                               f'[{job.results_name}]({job.results_url})')
                if st.button('⏹️ Stop sorting'):
                    job.cancel = True
            elif job.status == 'done':
                ss.result = {'df': job.df, 'folder': node.rel, 'key': run_key, 'box_url': job.results_url,
                             'box_name': job.results_name, 'box_problems': job.copy_problems}
                ss.pop('box_job', None)
                st.rerun(scope='app')
            else:
                (st.warning if job.status == 'cancelled' else st.error)(
                    job.message if job.status == 'cancelled' else f'Sorting stopped: {job.error}')
                if job.results_id:
                    st.markdown(f'Partial results: [{job.results_name}]({job.results_url})')
                ss.pop('box_job', None)
        box_progress()
else:
    st.markdown(f'Ready to check **{describe(n_img, len(files) - n_img)}**. This takes about **{fmt_time(wait)}**. '
                'Keep this page open while it works (you can use other tabs).')
    start = st.button('🔍 Sort my photos', type='primary', width='stretch')
    if start:
        with st.status('Sorting your photos…', expanded=True) as status:
            rule_json = model_or_stop(status)
            bar = st.progress(0.0, text='Starting…')

            def progress(done, total, name, left):
                bar.progress(done / total, text=f'Checked {done} of {total} · about {fmt_time(left)} left · {name}')

            thumbs = os.path.join(SESSION, 'thumbs', uuid.uuid4().hex[:8])
            df = run_folder(loader['ens'], rule_json['rule'], files, score_cache(), model_signature(rule_json), thumbs,
                            float(config.get('VIDEO_EVERY_SEC')), int(config.get('VIDEO_MAX_FRAMES')), progress)
            ss.result = {'df': add_outcomes(df, loader['train_md5']), 'folder': node.rel, 'key': run_key}
            status.update(label=f'Done! Checked {plural(len(df), "file")}.', state='complete', expanded=False)

# ---------------------------------------------------------------- 3. Results
res = ss.get('result')
if not res:
    st.stop()
df = res['df']
st.header('3. Results')
if res['key'] != run_key:
    st.info(f"These results are for **{res['folder']}**. Click **Sort my photos** to check your new choice.")

counts = df['pile'].value_counts()
cols = st.columns(4 if counts.get('Could not read') else 3)
cols[0].metric('🐦 Bird', counts.get('Bird', 0), border=True)
cols[1].metric('❓ Unsure, please check', counts.get('Unsure', 0), border=True)
cols[2].metric('⬜ Empty', counts.get('Empty', 0), border=True)
if counts.get('Could not read'):
    cols[3].metric('⚠️ Could not read', counts['Could not read'], border=True)

if res.get('box_url'):
    st.subheader('Saved in Box')
    st.link_button(f"📦 Open {res['box_name']} in Box", res['box_url'], type='primary', width='stretch')
    st.caption('It has the folders **1_bird**, **2_unsure_please_check** and **3_empty** with copies of the photos, '
               'and **results.csv** with every file\'s result and a link to the original.'
               + (' Because the photos had true labels, it also has **accuracy_check** (TP, TN, FP, FN), '
                  '**accuracy.txt** and **confusion_matrix.png**.' if (df['group'] != '').any() else '')
               + ' The original photos were not moved or changed.')
    if res.get('box_problems'):
        st.warning(f"{plural(len(res['box_problems']), 'copy', 'copies')} could not be made in Box: "
                   + '; '.join(res['box_problems'][:5]))
    st.download_button('⬇️ Download the results spreadsheet', data=results_csv(df), file_name='results.csv',
                       mime='text/csv', on_click='ignore')
else:
    st.subheader('Download')
    include_empty = st.checkbox('Include the Empty photos in the download', value=True)
    zip_name = f"sorted_{res['folder'].split('/')[-1].replace(' ', '_')}.zip"
    st.download_button('⬇️ Download all photos sorted into folders (.zip)',
                       data=lambda: build_zip(df, include_empty), file_name=zip_name, mime='application/zip',
                       type='primary', width='stretch', on_click='ignore')
    st.download_button('⬇️ Download the list only (spreadsheet)', data=results_csv(df), file_name='results.csv',
                       mime='text/csv', on_click='ignore')
    st.caption('The zip has the folders **1_bird**, **2_unsure_please_check** and **3_empty**, plus a spreadsheet '
               'with every file\'s result.' + (' Because your photos had true labels, it also has an '
                                               '**accuracy_check** folder with TP, TN, FP and FN.' if (df['group'] != '').any() else ''))

st.subheader('Look through the photos')
pile_tabs = [p for p in ('Unsure', 'Bird', 'Empty', 'Could not read') if counts.get(p) or p != 'Could not read']
tab_labels = [f'{PILE_ICON[p]} {p} ({counts.get(p, 0)})' for p in pile_tabs]
first = next((t for t, p in zip(tab_labels, pile_tabs) if counts.get(p)), tab_labels[0])
tabs = st.tabs(tab_labels, default=first)
for tab, p in zip(tabs, pile_tabs):
    with tab:
        if p == 'Unsure':
            st.caption('The model thinks these might have a bird. Please look at each one.')
        gallery(df[df['pile'] == p], key=f'pile_{p}')

# ---------------------------------------------------------------- 4. Accuracy (only with true labels)
labeled = df[df['group'] != '']
if len(labeled):
    st.header('4. How accurate was the model?')
    st.caption(f'Compared with the true labels for {plural(len(labeled), "file")}. "Flagged" means the model '
               'put it in Bird or Unsure.')
    cm = confusion(labeled)
    for name, k, n, text in summary_sentences(cm):
        icon = '✅' if k == n else '🔸'
        st.markdown(f'{icon} **{name}: {k} of {n} ({k / n:.0%})** {text}')
    seen = labeled[labeled['seen_in_training']]
    if len(seen):
        new = labeled[~labeled['seen_in_training']]
        msg = (f'⚠️ **{plural(len(seen), "of these files was", "of these files were")} used to train the model**, '
               'so the numbers above look better than they will on new photos.')
        if len(new):
            tp, fn, tn, fp = counts_of(new['group'])
            parts = []
            if tp + fn:
                parts.append(f'birds found {tp} of {tp + fn}')
            if tn + fp:
                parts.append(f'empties cleared {tn} of {tn + fp}')
            msg += f' On only the {plural(len(new), "file")} the model never saw: ' + ', '.join(parts) + '.'
        else:
            msg += ' None of these files is new to the model, so this is not a fair accuracy test.'
        st.warning(msg)
    c1, c2 = st.columns([1, 1.25])
    with c1:
        st.pyplot(confusion_figure(cm), width='stretch')
    with c2:
        st.markdown('**Confusion matrix in numbers**')
        st.dataframe(metrics_table(cm), hide_index=True, width='stretch')
        st.markdown('\n'.join(f'- **{g}, {GROUP_NAMES[g]}**: the file {GROUP_MEANING[g]}.' for g in ('TP', 'TN', 'FP', 'FN')))
    order = ['FN', 'FP', 'TP', 'TN']
    g_labels = [f'{GROUP_NAMES[g]} · {g} ({int((labeled["group"] == g).sum())})' for g in order]
    g_first = next((t for t, g in zip(g_labels, order) if (labeled['group'] == g).any()), g_labels[0])
    gtabs = st.tabs(g_labels, default=g_first)
    for tab, g in zip(gtabs, order):
        with tab:
            st.caption(f'Each file here {GROUP_MEANING[g]}.')
            gallery(labeled[labeled['group'] == g], key=f'group_{g}')

with st.expander('Details for every file'):
    st.dataframe(df[['rel', 'media', 'pile', 'score', 'true_label', 'group', 'error']]
                 .rename(columns={'rel': 'file', 'pile': 'model says', 'score': 'bird score',
                                  'true_label': 'true label', 'group': 'accuracy group'}),
                 hide_index=True, width='stretch',
                 column_config={'bird score': st.column_config.NumberColumn(format='%.3f')})

# ---------------------------------------------------------------- For the site administrator
with st.expander('About the model (for the site administrator)'):
    if not loader['done'].is_set():
        st.caption('The model is still loading.')
    elif loader['error']:
        st.error(f"The model did not load: {loader['error']}")
    else:
        rj, chk = loader['rule'], loader['check']
        (st.success if chk['verified'] else st.warning)(('✅ ' if chk['verified'] else '⚠️ ') + chk['message'])
        r = rj['rule']
        t = rj.get('test', {})
        lines = [f"- Model: {len(rj['models'])} fold models from run **{rj.get('model_run', '?')}**, photos at "
                 f"{rj['settings']['img_size'][0]}x{rj['settings']['img_size'][1]}, safety margin {rj.get('safety_factor', '?')}x",
                 f"- Empty below {r['cutoff']:.4f}" + (f" (unless the score is at least {r['floor']:.4f} and the best "
                                                        f"zoomed-in tile reaches {r['zoom_cutoff']:.4f})"
                                                        if r.get('zoom_cutoff') is not None else '')
                 + f"; Bird at {r['bird_cutoff']:.2f} and above; Unsure in between"]
        if t:
            lines.append(f"- Test photos in notebook 11: {t['_n_birds'] - t['_missed']} of {t['_n_birds']} birds found, "
                         f"{t['_n_empty'] - t['_flagged']} of {t['_n_empty']} empties cleared")
        try:
            import keras
            import tensorflow as tf
            lines.append(f'- Running TensorFlow {tf.__version__}, Keras {keras.__version__} '
                         '(the models were trained with TensorFlow 2.21.0, Keras 3.13.2)')
        except Exception:
            pass
        st.markdown('\n'.join(lines))
