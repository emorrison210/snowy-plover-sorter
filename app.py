"""Snowy Plover photo sorter: a website for staff.

1. Upload photos and videos (a folder or a zip) and see them as a folder tree.
2. Choose one folder to check.
3. The model sorts every file into Bird / Unsure / Empty. If the folder already has true labels
   (empty / non_empty subfolders or a spreadsheet), it also shows the confusion matrix.
4. Download everything sorted into folders (and into TP / TN / FP / FN when labels exist).
"""
import os
import shutil
import threading
import uuid

import pandas as pd
import streamlit as st

from snpl_app import config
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
    for k in ('result', 'chosen'):
        ss.pop(k, None)
    ss.uploader += 1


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
st.markdown('Upload photos and videos from a trail camera. A computer model checks each one for birds and sorts '
            'them into **Bird**, **Unsure** and **Empty**, so you only need to look at the ones that might '
            'have a bird.')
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
        f"{config.get('DELETE_AFTER_HOURS')} hours, or right away when you click **Delete my files**.")

# ---------------------------------------------------------------- 1. Upload
st.header('1. Upload your photos')
if not has_upload():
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
        st.rerun()
    st.caption('Tip: uploading a folder keeps its subfolders. A zip file works too. Supported: '
               'JPG/PNG/TIFF photos, AVI/MP4/MOV videos, and CSV spreadsheets.')
    st.stop()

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
        notes.append(f'{plural(len(missing), "file")} listed in the spreadsheet were not uploaded '
                     f'(for example {", ".join(missing[:3])}).')
else:
    files = all_files(folder)
    st.info('These photos have not been sorted by a person, so the site will just sort them. '
            '(To also check the model\'s accuracy, put photos in two folders named **empty** and **non_empty** '
            'and upload the parent folder.)')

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
st.markdown(f'Ready to check **{describe(n_img, len(files) - n_img)}**. This takes about **{fmt_time(wait)}**. '
            'Keep this page open while it works (you can use other tabs).')
run_key = (folder, use, tuple((f.rel, f.truth) for f in files))
start = st.button('🔍 Sort my photos', type='primary', width='stretch')

if start:
    with st.status('Sorting your photos…', expanded=True) as status:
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
        rule_json = loader['rule']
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
