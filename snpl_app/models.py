"""Find the final model (rule.json plus the fold models it lists) and check that it is the right one.

Expected layout (the same as in Drive, Revised Code/final/...):
    rule.json                      <- from final/final_model
    model_check.json               <- made by notebook 13 (optional, but strongly recommended)
    folds/fold_1/model.keras       <- from final/final_v1/folds/fold_1
    ...
    folds/fold_5/model.keras
If the files were uploaded without their folders (fold_1.keras ... fold_5.keras), any *.keras files are
used instead, as long as their number matches rule.json.

model_check.json holds the SHA-256 fingerprint of each correct model file. When it is present, the site
refuses to sort with any other files (for example the second_model_v1 folds, which are exactly the same
size as the final_v1 folds).
"""
from __future__ import annotations

import glob
import hashlib
import json
import os


def fetch_model_dir(model_repo, hf_token, local_dir, cache_dir):
    """Folder holding the model: the private Hugging Face repo if MODEL_REPO is set, else the local folder."""
    if model_repo:
        # Hugging Face's own cache keeps one folder per version of the repo, holding exactly that version's
        # files, so a file deleted from the repo can never be picked up again.
        from huggingface_hub import snapshot_download
        return snapshot_download(repo_id=model_repo, token=hf_token or None, cache_dir=os.path.join(cache_dir, 'hf'))
    path = local_dir if os.path.isabs(local_dir) else os.path.join(os.path.dirname(os.path.dirname(__file__)), local_dir)
    if not os.path.isdir(path):
        raise FileNotFoundError('No model found. Set MODEL_REPO (and HF_TOKEN) or put the model in the models/ folder. '
                                'See README.md.')
    return path


def load_rule(model_dir):
    hits = sorted(glob.glob(os.path.join(model_dir, '**', 'rule.json'), recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(f'rule.json not found in {model_dir}')
    with open(hits[0]) as f:
        rule_json = json.load(f)
    for k in ('rule', 'settings', 'models'):
        if k not in rule_json:
            raise KeyError(f'rule.json has no "{k}" entry; use the one from final/final_model')
    if 'safety_factor' not in rule_json:
        raise KeyError('This rule.json has no "safety_factor" entry, so it is not the final one. '
                       'Use rule.json from Revised Code/final/final_model.')
    return rule_json, os.path.dirname(hits[0])


def model_paths(model_dir, rule_json, rule_dir=None):
    rule_dir = rule_dir or model_dir
    want = rule_json['models']
    paths = [os.path.join(rule_dir, rel) for rel in want]
    if all(os.path.exists(p) for p in paths):
        return paths
    found = sorted(glob.glob(os.path.join(model_dir, '**', '*.keras'), recursive=True))
    if len(found) == len(want):
        return found
    raise FileNotFoundError(f'rule.json lists {len(want)} models ({", ".join(want)}), '
                            f'but {len(found)} .keras file(s) were found in the model folder.')


# ----------------------------------------------------------------------------
# Is it the right model?
# ----------------------------------------------------------------------------
def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def load_check(model_dir):
    """model_check.json from the model folder, or None if there is none."""
    hits = sorted(glob.glob(os.path.join(model_dir, '**', 'model_check.json'), recursive=True), key=len)
    if not hits:
        return None
    with open(hits[0]) as f:
        return json.load(f)


class WrongModelError(RuntimeError):
    pass


def verify_model(rule_json, paths, check):
    """Compare the model files and rule with model_check.json.

    Returns {'verified': bool, 'message': str}. Raises WrongModelError when model_check.json exists and
    something does not match, so the site never sorts with the wrong model.
    """
    if check is None:
        return {'verified': False,
                'message': 'No model_check.json was found next to the model, so the site cannot confirm these are '
                           'the right model files. Run notebook 13 in Colab and upload the model_check.json it makes.'}
    want = sorted(check.get('model_sha256', []))
    got = sorted(sha256(p) for p in paths)
    if not want or got != want:
        n_ok = len(set(got) & set(want))
        raise WrongModelError(
            f'Only {n_ok} of the {len(got)} model files are the ones notebook 13 checked. They are probably the wrong '
            'files (for example from second_model_v1 instead of final_v1). Run notebook 13 in Colab to find out '
            'which files are wrong and upload the correct ones.')
    for k in ('floor', 'cutoff', 'zoom_cutoff', 'bird_cutoff'):
        a, b = rule_json['rule'].get(k), check.get('rule', {}).get(k)
        if (a is None) != (b is None) or (a is not None and abs(float(a) - float(b)) > 1e-12):
            raise WrongModelError(f'rule.json does not match model_check.json ({k}: {a} vs {b}). '
                                  'Upload the rule.json from Revised Code/final/final_model.')
    for k in ('img_size', 'crop_top', 'crop_bottom', 'enhance', 'tta', 'zoom_grid', 'zoom_overlap'):
        if k in check.get('settings', {}) and rule_json['settings'].get(k) != check['settings'][k]:
            raise WrongModelError(f'rule.json settings do not match model_check.json ({k}).')
    return {'verified': True,
            'message': f"All {len(got)} model files and the rule match what notebook 13 checked on "
                       f"{check.get('checked_on', 'an earlier date')}: {check.get('summary', '')}".strip()}


def training_photo_md5s(check):
    """MD5s of the photos the model was trained on (empty set if unknown)."""
    return set((check or {}).get('training_md5', []))
