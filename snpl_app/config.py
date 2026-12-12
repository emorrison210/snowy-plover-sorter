"""Settings. Each one can be set as an environment variable (a Hugging Face Space secret or
variable) or in .streamlit/secrets.toml. Nothing here is needed by the people using the site."""
import os

DEFAULTS = {
    # Where the model comes from (one of the two):
    #   MODEL_REPO: a private Hugging Face model repo, e.g. "evanmorrison/snpl-final-model" (needs HF_TOKEN)
    #   MODEL_DIR:  a folder next to app.py holding rule.json and the fold models
    'MODEL_REPO': '',
    'HF_TOKEN': '',
    'MODEL_DIR': 'models',
    # Server folders
    'CACHE_DIR': '/tmp/snpl_cache',          # downloaded model, score cache
    'SESSION_DIR': '/tmp/snpl_sessions',     # each visitor's uploaded photos
    'DELETE_AFTER_HOURS': '12',              # uploads older than this are deleted
    # Largest single file (MB) that can be uploaded; a zip counts as one file
    'MAX_UPLOAD_MB': '4000',
    # Videos: one frame every VIDEO_EVERY_SEC seconds, at most VIDEO_MAX_FRAMES frames
    'VIDEO_EVERY_SEC': '1.0',
    'VIDEO_MAX_FRAMES': '120',
    # Box (optional). With BOX_CLIENT_ID and BOX_CLIENT_SECRET set, staff can sort Box folders directly.
    'BOX_CLIENT_ID': '',
    'BOX_CLIENT_SECRET': '',
    'BOX_REDIRECT_URI': '',                  # the site's address, e.g. https://snowy-plover-sorter.streamlit.app
    'TIMEZONE': 'America/Denver',            # for the date in the name of the results folder
}


def _streamlit_secret(key):
    try:
        import streamlit as st
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return None


def get(key):
    """Environment variable first, then Streamlit secrets, then the default."""
    if os.environ.get(key):
        return os.environ[key]
    val = _streamlit_secret(key)
    if val is not None:
        return str(val)
    return DEFAULTS.get(key, '')
