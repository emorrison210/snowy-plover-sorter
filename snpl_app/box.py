"""Talking to Box: sign-in (OAuth 2.0), reading folders and files, and writing results back.

Only the Box REST API is used (no SDK). Everything happens with the signed-in person's own Box permissions:
the site can only read folders they can read, and only write where they can upload.

Two ways in, both through the same Box app:
  * right-click a folder in Box -> Integrations -> the sorter: Box opens the site with a short-lived
    authorization code (auth_code) and the folder id;
  * "Sign in with Box" on the website: Box sends the person back to the site with a code.
Either code is exchanged for an access token (60 minutes) and a single-use refresh token.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import threading
import time
import urllib.parse

import requests

AUTHORIZE_URL = 'https://account.box.com/api/oauth2/authorize'
TOKEN_URL = 'https://api.box.com/oauth2/token'
API = 'https://api.box.com/2.0'
UPLOAD = 'https://upload.box.com/api/2.0'
FOLDER_LINK = 'https://app.box.com/folder/{}'
FILE_LINK = 'https://app.box.com/file/{}'


class BoxError(RuntimeError):
    """A Box request failed. `status` is the HTTP status (0 for network errors), `code` Box's error code."""

    def __init__(self, message, status=0, code=''):
        super().__init__(message)
        self.status, self.code = status, code


def friendly(e):
    """A sentence staff can act on."""
    if isinstance(e, BoxError):
        if e.status == 403:
            return ('Box says you do not have permission for this. To sort a folder you need to be able to download '
                    'its files and upload to it (Editor, or Viewer Uploader at least).')
        if e.status == 404:
            return 'Box could not find that folder or file. It may have been moved or deleted, or you may not have access.'
        if e.status == 401 or e.code in ('invalid_grant', 'expired_token'):
            return 'Your Box sign-in has expired. Please sign in with Box again.'
        if e.code == 'storage_limit_exceeded':
            return 'The Box account is out of storage, so the sorted copies could not be made.'
    return str(e)


# ----------------------------------------------------------------------------
# Signing in
# ----------------------------------------------------------------------------
def _state_key(client_secret):
    return hashlib.sha256(('plover-state:' + client_secret).encode()).digest()


def make_state(client_secret, folder_id='', now=None):
    """A signed, timestamped value for the OAuth `state` parameter.

    Streamlit starts a new session when Box sends the person back, so the check cannot rely on session
    memory: the state carries its own signature and expiry, and the folder to open afterwards.
    """
    body = json.dumps({'t': int(now or time.time()), 'f': str(folder_id or '')}, separators=(',', ':')).encode()
    sig = hmac.new(_state_key(client_secret), body, hashlib.sha256).digest()[:16]
    return base64.urlsafe_b64encode(body + sig).decode().rstrip('=')


def check_state(client_secret, state, max_age=900, now=None):
    """The folder id carried in a valid state ('' for none). Raises BoxError if it is forged or too old."""
    try:
        raw = base64.urlsafe_b64decode(state + '=' * (-len(state) % 4))
        body, sig = raw[:-16], raw[-16:]
        ok = hmac.compare_digest(sig, hmac.new(_state_key(client_secret), body, hashlib.sha256).digest()[:16])
        data = json.loads(body)
    except Exception:
        ok, data = False, {}
    if not ok:
        raise BoxError('The Box sign-in link was not valid. Please try signing in again.')
    if (now or time.time()) - data['t'] > max_age:
        raise BoxError('The Box sign-in link expired. Please try signing in again.')
    return data.get('f', '')


def authorize_url(client_id, redirect_uri, state):
    q = {'response_type': 'code', 'client_id': client_id, 'state': state}
    if redirect_uri:
        q['redirect_uri'] = redirect_uri
    return AUTHORIZE_URL + '?' + urllib.parse.urlencode(q)


# ----------------------------------------------------------------------------
# The client
# ----------------------------------------------------------------------------
class BoxClient:
    """A signed-in Box connection. Safe to share between the page and a background job."""

    def __init__(self, client_id, client_secret, session=None, sleep=time.sleep):
        self.client_id, self.client_secret = client_id, client_secret
        self.http = session or requests.Session()
        self.sleep = sleep
        self.tokens = None
        self.lock = threading.Lock()
        self.user = None

    # -- tokens --------------------------------------------------------------
    def _token_request(self, data):
        try:
            r = self.http.request('POST', TOKEN_URL, data={**data, 'client_id': self.client_id,
                                                          'client_secret': self.client_secret}, timeout=30)
        except requests.RequestException as e:
            raise BoxError(f'Could not reach Box: {e}')
        if r.status_code != 200:
            try:
                err = r.json()
            except Exception:
                err = {}
            code = err.get('error', '')
            msg = {'invalid_grant': 'The Box sign-in code has expired or was already used.',
                   'invalid_client': 'The site\'s Box app settings (client ID or secret) are wrong.'}.get(
                code, f"Box sign-in failed: {err.get('error_description') or r.status_code}")
            raise BoxError(msg, r.status_code, code)
        t = r.json()
        self.tokens = {'access': t['access_token'], 'refresh': t.get('refresh_token'),
                       'expires': time.time() + float(t.get('expires_in', 3600)) - 120}

    def sign_in(self, code):
        """Exchange an authorization code (valid only 30 seconds) for tokens, then look up who signed in."""
        self._token_request({'grant_type': 'authorization_code', 'code': code})
        self.user = self.get('/users/me', params={'fields': 'id,name,login'})
        return self.user

    def _refresh(self, used_access):
        with self.lock:
            if self.tokens['access'] != used_access and time.time() < self.tokens['expires']:
                return                                  # another thread already refreshed
            if not self.tokens.get('refresh'):
                raise BoxError('Your Box sign-in has expired. Please sign in with Box again.', 401)
            self._token_request({'grant_type': 'refresh_token', 'refresh_token': self.tokens['refresh']})

    def _access(self):
        if not self.tokens:
            raise BoxError('Not signed in to Box.', 401)
        if time.time() >= self.tokens['expires']:
            self._refresh(self.tokens['access'])
        return self.tokens['access']

    # -- requests ------------------------------------------------------------
    def request(self, method, url, ok=(200, 201, 204), stream=False, **kw):
        """One Box API call, with the token added, one refresh on 401, and retries on 429 / 5xx / network errors."""
        if not url.startswith('http'):
            url = API + url
        refreshed = False
        for attempt in range(6):
            token = self._access()
            headers = {**kw.pop('headers', {}), 'Authorization': f'Bearer {token}'}
            try:
                r = self.http.request(method, url, headers=headers, timeout=120, stream=stream, **kw)
            except requests.RequestException as e:
                if attempt == 5:
                    raise BoxError(f'Could not reach Box: {e}')
                self.sleep(min(30, 2 ** attempt))
                continue
            finally:
                kw['headers'] = {k: v for k, v in headers.items() if k != 'Authorization'}
            if r.status_code in ok:
                return r
            if r.status_code == 401 and not refreshed:
                refreshed = True
                self._refresh(token)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                if attempt < 5:
                    try:
                        wait = float(r.headers.get('Retry-After', 0)) or 2 ** attempt
                    except ValueError:
                        wait = 2 ** attempt
                    self.sleep(min(60, wait))
                    continue
            try:
                err = r.json()
            except Exception:
                err = {}
            raise BoxError(f"Box error {r.status_code}: {err.get('message') or err.get('code') or r.text[:200]}",
                           r.status_code, err.get('code', ''))
        raise BoxError('Box kept failing; please try again later.')

    def get(self, path, **kw):
        return self.request('GET', path, **kw).json()

    # -- folders and files ---------------------------------------------------
    def folder(self, folder_id):
        return self.get(f'/folders/{folder_id}', params={'fields': 'id,name,path_collection,permissions'})

    def items(self, folder_id):
        """Every item directly in a folder (marker pagination, 1000 per page)."""
        out, marker = [], None
        while True:
            params = {'fields': 'id,type,name,size', 'limit': 1000, 'usemarker': 'true'}
            if marker:
                params['marker'] = marker
            page = self.get(f'/folders/{folder_id}/items', params=params)
            out += page.get('entries', [])
            marker = page.get('next_marker')
            if not marker:
                return out

    def subfolders(self, folder_id):
        return sorted((e for e in self.items(folder_id) if e['type'] == 'folder'), key=lambda e: e['name'].lower())

    def walk(self, folder_id, skip=lambda name: False, prefix=''):
        """(relative path, item) for every file under a folder, and (relative path, folder id) for every folder."""
        files, folders = [], [('', str(folder_id))] if not prefix else []
        for e in self.items(folder_id):
            rel = f'{prefix}{e["name"]}'
            if e['type'] == 'file':
                files.append((rel, e))
            elif e['type'] == 'folder' and not skip(e['name']):
                folders.append((rel, e['id']))
                f2, d2 = self.walk(e['id'], skip, rel + '/')
                files += f2
                folders += d2
        return files, folders

    def download(self, file_id, dest):
        """Save a file's content to `dest` (Box answers with a redirect to a signed download link)."""
        r = self.request('GET', f'/files/{file_id}/content', stream=True, allow_redirects=True)
        os.makedirs(os.path.dirname(dest) or '.', exist_ok=True)
        tmp = dest + '.part'
        with open(tmp, 'wb') as f:
            for chunk in r.iter_content(1 << 20):
                if chunk:
                    f.write(chunk)
        os.replace(tmp, dest)
        return dest

    def create_folder(self, parent_id, name):
        """Id of a new folder, or of the existing one with that name."""
        try:
            return self.request('POST', '/folders', json={'name': name, 'parent': {'id': str(parent_id)}},
                                params={'fields': 'id,name'}).json()['id']
        except BoxError as e:
            if e.status != 409:
                raise
        for it in self.items(parent_id):
            if it['type'] == 'folder' and it['name'].lower() == name.lower():
                return it['id']
        raise BoxError(f'Could not create the folder "{name}" in Box.', 409)

    def copy(self, file_id, parent_id, name):
        """Copy a file inside Box (nothing is downloaded). Returns the new id, or None if that name already exists."""
        try:
            return self.request('POST', f'/files/{file_id}/copy', json={'parent': {'id': str(parent_id)}, 'name': name},
                                params={'fields': 'id'}).json()['id']
        except BoxError as e:
            if e.status == 409:
                return None
            raise

    def upload(self, parent_id, name, data: bytes):
        """Upload a small file (results spreadsheet, notes). An existing file with that name gets a new version."""
        files = [('attributes', (None, json.dumps({'name': name, 'parent': {'id': str(parent_id)}}), 'application/json')),
                 ('file', (name, data, 'application/octet-stream'))]
        try:
            return self.request('POST', f'{UPLOAD}/files/content', files=files).json()['entries'][0]['id']
        except BoxError as e:
            if e.status != 409:
                raise
        existing = next((it['id'] for it in self.items(parent_id)
                         if it['type'] == 'file' and it['name'].lower() == name.lower()), None)
        if not existing:
            raise BoxError(f'Could not upload {name} to Box.', 409)
        files = [('attributes', (None, json.dumps({'name': name}), 'application/json')),
                 ('file', (name, data, 'application/octet-stream'))]
        return self.request('POST', f'{UPLOAD}/files/{existing}/content', files=files).json()['entries'][0]['id']


FOLDER_URL_RE = re.compile(r'(?:box\.com/(?:folder|s/[^/]+/folder)/)(\d+)|^\s*(\d+)\s*$')


def folder_id_from_text(text):
    """A Box folder id from a pasted link (app.box.com/folder/123) or a bare number, else ''."""
    m = FOLDER_URL_RE.search(text or '')
    return (m.group(1) or m.group(2)) if m else ''
