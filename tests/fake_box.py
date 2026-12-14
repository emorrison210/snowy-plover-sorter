"""An in-memory stand-in for the Box API, used as the `requests` session of BoxClient in tests.

It implements only what the site uses: OAuth tokens, /users/me, folders (info, items with marker paging,
create), file download, copy, and small uploads (new file / new version), with Box's status codes.
Faults can be injected: `fail_next` (status codes to return once), expiring tokens, read-only folders.
"""
import itertools
import time
import json
import re
import urllib.parse

SHARED = None          # the fake Box the page tests use


class Resp:
    def __init__(self, status, body=None, content=b'', headers=None):
        self.status_code, self._body, self.content, self.headers = status, body, content, headers or {}
        self.text = json.dumps(body) if body is not None else content.decode('latin1')

    def json(self):
        if self._body is None:
            raise ValueError('no json')
        return self._body

    def iter_content(self, n):
        for i in range(0, len(self.content), n):
            yield self.content[i:i + n]


class FakeBox:
    PAGE = 3                               # small pages, so marker paging is exercised

    def __init__(self):
        self.ids = itertools.count(1000)
        self.items = {'0': {'type': 'folder', 'id': '0', 'name': 'All Files', 'parent': None}}
        self.content = {}
        self.codes = set()
        self.access, self.refresh = {}, set()
        self.readonly = set()
        self.fail_next = []                # e.g. [429, 500]: returned for the next API calls (not token calls)
        self.calls = []
        self.latency = 0.0                 # seconds each API call takes, like a real network round trip
        self.deny_copy = False
        self.user = {'type': 'user', 'id': '777', 'name': 'Staff Member', 'login': 'staff@example.org'}

    # -- building a tree -----------------------------------------------------
    def add_folder(self, parent, name):
        i = str(next(self.ids))
        self.items[i] = {'type': 'folder', 'id': i, 'name': name, 'parent': str(parent)}
        return i

    def add_file(self, parent, name, data):
        i = str(next(self.ids))
        self.items[i] = {'type': 'file', 'id': i, 'name': name, 'parent': str(parent), 'size': len(data)}
        self.content[i] = data
        return i

    def children(self, fid):
        return [it for it in self.items.values() if it['parent'] == str(fid)]

    def child(self, fid, name):
        return next((it for it in self.children(fid) if it['name'].lower() == name.lower()), None)

    def path(self, fid, name):
        """Item reached from folder fid by 'a/b/c'."""
        cur = {'id': str(fid)}
        for part in name.split('/'):
            cur = self.child(cur['id'], part)
            if cur is None:
                return None
        return cur

    def new_code(self):
        c = f'code{next(self.ids)}'
        self.codes.add(c)
        return c

    # -- the session interface used by BoxClient -----------------------------
    def request(self, method, url, headers=None, params=None, json=None, data=None, files=None, timeout=None,
                stream=False, allow_redirects=True):
        self.calls.append((method, url))
        if self.latency:
            time.sleep(self.latency)
        u = urllib.parse.urlparse(url)
        if u.path == '/oauth2/token':
            return self._token(data)
        auth = (headers or {}).get('Authorization', '')
        tok = auth.replace('Bearer ', '')
        if tok not in self.access or self.access[tok] <= 0:
            return Resp(401, {'type': 'error', 'status': 401, 'code': 'unauthorized', 'message': 'Unauthorized'})
        self.access[tok] -= 1                       # each token is good for a limited number of calls
        if self.fail_next:
            st = self.fail_next.pop(0)
            return Resp(st, {'type': 'error', 'status': st, 'code': 'x', 'message': f'injected {st}'},
                        headers={'Retry-After': '0'} if st == 429 else {})
        p = u.path.replace('/api/2.0', '').replace('/2.0', '')
        params = params or {}
        if method == 'GET' and p == '/users/me':
            return Resp(200, self.user)
        m = re.fullmatch(r'/folders/(\d+)', p)
        if method == 'GET' and m:
            return self._folder_info(m.group(1))
        m = re.fullmatch(r'/folders/(\d+)/items', p)
        if method == 'GET' and m:
            return self._list(m.group(1), params)
        m = re.fullmatch(r'/files/(\d+)/content', p)
        if method == 'GET' and m:
            fid = m.group(1)
            if fid not in self.content:
                return Resp(404, {'code': 'not_found', 'message': 'Not Found'})
            return Resp(200, content=self.content[fid])
        if method == 'POST' and p == '/folders':
            return self._create(json['parent']['id'], json['name'])
        m = re.fullmatch(r'/files/(\d+)/copy', p)
        if method == 'POST' and m:
            return self._copy(m.group(1), json['parent']['id'], json.get('name'))
        if method == 'POST' and p == '/files/content':
            return self._upload(files)
        m = re.fullmatch(r'/files/(\d+)/content', p)
        if method == 'POST' and m:
            return self._upload(files, existing=m.group(1))
        return Resp(400, {'code': 'bad_request', 'message': f'fake box does not know {method} {p}'})

    # -- handlers ------------------------------------------------------------
    def _token(self, data):
        if data.get('client_id') != 'cid' or data.get('client_secret') != 'secret':
            return Resp(400, {'error': 'invalid_client', 'error_description': 'bad client'})
        if data['grant_type'] == 'authorization_code':
            if data['code'] not in self.codes:
                return Resp(400, {'error': 'invalid_grant', 'error_description': 'Auth code expired'})
            self.codes.discard(data['code'])
        elif data['grant_type'] == 'refresh_token':
            if data['refresh_token'] not in self.refresh:
                return Resp(400, {'error': 'invalid_grant', 'error_description': 'Invalid refresh token'})
            self.refresh.discard(data['refresh_token'])            # single use, like Box
        a, r = f'acc{next(self.ids)}', f'ref{next(self.ids)}'
        self.access[a] = self.token_calls
        self.refresh.add(r)
        return Resp(200, {'access_token': a, 'refresh_token': r, 'expires_in': 3600, 'token_type': 'bearer'})

    token_calls = 10 ** 9

    def _folder_info(self, fid):
        it = self.items.get(fid)
        if not it or it['type'] != 'folder':
            return Resp(404, {'code': 'not_found', 'message': 'Not Found'})
        chain, cur = [], it['parent']
        while cur is not None:
            chain.insert(0, {'type': 'folder', 'id': cur, 'name': self.items[cur]['name']})
            cur = self.items[cur]['parent']
        return Resp(200, {'type': 'folder', 'id': fid, 'name': it['name'],
                          'path_collection': {'total_count': len(chain), 'entries': chain}})

    def _list(self, fid, params):
        if fid not in self.items:
            return Resp(404, {'code': 'not_found', 'message': 'Not Found'})
        kids = sorted(self.children(fid), key=lambda x: int(x['id']))
        start = int(params.get('marker') or 0)
        n = min(int(params.get('limit', 100)), self.PAGE)
        page = kids[start:start + n]
        body = {'entries': [{k: v for k, v in it.items() if k != 'parent'} for it in page], 'limit': n}
        if start + n < len(kids):
            body['next_marker'] = str(start + n)
        return Resp(200, body)

    def _create(self, parent, name):
        if parent in self.readonly:
            return Resp(403, {'code': 'access_denied_insufficient_permissions', 'message': 'Access denied'})
        ex = self.child(parent, name)
        if ex:
            return Resp(409, {'code': 'item_name_in_use', 'message': 'Item with the same name already exists',
                              'context_info': {'conflicts': [{'type': 'folder', 'id': ex['id']}]}})
        return Resp(201, {'type': 'folder', 'id': self.add_folder(parent, name), 'name': name})

    def _copy(self, src, parent, name):
        if self.deny_copy or parent in self.readonly or self._under_readonly(parent):
            return Resp(403, {'code': 'access_denied_insufficient_permissions', 'message': 'Access denied'})
        name = name or self.items[src]['name']
        if self.child(parent, name):
            return Resp(409, {'code': 'item_name_in_use', 'message': 'Item with the same name already exists'})
        return Resp(201, {'type': 'file', 'id': self.add_file(parent, name, self.content[src])})

    def _under_readonly(self, fid):
        while fid is not None:
            if fid in self.readonly:
                return True
            fid = self.items[fid]['parent']
        return False

    def _upload(self, files, existing=None):
        names = [f[0] for f in files]
        assert names[0] == 'attributes', 'attributes must come before file'
        attrs = json.loads(files[0][1][1])
        data = files[1][1][1]
        if existing:
            self.content[existing] = data
            return Resp(201, {'entries': [{'type': 'file', 'id': existing}]})
        parent = attrs['parent']['id']
        if self.child(parent, attrs['name']):
            return Resp(409, {'code': 'item_name_in_use', 'message': 'Item with the same name already exists'})
        return Resp(201, {'entries': [{'type': 'file', 'id': self.add_file(parent, attrs['name'], data)}]})
