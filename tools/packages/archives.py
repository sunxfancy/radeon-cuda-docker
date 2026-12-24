# SPDX-License-Identifier: MPL-2.0
"""Download pinned third-party archives and verify them by SHA-256.

This is a module, not a command. tools/assemble.py, tools/package.py and
installer/prepare.py use it:
    from packages.archives import acquire
    files = acquire(Path('build/pack-cache'), {'headers', 'aot'})
    files['cudnn.deb']    # path of the verified archive

Versions, URLs and hashes are in components.lock.json. The group 'rcd' comes
from runtime.lock.json. To update a dependency, change its URL and sha256
together. The available groups are:
    headers   headers needed only to build the hook
    bin       CUDA command line tools
    rcd       ZLUDA and ROCm runtime
    blas, dnn, aot, images   optional acceleration libraries and GPU images

Requires Python 3.11+ and curl.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent


def sha(path):
    """Return the SHA-256 of a file as lowercase hex."""
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def acquire(cache, groups, offline=False):
    """Return {file name: path} for every archive in the given groups.

    Cached files are verified on every call. Missing or damaged files are
    downloaded again, or raise ValueError if offline is true.
    """
    cache.mkdir(parents=True, exist_ok=True)
    records = json.loads((HERE/'components.lock.json').read_text())
    if 'rcd' in groups:
        records.extend(dict(item, group='rcd') for item in json.loads((HERE/'runtime.lock.json').read_text()))

    def fetch(r):
        dest = cache/r['file']
        if dest.is_file() and sha(dest) == r['sha256']:
            return dest
        if offline:
            raise ValueError(f'Missing or corrupt offline dependency: {dest}')
        print('Downloading', dest.name, flush=True)
        # Download under a temporary name so the cache never holds a partial file.
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
            part = Path(tmp.name)
        try:
            subprocess.run(['curl', '--proto', '=https', '--proto-redir', '=https',
                            '--retry', '3', '--connect-timeout', '30', '-fsSL',
                            r['url'], '-o', part], check=True)
            if sha(part) != r['sha256']:
                raise ValueError(f'SHA256 mismatch: {dest.name}')
            os.replace(part, dest)
        finally:
            part.unlink(missing_ok=True)
        return dest

    items = [r for r in records if r['group'] in groups]
    with ThreadPoolExecutor(4) as pool:
        return dict(zip((r['file'] for r in items), pool.map(fetch, items)))
