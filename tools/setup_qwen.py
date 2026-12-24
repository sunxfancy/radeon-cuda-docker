# SPDX-License-Identifier: MPL-2.0
"""Download the Qwen2.5-0.5B-Instruct files used by the offline model tests.

With Python 3.11+ and curl, from any directory on Windows or Linux:
    python tools/setup_qwen.py

To install the matching Python packages as well, use:
    ./tests/integration/setup/setup-qwen.ps1

Files are saved in .local/llm: model.safetensors (about 1 GB), config.json
and tokenizer.json. They come from one fixed Hugging Face revision and are
checked against known hashes. Allow about 2 GB of free space while the
weights are assembled.

Run it again after an interrupted download. Complete parts are reused, and
finished files are only verified. If a hash is wrong, delete the file named
in the message, or model.safetensors for "Incorrect weights", and retry.
"""
import argparse
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os

argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

root = Path(__file__).resolve().parents[1]/'.local/llm'
root.mkdir(parents=True,exist_ok=True)
# The revision, size and hashes belong together. Update them as one change.
base='https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/'
size=988097824
step=8*1024**2
sha='fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe'
target=root/'model.safetensors'

def fetch(name,path,*args):
    """Download one repository file with curl. args are extra curl options."""
    subprocess.run(['curl','-fsSL','--retry','4','--max-time','240',*args,base+name,'-o',str(path)],check=True)

def chunk(start):
    """Download one part of the weights, or reuse it if it is complete."""
    end=min(size,start+step)
    p=root/f'part-{start}'
    if not p.exists() or p.stat().st_size!=end-start:
        fetch(target.name,p,'-r',f'{start}-{end-1}')
    if p.stat().st_size!=end-start:
        raise ValueError(p)
    return p

if not target.exists():
    tmp=root/'assembling'
    with ThreadPoolExecutor(12) as pool,tmp.open('wb') as out:
        for p in pool.map(chunk,range(0,size,step)):
            out.write(p.read_bytes())
    with tmp.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha:
            raise ValueError('Incorrect weights')
    # The final name appears only after the hash matches.
    os.replace(tmp,target)
    for i in range(0,size,step):
        (root/f'part-{i}').unlink()
with target.open('rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest()!=sha:
        raise ValueError('Incorrect weights')
for name,blob in [('config.json','0dbb161213629a23f0fc00ef286e6b1e366d180f'),
                  ('tokenizer.json','443909a61d429dff23010e5bddd28ff530edda00')]:
    path=root/name
    if not path.exists():
        fetch(name,path)
    data=path.read_bytes()
    # Hugging Face identifies small files by their Git blob hash.
    if hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()!=blob:
        raise ValueError(name)
print('Verified Qwen weights, config and tokenizer')
