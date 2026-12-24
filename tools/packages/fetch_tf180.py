# SPDX-License-Identifier: MPL-2.0
"""Download the layers of the TensorFlow 2.18.0 GPU image from Docker Hub.

Layers are fetched in parallel pieces, so an interrupted download can
continue. Normally use the setup script, which gets the manifest, runs this
file and unpacks the layers into a Docker volume:
    ./tests/integration/setup/stage-tf180.ps1

To run it directly (Python 3.11+ with the requests package), start in the
directory that contains tf180.json. Files are written there too:
    cd .local
    docker manifest inspect tensorflow/tensorflow:2.18.0-gpu > tf180.json
    python ../tools/packages/fetch_tf180.py

In Windows PowerShell 5.1, > writes UTF-16. Use PowerShell 7.

Writes layer-0.gz to layer-17.gz, about 3.9 GB in total. Each layer is
checked against the SHA-256 in the manifest. Run it again to resume. The
script stops if the tag no longer points to the pinned image.
"""
import argparse
import hashlib,json,os,time,requests,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
base="https://registry-1.docker.io/v2/tensorflow/tensorflow/"
def auth():
    """Return headers with an anonymous Docker Hub pull token."""
    token=requests.get("https://auth.docker.io/token?service=registry.docker.io&scope=repository:tensorflow/tensorflow:pull",timeout=25).json()["token"]
    return {"Authorization":"Bearer "+token}
m=json.load(open("tf180.json",encoding="utf-8-sig"))
if m['config']['digest']!='sha256:df6d9691dd542a21b3e0b6e9f385c7d59b72da7544ad33e3e3d3468f1a4da864':raise ValueError("image config changed")
def fetch(i,d):
 """Download and verify layer i. d is its entry in the manifest."""
 dest=Path('layer-'+str(i)+'.gz')
 size=d['size'];url=base+'blobs/'+d['digest']
 if dest.exists() and hashlib.file_digest(dest.open('rb'),'sha256').hexdigest()==d['digest'][7:]:return
 # Docker Hub redirects to a download URL that needs no token.
 for n in range(5):
    try:
        r=requests.get(url,headers=auth(),stream=True,timeout=30,allow_redirects=False)
        target=r.headers['Location']
        r.close()
        break
    except Exception:
        if n==4:raise
        time.sleep(2)
 block=3*1024*1024
 def get(a):
    """Download the piece starting at byte a, or reuse a complete one."""
    b=min(size,a+block)-1
    part=Path(str(dest)+'.'+str(a))
    if part.exists() and part.stat().st_size==b-a+1:return
    for n in range(6):
        try:
            r=requests.get(target,headers={'Range':f'bytes={a}-{b}'},timeout=60)
            if r.status_code not in (200,206) or len(r.content)!=b-a+1: raise ValueError((r.status_code,len(r.content)))
            part.write_bytes(r.content)
            return
        except Exception:
            if n==5:raise
            time.sleep(2)
 with ThreadPoolExecutor(max_workers=32) as ex, dest.open('wb') as f:
    for a,_ in zip(range(0,size,block),ex.map(get,range(0,size,block))):
        part=Path(str(dest)+'.'+str(a))
        f.write(part.read_bytes())
        part.unlink()
        if a%(block*30)==0: print(i,a,size,flush=True)
 if hashlib.file_digest(dest.open('rb'),'sha256').hexdigest()!=d['digest'][7:]:raise ValueError('checksum')
 print('verified',i,flush=True)
# Layers 9 and 13 hold most of the data, so fetch them first.
for i in [9,13,0,1,2,3,4,5,6,7,8,10,11,12,14,15,16,17]:
 fetch(i,m['layers'][i])
