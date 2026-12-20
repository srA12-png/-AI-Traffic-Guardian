"""Acquire small public sources to D: with streamed files and SHA256 verification."""
import concurrent.futures
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

ROOT=Path('D:/CCAI_Training')

def download(url,target,expected=None):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and (expected is None or target.stat().st_size==expected):
        return str(target)
    if shutil.disk_usage(ROOT).free < (expected or 2*1024**3)+10*1024**3:
        raise RuntimeError('Insufficient free space with 10 GB reserve')
    req=urllib.request.Request(url,headers={'User-Agent':'CCAI research dataset preparation'})
    temp=target.with_suffix(target.suffix+'.part')
    with urllib.request.urlopen(req,timeout=90) as response,temp.open('wb') as output:
        content_type=response.headers.get('Content-Type','')
        if 'text/html' in content_type:
            raise RuntimeError('Download returned HTML; authentication or confirmation required')
        shutil.copyfileobj(response,output,1024*1024)
    if expected and temp.stat().st_size!=expected:
        raise RuntimeError('Downloaded size mismatch')
    temp.replace(target)
    print('DOWNLOADED',target.name,target.stat().st_size,flush=True)
    return str(target)

if __name__=='__main__':
    tree=json.loads((ROOT/'sources/hf_tree.txt').read_text())
    info=json.loads((ROOT/'sources/hf_info.txt').read_text())
    tasks=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        tasks.append(pool.submit(download,'https://www.kaggle.com/api/v1/datasets/download/aryashah2k/highway-traffic-videos-dataset',ROOT/'raw/highway/highway.zip'))
        for f in tree:
            if f['path'].endswith('.parquet'):
                url=f"https://huggingface.co/datasets/justjuu/traffic-accident-cctv-object-detection/resolve/{info['sha']}/{f['path']}?download=true"
                tasks.append(pool.submit(download,url,ROOT/'raw/cctv'/Path(f['path']).name,f['size']))
        for future in concurrent.futures.as_completed(tasks):
            try:print('READY',future.result(),flush=True)
            except Exception as exc:print('FAILED',type(exc).__name__,str(exc),flush=True)
    hashes={}
    for f in (ROOT/'raw').rglob('*'):
        if f.is_file() and f.suffix!='.part':
            with f.open('rb') as stream: hashes[str(f.relative_to(ROOT))]=hashlib.file_digest(stream,'sha256').hexdigest()
    (ROOT/'sources/download_hashes.json').write_text(json.dumps(hashes,indent=2))
