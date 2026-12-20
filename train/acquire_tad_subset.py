"""Fetch smallest TAD ZIP members via byte ranges, preserving source labels."""
import concurrent.futures,json,struct,urllib.request,zlib,binascii
from pathlib import Path
ROOT=Path('D:/CCAI_Training')
URL='https://drive.usercontent.google.com/download?id=14GNlNcWLzN-sbzvmrMuSbAg_rZZ5yd26&export=download&confirm=t'
def get(start,end):
 req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}'})
 with urllib.request.urlopen(req,timeout=40) as r:
  if r.status!=206:raise ValueError('Server ignored byte range')
  return r.read(end-start+1)
def member(e):
 offset=e['offset']
 if offset==4294967295:raise ValueError('ZIP64 offset unsupported in subset downloader')
 header=get(offset,offset+29)
 v=struct.unpack('<4s5H3L2H',header)
 if v[0]!=b'PK\x03\x04':raise ValueError('Invalid local header')
 start=offset+30+v[-2]+v[-1]
 compressed=get(start,start+e['compressed']-1)
 data=zlib.decompress(compressed,-15) if v[3]==8 else compressed if v[3]==0 else None
 if data is None or len(data)!=e['size']:raise ValueError('Invalid decompressed size')
 if (binascii.crc32(data)&0xffffffff)!=v[6]:raise ValueError('CRC mismatch')
 dest=ROOT/'raw/tad/subset'/e['name'];dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
 print('TAD',dest.name,len(data),flush=True)
 return dict(path=str(dest),source_member=e['name'],source_class='accident' if '/accident' in e['name'] else 'normal',
             source_split='train' if '/train/' in e['name'] else 'test',
             temporal_start_sec=None,temporal_end_sec=None,camera_id=None,
             review_status='pending',license_status='unresolved_dataset_terms')
if __name__=='__main__':
 entries=json.loads((ROOT/'sources/TAD_archive_inventory.json').read_text())
 selected=[]
 for split in ('train','test'):
  for label in ('accident','normal'):
   matches=[e for e in entries if e['name'].endswith('.mp4') and f'/{split}/' in e['name'] and f'/{label}' in e['name'] and e['offset']!=4294967295]
   selected.extend(sorted(matches,key=lambda e:e['size'])[:5])
 rows=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  for future in concurrent.futures.as_completed([pool.submit(member,e) for e in selected]):
   try:rows.append(future.result())
   except Exception as e:print(type(e).__name__,str(e),flush=True)
 (ROOT/'raw/tad/subset_manifest.json').write_text(json.dumps(rows,indent=2))
 print('TAD subset',len(rows),'clips',flush=True)
