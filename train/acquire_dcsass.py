"""Read public Kaggle ZIP ranges with size/CRC checks; preserve original data."""
import io
import json
import struct
import urllib.request
import zipfile
import zlib
from pathlib import Path

ROOT=Path('D:/CCAI_Training/raw/dcsass')
API='https://www.kaggle.com/api/v1/datasets/download/mateohervas/dcsass-dataset'

class Archive:
    def __init__(self):
        with urllib.request.urlopen(API,timeout=40) as response:
            self.url=response.url
        self.entries=json.loads((ROOT/'inventory_v2.json').read_text()) if (ROOT/'inventory_v2.json').exists() else self.index()

    def get(self,start,end):
        request=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}'})
        with urllib.request.urlopen(request,timeout=60) as response:
            if response.status != 206:
                raise ValueError('Range not supported')
            data=response.read()
        if len(data)!=end-start+1:
            raise ValueError('Truncated range')
        return data

    def index(self):
        tail=self.get(1453262946-65536,1453262945)
        end=struct.unpack('<4s4H2LH',tail[tail.rfind(b'PK\x05\x06'):][:22])
        central=self.get(end[6],end[6]+end[5]-1)
        entries=[]; pos=0
        while pos<len(central):
            fields=struct.unpack('<4s6H3L5H2L',central[pos:pos+46])
            assert fields[0]==b'PK\x01\x02'
            n,x,c=fields[10:13]
            name=central[pos+46:pos+46+n].decode('utf-8')
            entry=dict(name=name,method=fields[4],crc=fields[7],compressed=fields[8],size=fields[9],offset=fields[16])
            extra=central[pos+46+n:pos+46+n+x]; cursor=0
            while cursor+4 <= len(extra):
                tag,length=struct.unpack('<HH',extra[cursor:cursor+4]); cursor+=4
                payload=extra[cursor:cursor+length]; cursor+=length
                if tag==1:
                    k=0
                    for field in ('size','compressed','offset'):
                        if entry[field]==0xffffffff:
                            entry[field]=struct.unpack('<Q',payload[k:k+8])[0]; k+=8
            entries.append(entry)
            pos+=46+n+x+c
        (ROOT/'inventory_v2.json').write_text(json.dumps(entries,indent=2))
        return entries

    def fetch(self,entry):
        destination=ROOT/'subset'/entry['name']
        if not destination.resolve().is_relative_to((ROOT/'subset').resolve()):
            raise ValueError('Unsafe ZIP path')
        if destination.exists() and destination.stat().st_size==entry['size']:
            data=destination.read_bytes()
            if zlib.crc32(data)&0xffffffff==entry['crc']:
                return destination
        offset=entry['offset']
        header=struct.unpack('<4s5H3L2H',self.get(offset,offset+29))
        assert header[0]==b'PK\x03\x04'
        start=offset+30+header[-2]+header[-1]
        data=self.get(start,start+entry['compressed']-1)
        if entry['method']==8:
            data=zlib.decompress(data,-15)
        elif entry['method']!=0:
            raise ValueError('Unsupported compression')
        assert len(data)==entry['size'] and zlib.crc32(data)&0xffffffff==entry['crc']
        destination.parent.mkdir(parents=True,exist_ok=True); destination.write_bytes(data)
        return destination

if __name__=='__main__':
    archive=Archive()
    from collections import Counter
    print(Counter(e['name'].split('/')[1] for e in archive.entries),flush=True)
    for entry in archive.entries:
        if entry['name']=='DCSASS Dataset/Labels/RoadAccidents.csv':
            path=archive.fetch(entry)
            print(path, path.read_text(errors='replace')[:1600],flush=True)
