"""Fetch official aclImdb archive to a verified archive; no magic hash guessing."""
from pathlib import Path
import argparse, shutil, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request
URL='https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz'
SIZE=84125825
def fetch(out,parallel=8):
    p=Path(out); p.mkdir(parents=True,exist_ok=True); dst=p/'aclImdb_v1.tar.gz'
    if not dst.exists() or dst.stat().st_size!=SIZE:
        if dst.exists(): dst.unlink()
        part=p/'download.part'; size=part.stat().st_size if part.exists() else 0
        n=parallel; ranges=[]; chunk=(SIZE+n-1)//n
        for i in range(n):
            lo=size+i*chunk; hi=min(SIZE,(i+1)*chunk)-1
            if lo<=hi: ranges.append((i,lo,hi))
        with ThreadPoolExecutor(max_workers=n) as pool:
            def get(item):
                i,lo,hi=item; f=p/f'download.part.{i}'; expected=hi-lo+1
                if f.exists() and f.stat().st_size==expected: return i
                for attempt in range(3):
                    try:
                        r=urllib.request.Request(URL,headers={'Range':f'bytes={lo}-{hi}','Accept-Encoding':'identity','User-Agent':'courseproject/1'})
                        st=time.perf_counter()
                        with urllib.request.urlopen(r,timeout=45) as resp,f.open('wb') as w:
                            assert resp.status==206 and resp.headers['Content-Range']==f'bytes {lo}-{hi}/{SIZE}'
                            have=0
                            while data:=resp.read(262144):
                                w.write(data); have+=len(data)
                                if have%1048576<262144: print(f'segment {i} {have}/{expected} {have/max(1e-6,time.perf_counter()-st)/1e6:.2f} MB/s',flush=True)
                        if have!=expected: raise IOError(f'{i}: incomplete {have}/{expected}')
                        return i
                    except Exception as error: print('segment',i,attempt+1,str(error),flush=True)
                raise IOError(f'segment {i} failed')
            done=[f.result() for f in as_completed([pool.submit(get,it) for it in ranges])]
        with part.open('ab') as merged:
            for i,lo,hi in ranges:
                with (p/f'download.part.{i}').open('rb') as source: shutil.copyfileobj(source,merged,1024*1024)
        if part.stat().st_size!=SIZE: raise IOError(f'size {part.stat().st_size}!={SIZE}')
        part.replace(dst)
    from src.common import sha256
    digest=sha256(dst); print('Verified',SIZE,digest,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--out',default='data/raw'); parser.add_argument('--parallel',type=int,default=8); args=parser.parse_args(); fetch(args.out,args.parallel)
