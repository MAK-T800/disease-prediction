"""Download versioned public PhysioNet subsets. Cache only under data/signals."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

CACHE = Path(__file__).resolve().parent / "data" / "signals"
ECG = [100,101,105,106,108,112,115,116,119,121,123,200,203,205,208,210,213,215,219,221,228,233]
EEG = list(range(1,13))


def read(path, start=None, size=None):
    dest = CACHE / (path.replace("/","_") + ("" if start is None else f".{start}.{size}"))
    if dest.exists():
        return dest.read_bytes()
    CACHE.mkdir(parents=True,exist_ok=True)
    for attempt in range(4):
        try:
            headers = {} if start is None else {"Range":f"bytes={start}-{start+size-1}"}
            with urlopen(Request("https://physionet.org/files/"+path,headers=headers),timeout=50) as r:
                if start is not None:
                    if not r.headers.get("Content-Range","").startswith(f"bytes {start}-"):
                        raise ValueError(f"Missing byte range: {path}")
                elif r.status!=200:
                    raise ValueError(f"Unexpected partial response: {path}")
                data = r.read()
            if not data or (size is not None and len(data)!=size):
                raise ValueError(f"Short response: {path}")
            dest.write_bytes(data)
            return data
        except Exception:
            if attempt==3:
                raise
            time.sleep(2**attempt)


def events(case):
    name = f"chb{case:02d}"
    root = f"chbmit/1.0.0/{name}/"
    summary = read(root+name+"-summary.txt").decode()
    found = []
    for block in summary.split("File Name: ")[1:]:
        filename = block.splitlines()[0].strip()
        times = re.findall(r"Seizure(?: \d+)? (?:Start|End) Time:\s*(\d+)",block)
        if len(times)!=2:
            continue
        begin,end = map(int,times)
        if begin>=180 and end-begin>=12:
            found.append((root+filename,begin,end))
    return found[:2]


def eeg_parts(event):
    path,begin,end = event
    head = read(path,0,8192)
    n = int(head[252:256])
    offset = int(head[184:192])
    assert float(head[244:252])==1 and offset==256*(n+1)
    samples = [int(head[256+216*n+8*i:256+216*n+8*i+8]) for i in range(n)]
    assert set(samples)=={256}
    length = min(60,end-begin)//4*4
    size = n*512
    return (head,read(path,offset+(begin-180)*size,120*size),
            read(path,offset+begin*size,length*size))


def fetch(item):
    try:
        if item in ECG:
            for ext in ["hea","dat","atr"]:
                read(f"mitdb/1.0.0/{item}.{ext}")
            print("ECG",item,flush=True)
        else:
            ev = events(item)
            for e in ev:
                eeg_parts(e)
            print("EEG",item,len(ev),flush=True)
    except Exception as exc:
        print(item,repr(exc),flush=True)
        return False
    return True


if __name__=="__main__":
    with ThreadPoolExecutor(5) as pool:
        if not all(list(pool.map(fetch,EEG+ECG))):
            raise SystemExit(1)
