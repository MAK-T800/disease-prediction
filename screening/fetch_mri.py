"""Version check and resumable range download of the public Buda LGG archive."""
from pathlib import Path
from urllib.request import Request,urlopen
from concurrent.futures import ThreadPoolExecutor
import time,zipfile

DATA=Path(__file__).resolve().parent/"data"
ZIP=DATA/"lgg.zip"
SIZE=748584920
BLOCK=8*1024*1024
URL="https://api.kaggle.com/v1/datasets/download/mateuszbuda/lgg-mri-segmentation"


def part(start):
    end=min(SIZE,start+BLOCK)-1
    dest=DATA/f"lgg.part{start}"
    if dest.exists() and dest.stat().st_size==end-start+1:
        return dest
    for i in range(5):
        try:
            with urlopen(Request(URL,headers={"Range":f"bytes={start}-{end}"}),timeout=100) as r:
                if r.headers.get("Content-Range")!=f"bytes {start}-{end}/{SIZE}":
                    raise ValueError("Check dataset version and range support")
                raw=r.read()
            if len(raw)!=end-start+1:
                raise ValueError("Incomplete block")
            dest.write_bytes(raw)
            return dest
        except Exception:
            if i==4:
                raise
            time.sleep(2**i)


def download():
    DATA.mkdir(exist_ok=True)
    if not ZIP.exists() or ZIP.stat().st_size!=SIZE:
        with ThreadPoolExecutor(6) as pool:
            parts=list(pool.map(part,range(0,SIZE,BLOCK)))
        with ZIP.open("wb") as out:
            for path in parts:
                out.write(path.read_bytes())
        with zipfile.ZipFile(ZIP) as z:
            if z.testzip():
                raise ValueError("Invalid zip")
        for path in parts:
            path.unlink()


if __name__=="__main__":
    download()
