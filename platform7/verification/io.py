"""Small reproducible JSON/gzip archives with atomic per-file writes."""
import gzip
import json
from pathlib import Path


def dump(path,value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    packed = path.suffix == '.gz'
    raw = (json.dumps(value, default=lambda x:x.tolist(), allow_nan=False,sort_keys=True,
                      indent=None if packed else 2)+"\n").encode()
    temp = path.with_name(path.name+".part")
    temp.write_bytes(gzip.compress(raw, compresslevel=6,mtime=0) if packed else raw)
    temp.replace(path)


def read(path):
    path = Path(path)
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix==".gz" else path.read_bytes())
