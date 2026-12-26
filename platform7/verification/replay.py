"""Require complete agreement of every recorded histogram, evaluation and score."""
import sys
from pathlib import Path
from .io import read
from .audit import check
from .study import BASE


def stable(obj):
    if isinstance(obj,list):
        return [stable(v) for v in obj]
    if isinstance(obj,dict):
        return {k:stable(v) for k,v in obj.items() if k not in ("setup_s","cloud_s","audit_s")}
    return obj


def compare(new,group):
    old=BASE/"experiments"
    def paths(root):
        return sorted(file.relative_to(root) for file in (root/group).rglob("*")
                      if file.suffix in {".json",".gz"})
    files=paths(old)
    check(len(files)>0 and files==paths(new),"incomplete files")
    for f in files:
        check(stable(read(old/f))==stable(read(new/f)),str(f))
    print(group,len(files),"archives identical excluding wall clocks")


if __name__=="__main__":
    for part in sys.argv[2:]:
        compare(Path(sys.argv[1]),part)
