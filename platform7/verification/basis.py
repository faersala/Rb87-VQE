"""Additional independent basis benchmarks; never available to the controller."""
import json
from .reference import casci_check,validate_fci
from ..chemistry import build


def main():
    rows = []
    for name, points in (("H2",[.3,.45,.74,1.4,2.6,3.,5.]),("LiH",[1.,1.1,1.6,2.4,3.3,4.2,4.5,6.])):
        for r in points:
            base = casci_check(name,r)
            active = validate_fci(build(name,r))
            if abs(active-base['sigma']) > 1e-7:
                raise ValueError((name,r,active,base))
            larger = casci_check(name,r,"cc-pvdz")
            rows.append(dict(name=name,r=r,sto=base,ccpvdz=larger,
                             active_mha=1000*(active-base["frozen_all"]),
                             core_mha=1000*(base["frozen_all"]-base["all_electron"]),
                             basis_mha=1000*(base["frozen_all"]-larger["frozen_all"])))
    print(json.dumps(rows,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
