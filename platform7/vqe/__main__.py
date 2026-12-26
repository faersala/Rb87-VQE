"""Run one finite-shot development geometry without loading any references."""

import argparse
import json
from pathlib import Path

from .. import chemistry, physics
from . import solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("molecule", choices=["H2", "LiH"])
    parser.add_argument("distance", type=float, help="distance in angstroms")
    parser.add_argument("--profile", choices=["fast", "nominal", "compact", "quiet"], default="fast")
    parser.add_argument("--mode", choices=["bare", "readout", "detect", "distill"], default="detect")
    parser.add_argument("--optimizer", choices=["rotosolve", "spsa"], default="rotosolve")
    parser.add_argument("--seed", type=int, default=71031)
    parser.add_argument("--train", type=int, default=600000)
    parser.add_argument("--final", type=int, default=1000000)
    parser.add_argument("--sweeps", type=int, default=3)
    parser.add_argument("--output", type=Path, help="save all counts, costs and calibration to a new JSON file")
    args = parser.parse_args()
    h = chemistry.build(args.molecule, args.distance, orbitals="mp2")
    hw = physics.build(h.nqubits, profile=args.profile)
    result = solve(h, hw, args.seed, mode=args.mode, optimizer=args.optimizer,
                   train=args.train, final=args.final, sweeps=args.sweeps)
    options = {k:v for k,v in vars(args).items() if k!="output"}
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        data = dict(options=options, hardware=hw, result=result)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(data, out, allow_nan=False)
    keys = ("status","energy","se","raw_energy","readout_energy","nqubits","theta",
            "updates","failed_calls","seconds","shots","declared","loads","single","cz")
    print(json.dumps(dict(options=options, energy_unit="Ha",
                          result={k:result[k] for k in keys}), indent=2, allow_nan=False))
    if result["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
