"""Rb-C1 transport envelope. Regenerate independently from the P6 cold state."""
import json
from pathlib import Path

from platform5.physics import transport
from platform6.atomhardware import _inputs


DEST = Path(__file__).with_name("motion.json")
# Includes 15% hand-off on each end, ten millimetre acoustic aperture.
ENVELOPE = [(8, 110), (20, 180), (34, 245), (60, 400), (90, 520)]


def catalogue(samples=16384):
    cal, _ = _inputs()
    src = cal["source"] | {"temp_K": 16.e-6}
    return [transport.solve(720100+i, src, cal["motion"], distance*1e-6,
                            duration*1e-6, samples)
            for i, (distance, duration) in enumerate(ENVELOPE)]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    data = json.dumps(catalogue(), indent=2, allow_nan=False, sort_keys=True)+"\n"
    if parser.parse_args().write:
        DEST.write_text(data)
    elif DEST.read_text() != data:
        raise SystemExit("thermal trajectory drift")
    print("motion.json OK")
