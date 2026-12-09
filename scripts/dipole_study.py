"""IEEE 1528 validation dipole over a flat phantom at 900 MHz. Writes results/dipole_study.json.

    python scripts/dipole_study.py                       # 5, 3, 2.5 and 2 mm cells
    python scripts/dipole_study.py 5                     # selected cell sizes (mm) only, merged into the file
    python scripts/dipole_study.py 3 --power-balance     # also accepted vs absorbed + radiated power

A re-run cell size replaces its entry; with --power-balance the new "power_balance" key is added to the entry when
the SAR and impedance of the re-run agree with the stored ones (relative difference below 1e-9).
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rfdtd import dipole  # noqa: E402

PATH = ROOT / "results" / "dipole_study.json"


def same(a, b, keys=("psSAR_1g", "psSAR_10g", "peak_sar", "P_acc_per_V2")):
    ok = all(abs(a[k] - b[k]) <= 1e-9 * abs(b[k]) for k in keys)
    return ok and all(abs(x - y) <= 1e-9 * abs(y) for x, y in zip(a["Z_in"], b["Z_in"]))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    pb = "--power-balance" in sys.argv
    sizes = [float(a) for a in args] or [5.0, 3.0, 2.5, 2.0]
    out = json.loads(PATH.read_text()) if PATH.exists() and args else []
    for mm in sizes:
        t = time.time()
        r = dipole.run(mm / 1000, power_balance=pb)
        r["minutes"] = (time.time() - t) / 60
        print(json.dumps(r), flush=True)
        old = next((o for o in out if abs(o["dx_mm"] - r["dx_mm"]) < 1e-9), None)
        if old is not None and pb and same(r, old):
            old["power_balance"] = r["power_balance"]
            old["power_balance_minutes"] = r["minutes"]
        else:
            out = [o for o in out if o is not old] + [r]
        out.sort(key=lambda o: -o["dx_mm"])
        PATH.write_text(json.dumps(out, indent=1))
