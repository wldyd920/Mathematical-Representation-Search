"""Shared experiment settings. All outputs are tables, never training inputs."""
import os
from pathlib import Path
import csv
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2"
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "results" / "phase02"
OUT.mkdir(exist_ok=True, parents=True)
SEEDS = (17, 37, 97)


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows), flush=True)


def errors(pred, ref):
    diff = np.sqrt(np.mean(np.square(pred - ref), axis=-1))
    scale = np.sqrt(np.mean(np.square(ref), axis=-1))
    return np.nan_to_num(diff / np.maximum(scale, 1e-8), nan=1e30, posinf=1e30)


def stats(err):
    return dict(n=len(err), median=float(np.median(err)), p95=float(np.quantile(err, .95)),
                worst=float(np.max(err)), within1=float(np.mean(err <= .01)),
                within5=float(np.mean(err <= .05)))


def timing(fn, loops=10, repeat=7):
    fn()
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        for __ in range(loops):
            fn()
        times.append((time.perf_counter() - start) / loops)
    return float(np.median(times))
