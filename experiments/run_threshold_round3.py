"""Second set of threshold follow-ups.

Part C (stationarity): graphs of run_threshold_shift.py (n = 1e5; random
6-regular and Erdos-Renyi), q = 0.1, beta in {0, 0.9}, p/p_c in
{1.1, 1.2, 1.3}, plus {1.4, 1.5} at beta = 0.9, T = 1600 rounds, mean active fraction over rounds
801..1600 and, for comparison, over rounds 401..800 of the same run.

Part D (high recovery, finer grid): random 6-regular graph (n = 1e5),
q = 0.5, beta in {0, 0.3, 0.6, 0.9}, p/p_c in {1.00, 1.05, ..., 1.40},
4 replicates, T = 800, mean over rounds 401..800.

Every run starts fully active.
Output: experiments/results_structural/threshold_round3.csv
Run from the repository root: python3 experiments/run_threshold_round3.py
"""
import csv
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import run_structural_dynamics as S  # noqa: E402
import run_threshold_shift as TS  # noqa: E402

OUT = os.path.join(HERE, "results_structural", "threshold_round3.csv")
_CACHE = {}


def get_graph(fam):
    if fam not in _CACHE:
        _CACHE.clear()
        _CACHE[fam] = TS.graph(fam)
    return _CACHE[fam]


def run(task):
    part, fam, q, b, m, rep, T = task
    src, dst, nn = get_graph(fam)
    k = np.bincount(dst, minlength=nn).astype(float)
    kappa = (k ** 2).mean() / k.mean()
    p = m * q / kappa
    rng = np.random.default_rng(S.stable_seed("thr3", part, fam, q, b, m, rep))
    frac = np.asarray(S.simulate_uncontrolled(src, dst, nn, np.full(len(src), p), np.full(nn, q), b,
                                              np.ones(nn, bool), T, rng, 401)[0])
    early = float(frac[401:801].mean())
    late = float(frac[T // 2 + 1:].mean()) if T > 800 else early
    return [part, fam, nn, q, b, m, repr(float(p)), rep, T, repr(early), repr(late)]


def main():
    tasks = []
    for fam in ("regular", "er"):
        for b in (0.0, 0.9):
            for m in (1.1, 1.2, 1.3) + ((1.4, 1.5) if b == 0.9 else ()):
                tasks.append(("C", fam, 0.1, b, m, 0, 1600))
    for b in (0.0, 0.3, 0.6, 0.9):
        for i in range(9):
            for r in range(4):
                tasks.append(("D", "regular", 0.5, b, round(1.0 + 0.05 * i, 2), r, 800))
    tasks.sort(key=lambda t: t[1])
    rows = []
    with Pool(4) as pool:
        for i, row in enumerate(pool.imap_unordered(run, tasks, chunksize=1)):
            rows.append(row)
            print(i, len(tasks), row, flush=True)
    rows.sort(key=lambda r: (r[0], r[1], r[4], r[5], r[7]))
    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["part", "family", "n_nonisolated", "q", "beta", "p_over_pc", "p", "rep", "T",
                    "frac_401_800", "frac_second_half"])
        w.writerows(rows)
    print("done")


if __name__ == "__main__":
    main()
