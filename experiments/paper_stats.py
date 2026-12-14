"""Recompute the statistics cited in the manuscript's results sections from the
sweep CSVs (mean +/- 95% CI half-width, paired Wilcoxon signed-rank tests)."""
import csv, math, os, sys
from collections import defaultdict

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_multigraph")
ONE_SHOT = ["kkt_greedy", "fair_greedy", "imm", "robust_kempe"]
T_CRIT = {15: 2.145, 6: 2.571, 5: 2.776, 4: 3.182, 30: 2.045}


def load(target, sweep):
    d = defaultdict(dict)  # (algo, param) -> {trial: row}
    for r in csv.DictReader(open(os.path.join(R, target, f"{sweep}_sweep.csv"))):
        d[(r["algorithm"], float(r["param"]))][int(r["trial"])] = r
    return d


def vals(d, algo, p, key="time_avg_spread"):
    rows = d[(algo, p)]
    return [float(rows[t][key]) for t in sorted(rows)]


def mci(x):
    n = len(x); m = sum(x) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1)) if n > 1 else 0.0
    return m, T_CRIT.get(n, 2.0) * sd / math.sqrt(n)


def wilcoxon(x, y):
    """Two-sided paired Wilcoxon signed-rank (normal approx., zeros dropped,
    average ranks for ties). Returns (W = min rank sum, p)."""
    d = [a - b for a, b in zip(x, y) if a != b]
    n = len(d)
    if n == 0:
        return 0.0, 1.0
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    wp = sum(r for r, v in zip(ranks, d) if v > 0)
    wm = sum(r for r, v in zip(ranks, d) if v < 0)
    W = min(wp, wm)
    mu = n * (n + 1) / 4
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (W - mu) / sigma
    return W, math.erfc(abs(z) / math.sqrt(2))


def best_one_shot(d, p):
    return max(ONE_SHOT, key=lambda a: sum(vals(d, a, p)) / len(vals(d, a, p)))


def main_benchmark():
    t = "main_study_fullbudget"
    B, Q, A = load(t, "beta"), load(t, "q"), load(t, "alpha")
    cols = [("beta=0,q=0.05", B, 0.0), ("beta=0.7,q=0.05", B, 0.7), ("beta=0.15,q=0.4", Q, 0.4)]
    print("== Table I (mean +/- CI) ==")
    for algo in ONE_SHOT + ["repeated_greedy", "mf_bwi_fair"]:
        print(f"{algo:16s}", "  ".join(f"{mci(vals(d, algo, p))[0]:6.1f}+-{mci(vals(d, algo, p))[1]:.1f}" for _, d, p in cols))
    print("== Wilcoxon MF vs RG and vs best one-shot, every sweep point ==")
    for name, d in (("beta", B), ("q", Q)):
        for p in sorted({k[1] for k in d}):
            mf = vals(d, "mf_bwi_fair", p); rg = vals(d, "repeated_greedy", p); bo = best_one_shot(d, p)
            W1, p1 = wilcoxon(mf, rg); W2, p2 = wilcoxon(mf, vals(d, bo, p))
            print(f"{name}={p:<5} MF={mci(mf)[0]:6.2f} RG={mci(rg)[0]:6.2f} (W={W1:.0f}, p={p1:.4f})  best1shot[{bo}]={mci(vals(d,bo,p))[0]:6.2f} (W={W2:.0f}, p={p2:.2g})  ratio MF/1shot={mci(mf)[0]/mci(vals(d,bo,p))[0]:.2f}")
    print("== Min-group reach MF vs RG ==")
    for name, d, p in (("beta", B, 0.0), ("beta", B, 0.7), ("q", Q, 0.4), ("q", Q, 0.0)):
        print(f"{name}={p}: MF={mci(vals(d,'mf_bwi_fair',p,'min_group_reach'))[0]:.3f} RG={mci(vals(d,'repeated_greedy',p,'min_group_reach'))[0]:.3f}")
    print("== Alpha sweep (MF min-reach / spread; RG fixed) ==")
    for p in sorted({k[1] for k in A}, reverse=True):
        mr = mci(vals(A, "mf_bwi_fair", p, "min_group_reach")); sp = mci(vals(A, "mf_bwi_fair", p))
        print(f"alpha={p:5}: MF min-reach={mr[0]:.3f}+-{mr[1]:.3f} spread={sp[0]:.1f}+-{sp[1]:.1f}")
    rg = vals(A, "repeated_greedy", 1.0, "min_group_reach")
    print(f"RG min-reach (alpha-independent) = {mci(rg)[0]:.3f}")


def gaps(target, sweeps=("beta", "q", "alpha")):
    """Per-point MF vs RG and vs best one-shot % gaps with paired tests."""
    print(f"== {target} ==")
    allg = []
    per_trial = {}
    for s in sweeps:
        try:
            d = load(target, s)
        except FileNotFoundError:
            continue
        for p in sorted({k[1] for k in d}):
            mf = vals(d, "mf_bwi_fair", p); rg = vals(d, "repeated_greedy", p); bo = best_one_shot(d, p); b1 = vals(d, bo, p)
            g = [(a - b) / b * 100 for a, b in zip(mf, rg)]; allg += g
            if s in ("beta", "q"):
                for i, x in enumerate(g):
                    per_trial.setdefault(i, []).append(x)
            _, prg = wilcoxon(mf, rg); _, p1 = wilcoxon(mf, b1)
            print(f"{s}={p:<5} MF={mci(mf)[0]:7.2f} RG={mci(rg)[0]:7.2f} gapRG={mci(g)[0]:+6.2f}% (p={prg:.3f})  1shot[{bo}]={mci(b1)[0]:7.2f} gap1={(mci(mf)[0]-mci(b1)[0])/mci(b1)[0]*100:+6.2f}% (p={p1:.3f})  MFmin={mci(vals(d,'mf_bwi_fair',p,'min_group_reach'))[0]:.3f} RGmin={mci(vals(d,'repeated_greedy',p,'min_group_reach'))[0]:.3f}")
    tm = [sum(v) / len(v) for v in per_trial.values()]
    m, h = mci(tm)
    print(f"pooled gap vs RG (beta/q points averaged per trial, t-CI over trials): {m:+.2f}% [{m-h:+.2f}, {m+h:+.2f}], n_trials={len(tm)}, positive {sum(x > 0 for x in tm)}/{len(tm)}")
    rg_curve(target)


RG_VARIANTS = (("repeated_greedy_s4", 4), ("repeated_greedy", 16), ("repeated_greedy_s64", 64))


def rg_curve(target):
    """Pooled MF-vs-RG spread gap and runtime ratio for each RG sample count
    (beta/q points averaged per trial, t-CI over trials)."""
    per = {a: {} for a, _ in RG_VARIANTS}
    rt = {a: [] for a, _ in RG_VARIANTS}
    mft = []
    for s in ("beta", "q"):
        try:
            d = load(target, s)
        except FileNotFoundError:
            continue
        for p in sorted({k[1] for k in d}):
            mf = vals(d, "mf_bwi_fair", p)
            mft += vals(d, "mf_bwi_fair", p, "runtime_s")
            for a, _ in RG_VARIANTS:
                if (a, p) not in d:
                    continue
                for i, (x, y) in enumerate(zip(mf, vals(d, a, p))):
                    per[a].setdefault(i, []).append((x - y) / y * 100)
                rt[a] += vals(d, a, p, "runtime_s")
    for a, S in RG_VARIANTS:
        if not per[a]:
            continue
        tm = [sum(v) / len(v) for v in per[a].values()]
        m, h = mci(tm)
        ratio = (sum(rt[a]) / len(rt[a])) / (sum(mft) / len(mft))
        print(f"  RG S={S:<3} pooled MF gap {m:+.2f}% [{m-h:+.2f}, {m+h:+.2f}]  RG/MF runtime {ratio:.1f}x")


if __name__ == "__main__":
    main_benchmark()
    for t in sys.argv[1:] or ["real_facebook_348_fullbudget", "real_facebook_686_fullbudget", "real_facebook_3437_fullbudget",
                              "real_facebook_348", "small_sbm", "large_sbm", "barabasi_albert", "large_community_sbm"]:
        gaps(t)
