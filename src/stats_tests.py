"""Diebold-Mariano test (squared errors, Newey-West HAC variance) + moving-block bootstrap CI for RMSE differences.
Runs on saved P2 predictions (policy drop, h=1, first seed). Output: results/tables/dm_tests.csv"""
import os, sys, itertools
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))


def nw_var(d, L):
    n = len(d); dm = d - d.mean(); s = dm @ dm / n
    for l in range(1, L + 1):
        s += 2 * (1 - l / (L + 1)) * (dm[l:] @ dm[:-l]) / n
    return max(s / n, 1e-12)


def dm_test(e1, e2, L=24):
    d = e1 ** 2 - e2 ** 2
    stat = d.mean() / np.sqrt(nw_var(d, L))
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))     # stat<0 => model 1 has lower squared error


def block_bootstrap(e1, e2, block=24, B=1000, seed=0):
    rng = np.random.default_rng(seed); n = len(e1); nb = int(np.ceil(n / block))
    diffs = np.empty(B)
    for b in range(B):
        idx = (rng.integers(0, n - block + 1, nb)[:, None] + np.arange(block)[None, :]).ravel()[:n]
        diffs[b] = np.sqrt(np.mean(e1[idx] ** 2)) - np.sqrt(np.mean(e2[idx] ** 2))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def holm(p):
    """Holm-Bonferroni adjusted p-values (family-wise error control), returned in the input order."""
    p = np.asarray(p, dtype=float); n = len(p); order = np.argsort(p); adj = np.empty(n); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (n - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def load(row):
    z = np.load(row["pred_path"]); return z["y"], z["p"], z["tidx"]


def main():
    R = pd.read_csv("results/all_results.csv")
    R = R[(R.protocol == "P2") & (R.policy == "drop") & (R.horizon == 1) & R.pred_path.notna()]
    R = R[R.seed == R.groupby("model")["seed"].transform("min")].copy()
    # setting "none" (24 lags of all 3 variables) is numerically identical to NARX_d0_o24 on P2: drop the duplicate
    # so no test is run twice (PERSIST/SNAIVE are stored under "none" and stay).
    R = R[~((R.setting == "none") & ~R.model.isin(["PERSIST", "SNAIVE"]))].copy()
    R = R[R.model != "LSTMC"].copy()                       # LSTMC = diagnostic variant (see models.py), not part of the main study
    R["id"] = R["model"] + "|" + R["setting"] + "|" + R["target"]
    R = R.set_index("id")
    pairs, fam = [], {}
    pers = "PERSIST|none|absolute"
    for i in R.index:
        if "ALL7" in i: continue                                         # ALL7_d0_o1 only enters its own families below
        if i != pers and pers in R.index: pairs.append((i, pers)); fam[(i, pers)] = "vs_persistence"
    for i in R.index:                                                    # residual vs absolute, same model/setting
        if "ALL7" not in i and i.endswith("|residual") and i.replace("|residual", "|absolute") in R.index:
            pairs.append((i, i.replace("|residual", "|absolute"))); fam[pairs[-1]] = "residual_vs_absolute"
    for m in R["model"].unique():                                        # PV vs best fixed (same model, target)
        for t in ["absolute", "residual"]:
            sub = R[(R.model == m) & (R.target == t)]
            fx, pv = sub[~sub.setting.isin(["PV", "ALL7_d0_o1"])], sub[sub.setting == "PV"]
            if len(fx) and len(pv):
                pairs.append((pv["RMSE"].idxmin(), fx["RMSE"].idxmin())); fam[pairs[-1]] = "pv_vs_best_fixed"
    top = R[~R.model.isin(["PERSIST", "SNAIVE"]) & (R.setting != "ALL7_d0_o1")].nsmallest(5, "RMSE").index   # top-5 pairwise
    for pr in itertools.combinations(top, 2): pairs.append(pr); fam.setdefault(pr, "top5_pairwise")
    # S13: separate the two changes inside PV (same model, same target, seed 42)
    for m in R["model"].unique():
        for t in ["absolute", "residual"]:
            a7, b2, c = f"{m}|ALL7_d0_o1|{t}", f"{m}|NARX_d0_o1|{t}", f"{m}|PV|{t}"
            if a7 in R.index and b2 in R.index: pairs.append((a7, b2)); fam[pairs[-1]] = "extra_vars_vs_wind_rain"
            if c in R.index and a7 in R.index: pairs.append((c, a7)); fam[pairs[-1]] = "pv_dq_vs_all7_fixed"
    out = []
    for a, b in dict.fromkeys(pairs):
        ya, pa, ta = load(R.loc[a]); yb, pb, tb = load(R.loc[b])
        assert np.array_equal(ta, tb), f"different test rows: {a} vs {b}"
        ea, eb = pa - ya, pb - yb
        s, p = dm_test(ea, eb); lo, hi = block_bootstrap(ea, eb)
        out.append({"family": fam.get((a, b), "other"), "A": a, "B": b, "RMSE_A": R.loc[a, "RMSE"], "RMSE_B": R.loc[b, "RMSE"],
                    "diff": R.loc[a, "RMSE"] - R.loc[b, "RMSE"], "DM_stat": s, "p_value": p,
                    "boot_lo": lo, "boot_hi": hi, "significant_5pct": bool(p < 0.05)})
    os.makedirs("results/tables", exist_ok=True)
    o = pd.DataFrame(out)
    # Holm correction inside each family of pre-specified comparisons (the raw p_value column is kept)
    o["p_holm"] = np.nan
    for f, g in o.groupby("family"):
        o.loc[g.index, "p_holm"] = holm(g["p_value"].values)
    o["significant_holm_5pct"] = o["p_holm"] < 0.05
    o.to_csv("results/tables/dm_tests.csv", index=False)
    print(f"{len(out)} pairs written to results/tables/dm_tests.csv")


if __name__ == "__main__":
    main()
