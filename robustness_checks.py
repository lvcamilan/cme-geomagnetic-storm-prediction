"""Robustness checks for the CME -> geomagnetic storm project.

Usage: python robustness_checks.py path/to/cme_events_2year.csv
Needs ml2_space_weather.py in the same folder (build_models is reused unchanged).
"""
import re
import sys

from ml2_space_weather import build_models, BASE_FEATURES, SEED, TRAIN_FRAC  # sets thread limits first
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score as ap
from sklearn.model_selection import StratifiedKFold

ENGINEERED = ["earth_alignment_angle", "prev_24h_cme_count", "prev_24h_max_speed"]
FULL = BASE_FEATURES + ENGINEERED
ALIGN = BASE_FEATURES + ["earth_alignment_angle"]
NAMES = ["LogReg", "RandomForest", "XGBoost", "NeuralNet", "Ensemble"]


def load(path):
    df = pd.read_csv(path, low_memory=False)
    df["t"] = pd.to_datetime(df["start_time"], utc=True).dt.tz_localize(None).astype("datetime64[ns]")
    df["ta"] = pd.to_datetime(df["analysis_time"], utc=True).dt.tz_localize(None).astype("datetime64[ns]")
    df = df.sort_values("t", kind="stable").reset_index(drop=True)
    links = df["linked_events"].fillna("")
    df["y"] = links.str.contains("GST").astype(int)
    df["storm"] = links.map(lambda s: (re.findall(r"[\dT:\-]+-GST-\d+", s) or [""])[0])
    la, lo = np.radians(df["latitude"]), np.radians(df["longitude"])
    df["earth_alignment_angle"] = np.degrees(np.arccos(np.clip(np.cos(la) * np.cos(lo), -1, 1)))
    s = df.set_index("t")["speed"]
    df["prev_24h_cme_count"] = s.notna().astype(float).rolling("24h", closed="left").sum().values
    df["prev_24h_max_speed"] = s.rolling("24h", closed="left").max().fillna(0.0).values
    return df


def fit_predict(tr, te, feats, seed=SEED, ytr=None):
    y = tr["y"] if ytr is None else ytr
    models = build_models((y == 0).sum() / max((y == 1).sum(), 1))
    p = {}
    for n, m in models.items():
        m.steps[-1][1].set_params(**({"seed": seed} if n == "NeuralNet" else {"random_state": seed}))
        m.fit(tr[feats], y)
        p[n] = m.predict_proba(te[feats])[:, 1]
    p["Ensemble"] = np.mean([p["XGBoost"], p["RandomForest"], p["NeuralNet"]], axis=0)
    return p, models


def rnd(d):
    return {k: round(float(v), 3) for k, v in d.items()}


def head(s):
    print(f"\n=== {s} ===")


def main(path):
    df = load(path)
    cut = int(len(df) * TRAIN_FRAC)
    cut = int((df["t"] < df["t"].iloc[cut]).sum())
    tr, te = df.iloc[:cut], df.iloc[cut:]
    y = te["y"].to_numpy()

    head("1. Storm counts behind the positive rows")
    for n, d in (("train", tr), ("test", te)):
        print(n, "rows", len(d), "positive CMEs", d.y.sum(), "storms", d.loc[d.y == 1, "storm"].nunique())
    print("storms in both:", set(tr.storm) & set(te.storm) - {""})
    v = tr.iloc[int(len(tr) * 0.85):]
    print("NN early-stopping slice: rows", len(v), "positives", v.y.sum(), "storms", v.loc[v.y == 1, "storm"].nunique())

    head("2. Test PR-AUC: event bootstrap 95% interval")
    p4, m4 = fit_predict(tr, te, BASE_FEATURES)
    p7, _ = fit_predict(tr, te, FULL)
    rng = np.random.default_rng(SEED)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    boots = [np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(2000)]
    for n in NAMES:
        b4 = np.array([ap(y[i], p4[n][i]) for i in boots])
        b7 = np.array([ap(y[i], p7[n][i]) for i in boots])
        q = lambda a: np.round(np.percentile(a, [2.5, 97.5]), 3)
        print(f"{n:13s} 4f {ap(y, p4[n]):.3f} {q(b4)} | 7f {ap(y, p7[n]):.3f} {q(b7)} | delta {ap(y, p7[n]) - ap(y, p4[n]):+.3f} {q(b7 - b4)}")

    head("3. Test PR-AUC when one storm is left out (4 features)")
    for s in [x for x in te.storm.unique() if x]:
        k = (te.storm != s).to_numpy()
        print("without", s, "n_pos", y[k].sum(), rnd({n: ap(y[k], p4[n][k]) for n in NAMES}))

    head("4. Test PR-AUC over 10 seeds (4 features), mean / min / max")
    rows = [{n: ap(y, p[n]) for n in NAMES} for p in (fit_predict(tr, te, BASE_FEATURES, s)[0] for s in range(10))]
    print(pd.DataFrame(rows).agg(["mean", "std", "min", "max"]).round(3).to_string())

    head("5. No-training baselines on the test set")
    base = {
        "speed": te.speed, "half_angle": te.half_angle, "-alignment angle": -te.earth_alignment_angle,
        "half_angle - alignment angle": te.half_angle - te.earth_alignment_angle,
        "speed > 800 flag": te.potentially_geoeffective.astype(int),
    }
    for n, s in base.items():
        print(f"{n:30s} {ap(y, s):.3f}")

    head("6. Expanding-window validation, 5 folds, no storm shared by train and test")
    edges = np.linspace(0.4, 1.0, 6)
    out = []
    imp = []
    for a, b in zip(edges[:-1], edges[1:]):
        i, j = int(len(df) * a), int(len(df) * b)
        T, E = df.iloc[:i], df.iloc[i:j]
        shared = set(T.storm) & set(E.storm) - {""}
        T = T[~T.storm.isin(shared)]
        ye = E.y.to_numpy()
        base_score = (E.half_angle - E.earth_alignment_angle).to_numpy()
        r = {"start": str(E.t.iloc[0].date()), "end": str(E.t.iloc[-1].date()), "tr_pos": T.y.sum(), "te_n": len(E),
             "te_pos": ye.sum(), "storms": E.loc[E.y == 1, "storm"].nunique(), "purged": len(shared), "rand": ye.mean(), "rule": ap(ye, base_score)}
        for f, feats in (("4", BASE_FEATURES), ("5", ALIGN), ("7", FULL)):
            p, m = fit_predict(T, E, feats)
            for n in NAMES:
                r[f"{n}_{f}"] = ap(ye, p[n])
            if f == "7":
                for n in ("LogReg", "XGBoost"):
                    pi = permutation_importance(m[n], E[feats], ye, scoring="average_precision", n_repeats=20, random_state=SEED)
                    imp.append(pd.Series(pi.importances_mean, feats, name=n))
        out.append(r)
    cv = pd.DataFrame(out)
    print(cv.iloc[:, :9].round(3).to_string(index=False))
    print(cv[[c for c in cv if "_" in c and c not in ("tr_pos", "te_n", "te_pos")]].T.assign(mean=lambda d: d.mean(axis=1), sd=lambda d: d.iloc[:, :5].std(axis=1)).round(3).to_string())
    print("rule mean", cv.rule.mean().round(3), "sd", cv.rule.std().round(3), "random mean", cv.rand.mean().round(3))
    I = pd.DataFrame(imp)
    for n in ("LogReg", "XGBoost"):
        print(f"\nPermutation importance across folds, {n}, 7 features")
        print(I[I.index == n].agg(["mean", "std", "min", "max"]).T.round(3).to_string())

    head("7. Shuffled stratified 5-fold (the leaky alternative), 4 and 7 features")
    for f, feats in (("4", BASE_FEATURES), ("7", FULL)):
        sc = {n: [] for n in NAMES}
        for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, df.y):
            p, _ = fit_predict(df.iloc[a], df.iloc[b], feats)
            for n in NAMES:
                sc[n].append(ap(df.y.iloc[b], p[n]))
        print(f, rnd({n: np.mean(s) for n, s in sc.items()}))

    head("8. LogReg standardised coefficients (train)")
    _, m7 = fit_predict(tr, te, FULL)
    print("4f", rnd(dict(zip(BASE_FEATURES, m4["LogReg"][-1].coef_[0]))))
    print("7f", rnd(dict(zip(FULL, m7["LogReg"][-1].coef_[0]))))

    head("9. Was the 24 h history available at forecast time?")
    t, ta = df.t.to_numpy(), df.ta.to_numpy()
    tot = late_start = late_an = 0
    for i in range(len(df)):
        j = np.where((t < t[i]) & (t >= t[i] - np.timedelta64(24, "h")))[0]
        tot += len(j); late_start += (ta[j] > t[i]).sum(); late_an += (ta[j] > ta[i]).sum()
    print("history pairs", tot, "| not yet analysed at eruption", round(late_start / tot, 3), "| at this CME's own analysis time", round(late_an / tot, 3))

    head("10. Horizon target: train rows whose label looks into the test period, and purged scores")
    tn, prefix = df.t.to_numpy(), np.r_[0, np.cumsum(df.y)]
    for h in (1, 2, 3, 5, 7):
        d = np.timedelta64(h, "D")
        a, b = np.searchsorted(tn, tn, "right"), np.searchsorted(tn, tn + d, "right")
        yh = ((prefix[b] - prefix[a]) > 0).astype(int)
        keep_tr = (np.arange(len(df)) < cut) & (tn + d < tn[cut])
        keep_te = (np.arange(len(df)) >= cut) & (tn + d <= tn[-1])
        p, _ = fit_predict(df[keep_tr], df[keep_te], BASE_FEATURES, ytr=pd.Series(yh[keep_tr], df.index[keep_tr]))
        print(h, "train purged", cut - keep_tr.sum(), "test purged", len(df) - cut - keep_te.sum(), "rand", round(yh[keep_te].mean(), 3),
              rnd({n: ap(yh[keep_te], p[n]) for n in NAMES}))

    head("11. Measurement technique")
    print(df.groupby("measurement_technique").agg(n=("y", "size"), pos=("y", "sum"), abs_lon=("longitude", lambda s: s.abs().median()), ha=("half_angle", "median"),
          share90=("longitude", lambda s: (s.abs() == 90).mean())).round(3).to_string())
    print("post-hoc: rows within 5 days of data end", (df.t > df.t.max() - pd.Timedelta(days=5)).sum())
    r = pd.DataFrame({"y": y, **{n: pd.Series(p4[n]).rank(ascending=False).values for n in NAMES}})
    r["storm"] = te.storm.values; r["speed"] = te.speed.values; r["ha"] = te.half_angle.values; r["al"] = te.earth_alignment_angle.values
    head("13. Plane-of-sky rows: longitude 0 is a placeholder")
    pos_sky = df.measurement_technique.eq("Plane-of-sky")
    print("plane-of-sky rows", pos_sky.sum(), "with longitude exactly 0:", (df.longitude[pos_sky] == 0).sum(),
          "| other rows with longitude 0:", (df.longitude[~pos_sky] == 0).sum())
    print("latitudes", df.latitude[pos_sky].describe().round(1).to_dict())
    print("share in train", round(pos_sky[:cut].mean(), 3), "test", round(pos_sky[cut:].mean(), 3))
    for d, n in ((df, "all rows"), (df[~pos_sky], "plane-of-sky removed")):
        g = d.groupby(pd.cut(d.earth_alignment_angle, [0, 15, 30, 45, 60, 90, 181], right=False), observed=True).y.agg(["size", "sum", "mean"])
        print(n); print(g.round(4).to_string())
    fx = df.copy()
    fx["plane_of_sky"] = pos_sky.astype(int)
    fx.loc[pos_sky, ["longitude", "earth_alignment_angle"]] = np.nan
    sets = {"4": BASE_FEATURES, "4 fixed": BASE_FEATURES + ["plane_of_sky"], "5": ALIGN, "5 fixed": ALIGN + ["plane_of_sky"],
            "7": FULL, "7 fixed": FULL + ["plane_of_sky"]}
    fold = {k: [] for k in sets}
    single = {}
    rule_fold = []
    for k, feats in sets.items():
        D = fx if "fixed" in k else df
        p, _ = fit_predict(D[:cut], D[cut:], feats)
        single[k] = rnd({n: ap(y, p[n]) for n in NAMES})
        for a, b in zip(edges[:-1], edges[1:]):
            i, j = int(len(D) * a), int(len(D) * b)
            p, _ = fit_predict(D[:i], D[i:j], feats)
            fold[k].append({n: ap(D.y[i:j], p[n]) for n in NAMES})
    for k in sets:
        print(f"{k:8s} test {single[k]}\n         expanding mean {rnd(pd.DataFrame(fold[k]).mean())}")
    score = (df.half_angle - df.earth_alignment_angle).where(~pos_sky, -999)
    print("rule, plane-of-sky ranked last: test", round(ap(y, score[cut:]), 3), "expanding", [round(ap(df.y[int(len(df)*a):int(len(df)*b)], score[int(len(df)*a):int(len(df)*b)]), 3) for a, b in zip(edges[:-1], edges[1:])])

    head("14. Feature-set choice on pre-test folds only (folds 1-3), then the corrected 5-feature set in detail")
    for k in sets:
        print(f"{k:8s} folds 1-3 mean {rnd(pd.DataFrame(fold[k][:3]).mean())}")
    F5 = sets["5 fixed"]
    print("per fold", [rnd(f) for f in fold["5 fixed"]])
    pf, mf = fit_predict(fx[:cut], fx[cut:], F5)
    rs = score[cut:].to_numpy()
    for n in NAMES:
        b = np.array([ap(y[i], pf[n][i]) for i in boots])
        d = np.array([ap(y[i], pf[n][i]) - ap(y[i], p4[n][i]) for i in boots])
        yh = pf[n] >= 0.5
        print(f"{n:13s} {ap(y, pf[n]):.3f} {np.percentile(b, [2.5, 97.5]).round(3)} gain vs base {np.percentile(d, [2.5, 97.5]).round(3)} | alerts {yh.sum()} hits {y[yh].sum()} | hits in top 20: {y[np.argsort(-pf[n])[:20]].sum()} (base {y[np.argsort(-p4[n])[:20]].sum()})")
    b = np.array([ap(y[i], rs[i]) for i in boots])
    print("rule", round(ap(y, rs), 3), np.percentile(b, [2.5, 97.5]).round(3), "hits in top 20:", y[np.argsort(-rs)[:20]].sum())
    for st in [x for x in te.storm.unique() if x]:
        k = (te.storm != st).to_numpy()
        print("without", st, rnd({n: ap(y[k], pf[n][k]) for n in NAMES}), "rule", round(ap(y[k], rs[k]), 3))
    sd = pd.DataFrame([{n: ap(y, q[n]) for n in NAMES} for q in (fit_predict(fx[:cut], fx[cut:], F5, z)[0] for z in range(10))])
    print(sd.agg(["mean", "min", "max"]).round(3).to_string())
    for n in ("LogReg", "XGBoost"):
        pi = permutation_importance(mf[n], fx[cut:][F5], y, scoring="average_precision", n_repeats=20, random_state=SEED)
        print(n, {a: (round(float(u), 3), round(float(w), 3)) for a, u, w in zip(F5, pi.importances_mean, pi.importances_std)})
    print("coef", rnd(dict(zip(F5, mf["LogReg"][-1].coef_[0]))))

    head("12. Rank of each true positive in the test set (1 = highest risk)")
    print(r[r.y == 1].round(0).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])

