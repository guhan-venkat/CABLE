"""BRIDGE-009 second round of post-review analyses (2026-12-14). Exploratory and post hoc: the frozen method (A6) is
unchanged, no confirmatory score is recomputed, and every fit uses the registered library functions (b9lib) except
where a variant is the point of the analysis.

Plain multiprocessing script (no Modal: the workspace was over its spend limit). Layout under EVIDENCE (copies of the
Modal volume eeg-fmri-bridge-evidence):
  bridge009/cache/{scan}.npz             Y7 (training targets)
  bridge009/feat2/{scan}.npz             frozen feature families (the registered cache)
  bridge009/phys/{scan}.npz              ecg, eogemg, slow (b9phys.py)
  bridge009/mel/{scan}.npz               MEL tokens (mel_zp) and scoring targets (Ynb)
  bridge009/ds003768/cache3/*.npz        ds003768 families (native and v26_), Y7, Ynb
  neurobolt_data/EEG/*.set|fdt           raw EEG, only for the stage `cwl`

Stages (results under EVIDENCE/bridge009/rev2/):
  nb    NeuroBOLT-data members, one job per (member, group):
          ctl        registered recipe (fit on training + validation scans) on 4 splits: must reproduce the registered
                     predictions
          to_C1a/b   the 12 frozen members fitted on the TRAINING scans only (validation scans left out; penalty by
                     the registered inner cross-validation over training subjects)
          phys       ridge members on channels that are not scalp EEG (ecg, eogemg; A8), registered recipe
          abl        members m09, m11 (no covariance alignment) and m01 (aligned) with every running per-recording
                     z-score replaced by a z-score with training-set statistics (`trz`), and the same without the
                     forward high-pass as well (`trz_nohp`: no per-recording normalization of any kind)
  ext   ds003768: the 12 frozen members refitted on the 11 registered folds (native and 26-channel input) and the
        zero-shot model (trained on all 29 NeuroBOLT-data scans), saving member predictions
  cwl   carbon-wire-loop (motion sensor) band power for the scans that have the channels, then ridge members trained
        and tested within those scans only (motion-only, ocular/muscle-only and one EEG member on the same scans)
  mel   MEL-Ridge refits from the saved tokens (numpy only, seconds): registered recipe (control), fitted on
        training + validation scans, and with running per-recording standardization

    python b9rev2.py nb 4 ; python b9rev2.py ext 4 ; python b9rev2.py cwl 6 ; python b9rev2.py mel 1
    python b9rev2.py ext 2 native m01,m09,m10,m12,m11      (optional: groups, then members)
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
EV = os.environ.get("EVIDENCE", "/evidence")
ROOT = f"{EV}/bridge009/rev2"
K = dict(hp=0.002, lp=None, n_lags=30, lag0=1, winsor=3.0)
FROZEN = {                                                       # amendment A6, copied verbatim from b9confirm.py
    "m01": dict(fams=["fa_cf2", "rc_cc7_2"], pca_k=40, **K),
    "m02": dict(fams=["fa_cf2", "ea_cc7_2"], pca_k=40, **K),
    "m03": dict(fams=["ea_cf2", "rc_cc7_2"], pca_k=40, **K),
    "m04": dict(fams=["fa_cf4", "rc_cc7_4"], pca_k=40, **K),
    "m05": dict(fams=["fa_cf2_s2"], pca_k=20, **K),
    "m06": dict(fams=["ea_cf2", "ea_cc7_2"], pca_k=40, **K),
    "m07": dict(fams=["fa1_cf4"], pca_k=25, **K),
    "m08": dict(fams=["ea_cf4", "ea_cc7_4"], pca_k=40, **K),
    "m09": dict(fams=["cf2", "cc7_2"], pca_k=40, **K),
    "m10": dict(fams=["cf4", "cc7_4"], pca_k=40, **K),
    "m11": dict(fams=["cf2"], pca_k=20, **K),
    "m12": dict(fams=["cc7_2"], pca_k=30, **K),
}
PHYS = {"p_ecg": dict(fams=["ecg"], pca_k=4, **K), "p_eogemg": dict(fams=["eogemg"], pca_k=15, **K),      # A8, verbatim
        "p_ecg_eogemg": dict(fams=["ecg", "eogemg"], pca_k=19, **K)}                                       # dev q_ecg_eogemg
CWLM = {"c_cwl": dict(fams=["cwl"], pca_k=12, **K), "c_eogemg": PHYS["p_eogemg"], "c_m09": FROZEN["m09"],
        "c_m01": FROZEN["m01"]}
N_VOL = 575
FIRST = 12
CTL = ["loso_sub01", "loso_sub11", "c1b_00", "c1b_10"]


# ------------------------------------------------------------------------------------------------------------ loading
def nb_runs(fams):
    """NeuroBOLT-data runs with only the families one member needs. Same values, order and validity flags as
    b9lib.load_cache (which reads every family, about 8 GB)."""
    import numpy as np
    runs = []
    for f in sorted(Path(f"{EV}/bridge009/cache").glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        n = len(z["valid"])
        r = {"run": f.stem, "sub": f.stem.split("-scan")[0], "Y7": z["Y7"], "nvol": N_VOL}

        def get(src, k):
            a = src[k][:n]
            return np.vstack([a, np.full((n - len(a), a.shape[1]), np.nan, a.dtype)]) if len(a) < n else a

        src = {x: np.load(p) for x in ("phys", "feat2", "cwl") if (p := Path(f"{EV}/bridge009/{x}/{f.stem}.npz")).exists()}
        r["valid"] = np.isfinite(get(src["feat2"], "cf2")).all(1)
        for fam in fams:
            for x in ("cwl", "feat2", "phys"):
                if x in src and fam in src[x].files:
                    r[fam] = get(src[x], fam); break
            else:
                r[fam] = None                                       # family not recorded for this scan (cwl)
        r["Ynb"] = np.load(f"{EV}/bridge009/mel/{f.stem}.npz")["Ynb"]
        runs.append(r)
    return runs


def ext_runs(prefix, fams):
    """ds003768 runs (b9c3.load_ext) with only the families one member needs."""
    import numpy as np
    allowed = set(json.loads((HERE / "results" / "c3_folds.json").read_text())["runs"])
    runs = []
    for f in sorted(Path(f"{EV}/bridge009/ds003768/cache3").glob("*.npz")):
        sub, run = f.stem.split("-run")
        name = f"sub{int(sub.split('-')[1]):02d}-scan{int(run):02d}"
        if name not in allowed:
            continue
        z = np.load(f)
        r = {"run": name, "sub": name.split("-scan")[0], "valid": np.isfinite(z[prefix + "cf2"]).all(1),
             "Y7": z["Y7"], "Ynb": z["Ynb"]}
        for fam in fams:
            r[fam] = z[prefix + fam]
        runs.append(r)
    return runs


def rows_of(ks):
    import numpy as np
    import b9lib
    return np.clip(np.round(np.asarray(ks) * b9lib.TR / 0.8 - 0.5).astype(int), 0, None)


def save(path, arrays):
    import numpy as np
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz"); np.savez(tmp, **arrays); os.replace(tmp, path)


# ---------------------------------------------------------------------------------- training-set standardization variant
def feats_trainz(runs, F, tr, cfg, hp):
    """b9lib.featurize with each running z-score (mean and variance from the recording's own past) replaced by a z-score
    with the mean and standard deviation of the training scans. F[fam][i] = forward-filled family (fold independent)."""
    import numpy as np
    from scipy.signal import butter, lfilter
    import b9lib

    def trz(A):
        X = np.concatenate([A[i][runs[i]["valid"]] for i in tr])
        m, s = X.mean(0), X.std(0)
        return [(a - m) / (s + 1e-9) for a in A]

    blocks = []
    for fam in cfg["fams"]:
        A = trz(F[fam])
        if hp:
            b, a = butter(2, hp / (b9lib.FS / 2), btype="high")
            A = trz([lfilter(b, a, x, axis=0) for x in A])
        blocks.append(A)
    d0 = blocks[0][0].shape[1]
    return {i: np.concatenate([blk[i] * np.sqrt(d0 / blk[i].shape[1]) for blk in blocks], 1) for i in range(len(runs))}


def designs_trainz(runs, feats, tr, cfg):
    """b9lib.build_designs with the running z-score of the principal-component scores replaced by training-set z."""
    import numpy as np
    import b9lib
    k = cfg["pca_k"]
    Xtr = np.concatenate([feats[i][runs[i]["valid"]] for i in tr])
    mu = Xtr.mean(0)
    C = (Xtr - mu).T @ (Xtr - mu)
    w, V = np.linalg.eigh(C)
    V = V[:, ::-1][:, :k]
    S = (Xtr - mu) @ V
    m, s = S.mean(0), S.std(0)
    lags = list(range(cfg["lag0"], cfg["lag0"] + cfg["n_lags"]))
    D = {}
    for i in range(len(runs)):
        Z = np.clip(((feats[i] - mu) @ V - m) / (s + 1e-9), -cfg["winsor"], cfg["winsor"])
        D[i] = b9lib.lag_design(Z, lags)
    return D, lags[-1]


# ------------------------------------------------------------------------------------------------------------- nb jobs
def nb_job(job):
    name, cfg, group = job
    import numpy as np
    import b9lib
    out_p = Path(f"{ROOT}/nb/{group}__{name}.npz")
    if out_p.exists():
        return {"job": f"{group}__{name}", "status": "exists"}
    t0 = time.time()
    sp = json.loads((HERE / "results" / "confirm_splits.json").read_text())
    allsp = {s["name"]: s for st in ("C1a", "C1b") for s in sp[st]}
    runs = nb_runs(cfg["fams"])
    if group == "ctl":
        plan = [("trainval", allsp[n]) for n in CTL]
    elif group in ("to_C1a", "to_C1b"):
        plan = [("trainonly", s) for s in sp[group[3:]]]
    elif group == "phys":
        plan = [("trainval", s) for st in ("C1a", "C1b") for s in sp[st]]
    elif group == "abl":
        plan = [(v, s) for s in sp["C1a"] for v in ("trz", "trz_nohp")]
    else:
        raise ValueError(group)
    if group == "abl":
        F = {fam: [b9lib.ffill(np.where(r["valid"][:, None], r[fam].astype(np.float64), np.nan)) for r in runs] for fam in cfg["fams"]}
    else:
        feats = {i: b9lib.featurize(r, cfg) for i, r in enumerate(runs)}
    out, alphas, mean_r = {}, {}, {}
    for mode, split in plan:
        te = [i for i, r in enumerate(runs) if r["run"] in split["test"]]
        hold = set(split["test"]) | (set(split["val"]) if mode == "trainonly" else set())
        tr = [i for i, r in enumerate(runs) if r["run"] not in hold]
        if mode in ("trz", "trz_nohp"):
            D, minrow = designs_trainz(runs, feats_trainz(runs, F, tr, cfg, cfg["hp"] if mode == "trz" else None), tr, cfg)
        else:
            D, minrow = b9lib.build_designs(runs, feats, tr, cfg)
        W, alpha, _ = b9lib.ridge_nested(runs, D, "Y7", tr, minrow)
        alphas[f"{mode}|{split['name']}"] = float(alpha)
        rr = []
        for i in te:
            ks = np.arange(FIRST, N_VOL)
            P = (D[i] @ W)[rows_of(ks)]
            out[f"{mode}|{split['name']}|{runs[i]['run']}"] = P.astype(np.float32)
            rr.append(float(np.mean(b9lib.corr_cols(P, runs[i]["Ynb"][FIRST:N_VOL]))))
        mean_r[f"{mode}|{split['name']}"] = float(np.mean(rr))
        del D
    save(out_p, out)
    return {"job": f"{group}__{name}", "status": "ok", "n_train_last": len(tr), "alphas": alphas, "mean_r": mean_r,
            "sec": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------------------------------------ ext jobs
def ext_job(job):
    name, cfg, group = job                                           # group: native | v26_ | zs
    import numpy as np
    import b9lib
    out_p = Path(f"{ROOT}/ext/{group}__{name}.npz")
    if out_p.exists():
        return {"job": f"{group}__{name}", "status": "exists"}
    t0 = time.time()
    cf = json.loads((HERE / "results" / "c3_folds.json").read_text())
    out, mean_r = {}, {}
    if group == "zs":
        nb = nb_runs(cfg["fams"]); ext = ext_runs("v26_", cfg["fams"])
        runs = nb + ext
        ks = np.arange(FIRST, min(len(r["Ynb"]) for r in ext))
        plan = [("all", list(range(len(nb))), list(range(len(nb), len(runs))))]
    else:
        runs = ext_runs("" if group == "native" else group, cfg["fams"])
        ks = np.arange(FIRST, min(len(r["Ynb"]) for r in runs))
        plan = [(f["name"], [i for i, r in enumerate(runs) if r["run"] not in f["test"]],
                 [i for i, r in enumerate(runs) if r["run"] in f["test"]]) for f in cf["folds"]]
    feats = {i: b9lib.featurize(r, cfg) for i, r in enumerate(runs)}
    for r in runs:                                                   # raw families are not needed again (memory)
        for fam in cfg["fams"]:
            r.pop(fam, None)
    for fname, tr, te in plan:
        D, minrow = b9lib.build_designs(runs, feats, tr, cfg)
        W, alpha, _ = b9lib.ridge_nested(runs, D, "Y7", tr, minrow)
        rr = []
        for i in te:
            P = (D[i] @ W)[rows_of(ks)]
            out[f"{fname}|{runs[i]['run']}"] = P.astype(np.float32)
            rr.append(float(np.mean(b9lib.corr_cols(P, runs[i]["Ynb"][ks]))))
        mean_r[fname] = float(np.mean(rr))                           # same quantity as `members` in c3_results.jsonl
        del D
    save(out_p, out)
    if name == "m11" and group == "native":                          # scoring targets, once
        save(f"{ROOT}/ext/targets.npz", {r["run"]: r["Ynb"][ks].astype(np.float32) for r in runs})
    return {"job": f"{group}__{name}", "status": "ok", "n_vol_scored": int(len(ks)), "mean_r": mean_r, "sec": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------------------------------------ cwl jobs
def causal_bandpower(x, sf, nb, lo, hi, win_s):
    """Copied verbatim from b9phys.py: mean square of a forward-only band-passed signal over [end - win, end]."""
    import numpy as np
    from scipy.signal import butter, sosfilt
    sos = butter(2, [lo, hi], btype="band", fs=sf, output="sos") if lo > 0 else butter(2, hi, btype="low", fs=sf, output="sos")
    y = sosfilt(sos, x, axis=-1) ** 2
    cs = np.concatenate([np.zeros(y.shape[:-1] + (1,)), np.cumsum(y, -1)], -1)
    ends = np.minimum(np.round((np.arange(nb) + 1) * 0.8 * sf).astype(int), y.shape[-1])
    starts = np.maximum(ends - int(round(win_s * sf)), 0)
    return np.log((cs[..., ends] - cs[..., starts]) / np.maximum(ends - starts, 1) + 1e-30)


def cwl_feat(stem):
    """Motion-sensor (carbon-wire loop) log band power, the same bands and causal 4-s window as b9phys `eogemg`."""
    import mne
    import numpy as np
    out_p = Path(f"{EV}/bridge009/cwl/{stem}.npz")
    raw = mne.io.read_raw_eeglab(f"{EV}/neurobolt_data/EEG/{stem}_eeg.set", preload=True, verbose="ERROR")
    cw = [i for i, c in enumerate(raw.ch_names) if c.upper().startswith("CWL")]
    if not cw:
        return {"stem": stem, "status": "no cwl channels", "n_ch": len(raw.ch_names)}
    sf = float(raw.info["sfreq"])
    x = raw.get_data(picks=cw) * 1e6
    n_tr = len([d for d in raw.annotations.description if d.strip() == "R149"])
    nb = int(np.floor(n_tr * 2.1 / 0.8))
    f = np.concatenate([causal_bandpower(x, sf, nb, lo, hi, 4.0) for lo, hi in ((0.1, 1), (1, 4), (4, 15), (15, 45))], 0).T
    save(out_p, {"cwl": f.astype(np.float32)})
    return {"stem": stem, "status": "ok", "channels": [raw.ch_names[i] for i in cw], "nb": nb, "shape": list(f.shape)}


def cwl_job(job):
    """Leave-one-subject-out within the scans that have motion-sensor channels (training scans = the other such scans)."""
    name, cfg = job
    import numpy as np
    import b9lib
    out_p = Path(f"{ROOT}/cwl/{name}.npz")
    if out_p.exists():
        return {"job": name, "status": "exists"}
    t0 = time.time()
    have = {p.stem for p in Path(f"{EV}/bridge009/cwl").glob("*.npz")}
    runs = [r for r in nb_runs(cfg["fams"] + ["cwl"]) if r["run"] in have]
    feats = {i: b9lib.featurize(r, cfg) for i, r in enumerate(runs)}
    out, mean_r = {}, {}
    for s in sorted({r["sub"] for r in runs}):
        te = [i for i, r in enumerate(runs) if r["sub"] == s]; tr = [i for i, r in enumerate(runs) if r["sub"] != s]
        D, minrow = b9lib.build_designs(runs, feats, tr, cfg)
        W, alpha, _ = b9lib.ridge_nested(runs, D, "Y7", tr, minrow)
        for i in te:
            P = (D[i] @ W)[rows_of(np.arange(FIRST, N_VOL))]
            out[f"cwlloso|{s}|{runs[i]['run']}"] = P.astype(np.float32)
            mean_r[runs[i]["run"]] = float(np.mean(b9lib.corr_cols(P, runs[i]["Ynb"][FIRST:N_VOL])))
    save(out_p, out)
    return {"job": name, "status": "ok", "n_scans": len(runs), "n_subjects": len({r["sub"] for r in runs}), "mean_r": mean_r,
            "sec": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------------------------------------- mel stage
def mel_stage():
    """MEL-Ridge from the saved tokens. `reg` repeats b9mel.mel_fit_predict(readout='ridge') (control).
    `tv_cv`   training + validation scans pooled, penalty per target by 4-fold cross-validation across subjects (the
              recipe CABLE's ridge uses), fitted on all of them.
    `tv_refit` penalty per target chosen on the validation scans as registered, then refitted on training + validation.
    `runz`    registered protocol, tokens standardized with a running mean and variance from the recording's own past
              (b9lib.causal_zs over volumes) instead of training-set statistics."""
    import numpy as np
    sys.path.append(str(HERE))
    import b9lib
    F0, S0 = 8, 12                                                    # b9mel.FIRST, SCORE_FROM
    grid = 10.0 ** np.linspace(-1, 7, 31)
    runs = {}
    for f in sorted(Path(f"{EV}/bridge009/mel").glob("*.npz")):
        z = np.load(f)
        runs[f.stem] = {"X": z["mel_zp"].reshape(len(z["mel_zp"]), -1).astype(np.float64), "Y": z["Ynb"].astype(np.float64)}
    for r in runs.values():
        r["Xr"] = np.vstack([np.zeros((F0, r["X"].shape[1])), b9lib.causal_zs(r["X"][F0:])])   # rows before F0 lack a full history

    def pr(P, Y):
        Pz = (P - P.mean(0)) / (P.std(0) + 1e-9); Yz = (Y - Y.mean(0)) / (Y.std(0) + 1e-9)
        return (Pz * Yz).mean(0)

    def fit(train, key="X", calib=True):
        Xtr = np.concatenate([runs[s][key][F0:] for s in train]); Ytr = np.concatenate([runs[s]["Y"][F0:] for s in train])
        mu, sd = (Xtr.mean(0), Xtr.std(0) + 1e-6) if calib else (0.0, 1.0)
        Xtr = (Xtr - mu) / sd
        ev, EVc = np.linalg.eigh(Xtr.T @ Xtr); B = EVc.T @ (Xtr.T @ (Ytr - Ytr.mean(0)))
        return (lambda s: (runs[s][key][S0:] - mu) / sd), ev, EVc, B

    def scores(Z, ev, EVc, B, val):
        sc = np.zeros((len(grid), 7))
        for ai, a in enumerate(grid):
            W = EVc @ (B / (ev + a)[:, None])
            sc[ai] = np.mean([pr(Z(s) @ W, runs[s]["Y"][S0:]) for s in val], 0)
        return sc

    def weights(ev, EVc, B, best):
        return np.stack([EVc @ (B[:, j] / (ev + grid[best[j]])) for j in range(7)], 1)

    sp = json.loads((HERE / "results" / "confirm_splits.json").read_text())
    out, log = {}, []
    for st in ("C1a", "C1b"):
        for split in sp[st]:
            test, val = split["test"], split["val"]
            train = [s for s in runs if s not in test and s not in val]
            tv = [s for s in runs if s not in test]
            Z, ev, EVc, B = fit(train)                                               # registered
            best = scores(Z, ev, EVc, B, val).argmax(0)
            P = {"reg": {s: Z(s) @ weights(ev, EVc, B, best) for s in test}}
            Z2, ev2, EV2, B2 = fit(tv)                                               # refit on training + validation
            P["tv_refit"] = {s: Z2(s) @ weights(ev2, EV2, B2, best) for s in test}
            subs = sorted({s.split("-scan")[0] for s in tv}); fold_of = {s: j % 4 for j, s in enumerate(subs)}
            sc = np.zeros((len(grid), 7))
            for f in range(4):                                                       # inner CV across subjects
                va = [s for s in tv if fold_of[s.split("-scan")[0]] == f]
                Zf, evf, EVf, Bf = fit([s for s in tv if s not in va])
                sc += scores(Zf, evf, EVf, Bf, va) / 4
            bcv = sc.argmax(0)
            P["tv_cv"] = {s: Z2(s) @ weights(ev2, EV2, B2, bcv) for s in test}
            Zr, evr, EVr, Br = fit(train, key="Xr", calib=False)                     # running standardization
            br = scores(Zr, evr, EVr, Br, val).argmax(0)
            P["runz"] = {s: Zr(s) @ weights(evr, EVr, Br, br) for s in test}
            for v, d in P.items():
                for s, p in d.items():
                    out[f"{v}|{split['name']}|{s}"] = p.astype(np.float32)
            log.append({"split": split["name"], "n_train": len(train), "n_trainval": len(tv),
                        "per_scan_reg": {s: pr(P["reg"][s], runs[s]["Y"][S0:]).tolist() for s in test},
                        "lambda_reg": [float(grid[b]) for b in best], "lambda_cv": [float(grid[b]) for b in bcv]})
            print("[mel]", split["name"], {v: round(float(np.mean([pr(p, runs[s]["Y"][S0:]).mean() for s, p in d.items()])), 4)
                                           for v, d in P.items()}, flush=True)
    save(f"{ROOT}/mel/mel_ridge_variants.npz", out)
    Path(f"{ROOT}/log_mel.jsonl").write_text("".join(json.dumps(l) + "\n" for l in log))


# ---------------------------------------------------------------------------------------------------------------- pool
def run(fn, jobs, procs, tag):
    import multiprocessing as mp
    Path(ROOT).mkdir(parents=True, exist_ok=True)
    log = open(f"{ROOT}/log_{tag}.jsonl", "a")
    t0 = time.time()
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for n, r in enumerate(pool.imap_unordered(_safe, [(fn.__name__, j) for j in jobs], chunksize=1), 1):
            log.write(json.dumps(r) + "\n"); log.flush()
            print(f"[{tag}] {n}/{len(jobs)} {time.time() - t0:.0f}s {json.dumps(r)[:300]}", flush=True)


def _safe(a):
    name, job = a
    sys.path.append(str(HERE))
    try:
        return globals()[name](job)
    except Exception as e:                                             # keep going; every job is resumable
        import traceback
        return {"job": str(job)[:120], "error": repr(e)[:300], "tb": traceback.format_exc()[-1500:]}


if __name__ == "__main__":
    sys.path.append(str(HERE))
    stage, procs = sys.argv[1], int(sys.argv[2])
    only = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] != "all" else None       # groups
    members = sys.argv[4].split(",") if len(sys.argv) > 4 else None                               # member names, in this order
    if stage == "nb":
        jobs = ([(m, c, "ctl") for m, c in FROZEN.items()] + [(m, c, "phys") for m, c in PHYS.items()]
                + [(m, c, "to_C1a") for m, c in FROZEN.items()] + [(m, c, "to_C1b") for m, c in FROZEN.items()]
                + [(m, FROZEN[m], "abl") for m in ("m11", "m09", "m01")])
        run(nb_job, [j for j in jobs if only is None or j[2] in only], procs, "nb")
    elif stage == "ext":
        jobs = [(m, c, g) for g in ("native", "v26_", "zs") for m, c in FROZEN.items()]
        jobs.sort(key=lambda j: (j[2] != "native", j[0] not in ("m01", "m09", "m11")))
        jobs = [j for j in jobs if only is None or j[2] in only]
        if members:
            jobs = sorted([j for j in jobs if j[0] in members], key=lambda j: members.index(j[0]))
        run(ext_job, jobs, procs, "ext")
    elif stage == "cwl":
        stems = sorted(p.stem for p in Path(f"{EV}/bridge009/cache").glob("*.npz"))
        run(cwl_feat, stems, procs, "cwlfeat")
        run(cwl_job, list(CWLM.items()), min(procs, 4), "cwl")
    elif stage == "mel":
        mel_stage()
    print("STAGE_DONE", stage, flush=True)
