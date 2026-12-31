"""NATVIEW raw BOLD -> region targets with the unchanged functions of ../fmri/fmri2.py.   python nat_fmri.py PROCS [regex of run names]

One T1 per person (the T1 of the first full session) for all runs of all days, so the regions are the same tissue on both days; every run has its own
rigid EPI-to-T1 match. Slice times come from each run's own JSON. Motion regression, polynomials, smoothing: fmri2.series, unchanged."""
import json, os, re, shutil, sys, tempfile, time, warnings
os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "2"); os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("ANTS_RANDOM_SEED", "1"); os.environ.setdefault("PYTHONWARNINGS", "ignore"); warnings.filterwarnings("ignore")
import multiprocessing as mp
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path += [str(HERE), str(HERE.parent / "fmri")]
import runs as N
OUT = Path("/data/nat"); T1SES = {"sub-17": "ses-02"}
def t1_of(r): s = T1SES.get(r["sub"], "ses-01"); return f"{N.RAW}/{r['sub']}/{s}/anat/{r['sub']}_{s}_T1w.nii.gz"
def wrap(f, a, key):
    t = time.time(); os.makedirs("/data/tmp", exist_ok=True); d = tempfile.mkdtemp(dir="/data/tmp"); os.environ["TMPDIR"] = d; tempfile.tempdir = d
    try: r = f(a, d)
    except Exception as e: import traceback; r = dict(error=repr(e)[:300], tb=traceback.format_exc()[-900:])
    finally: shutil.rmtree(d, ignore_errors=True); tempfile.tempdir = None
    return json.dumps(dict(id=key, **r, s=round(time.time() - t)))
def _t1(r, d): import ants, fmri2 as f; f.person_t1(f"nat{r['sub'][4:]}", t1_of(r), ants.image_read(f.atlas()["t1"])); return dict(t1=t1_of(r).split("/")[-1])
def _run(r, d):
    import nibabel as nib, fmri2 as f
    o = OUT / f"fmri/{r['run']}.npz"
    if o.exists(): return dict(skipped=True)
    img = nib.load(N.path(r, "bold") + ".nii.gz"); tr = float(r["tr"]); mc, P = f.realign(img, tr, r["st"], d); (OUT / "qc").mkdir(parents=True, exist_ok=True); o.parent.mkdir(exist_ok=True)
    Y, names, q = f.series(mc, P, f"nat{r['sub'][4:]}", t1_of(r), d, OUT / f"qc/{r['run']}.npz"); fd = f.fd_power(P); assert np.isfinite(Y).all() and len(Y) == len(P) == img.shape[3]
    t = f"{o}.part.npz"; np.savez_compressed(t, roi=Y.astype(np.float32), roi_names=np.array(names), motion=P, fd=fd, tr=tr, tsnr=q["tsnr"], dice=q["dice"]); os.replace(t, o)
    return dict(n_vol=len(Y), mean_fd=round(float(fd.mean()), 3), max_fd=round(float(fd.max()), 2), **q)
def t1_job(r): return wrap(_t1, r, r["sub"])
def run_job(r): return wrap(_run, r, r["run"])
if __name__ == "__main__":
    import fmri2; fmri2.atlas(); R = [r for r in N.runs() if len(sys.argv) < 3 or re.search(sys.argv[2], r["run"])]; one_day = {"sub-01", "sub-02", "sub-03", "sub-09", "sub-18"}; R.sort(key=lambda r: (r["sub"] in one_day, r["sub"], r["ses"]))
    T = {r["sub"]: r for r in R if not (fmri2.XFM / f"nat{r['sub'][4:]}" / "done").exists()}
    with mp.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=4) as pool:
        for l in pool.imap_unordered(t1_job, T.values()): print(l, flush=True)
        for i, l in enumerate(pool.imap_unordered(run_job, R), 1): print(f"{i}/{len(R)}", l, flush=True)
    print("STAGE_DONE fmri", flush=True)
