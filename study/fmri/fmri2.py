"""fMRI targets from raw BOLD, one script for every set preprocessed by us.
    python fmri2.py SET PROCS [only: comma list of people]      SET: rest | sleep (ds003768)   oddball (ds000116)   ucl (OSF 94c5t)

 1. slice timing: every slice to the middle of its TR (AFNI 3dTshift, quintic)
 2. rigid realignment, two passes: to the middle volume, then to the mean of the first pass (AFNI 3dvolreg); 3 rotations + 3 shifts
 3. mean EPI to T1 (ANTs rigid, Mattes); T1 to MNI152NLin2009cAsym (ANTs SyN, once per person); DiFuMo-64 maps and brain mask into EPI space
 4. 3 mm smoothing; confounds = 6 motion, their 6 derivatives, polynomials 0-4; region series = least-squares DiFuMo weights per volume;
    "global signal clean" = mean inside the brain mask after the same regression
Writes OUT/SET/{run}.npz: roi (volumes x 66), roi_names, motion (roll, pitch, yaw in degrees; dS, dL, dP in mm), fd (Power, 50 mm sphere, mm), tr."""
import json, os, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
import numpy as np
OUT = Path(os.environ.get("FMRI2_OUT", "/data/fmri2")); RAW = Path("/data/raw"); XFM = Path("/data/xfm"); AFNI = "/data/afni"
S3 = "https://s3.amazonaws.com/openneuro.org"
SLEEP = {1: 3, 3: 8, 4: 7, 5: 6, 6: 4, 7: 5, 8: 7, 9: 6, 10: 6, 11: 6, 12: 3, 13: 4, 14: 7, 15: 6, 16: 8, 17: 7, 18: 5, 19: 5, 20: 5, 22: 8, 23: 8, 24: 6, 25: 6, 26: 6, 27: 7, 28: 6, 29: 7, 30: 6, 31: 6, 32: 8, 33: 7}
ODD = {1: "auditoryoddballwithbuttonresponsetotargetstimuli", 2: "visualoddballwithbuttonresponsetotargetstimuli"}
ODD_ORDER = [1, 7, 13, 19, 25, 31, 2, 8, 14, 20, 26, 32, 3, 9, 15, 21, 27, 4, 10, 16, 22, 28, 5, 11, 17, 23, 29, 6, 12, 18, 24, 30]     # authors' slice order

def fetch(url, dest):
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    for k in range(6):
        if dest.exists(): return dest
        try: tmp = Path(f"{dest}.part{os.getpid()}"); urllib.request.urlretrieve(url, tmp); os.replace(tmp, dest)
        except Exception:
            if k == 5: raise
            time.sleep(2 + 3 * k)
    return dest
def jobs(set_):
    """run name -> person, files, TR, slice times"""
    if set_ == "rest": return [dict(run=f"sub-{s:02d}-run{r}", sub=f"sub-{s:02d}", bold=f"ds003768/sub-{s:02d}/func/sub-{s:02d}_task-rest_run-{r}_bold", t1=f"ds003768/sub-{s:02d}/anat/sub-{s:02d}_T1w.nii.gz") for s in range(1, 34) for r in (1, 2)]
    if set_ == "sleep": return [dict(run=f"sub-{s:02d}-run{r}", sub=f"sub-{s:02d}", bold=f"ds003768/sub-{s:02d}/func/sub-{s:02d}_task-sleep_run-{r}_bold", t1=f"ds003768/sub-{s:02d}/anat/sub-{s:02d}_T1w.nii.gz") for s, n in SLEEP.items() for r in range(1, n + 1) if (s, r) != (16, 1)]
    if set_ == "oddball": return [dict(run=f"sub{s:02d}-scan{(t - 1) * 3 + r:02d}", sub=f"odd-{s:02d}", bold=f"ds000116/sub-{s:02d}/func/sub-{s:02d}_task-{ODD[t]}_run-{r:02d}_bold", t1=f"ds000116/sub-{s:02d}/anat/sub-{s:02d}_T1w.nii.gz") for s in range(1, 18) for t in (1, 2) for r in (1, 2, 3)]
    raise SystemExit(set_)
def sh(*a, cwd=None):
    p = subprocess.run([str(x) for x in a], cwd=cwd, capture_output=True, text=True, env={**os.environ, "LD_LIBRARY_PATH": AFNI, "AFNI_NIFTI_TYPE_WARN": "NO", "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2")})
    if p.returncode: raise RuntimeError(f"{a[0]} failed: {p.stderr[-500:]}")
def realign(img, tr, st, W):
    """slice timing and rigid realignment -> (path of the realigned series, 6 motion parameters per volume)"""
    import nibabel as nib
    x = nib.Nifti1Image(img.get_fdata(dtype=np.float32), img.affine); x.header.set_zooms(img.header.get_zooms()[:3] + (tr,)); x.header.set_xyzt_units("mm", "sec"); x.set_sform(img.affine, 1); x.set_qform(img.affine, 1); nib.save(x, f"{W}/raw.nii")
    assert len(st) == img.shape[2] and 0 <= min(st) and max(st) < tr, (len(st), img.shape, min(st), max(st), tr); np.savetxt(f"{W}/st.1D", np.asarray(st)[None], fmt="%.5f")
    sh(f"{AFNI}/3dTshift", "-TR", f"{tr}s", "-tzero", f"{tr / 2:.5f}", "-tpattern", "@st.1D", "-quintic", "-prefix", "tshift.nii", "raw.nii", cwd=W)
    sh(f"{AFNI}/3dvolreg", "-zpad", 4, "-heptic", "-base", img.shape[3] // 2, "-1Dfile", "p1.1D", "-prefix", "p1.nii", "tshift.nii", cwd=W)
    m = nib.load(f"{W}/p1.nii"); nib.save(nib.Nifti1Image(m.get_fdata(dtype=np.float32).mean(3), m.affine, None), f"{W}/base.nii")
    sh(f"{AFNI}/3dvolreg", "-zpad", 4, "-heptic", "-base", "base.nii", "-1Dfile", "mot.1D", "-prefix", "mc.nii", "tshift.nii", cwd=W); return f"{W}/mc.nii", np.loadtxt(f"{W}/mot.1D")
def fd_power(P): d = np.abs(np.diff(P, axis=0)); return np.r_[0, d[:, 3:].sum(1) + 50 * np.deg2rad(d[:, :3]).sum(1)]
def atlas():
    TF = "https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_"; f = {"t1": "res-01_T1w.nii.gz", "mask": "res-01_desc-brain_mask.nii.gz", "difumo": "res-02_atlas-DiFuMo_desc-64dimensions_probseg.nii.gz", "labels": "atlas-DiFuMo_desc-64dimensions_probseg.tsv"}
    return {k: str(fetch(TF + v, Path("/data/atlas") / v)) for k, v in f.items()}
def person_t1(sub, t1_p, tpl):
    import ants
    d = XFM / sub; d.mkdir(parents=True, exist_ok=True); a, w, n = d / "aff.mat", d / "invwarp.nii.gz", d / "t1n4.nii.gz"
    if not (d / "done").exists():
        t1 = ants.n4_bias_field_correction(ants.image_read(str(t1_p))); g = ants.registration(fixed=tpl, moving=t1, type_of_transform="SyN"); ants.image_write(t1, str(n)); shutil.copy(g["invtransforms"][0], a); shutil.copy(g["invtransforms"][1], w); (d / "done").write_text("ok")
    return ants.image_read(str(n)), [str(a), str(w)]
def series(mc_path, P, sub, t1_p, W, qc):
    """region series and global signal from a realigned run"""
    import ants, nibabel as nib, pandas as pd
    from nilearn import image as nimg
    from nilearn.maskers import NiftiMapsMasker
    tf = atlas(); tpl = ants.image_read(tf["t1"]); epi = nib.load(mc_path); nt = epi.shape[3]; nib.save(nib.Nifti1Image(epi.get_fdata(dtype=np.float32).mean(3), epi.affine), f"{W}/mean.nii.gz"); mean = ants.image_read(f"{W}/mean.nii.gz")
    t1, inv = person_t1(sub, t1_p, tpl); g = ants.registration(fixed=t1, moving=ants.n4_bias_field_correction(mean), type_of_transform="Rigid", aff_metric="mattes"); kw = dict(fixed=mean, transformlist=g["invtransforms"] + inv, whichtoinvert=[True, True, False])      # first in the list = first applied to a point: EPI -> T1 -> template (test_order.py)
    m4 = nib.load(tf["difumo"]); maps = []
    for j in range(m4.shape[3]): nib.save(nimg.index_img(m4, j), f"{W}/map.nii.gz"); maps.append(ants.apply_transforms(moving=ants.image_read(f"{W}/map.nii.gz"), interpolator="linear", **kw).numpy())
    bm = ants.apply_transforms(moving=ants.image_read(tf["mask"]), interpolator="nearestNeighbor", **kw).numpy() > .5; pol = np.stack([np.linspace(-1, 1, nt) ** p for p in range(5)], 1); mot = np.c_[P, np.vstack([np.zeros((1, 6)), np.diff(P, axis=0)])]; sm = nimg.smooth_img(epi, 3.0)
    R = NiftiMapsMasker(maps_img=nib.Nifti1Image(np.stack(maps, 3).astype(np.float32), epi.affine), mask_img=nib.Nifti1Image(bm.astype(np.uint8), epi.affine), standardize=False, detrend=False).fit_transform(sm, confounds=np.c_[mot, pol[:, 1:]]); R = R - R.mean(0)      # motion and polynomials in one regression
    V = sm.get_fdata(dtype=np.float32)[bm].T; C = np.c_[mot, pol]; clean = (V - C @ np.linalg.lstsq(C, V, rcond=None)[0]); names = [str(n) for n in pd.read_csv(tf["labels"], sep="\t")["Difumo_names"]]
    em = ants.get_mask(ants.n4_bias_field_correction(mean)).numpy() > .5; np.savez_compressed(qc, mean=(mean.numpy() / np.percentile(mean.numpy(), 99.5) * 1000).clip(0, 3000).astype(np.int16), mask=bm, maps=(np.stack([maps[i] for i in (59, 44, 57, 53, 24, 46)]) * 1e6).clip(0, 65000).astype(np.uint16)); q = dict(dice=round(float(2 * (bm & em).sum() / (bm.sum() + em.sum())), 3), mask_vox=int(bm.sum()), tsnr=round(float(np.median(V.mean(0) / (clean.std(0) + 1e-6))), 1)); return np.c_[R, V.mean(1) - V.mean(), clean.mean(1)], names + ["global signal", "global signal clean"], q
def one(a):
    set_, j = a; t0 = time.time(); out = OUT / set_ / f"{j['run']}.npz"
    if out.exists(): return json.dumps(dict(run=j["run"], skipped=True))
    os.makedirs("/data/tmp", exist_ok=True); W = tempfile.mkdtemp(dir="/data/tmp"); os.environ["TMPDIR"] = W; tempfile.tempdir = W; os.environ["ANTS_RANDOM_SEED"] = "1"
    try:
        import nibabel as nib
        loc = lambda p: RAW / (p.split("/")[-1] if p.startswith("ds003768") else p)                    # ds003768 files already sit flat in RAW
        b = fetch(f"{S3}/{j['bold']}.nii.gz", loc(j["bold"] + ".nii.gz")); t1 = fetch(f"{S3}/{j['t1']}", loc(j["t1"])); img = nib.load(b)
        if set_ == "oddball": tr = 2.0; st = [ODD_ORDER.index(z + 1) * tr / len(ODD_ORDER) for z in range(img.shape[2])]
        else: meta = json.loads(fetch(f"{S3}/{j['bold']}.json", loc(j["bold"] + ".json")).read_text()); tr = float(meta["RepetitionTime"]); st = [float(v) for v in meta["SliceTiming"]]
        mc, P = realign(img, tr, st, W); t1s = time.time(); out.parent.mkdir(parents=True, exist_ok=True); (OUT / "qc" / set_).mkdir(parents=True, exist_ok=True); Y, names, q = series(mc, P, j["sub"], t1, W, OUT / "qc" / set_ / f"{j['run']}.npz"); fd = fd_power(P); assert np.isfinite(Y).all() and len(Y) == len(P) == img.shape[3]
        tmp = f"{out}.part.npz"; np.savez_compressed(tmp, roi=Y.astype(np.float32), roi_names=np.array(names), motion=P, fd=fd, tr=tr); os.replace(tmp, out)
        return json.dumps(dict(run=j["run"], n_vol=len(Y), mean_fd=round(float(fd.mean()), 3), max_fd=round(float(fd.max()), 2), **q, s_align=round(t1s - t0), s=round(time.time() - t0)))
    except Exception as e:
        import traceback; return json.dumps(dict(run=j["run"], error=repr(e)[:300], tb=traceback.format_exc()[-600:]))
    finally: tempfile.tempdir = None; shutil.rmtree(W, ignore_errors=True)
def t1_only(a): import ants; set_, j = a; person_t1(j["sub"], fetch(f"{S3}/{j['t1']}", RAW / (j["t1"].split("/")[-1] if j["t1"].startswith("ds003768") else j["t1"])), ants.image_read(atlas()["t1"])); return json.dumps(dict(t1=j["sub"]))
if __name__ == "__main__":
    import multiprocessing as mp
    set_, procs = sys.argv[1], int(sys.argv[2]); only = sys.argv[3].split(",") if len(sys.argv) > 3 else None; J = [(set_, j) for j in jobs(set_) if not only or j["sub"] in only or j["run"] in only]; atlas()
    need = {j["sub"]: (s, j) for s, j in J if not (XFM / j["sub"] / "done").exists()}
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=4) as pool:
        for l in pool.imap_unordered(t1_only, need.values()): print(l, flush=True)
        for i, l in enumerate(pool.imap_unordered(one, J), 1): print(f"{i}/{len(J)}", l, flush=True)
    print("SET_DONE", set_)
