"""The Penn State resting runs once more, cleaned the way many laboratories do it (Part S, S10): five components of white matter and five of cerebrospinal fluid (aCompCor) in the same regression as motion and polynomials.
    python compcor.py PROCS [only: comma list of runs]      writes OUT/{run}.npz: roi (volumes x 66) with the components, plain (the same without them, to check against fmri2.py), voxels in the two masks, share of variance
Slice timing, realignment, transforms, atlas and smoothing are those of fmri2.py. Tissue maps: probability maps of the MNI152NLin2009cAsym template, thresholded at .95, eroded (white matter 3 mm, fluid 1 mm), brought into the scan with the
person's own transforms, voxels kept where the warped mask exceeds .9. Components: polynomials removed from the unsmoothed series, every voxel scaled to unit variance, first five left singular vectors of each mask."""
import json, os, shutil, sys, tempfile, time; from pathlib import Path
import numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import fmri2
fmri2.RAW, fmri2.XFM, fmri2.AFNI = Path("/sleep/raw"), Path("/sleep/xfm"), "/sleep/afni"; AT = Path("/sleep/atlas"); OUT = Path(os.environ.get("OUT", "/home/ubuntu/w/fmri_cc/rest")); TMP = Path("/home/ubuntu/w/tmp"); TF = "https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_"
fmri2.atlas = lambda: {"t1": str(AT / "res-01_T1w.nii.gz"), "mask": str(AT / "res-01_desc-brain_mask.nii.gz"), "difumo": str(AT / "res-02_atlas-DiFuMo_desc-64dimensions_probseg.nii.gz"), "labels": str(AT / "atlas-DiFuMo_desc-64dimensions_probseg.tsv")}
def tissue():
    """eroded masks of the template, made once"""
    import nibabel as nib; from scipy.ndimage import binary_erosion
    out = {}
    for k, n in (("WM", 3), ("CSF", 1)):
        p = TMP / f"{k}.nii.gz"
        if not p.exists(): f = fmri2.fetch(TF + f"res-01_label-{k}_probseg.nii.gz", TMP / f"{k}_prob.nii.gz"); m = nib.load(f); nib.save(nib.Nifti1Image(binary_erosion(m.get_fdata() > .95, iterations=n).astype(np.float32), m.affine), p)
        out[k] = str(p)
    return out
def one(j):
    import ants, nibabel as nib, pandas as pd; from nilearn import image as nimg; from nilearn.maskers import NiftiMapsMasker
    t0 = time.time(); out = OUT / f"{j['run']}.npz"
    if out.exists(): return json.dumps(dict(run=j["run"], skipped=True))
    W = tempfile.mkdtemp(dir=TMP); os.environ["TMPDIR"] = W; tempfile.tempdir = W; os.environ["ANTS_RANDOM_SEED"] = "1"
    try:
        loc = lambda p: fmri2.RAW / p.split("/")[-1]; meta = json.loads(loc(j["bold"] + ".json").read_text()); tr = float(meta["RepetitionTime"]); mc, P = fmri2.realign(nib.load(loc(j["bold"] + ".nii.gz")), tr, [float(v) for v in meta["SliceTiming"]], W)
        tf = fmri2.atlas(); epi = nib.load(mc); nt = epi.shape[3]; X = epi.get_fdata(dtype=np.float32); nib.save(nib.Nifti1Image(X.mean(3), epi.affine), f"{W}/mean.nii.gz"); mean = ants.image_read(f"{W}/mean.nii.gz"); assert (fmri2.XFM / j["sub"] / "done").exists()
        t1, inv = fmri2.person_t1(j["sub"], loc(j["t1"]), None); g = ants.registration(fixed=t1, moving=ants.n4_bias_field_correction(mean), type_of_transform="Rigid", aff_metric="mattes"); kw = dict(fixed=mean, transformlist=g["invtransforms"] + inv, whichtoinvert=[True, True, False]); m4 = nib.load(tf["difumo"]); maps = []
        for q in range(m4.shape[3]): nib.save(nimg.index_img(m4, q), f"{W}/map.nii.gz"); maps.append(ants.apply_transforms(moving=ants.image_read(f"{W}/map.nii.gz"), interpolator="linear", **kw).numpy())
        bm = ants.apply_transforms(moving=ants.image_read(tf["mask"]), interpolator="nearestNeighbor", **kw).numpy() > .5; T = {k: ants.apply_transforms(moving=ants.image_read(p), interpolator="linear", **kw).numpy() > .9 for k, p in tissue().items()}
        pol = np.stack([np.linspace(-1, 1, nt) ** p for p in range(5)], 1); Q = np.linalg.qr(pol)[0]; comp, info = [], {}
        for k, m in T.items(): x = X[m & bm].T.astype(float); x = x - Q @ (Q.T @ x); x = x[:, x.std(0) > 1e-6]; x = x / x.std(0); u, s, _ = np.linalg.svd(x, full_matrices=False); comp.append(u[:, :5]); info[k] = (int(x.shape[1]), round(float((s[:5] ** 2).sum() / (s ** 2).sum()), 3))
        mot = np.c_[P, np.vstack([np.zeros((1, 6)), np.diff(P, axis=0)])]; sm = nimg.smooth_img(epi, 3.0); names = [str(n) for n in pd.read_csv(tf["labels"], sep="\t")["Difumo_names"]] + ["global signal raw", "global signal clean"]; V = sm.get_fdata(dtype=np.float32)[bm].T; R = {}
        for tag, extra in (("plain", np.zeros((nt, 0))), ("roi", np.hstack(comp))):
            C = np.c_[mot, extra, pol]; y = NiftiMapsMasker(maps_img=nib.Nifti1Image(np.stack(maps, 3).astype(np.float32), epi.affine), mask_img=nib.Nifti1Image(bm.astype(np.uint8), epi.affine), standardize=False, detrend=False).fit_transform(sm, confounds=np.c_[mot, extra, pol[:, 1:]]); R[tag] = np.c_[y - y.mean(0), V.mean(1), (V - C @ np.linalg.lstsq(C, V, rcond=None)[0]).mean(1)].astype(np.float32)
        OUT.mkdir(parents=True, exist_ok=True); np.savez_compressed(f"{out}.part.npz", **R, roi_names=np.array(names), comps=np.hstack(comp).astype(np.float32), motion=P, tr=tr, masks=json.dumps(info)); os.replace(f"{out}.part.npz", out); old = np.load(f"/data/fmri2/rest/{j['run']}.npz"); low = [str(n).lower().replace("'", "’") for n in old["roi_names"]]; ol = [low.index(n.lower().replace("'", "’")) for n in names[:64]] + [low.index("global signal clean")]
        a, b = R["plain"][:, list(range(64)) + [65]], old["roi"][:, ol]; r = [np.corrcoef(a[:, q], b[:, q])[0, 1] for q in range(65)]; return json.dumps(dict(run=j["run"], masks=info, same_as_before=round(float(np.median(r)), 5), worst=round(float(np.min(r)), 4), r_with_components=round(float(np.median([np.corrcoef(R["roi"][:, q], R["plain"][:, q])[0, 1] for q in range(64)])), 3), s=round(time.time() - t0)))
    except Exception as e: import traceback; return json.dumps(dict(run=j["run"], error=repr(e)[:300], tb=traceback.format_exc()[-600:]))
    finally: tempfile.tempdir = None; shutil.rmtree(W, ignore_errors=True)
if __name__ == "__main__":
    import multiprocessing as mp
    TMP.mkdir(parents=True, exist_ok=True); used = {f"sub-{n[3:5]}-run{int(n[-2:])}" for n in json.loads(Path("/data/folds2/c3_folds.json").read_text())["runs"]}; only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else used; J = [j for j in fmri2.jobs("rest") if j["run"] in used & only]; print(len(J), "runs", tissue(), flush=True)
    with mp.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=4) as pool:
        for i, l in enumerate(pool.imap_unordered(one, J), 1): print(f"{i}/{len(J)}", l, flush=True)
    print("COMPCOR_DONE")
