"""Is a person's anatomy mirrored left to right against the fMRI?  In ds000116 it is for one person (sub-15), and nothing in the pipeline stops there: a mirrored
brain still fits its outline. Test: the mean fMRI image is matched rigidly to the T1 and to the T1 mirrored by hand, with the same two steps as ucl.steady,
and the mutual information of the two images inside the brain is compared. The folds of the two halves differ, so the right side wins. MRI alone.
    python check_sides.py PROCS [IDS]        reads UCL_SRC and UCL_OUT/qc; needs the atlas and transforms of ../fmri/fmri2.py under /data"""
import json, os, sys
os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "3"); os.environ.setdefault("ANTS_RANDOM_SEED", "1")
import glob, numpy as np, ucl
def information(a, b, m, n=48):
    """mutual information of two images inside a mask, in bits: each image cut into n grey levels with equally many voxels"""
    q = [np.clip(np.searchsorted(np.quantile(v[m], np.linspace(0, 1, n + 1)[1:-1]), v[m]), 0, n - 1) for v in (a, b)]; h = np.histogram2d(*q, bins=n, range=[[-.5, n - .5]] * 2)[0]; p = h / h.sum(); e = p.sum(1, keepdims=True) @ p.sum(0, keepdims=True); k = p > 0; return float((p[k] * np.log2(p[k] / e[k])).sum())
def one(i):
    import ants, nibabel as nib, tempfile, fmri2 as f
    W = tempfile.mkdtemp(); d = ucl.SRC / "fMRI" / i; t = nib.as_closest_canonical(nib.load(glob.glob(f"{d}/*fl3D*.nii.gz")[0])); t1_p = glob.glob(f"{d}/*fl3D*.nii.gz")[0]
    A = f.atlas(); t1, inv = f.person_t1(f"sub-{i}", t1_p, ants.image_read(A["t1"])); brain = ants.apply_transforms(fixed=t1, moving=ants.image_read(A["mask"]), transformlist=inv, whichtoinvert=[True, False], interpolator="nearestNeighbor")
    aff = nib.load(glob.glob(f"{d}/*mepi_rest*.nii.gz")[0]).affine.copy(); aff[:3, 2] *= 4 / 3; nib.save(nib.Nifti1Image(np.load(ucl.OUT / f"qc/sub-{i}_run-1.npz")["mean"].astype(np.float32), aff), W + "/mean.nii.gz"); mean = ants.n4_bias_field_correction(ants.image_read(W + "/mean.nii.gz")); ants.image_write(t1, W + "/t1.nii.gz"); ants.image_write(brain, W + "/brain.nii.gz"); o = {}
    for side in ("as it is", "mirrored"):
        im = []
        for n in ("t1", "brain"):
            z = nib.as_closest_canonical(nib.load(f"{W}/{n}.nii.gz")); x = np.asarray(z.dataobj); nib.save(nib.Nifti1Image((x if side == "as it is" else x[::-1]).astype(np.float32), z.affine), W + "/now.nii.gz"); im.append(ants.image_read(W + "/now.nii.gz"))
        T, B = im; reg = ucl.steady(ants.registration, B)(fixed=T, moving=mean, type_of_transform="Rigid"); w = ants.apply_transforms(fixed=T, moving=mean, transformlist=reg["fwdtransforms"]); m = B.numpy() > .5; o[side] = round(information(T.numpy(), w.numpy(), m), 4)
    return json.dumps({"id": i, **o, "difference": round(o["as it is"] - o["mirrored"], 4)})
if __name__ == "__main__":
    import multiprocessing as mp
    R = []
    with mp.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=1) as p:
        for l in p.imap(one, sys.argv[2].split(",") if len(sys.argv) > 2 else ucl.IDS): print(l, flush=True); R.append(json.loads(l))
    d = [r["difference"] for r in R]; print(len(R), "people; mirrored anatomy fits better in", sum(v <= 0 for v in d), "| difference in bits, lowest", min(d), "median", round(float(np.median(d)), 4), "highest", max(d))
