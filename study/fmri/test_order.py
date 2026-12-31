"""Which order of the three transforms puts the template brain onto a person's EPI?  fMRI and anatomy only.   python test_order.py SET RUN ...
A point moved by hand through EPI -> T1 -> template settles it; the brain-mask overlap shows how much it matters."""
import os, sys, tempfile, json; os.environ["ANTS_RANDOM_SEED"] = "1"; sys.path.insert(0, "/data/code/fmri")
import numpy as np, ants, nibabel as nib, pandas as pd
from fmri2 import *
W = tempfile.mkdtemp(dir="/data"); tf = atlas(); tpl = ants.image_read(tf["t1"]); tm = ants.image_read(tf["mask"]); dif = nib.load(tf["difumo"]); J = {j["run"]: j for j in jobs(sys.argv[1])}
pick = [59, 44, 57, 53, 24, 46]; names = [str(n) for n in pd.read_csv(tf["labels"], sep="\t")["Difumo_names"]]
for run in sys.argv[2:]:
    j = J[run]; b = RAW / ((j["bold"] + ".nii.gz").split("/")[-1] if j["bold"].startswith("ds003768") else j["bold"] + ".nii.gz"); im = nib.load(fetch(f"{S3}/{j['bold']}.nii.gz", b)); m = im.dataobj[..., 5:60].astype(np.float32).mean(3); nib.save(nib.Nifti1Image(m, im.affine), f"{W}/m.nii.gz"); epi = ants.image_read(f"{W}/m.nii.gz")
    t1, inv = person_t1(j["sub"], fetch(f"{S3}/{j['t1']}", RAW / (j["t1"].split("/")[-1] if j["t1"].startswith("ds003768") else j["t1"])), tpl); g = ants.registration(fixed=t1, moving=ants.n4_bias_field_correction(epi), type_of_transform="Rigid", aff_metric="mattes"); r = g["invtransforms"]
    P = ants.read_transform(g["fwdtransforms"][0]).parameters; cand = {"as in the code": (inv + r, [True, False, True]), "EPI-T1 first": (r + inv, [True, True, False])}
    # truth, one point at a time: EPI point -> T1 by the rigid inverse -> template by the person's inverse (each call uses one registration only)
    pts = pd.DataFrame(np.array([[0, 0, 0], [30, 20, 30], [-30, -40, 20], [20, -60, 10]], float) + np.array(ants.get_center_of_mass(epi)), columns=list("xyz")); a = ants.apply_transforms_to_points(3, pts, r, whichtoinvert=[True]); truth = ants.apply_transforms_to_points(3, a, inv, whichtoinvert=[True, False])
    em = ants.get_mask(ants.n4_bias_field_correction(epi)).numpy() > .5; tm_t1 = ants.apply_transforms(fixed=t1, moving=tm, transformlist=inv, whichtoinvert=[True, False], interpolator="nearestNeighbor"); ref = ants.apply_transforms(fixed=epi, moving=tm_t1, transformlist=r, whichtoinvert=[True], interpolator="nearestNeighbor").numpy() > .5; print(run, "rigid shift EPI-T1 mm", np.round(P[-3:], 1).tolist()); mp = {}
    for n, (tl, wi) in cand.items():
        q = ants.apply_transforms_to_points(3, pts, tl, whichtoinvert=wi); k = ants.apply_transforms(fixed=epi, moving=tm, transformlist=tl, whichtoinvert=wi, interpolator="nearestNeighbor").numpy() > .5; d = lambda a, b: 2 * (a & b).sum() / (a.sum() + b.sum()); mp[n] = []
        for i in pick: nib.save(nib.Nifti1Image(dif.dataobj[..., i].astype(np.float32), dif.affine), f"{W}/r.nii.gz"); mp[n].append(ants.apply_transforms(fixed=epi, moving=ants.image_read(f"{W}/r.nii.gz"), transformlist=tl, whichtoinvert=wi, interpolator="linear").numpy())
        print(f"   {n:16s} distance from the hand-made path, mm: {np.sqrt(((q[list('xyz')].values - truth[list('xyz')].values) ** 2).sum(1)).round(1).tolist()} | brain mask overlap with the two-step mask {d(k, ref):.3f}, with the EPI's own bright voxels {d(k, em):.3f}")
    A, B = mp.values(); vox = np.array(epi.spacing); cm = lambda x: np.array([(np.arange(s) * x.sum(tuple(t for t in range(3) if t != a))).sum() / x.sum() for a, s in enumerate(x.shape)]); print("   region centres moved by, mm:", {names[i][:22]: round(float(np.linalg.norm((cm(a) - cm(b)) * vox)), 1) for i, a, b in zip(pick, A, B)}, "| map correlation", [round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 2) for a, b in zip(A, B)], flush=True)
shutil.rmtree(W)
