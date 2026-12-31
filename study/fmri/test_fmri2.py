"""Does the pipeline do what it says? One real run, no EEG.   1 slice timing on a known wave   2 a head moved by a known amount   3 old against new"""
import os, sys, json, tempfile; sys.path.insert(0, "/data/code/fmri"); import numpy as np, nibabel as nib
from scipy.ndimage import affine_transform
from fmri2 import *
W = tempfile.mkdtemp(dir="/data"); b = "/data/raw/sub-01_task-rest_run-1_bold"; img = nib.load(b + ".nii.gz"); meta = json.load(open(b + ".json")); tr = float(meta["RepetitionTime"]); st = np.array(meta["SliceTiming"], float); print("shape", img.shape, "TR", tr, "slice times", np.round(st, 3).tolist())
base = img.dataobj[..., 100].astype(np.float32); nt = 120; t = np.arange(nt) * tr; f0 = 1 / 23.; wave = np.sin(2 * np.pi * f0 * (t[None] + st[:, None])); X = base[..., None] * (1 + .05 * wave[None, None]); w1 = os.path.join(W, "a"); os.mkdir(w1); mc, P = realign(nib.Nifti1Image(X.astype(np.float32), img.affine), tr, st, w1)
Z = nib.load(w1 + "/tshift.nii").get_fdata(); ref = np.sin(2 * np.pi * f0 * (t + tr / 2)); mask = base > np.percentile(base, 75); err = []
for z in range(base.shape[2]):
    if mask[:, :, z].sum() > 20: s = (Z[:, :, z][mask[:, :, z]] / base[:, :, z][mask[:, :, z]][:, None] - 1).mean(0) / .05; err.append([np.abs(s - ref)[5:-5].max(), np.abs(wave[z] - ref)[5:-5].max()])
print("1 slice timing: largest error against mid-TR after correction %.3f, before %.3f" % tuple(np.max(err, 0))); print("  motion found in a still head, mm/deg:", np.abs(P).max(0).round(3))
vox = np.array(img.header.get_zooms()[:3]); Y = np.repeat(base[..., None], 40, 3); mv = [(0, 0, 0)] * 10 + [(2, 0, 0)] * 10 + [(0, 2, 0)] * 10 + [(0, 0, 2)] * 10
for k, m in enumerate(mv): Y[..., k] = affine_transform(base, np.eye(3), offset=-np.array(m) / vox, order=3)
w2 = os.path.join(W, "b"); os.mkdir(w2); _, P = realign(nib.Nifti1Image(Y, img.affine), tr, np.full(img.shape[2], tr / 2), w2); print("2 head moved 2 mm along x, y, z; columns roll pitch yaw dS dL dP"); [print("  ", n, (P[a:a + 10].mean(0) - P[:10].mean(0)).round(2).tolist()) for n, a in (("x", 10), ("y", 20), ("z", 30))]; print("   FD at the first jump %.2f mm" % fd_power(P)[10])
shutil.rmtree(W)
