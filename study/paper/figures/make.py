"""Figures of the paper, drawn from the small files in jne/results.

    python make.py RESULTS OUT [overview newpeople features body heart gaps response]        writes OUT/fig_*.pdf and .png

Colours: blue is CABLE, orange heart rate, grey everything else. A dot is a participant or a mean, a bar a 95% t interval over participants."""
import json, sys
from pathlib import Path
import matplotlib as mpl
import numpy as np
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import t as tdist

RES, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, INK, SOFT, GREY, PALE, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#8a8a8a", "#cfcfcf", "#e9e9e9"
K = 1.2                                                                                 # lettering: 8 pt or more when the figure is printed 15 cm wide
for q in Path("/usr/share/fonts/truetype").glob("liberation*/LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(q))
mpl.rcParams.update({"font.family": "Liberation Sans", "font.size": 8 * K, "axes.titlesize": 8.5 * K, "axes.labelsize": 8 * K, "xtick.labelsize": 7.5 * K, "ytick.labelsize": 7.5 * K,
                     "axes.edgecolor": SOFT, "axes.linewidth": .6, "xtick.color": SOFT, "ytick.color": SOFT, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": .6, "ytick.major.width": .6, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.dpi": 300, "legend.frameon": False, "legend.fontsize": 7.5 * K})


# helpers
SIG = ["cuneus", "Heschl's gyrus", "middle frontal gyrus", "precuneus", "putamen", "thalamus", "global signal"]
def load(name): return json.loads((RES / f"{name}.json").read_text())
def ci(v): v = np.asarray(v, float); return tdist.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
def num(x, d=2, sign=False): return f"{x:{'+' if sign else ''}.{d}f}".replace("-", "\u2212")
def tag(ax, s, x=-.02, y=1.06): ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=9 * K, ha="right", va="bottom")
def title(ax, s): ax.set_title(s, loc="left", pad=6)
def bar(ax, x, y, col, h=None, lo=None, hi=None, size=34, marker="o", face=None, vertical=False, z=3, lw=1.8):
    """a mean with its interval: h half width, or lo and hi"""
    lo, hi = (x - h, x + h) if h is not None else (lo, hi)
    a, b = ([y, y], [lo, hi]) if vertical else ([lo, hi], [y, y])
    ax.plot(a, b, color=col, lw=lw, solid_capstyle="butt", zorder=z)
    p = (y, x) if vertical else (x, y)
    ax.scatter(*p, s=size, color=face or col, edgecolor=col if face else "white", lw=1.1 if face else .7, marker=marker, zorder=z + 1)
def rows(ax, labels, ys):
    ax.set_yticks(ys, labels); ax.tick_params(axis="y", length=0, labelcolor=INK); ax.spines["left"].set_visible(False)
def save(f, name):
    f.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=.03); f.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=.05, dpi=220); b = f.get_tightbbox(); plt.close(f); print("drew", name, f"{b.width:.2f} x {b.height:.2f} in")


# the recordings, the alignment, the features, one prediction, the model and the design of the exchange; every trace is real (export_overview.py, export_alignment.py)
def overview():
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import FancyBboxPatch, Rectangle
    from scipy.signal import butter, sosfiltfilt
    D, A = load("overview"), load("overview_alignment"); DIV = LinearSegmentedColormap.from_list("d", ["#0b3f86", BLUE, "#f3f3f3", ORANGE, "#99380a"])
    f = plt.figure(figsize=(6.5, 7.6)); g = f.add_gridspec(3, 1, height_ratios=[2.3, 1.75, 1.6], hspace=.76); top = g[0].subgridspec(1, 3, width_ratios=[.98, 1.05, .9], wspace=.75)
    ax = f.add_subplot(top[0]); E = np.array(D["eeg"]); t = -24 + np.arange(E.shape[1]) * D["step"]; e = np.array(D["ecg"]); te = -24 + np.arange(len(e)) * D["step"]
    for i, (c, x) in enumerate(zip(D["channels"], E)): ax.plot(t, x / 75 - i, color=INK, lw=.35); ax.text(-24.6, -i, c, ha="right", va="center", fontsize=7.5 * K)
    e = sosfiltfilt(butter(2, [5, 20], "bandpass", fs=1 / D["step"], output="sos"), e); ax.plot(te, .5 * e / np.percentile(np.abs(e), 99.7) - 4.55, color=ORANGE, lw=.45); ax.text(-24.6, -4.55, "ECG", ha="right", va="center", fontsize=7.5 * K)
    ax.vlines(D["beats"], -5.5, -5.2, color=ORANGE, lw=1.1); ax.text(-24.6, -5.35, "beats", ha="right", va="center", fontsize=7.5 * K)
    ax.add_patch(Rectangle((0, -5.7), 2.1, 6.4, fc=BLUE, alpha=.18, lw=0)); ax.text(1.2, -2.5, "one fMRI volume", rotation=90, ha="center", va="center", fontsize=7 * K)
    ax.set_xlim(-24, 2.2); ax.set_ylim(-5.8, .8); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xticks([-24, -16, -8, 0]); ax.set_xlabel("time relative to the volume (s)"); title(ax, "Recordings"); tag(ax, "a", -.1, 1.02)
    m = top[1].subgridspec(2, 2, hspace=.1, wspace=.1)
    for i, q in enumerate(A["recordings"]):
        for j, w in enumerate(("before", "after")):
            ax = f.add_subplot(m[i, j]); im = ax.imshow(np.array(q[w]), cmap=DIV, vmin=-1.5, vmax=1.5, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); [z.set_visible(False) for z in ax.spines.values()]
            if i == 0: ax.set_title(("recorded", "whitened")[j], fontsize=7.5 * K, pad=3)
            if j == 0: ax.set_ylabel(("development", "UCL")[i], fontsize=7.5 * K, labelpad=4)
            if i == 0 and j == 0: ax.text(-.3, 1.3, "(b)", transform=ax.transAxes, fontsize=9 * K, ha="right", va="bottom"); ax.text(0, 1.3, "Whitening", transform=ax.transAxes, fontsize=8.5 * K, va="bottom")
            if i == 1 and j == 1: cx = ax.inset_axes([1.07, .1, .08, .8]); cb = f.colorbar(im, cax=cx); cb.outline.set_visible(False); cb.set_ticks([-1, 0, 1], labels=["\u22121", "0", "1"]); cx.tick_params(length=1.5, labelsize=7 * K, pad=1.5)
    ax.text(-.05, -.09, "covariance of 26 channels,\n10 to 13 Hz", transform=ax.transAxes, fontsize=8 * K, ha="center", va="top")
    m = top[2].subgridspec(2, 1, height_ratios=[2.6, 1], hspace=.16); ax = f.add_subplot(m[0]); G = np.array(D["maps"]).T
    im = ax.imshow(G, origin="lower", aspect="auto", cmap=DIV, vmin=-3, vmax=3, extent=(-24, 0, 1, 45), interpolation="nearest"); ax.set_yticks([10, 20, 30, 40]); ax.set_ylabel("frequency (Hz)"); ax.set_xticks([]); title(ax, "Features"); tag(ax, "c", -.26, 1.03)
    for q in ax.spines.values(): q.set_visible(False)
    cx = ax.inset_axes([1.03, .06, .045, .88]); cb = f.colorbar(im, cax=cx); cb.outline.set_visible(False); cb.set_ticks([-3, 0, 3], labels=["\u22123", "0", "3"]); cx.tick_params(length=1.5, labelsize=7 * K, pad=1.5); cx.set_title("SD", fontsize=7 * K, pad=3)
    ax = f.add_subplot(m[1]); ax.plot(-24 + .8 * np.arange(1, 31), D["heart_rate"], color=ORANGE, lw=1.6); ax.set_xlim(-24, 0); ax.set_xticks([-24, -16, -8, 0]); ax.set_xlabel("time relative to the volume (s)"); ax.set_ylabel("beats\n/min"); ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3, integer=True))
    ax = f.add_subplot(g[1]); Y, P, r, r2 = np.array(D["measured"]), np.array(D["predicted_eeg"]), D["r_eeg"], D["r"]; x = (np.arange(len(Y)) + 12) * D["tr"] / 60; weak = int(np.argmin(r))
    for i, (j, n) in enumerate(((6, "global signal"), (0, "cuneus"), (weak, SIG[weak]))):
        o = -5.2 * i; ax.plot(x, Y[:, j] + o, color=INK, lw=.8, label="measured" if i == 0 else None); ax.plot(x, P[:, j] * 1.0 + o, color=BLUE, lw=1.8, label="predicted from the EEG" if i == 0 else None); ax.text(-.012, o, f"{n}\nr = {num(r[j])} ({num(r2[j])})", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.8 * K)
    ax.set_xlim(x[0], x[-1]); ax.set_ylim(-13.6, 3.6); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(5)); ax.xaxis.set_major_formatter("{x:.0f}"); ax.set_xlabel("time in the scan (min)"); title(ax, "One scan of a held-out participant"); tag(ax, "d", -.125, 1.02); ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, borderpad=0, handlelength=1.6, columnspacing=1.2)
    low = g[2].subgridspec(1, 2, width_ratios=[1, 1.5], wspace=.62); ax = f.add_subplot(low[0]); ax.set_xlim(-.01, 1.01); ax.set_ylim(-.06, 1.01); ax.axis("off"); q = ax.get_position(); ax.set_position([q.x0, q.y0, q.width, q.height * 1.16]); ax.text(0, 1.3 / 1.16, "Linear model", transform=ax.transAxes, fontsize=8.5 * K, va="bottom"); ax.text(-.1, 1.3 / 1.16, "(e)", transform=ax.transAxes, fontsize=9 * K, ha="right", va="bottom")
    def box(x, y, w, h, lines, fc, dash=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.03", fc="white" if dash else fc, ec=ORANGE if dash else "none", lw=1.1, ls=(0, (3, 2)) if dash else "-"))
        for i, (txt, c, z) in enumerate(lines): ax.text(x + w / 2, y + h - .095 - .125 * i, txt, ha="center", va="center", fontsize=z * K, color=c)
    arrow = lambda x0, y0, x1, y1: ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=SOFT, lw=1, shrinkA=0, shrinkB=0, mutation_scale=8), annotation_clip=False)
    box(0, .7, .47, .3, [("EEG", INK, 8), ("800 numbers", SOFT, 7)], "#f3f3f3"); box(.53, .7, .47, .3, [("heart rate", INK, 8), ("second input", SOFT, 7)], "#f3f3f3", dash=True)
    arrow(.235, .685, .235, .535); arrow(.765, .685, .765, .535)
    box(0, .22, 1, .3, [("one set of weights", INK, 8), ("fitted on other participants", SOFT, 7)], "#e3eefc")
    arrow(.5, .205, .5, .075); ax.text(.5, .01, "seven fMRI signals", fontsize=8 * K, ha="center", va="center"); ax.text(.5, -.13, "CABLE averages 12 such models", fontsize=7 * K, ha="center", va="center", color=SOFT)
    ax = f.add_subplot(low[1]); cols = ["linear", "MEL\nnetwork", "SIREN", "SPaRC-\nNet", "Un-\nEBOLT", "Neuro-\nBOLT"]; ins = [("EEG voltages", (2, 3, 4, 5)), ("Morlet energies", (0, 1)), ("aligned features\nwithout whitening", (0, 1, 2, 3)), ("aligned features", (0, 1, 2, 3))]      # (f) which model was trained on which input
    px = [0, 1.12, 2.3, 3.4, 4.5, 5.6]
    for y, (n, have) in enumerate(ins):
        for x_ in range(6): ax.scatter(px[x_], -y, s=52 if x_ in have else 9, color=(BLUE if x_ == 0 else GREY) if x_ in have else PALE, lw=0, zorder=3)
    ax.set_xticks(px, cols); ax.xaxis.tick_top(); ax.tick_params(length=0, labelcolor=INK, pad=2); ax.tick_params(axis="x", labelsize=7 * K); ax.set_yticks([-y for y in range(4)], [n for n, _ in ins]); ax.set_xlim(-.5, 6.1); ax.set_ylim(-3.5, .5); [z.set_visible(False) for z in ax.spines.values()]; ax.text(-.33, 1.3, "Inputs exchanged between models", transform=ax.transAxes, fontsize=8.5 * K, va="bottom"); ax.text(-.36, 1.3, "(f)", transform=ax.transAxes, fontsize=9 * K, ha="right", va="bottom")
    save(f, "fig_overview")


# pairs of models: one value per person for every test (results/people.json)
FOUR = ["ds003768", "natview", "ds000116", "neurobolt"]; NETS = [("siren", "SIREN"), ("mel", "MEL network"), ("sparcnet", "SPaRCNet"), ("unebolt", "UnEBOLT")]; SITES = ["ucl_new", "ds000116_new"]
SHORT = dict(neurobolt="Development", ds003768="Penn State", natview="NATVIEW", ds000116="Oddball", ucl="UCL", ucl_new="UCL", ds000116_new="Oddball")
def stack(T, tests, k): return np.concatenate([np.asarray(T[t][k], float) for t in tests]) if all(k in T[t] for t in tests) else None
def zero(ax, x=0, vertical=True): (ax.axvline if vertical else ax.axhline)(x, color=SOFT, lw=.7, zorder=0)
def grid(ax, axis="x"): (ax.xaxis if axis == "x" else ax.yaxis).grid(True, color=GRID, lw=.6); ax.set_axisbelow(True)
def ticks(ax, v, d=1, axis="x"): (ax.set_xticks if axis == "x" else ax.set_yticks)(v, [num(x, d) if x else "0" for x in v])
def mark(c, m="o", face=None, ms=5.5): return plt.Line2D([], [], color="white" if face is None else c, marker=m, mfc=face or c, mec=c if face else "white", mew=1.2 if face else .6, ms=ms, lw=0)
def forest(ax, R, refs, colour, xlim, tk, d=1, first=True, size=20):
    """R: {name: one difference per person}; size=None: a short upright line for the mean, so that a narrow interval stays visible"""
    for y, (k, _) in enumerate(refs):
        v = R.get(k)
        if v is None: ax.text(.03 * (xlim[1] - xlim[0]), -y, "not run", fontsize=7 * K, color=SOFT, va="center"); continue
        if size: bar(ax, v.mean(), -y, colour(k), ci(v), size=size); continue
        ax.plot([v.mean() - ci(v), v.mean() + ci(v)], [-y, -y], color=colour(k), lw=1.6, solid_capstyle="butt", zorder=3); ax.plot([v.mean()] * 2, [-y - .3, -y + .3], color=colour(k), lw=2.2, solid_capstyle="butt", zorder=4)
    if size: zero(ax)
    else: ax.axvline(0, color=INK, lw=.8, zorder=1)
    rows(ax, [b for _, b in refs] if first else [""] * len(refs), [-y for y in range(len(refs))]); ax.set_ylim(-len(refs) + .45, .55); ax.set_xlim(xlim); ticks(ax, tk, d); grid(ax)


# accuracy in held-out participants
MK = {"ds003768": ("o", "white"), "natview": ("+", BLUE), "ds000116": ("x", BLUE), "neurobolt": ("o", BLUE)}
def dots(ax, x, y, k, s=16, lab=None): m, face = MK[k]; ax.scatter(x, y, s=s, marker=m, color=face if m == "o" else BLUE, edgecolor=None if m in "+x" else "white" if face == BLUE else BLUE, lw=1 if m in "+x" or face == "white" else .4, zorder=3, label=lab)
def newpeople():
    P = load("people"); T = P["tests"]; f = plt.figure(figsize=(6.5, 6.2)); g = f.add_gridspec(2, 1, height_ratios=[1, .95], hspace=.55, left=.2, right=.785); up = g[0].subgridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=.14)
    ax = f.add_subplot(up[0]); ys = [0, -1, -2, -3, -4.7, -5.7]; tests = [(k, f"{SHORT[k]} ({len(T[k]['cable'])})") for k in FOUR + SITES]
    for y, (k, _) in zip(ys, tests):
        v = {a: np.mean(b) for a, b in T[k].items()}; nets = [v[a] for a in ("siren", "mel", "sparcnet", "unebolt", "neurobolt") if a in v]; ax.plot([0, .5], [y, y], color=GRID, lw=.8, zorder=0)
        ax.scatter(nets, [y + .13] * len(nets), s=20, color="none", edgecolor=GREY, lw=1.1, zorder=3); ax.scatter(v["curve"], y - .17, s=26, color=ORANGE, marker="D", edgecolor="white", lw=.7, zorder=4); ax.scatter(v["cable"], y, s=44, color=BLUE, edgecolor="white", lw=.9, zorder=5)
    rows(ax, [n for _, n in tests], ys); ax.set_ylim(-6.3, .6); ax.set_xlim(.08, .47); ticks(ax, [.1, .2, .3, .4]); ax.set_xlabel("r"); title(ax, "Mean accuracy"); tag(ax, "a", x=-.62)
    ax.text(.083, -3.85, "new sites", ha="left", va="center", fontsize=7.5 * K, color=SOFT); ax.legend([mark(BLUE, ms=6.5), mark(GREY, face="none", ms=5), mark(ORANGE, "D", ms=5)], ["CABLE", "networks", "heart rate"], loc="upper left", bbox_to_anchor=(-.74, -.245), ncol=3, handletextpad=0, columnspacing=.6, borderpad=0)
    for t in FOUR + SITES: T[t]["best"] = max((T[t][k] for k in ("siren", "mel", "sparcnet", "unebolt", "neurobolt") if k in T[t]), key=np.mean)      # the network with the highest mean in the data set or at the site
    refs = [("best", "Best network"), ("one", "Single linear model")] + NETS + [("ensemble", "Network ensemble"), ("ridge", "MEL ridge"), ("loud", "Mean EEG power"), ("curve", "Heart-rate baseline")]
    for c, (tt, name) in enumerate(((FOUR, "Four sets (93)"), (SITES, "New sites (33)"))):
        ax = f.add_subplot(up[c + 1]); forest(ax, {k: stack(T, tt, "cable") - v for k, _ in refs if (v := stack(T, tt, k)) is not None}, refs, lambda k: ORANGE if k == "curve" else BLUE, *(((-.012, .12), [0, .05, .1], 2) if c == 0 else ((-.112, .112), [-.1, 0, .1], 1)), first=False, size=None); title(ax, name)
        if c == 0: tag(ax, "b", x=-.04); ax.set_xlabel("CABLE minus the other model\n(difference in r)", x=1.05)
        if c == 1: ax.yaxis.tick_right(); ax.set_yticks([-y for y in range(len(refs))], [b for _, b in refs]); ax.tick_params(axis="y", length=0, labelcolor=INK)
    lo = g[1].subgridspec(1, 2, wspace=.42); ax = f.add_subplot(lo[0]); m = [-.06, .75]; ax.plot(m, m, color=SOFT, lw=.7, zorder=1)
    for k in FOUR: dots(ax, T[k][P["best"][k]], T[k]["cable"], k)
    ax.set_xlim(m); ax.set_ylim(m); ax.set_box_aspect(1); ax.set_xlabel("r of the best network\nof the data set"); ax.set_ylabel("r of CABLE"); title(ax, "Every participant (93)"); tag(ax, "c", x=-.24)
    ax = f.add_subplot(lo[1]); m = [0, .72]; ax.plot(m, m, color=SOFT, lw=.7, zorder=1)
    for k in FOUR: D = load(f"regions64_{k}"); dots(ax, np.array(D["r"]["UnEBOLT"])[:, :64].mean(0), np.array(D["r"]["CABLE"])[:, :64].mean(0), k, s=13)
    ax.set_xlim(m); ax.set_ylim(m); ax.set_box_aspect(1); ax.set_xlabel("r of UnEBOLT"); ax.set_ylabel("r of CABLE"); title(ax, "Every region (64)"); tag(ax, "d", x=-.24)
    for a in f.axes[-2:]: ticks(a, [0, .2, .4, .6]); ticks(a, [0, .2, .4, .6], axis="y")
    ax.legend([mark(BLUE, MK[k][0], face=None if MK[k][1] == BLUE else "white", ms=5.5) if MK[k][0] == "o" else plt.Line2D([], [], color=BLUE, marker=MK[k][0], ms=6, mew=1.2, lw=0) for k in FOUR], [SHORT[k] for k in FOUR], loc="center left", bbox_to_anchor=(1.08, .5), handletextpad=.2, borderpad=0, labelspacing=.6)
    save(f, "fig_new_people")


# where the difference comes from: features exchanged, alignment, size, ingredients
def features():
    P = load("people"); T, X, N = P["tests"], P["exchange"], load("numbers"); A, O = load("ablate_both"), load("sizes"); f = plt.figure(figsize=(6.5, 7.7)); g = f.add_gridspec(5, 2, height_ratios=[1, .95, 1, .65, 1], hspace=0, wspace=.78)
    pool = lambda k, w="seven": np.concatenate([np.asarray(X[w][k][s], float) for s in FOUR]) if k in X[w] else None
    ax = f.add_subplot(g[0, 0])                                                                     # (a) four models, three inputs
    for y, (n, own, mid, new) in enumerate((("linear model", "morlet_est", "level_est", "maps_est"), ("MEL network", "morlet_mlp", "level_mlp", "maps_mlp"), ("SIREN", "siren", "siren_level", "siren_m01"), ("SPaRCNet", "sparcnet", "sparcnet_level", "sparcnet_m01"))):
        c = BLUE if y == 0 else GREY; a, m, b = pool(own), pool(mid), pool(new); ax.plot([a.mean(), b.mean()], [-y, -y], color=c, lw=1.6, zorder=2); ax.scatter(a.mean(), -y, s=34, color="white", edgecolor=c, lw=1.3, zorder=3); ax.scatter(b.mean(), -y, s=40, color=c, edgecolor="white", lw=.8, zorder=5)
        if m is not None: ax.scatter(m.mean(), -y, s=28, marker="s", color="white", edgecolor=c, lw=1.3, zorder=4)
    rows(ax, ["linear model", "MEL network", "SIREN", "SPaRCNet"], [0, -1, -2, -3]); ax.set_ylim(-3.6, .6); ax.set_xlim(.295, .356); ticks(ax, [.3, .32, .34], 2); grid(ax); ax.set_xlabel("r (93 participants)"); title(ax, "Input exchanged"); tag(ax, "a", x=-.62)
    ax.legend([mark(GREY, face="white"), mark(GREY, "s", face="white", ms=5), mark(GREY, ms=6)], ["original input", "aligned features without whitening", "aligned features"], loc="upper left", bbox_to_anchor=(-.64, -.27), handletextpad=0, borderpad=0, labelspacing=.25)
    ax = f.add_subplot(g[0, 1]); w = "linear minus one hidden layer on CABLE's features"; L = [("all sets (93)", "exchange/2x2 features/93", f"exchange/{w}/93")] + [(SHORT[s], f"exchange/2x2 features/{s}", f"exchange/{w}/{s}") for s in FOUR] + [("body signals out", "exchange, body out/2x2 features/four sets", f"exchange, body out/{w}/four sets"), ("global signal out", "exchange, regions/2x2 features/93", f"exchange, regions/{w}/93"), ("regional signals", "six/2x2 features/93", "six/linear-maps_mlp/93"), ("three networks", "exchange/three networks, features/93", "exchange/three networks, linear minus network/93")]; at = []      # (b) two effects
    for i, (n, a, b) in enumerate(L):
        y = -i - .4 * ((i > 0) + (i > 4) + (i > 7)); at.append(y)
        for dy, k, c, mk in ((.17, a, BLUE, "o"), (-.17, b, GREY, "s")): q = N[k]; bar(ax, q["mean"], y + dy, c, lo=q["low"], hi=q["high"], size=19, lw=1.5, marker=mk)
    zero(ax); rows(ax, [q[0] for q in L], at); ax.set_ylim(at[-1] - .55, .55); ax.set_xlim(-.014, .076); ticks(ax, [0, .03, .06], 2); grid(ax); ax.set_xlabel("change in r"); title(ax, "Features and model"); tag(ax, "b", x=-.62)
    ax.legend([mark(BLUE, ms=6), mark(GREY, "s", ms=5.5)], ["aligned features minus original input", "linear model minus network"], loc="upper left", bbox_to_anchor=(-.64, -.27), handletextpad=0, borderpad=0, labelspacing=.25)
    ax = f.add_subplot(g[2, 0]); zero(ax, vertical=False)                                                    # (c) whitening by scaling
    for dx, cells, face in ((-.09, ("rawhp", "popwfix", "fixed"), "white"), (.09, ("level", "popw", "own"), BLUE)):
        q = [N[f"grid/{c}-best network/four sets"] for c in cells]; xs = np.arange(3) + dx; ax.plot(xs, [v["mean"] for v in q], color=BLUE, lw=1, zorder=2)
        for x, v in zip(xs, q): bar(ax, v["mean"], x, BLUE, lo=v["low"], hi=v["high"], size=24, face=None if face == BLUE else "white", vertical=True, lw=1.4)
    ax.set_xticks(range(3), ["none", "training\nset", "own\npast"]); ax.tick_params(axis="x", length=0, labelcolor=INK); ax.set_xlim(-.45, 2.45); ax.set_ylim(-.004, .06); ticks(ax, [0, .02, .04], 2, "y"); grid(ax, "y"); ax.set_xlabel("whitening matrices from"); ax.set_ylabel("r minus best network", labelpad=2); title(ax, "Alignment"); tag(ax, "c", x=-.3)
    ax.legend([mark(BLUE, face="white"), mark(BLUE, ms=6)], ["scaled by the training set", "scaled by its own past"], loc="upper left", bbox_to_anchor=(-.02, 1.03), handletextpad=0, borderpad=0, labelspacing=.2, fontsize=7 * K)
    ax = f.add_subplot(g[2, 1]); at, lab = [], []; a = A["base"]                                                    # (d) one ingredient removed
    for y, (n, k) in enumerate((("spectra", "nospec"), ("whitening", "noalign"), ("EEG older than 8 s", "lag8"), ("alertness term", "nostate"), ("22 narrow bands", "bands5"), ("covariances", "nocov"), ("EEG older than 16 s", "lag16"))): d = np.array([A[k][u] - a[u] for u in a]); bar(ax, d.mean(), -y, BLUE, ci(d), size=22); at.append(-y); lab.append(n)
    zero(ax); rows(ax, lab, at); ax.set_xlim(-.062, .008); ax.set_ylim(-6.6, .6); ticks(ax, [-.06, -.03, 0], 2); grid(ax); ax.set_xlabel("change in r (54 participants)"); title(ax, "Ingredients removed"); tag(ax, "d", x=-.62)
    ax = f.add_subplot(g[4, 0]); Q = O["tests"]["54 people, all seven signals"]                                # (e) size, computed inputs
    for inp, face in (("maps", GREY), ("morlet", "white")): V = sorted((v["weights"], v["r"]) for k, v in Q.items() if k.startswith(inp + "_") and "x" in k and not k.endswith("0x0") and isinstance(v, dict) and v.get("weights")); ax.scatter([q[0] for q in V], [q[1] for q in V], s=26, color=face, edgecolor=GREY if face == "white" else "white", lw=1.1 if face == "white" else .7, zorder=3); ax.axhline(Q[f"{inp}_est"]["r"], color=BLUE, lw=1.4, ls="-" if inp == "maps" else (0, (4, 2)), zorder=2)
    ax.set_xscale("log"); ax.set_xlim(1.5e4, 3e7); ax.set_ylim(.325, .425); ticks(ax, [.34, .36, .38, .4], 2, "y"); ax.set_xticks([1e5, 1e6, 1e7], ["$10^5$", "$10^6$", "$10^7$"]); ax.minorticks_off(); ax.set_xlabel("weights of the network"); ax.set_ylabel("r (54 participants)", labelpad=2); grid(ax, "y"); title(ax, "Size, features as input"); tag(ax, "e", x=-.3)
    ax.text(1.8e4, Q["maps_est"]["r"] + .003, "aligned features", fontsize=7.5 * K, va="bottom"); ax.text(1.8e4, Q["morlet_est"]["r"] - .003, "Morlet energies", fontsize=7.5 * K, va="top")
    ax = f.add_subplot(g[4, 1]); ax.set_visible((RES / "size_voltage.json").exists())
    if (RES / "size_voltage.json").exists():                                                                             # (f) size, voltage as the input
        W = load("size_voltage"); ks = sorted(W["r"], key=lambda k: W["weights"][k]); x = [W["weights"][k] for k in ks]
        for s in W["sets"]: y = [np.mean(list(W["r"][k][s].values())) for k in ks]; ax.plot(x, y, color=GREY, lw=1.6, marker="o", ms=6, mec="white", zorder=3); c = np.mean(T[s]["cable"]); ax.plot([1.5e4, 3e7], [c, c], color=BLUE, lw=1.4, zorder=2); ax.text(1.8e4, c + .006, SHORT[s], fontsize=7.5 * K, va="bottom")
        ax.set_xscale("log"); ax.set_xlim(1.5e4, 3e7); ax.set_xticks([1e5, 1e6, 1e7], ["$10^5$", "$10^6$", "$10^7$"]); ax.minorticks_off(); ax.set_ylim(.1, .46); ticks(ax, [.1, .2, .3, .4], 1, "y"); grid(ax, "y"); ax.set_xlabel("weights of SIREN"); ax.set_ylabel("r", labelpad=2); title(ax, "Size, EEG as input"); tag(ax, "f", x=-.3)
    save(f, "fig_features")


# what the prediction shares with the body
def body():
    B, N = load("people")["body2"], load("numbers"); f = plt.figure(figsize=(6.5, 6.75)); g = f.add_gridspec(3, 1, height_ratios=[1, 1, 1.12], hspace=.92); up = g[0].subgridspec(1, 6, wspace=.14)
    for c, k in enumerate(FOUR + SITES):                                                                                  # (a) three ways of scoring
        ax = f.add_subplot(up[c]); st = ("as measured", "body", "body+g7"); zero(ax, vertical=False)
        for m, col, lw, z in [(q[0], GREY, 1, 2) for q in NETS] + [("cable", BLUE, 2, 4)]: v = [np.mean(B[k][s][m]) for s in st]; ax.plot(range(3), v, color=col, lw=lw, marker="o", ms=5 if m == "cable" else 3.6, mec="white", mew=.6, zorder=z)
        ax.scatter(0, np.mean(B[k]["as measured"]["heart"]), s=30, marker="D", color=ORANGE, edgecolor="white", lw=.7, zorder=3)
        ax.set_xlim(-.35, 2.35); ax.set_ylim(-.03, .48); ax.set_xticks(range(3), ["1", "2", "3"]); ticks(ax, [0, .1, .2, .3, .4], 1, "y"); grid(ax, "y"); ax.set_title({"neurobolt": "Develop-\nment"}.get(k, SHORT[k] + ("\n(new site)" if k in SITES else "")), loc="left", pad=5, fontsize=8 * K); ax.tick_params(axis="y", labelleft=c == 0)
        if c == 0: ax.set_ylabel("r"); tag(ax, "a", x=-.5, y=1.1)
        if c == 2: ax.set_xlabel("1: as measured    2: body signals out    3: body and global signal out", x=1.05)
    ax.legend([plt.Line2D([], [], color=c_, lw=w, marker=k_, ms=m_, mec="white") for c_, w, m_, k_ in ((BLUE, 2, 5.5, "o"), (GREY, 1, 4, "o"), (ORANGE, 0, 5, "D"))], ["CABLE", "networks", "trained heart-rate model"], loc="lower right", bbox_to_anchor=(1.02, 1.34), ncol=3, borderpad=0, handlelength=1.6, columnspacing=1.2)
    mid = g[1].subgridspec(1, 3, wspace=.12)
    for c, (k, name) in enumerate((("C3", "Penn State (32)"), ("nat", "NATVIEW (21)"), ("C1a", "Development (22)"))):              # (b) one delay at a time, counted to the middle of the volume (half of 2.1 s later than its start)
        ax = f.add_subplot(mid[c]); zero(ax, vertical=False); zero(ax); D = [load(q) for q in (f"controls/delays_{k}", f"v48/delays_{k}_body", f"v48/delays_{k}_body+g7")]
        x = np.array(D[0]["delay"]) + 1.05; q = (x >= -5.2) & (x <= 21.2); ax.plot(x[q], np.nanmean(np.array(D[0]["heart"], float), 1)[q], color=ORANGE, lw=1.4, ls=(0, (1, 1.2)), zorder=2)
        for d, col, ls in zip(D, (BLUE, BLUE, AQUA), ("-", (0, (3, 1.6)), (0, (5, 1.4, 1, 1.4)))): v = np.array(d["eeg"], float)[q]; m = v.mean(1); h = np.array([ci(z) for z in v]); ax.fill_between(x[q], m - h, m + h, color=col, alpha=.12, lw=0, zorder=1); ax.plot(x[q], m, color=col, lw=1.8, ls=ls, zorder=3)
        ax.set_xlim(-5, 21); ax.set_ylim(-.1, .33); ax.set_xticks([-5, 0, 5, 10, 15, 20], ["\u22125", "0", "5", "10", "15", "20"]); ticks(ax, [-.1, 0, .1, .2, .3], 1, "y"); ax.tick_params(axis="y", labelleft=c == 0); title(ax, name); grid(ax, "y")
        if c == 0: ax.set_ylabel("r, one delay"); tag(ax, "b", x=-.25)
        if c == 1: ax.set_xlabel("time from the EEG or the heartbeats to the volume (s)")
        if c == 2: ax.legend([plt.Line2D([], [], color=c_, lw=w_, ls=l) for c_, l, w_ in ((BLUE, "-", 1.8), (BLUE, (0, (3, 1.6)), 1.8), (AQUA, (0, (5, 1.4, 1, 1.4)), 1.8), (ORANGE, (0, (1, 1.2)), 1.4))], ["EEG, as measured", "EEG, body signals out", "EEG, body and global signal out", "heart rate, as measured"], loc="lower right", bbox_to_anchor=(1.02, 1.16), ncol=2, borderpad=0, handlelength=1.9, columnspacing=1.6, labelspacing=.25)
    lo = g[2].subgridspec(1, 2, wspace=.32, width_ratios=[1.05, 1]); ax = f.add_subplot(lo[0]); w = {s: np.array(N[f"body2/{s}/by signal"]["body+g7"]) for s in FOUR}; n = {s: len(B[s]["body"]["cable"]) for s in FOUR}
    order = [0, 1, 5, 4, 2, 3]                                                                                                      # (c) regions
    for y, i in enumerate(order):
        m = sum(w[s][i] * n[s] for s in FOUR) / sum(n.values()); ax.plot([0, m], [-y, -y], color="#cfe2fa", lw=8, solid_capstyle="butt", zorder=1)
        for s in FOUR: dots(ax, w[s][i], -y, s, s=26)
    zero(ax); rows(ax, [{"middle frontal gyrus": "middle frontal"}.get(SIG[i], SIG[i]) for i in order], [-y for y in range(6)]); ax.set_ylim(-5.6, .6); ax.set_xlim(-.005, .262); ticks(ax, [0, .1, .2]); ax.set_xlabel("r of CABLE"); title(ax, "What is left, by region"); tag(ax, "c", x=-.5)
    ax.legend([mark(BLUE, MK[k][0], face=None if MK[k][1] == BLUE else "white", ms=5.5) if MK[k][0] == "o" else plt.Line2D([], [], color=BLUE, marker=MK[k][0], ms=6, mew=1.2, lw=0) for k in FOUR], [SHORT[k] for k in FOUR], loc="upper left", bbox_to_anchor=(-.52, -.34), ncol=2, handletextpad=.1, columnspacing=1, borderpad=0, labelspacing=.25)
    ax = f.add_subplot(lo[1]); bands = ["0-0.02 Hz", "0.02-0.05 Hz", "0.05-0.15 Hz"]; best = load("people")["best"]                                 # (d) slow and fast
    for i, b in enumerate(bands):
        for dx, v, col, m in ((-.22, stack({s: B[s][b] for s in FOUR}, FOUR, "cable"), BLUE, "o"), (0, np.concatenate([np.asarray(B[s][b][best[s]], float) for s in FOUR]), GREY, "s"), (.22, stack({s: B[s][b] for s in FOUR}, FOUR, "heart"), ORANGE, "D")): bar(ax, v.mean(), i + dx, col, ci(v), vertical=True, marker=m, size=26)
    ax.set_xticks(range(3), ["below\n0.02", "0.02 to\n0.05", "0.05 to\n0.15"]); ax.set_xlabel("frequency of the fMRI (Hz)"); ax.set_xlim(-.55, 2.55); ax.set_ylim(.1, .47); ticks(ax, [.1, .2, .3, .4], 1, "y"); ax.set_ylabel("r"); grid(ax, "y"); title(ax, "Slow and fast fluctuations"); tag(ax, "d", x=-.2)
    ax.legend([mark(BLUE, ms=6), mark(GREY, "s", ms=5.5), mark(ORANGE, "D", ms=5)], ["CABLE", "best network", "trained heart-rate model"], loc="upper left", bbox_to_anchor=(-.24, -.44), ncol=2, handletextpad=0, columnspacing=.8, borderpad=0, labelspacing=.25)
    save(f, "fig_body")


# heart rate alone and as a second input
def heart():
    P = load("people"); T, W = P["tests"], P["heart"]; f = plt.figure(figsize=(6.5, 5.7)); g = f.add_gridspec(2, 1, height_ratios=[.92, 1.1], hspace=.78); up = g[0].subgridspec(1, 6, wspace=.14); refs = [("cable", "CABLE")] + NETS
    for c, (k, name) in enumerate([(k, SHORT[k]) for k in FOUR] + [("ucl_new", "UCL"), ("ds000116_new", "Oddball")]):      # (a) every EEG model against heart rate through the published curve
        ax = f.add_subplot(up[c]); n = len(T[k]["cable"]); new = c >= 4; forest(ax, {m: v - np.asarray(T[k]["curve"], float) for m, _ in refs if (v := np.asarray(T[k].get(m, []), float)).size}, refs, lambda m: BLUE if m == "cable" else GREY, (-.19, .235), [-.1, 0, .1, .2] if not new else [-.1, 0, .1, .2], first=c == 0, size=18)
        if new:
            two = T[k + "_two"]
            for y, (m, _) in enumerate(refs):
                if m in two: v = np.asarray(two[m], float) - np.asarray(two["curve"], float); bar(ax, v.mean(), -y - .26, BLUE if m == "cable" else GREY, ci(v), size=18, face="white", lw=1.2)
            ax.set_facecolor("#f6f6f6")
        ax.set_xticks([-.1, 0, .1, .2], ["\u22120.1", "", "0.1", ""]); ax.set_ylim(-4.75, .55); ax.set_title({"Development": "Develop-\nment"}.get(name, name) + (f" ({n})" if name == "Development" else f"\n({n})" if not new else f", new\nsite ({n})"), loc="left", pad=5, fontsize=8 * K); ax.axvline(0, color=ORANGE, lw=1.3, zorder=1)
        if c == 0: tag(ax, "a", x=-1.15, y=1.12)
        if c == 2: ax.set_xlabel("difference in r from the heart-rate baseline (orange line)", x=1.05)
    ax.legend([mark(GREY, ms=6), mark(GREY, face="white")], ["trained on one data set", "on two"], loc="upper right", bbox_to_anchor=(1.04, -.36), ncol=2, handletextpad=0, columnspacing=.8, borderpad=0)
    lo = g[1].subgridspec(1, 3, wspace=.62, width_ratios=[1.3, .95, 1]); ax = f.add_subplot(lo[0]); x = 0; tk = []
    for name, key, cv in (("UCL", "heart/score_ucl", "ucl"), ("Oddball", "heart_ds000116", "ds000116")):                              # (b) CABLE without and with heart rate, per person
        z = next(iter(load(key).values()))["people"]; v = np.array(list(z.values())); a, b = v[:, 0], v[:, 1]; up_ = int((b > a).sum())
        for p, q in zip(a, b): ax.plot([x, x + 1], [p, q], color=BLUE if q > p else GREY, lw=.7, alpha=.35, zorder=2)
        ax.plot([x, x + 1], [a.mean(), b.mean()], color=INK, lw=1.6, zorder=4); ax.scatter(x, a.mean(), s=36, color="white", edgecolor=BLUE, lw=1.4, zorder=5); ax.scatter(x + 1, b.mean(), s=36, color=BLUE, edgecolor="white", lw=1, zorder=5)
        ax.text(x - .38, a.mean(), num(a.mean()), ha="right", va="center", fontsize=7.5 * K); ax.text(x + 1.32, b.mean(), num(b.mean()), ha="left", va="center", fontsize=7.5 * K, fontweight="bold"); ax.text(x + .5, .6, f"{up_} of {len(a)}", ha="center", fontsize=7.5 * K); tk.append((x + .5, name)); x += 4.1
    ax.set_xticks([a for a, _ in tk], [b for _, b in tk]); ax.tick_params(axis="x", length=0, labelcolor=INK); ax.set_xlim(-2.1, x - .9); ax.set_ylim(-.02, .66); ticks(ax, [0, .2, .4, .6], 1, "y"); ax.set_ylabel("r of CABLE"); title(ax, "Second input"); tag(ax, "b", x=-.2)
    ax.legend([mark(BLUE, face="white"), mark(BLUE, ms=6)], ["EEG", "EEG and heart rate"], loc="upper left", bbox_to_anchor=(-.2, -.17), ncol=2, handletextpad=0, columnspacing=.6, borderpad=0)
    ax = f.add_subplot(lo[1]); S = load("heart/shift"); s, m, l, h = [np.array(S[k]) for k in ("seconds", "gain", "low", "high")]; q = s >= 0          # (c) delayed heartbeats
    zero(ax, vertical=False); ax.fill_between(s[q], l[q], h[q], color=BLUE, alpha=.15, lw=0); ax.plot(s[q], m[q], color=BLUE, lw=1.8, marker="o", ms=4.6, mec="white", zorder=3); o = S["other_person"][0]; ax.axhline(o, color=ORANGE, lw=1.3, ls=(0, (4, 2)), zorder=1); ax.text(62, o - .002, "another person", ha="right", va="top", fontsize=7 * K, linespacing=.95)
    ax.set_xlabel("delay of the heartbeats (s)"); ax.set_ylabel("gain in r", labelpad=1); ax.set_ylim(-.017, .083); ticks(ax, [0, .04, .08], 2, "y"); ax.set_xticks([0, 20, 40, 60]); title(ax, "Timing"); tag(ax, "c", x=-.36)
    ax = f.add_subplot(lo[2]); M7 = [("cable", "CABLE"), ("siren", "SIREN"), ("mel2", "MEL network"), ("sparcnet", "SPaRCNet"), ("unebolt", "UnEBOLT"), ("mel2ridge", "MEL ridge")]                                   # (d) every model with heart rate
    for y, (k, _) in enumerate(M7): a, b = (np.concatenate([W[t][k][i] for t in FOUR]) for i in (0, 1)); col = BLUE if k == "cable" else GREY; ax.plot([a.mean(), b.mean()], [-y, -y], color=col, lw=1.8, zorder=2); ax.scatter(a.mean(), -y, s=32, color="white", edgecolor=col, lw=1.3, zorder=3); ax.scatter(b.mean(), -y, s=36, color=col, edgecolor="white", lw=.9, zorder=4)
    ax.axvline(np.mean(np.concatenate([T[t]["heart"] for t in FOUR])), color=ORANGE, lw=1.3, ls=(0, (4, 2)), zorder=1); rows(ax, [n for _, n in M7], [-y for y in range(len(M7))]); ax.set_ylim(-len(M7) + .4, .6); ax.set_xlim(.27, .425); ticks(ax, [.3, .4]); ax.set_xlabel("r (93 participants)"); title(ax, "Every model"); tag(ax, "d", x=-.78)
    save(f, "fig_heart")


# the response to a change in heart rate, learned in each data set (appendix)
def response():
    D = load("questions/heart_shape"); f, ax = plt.subplots(figsize=(3.7, 2.35)); t = np.array(D["t"]); sets = [k for k, v in D.items() if isinstance(v, dict)]
    ax.axhline(0, color=SOFT, lw=.6); [ax.plot(t, D[k]["global_"], color=BLUE, lw=1.1, alpha=.65, zorder=2, label="learned in one data set" if i == 0 else None) for i, k in enumerate(sets)]
    ax.plot(t, D["published"], color=ORANGE, lw=2, zorder=3, label="published curve"); ax.set_xlim(0, 24); ax.set_xticks([0, 6, 12, 18, 24]); ax.set_ylim(-1.05, 1.12); ax.set_yticks([-1, 0, 1], ["\u22121", "0", "1"]); ax.yaxis.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.set_xlabel("time after a change in heart rate (s)"); ax.set_ylabel("global signal (peak = 1)"); ax.legend(loc="upper right", handlelength=1.6, borderpad=.2); save(f, "fig_response")


# gaps
SETS = [("natview", "NATVIEW (22)", 2.1), ("ds000116", "Oddball (17)", 2.0), ("ucl", "UCL (16)", 2.16), ("ds003768", "Penn State (32)", 2.1), ("neurobolt", "Development (22)", 2.1)]
def gaps():
    C = load("final/course"); V = load("people")["gaps"]; f = plt.figure(figsize=(7.1, 5.0)); g = f.add_gridspec(2, 1, height_ratios=[1.05, 1], hspace=.62); top = g[0].subgridspec(3, 1, hspace=.12); a, tr = C["amount"], C["tr"]
    Y, P, Q = [np.array(C[k]) for k in ("real", "cable", "without")]; n = len(Y); t = (np.arange(n) + 12) * tr / 60
    for i, s in enumerate((0, 5, 6)):
        ax = f.add_subplot(top[i])
        for k in range(1, n // a + 1, 2):
            q = np.arange(k * a, min(n, (k + 1) * a))
            if len(q): ax.axvspan(t[q[0]] - tr / 120, t[q[-1]] + tr / 120, color="#f0f0f0", lw=0, zorder=0); ax.plot(t[q], Q[q, s], color=GREY, lw=1.5, zorder=3); ax.plot(t[q], P[q, s], color=BLUE, lw=1.8, zorder=4)
        ax.plot(t, Y[:, s], color=INK, lw=.8, zorder=2); ax.set_xlim(t[0], t[-1]); ax.set_ylim(-4, 4.4); ax.set_yticks([-2, 0, 2], ["\u22122", "0", "2"]); ax.set_ylabel(SIG[s].replace(" signal", "\nsignal"), rotation=0, ha="right", va="center", labelpad=6)
        if i < 2: ax.tick_params(axis="x", labelbottom=False, length=0); ax.spines["bottom"].set_visible(False)
        else: ax.set_xlabel("time in the scan (min)")
        if i == 0:
            tag(ax, "a", x=-.09)
            ax.legend([plt.Line2D([], [], color=c, lw=w) for c, w in ((INK, .8), (BLUE, 1.8), (GREY, 1.5))], ["measured", "estimated with EEG and heart rate", "estimated from fMRI alone"], loc="lower right", bbox_to_anchor=(1.0, .98), ncol=3, handlelength=1.4, columnspacing=1.0, borderpad=0)
    low = g[1].subgridspec(1, len(SETS), wspace=.12); L4 = [("surrounding fMRI alone", GREY, "s", "white"), ("and EEG", BLUE, "o", "white"), ("and heart rate", ORANGE, "^", "white"), ("and both", BLUE, "o", BLUE)]
    for i, (k, lab, tr) in enumerate(SETS):
        ax = f.add_subplot(low[i]); L = [n for n in (2, 5, 10, 20, 40, 80) if f"gap{n}" in V[k]]
        for j, (_, col, mk, face) in enumerate(L4): v = [np.array(V[k][f"gap{n}"][j], float) for n in L]; ax.errorbar([n * tr * (1 + .035 * (j - 1.5)) for n in L], [x.mean() for x in v], [ci(x) for x in v], color=col, lw=1.8 if face == BLUE else 1.2, marker=mk, ms=4.8 if face == BLUE else 4.2, mfc=face, mec="white" if face == BLUE else col, mew=.6 if face == BLUE else 1, elinewidth=.7, capsize=0, zorder=4 if face == BLUE else 3)
        ax.set_xscale("log"); ax.set_xticks([4.2, 42, 168], ["4", "42", "168"]); ax.set_xticks([10.5, 21, 84], ["", "", ""], minor=True); ax.tick_params(axis="x", which="minor", length=2.5); ax.set_xlim(3.2, 220); ax.set_ylim(0, .92); ax.set_yticks([0, .2, .4, .6, .8], ["0", "0.2", "0.4", "0.6", "0.8"]); ax.yaxis.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True); title(ax, lab); tag(ax, "bcdef"[i], x=.02 if i else -.2, y=1.2 if i else 1.2) if False else None
        if i == 2: ax.set_xlabel("length of the hidden stretches (s)")
        if i: ax.tick_params(axis="y", labelleft=False)
        else: tag(ax, "b", x=-.42); ax.set_ylabel("r in the hidden volumes"); f.legend([plt.Line2D([], [], color=c, lw=1.8 if fc == BLUE else 1.2, marker=m, ms=5, mfc=fc, mec="white" if fc == BLUE else c) for _, c, m, fc in L4], [q[0] for q in L4], loc="lower left", bbox_to_anchor=(0, 1.16), bbox_transform=ax.transAxes, ncol=4, handlelength=1.8, columnspacing=1.4, borderpad=0)
    save(f, "fig_gaps")


if __name__ == "__main__":
    for n in sys.argv[3:] or ["overview", "newpeople", "features", "body", "heart", "gaps", "response"]: globals()[n]()
