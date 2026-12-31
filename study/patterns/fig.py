"""Figure: which scalp EEG goes with the fMRI signals that CABLE predicts, and with the measured ones.

    python fig.py RESULTS OUT [name ...]       reads RESULTS/patterns.json (stats.py both); names: fig_patterns (NeuroBOLT data, one row: the figure of the paper), fig_patterns_scalp (the same with scalp maps), fig_patterns_ds003768,
                                               fig_patterns_relative (NeuroBOLT data, power of each band relative to the mean of all bands); writes OUT/name.pdf and .png

Upper row: the prediction for people the model never saw. Lower row: their measured fMRI. (a-c, e-g) correlation of the signal with log EEG power, mean of nine posterior channels;
cells that do not pass the false discovery rate are faded. (d, h) the same correlation on the scalp at the middle delay of the dashed box. One colour scale. Style and helpers come
from paper/figures/make.py."""
import sys; from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "paper" / "figures")]; from make import *                      # noqa: colours, fonts, load, save, tag
import mne; from matplotlib.colors import LinearSegmentedColormap, ListedColormap; from matplotlib.patches import Rectangle
MAP = LinearSegmentedColormap.from_list("low grey high", ["#0a3a7a", BLUE, "#8db8ea", "#eeeeee", "#f7b28d", ORANGE, "#8f3607"], 512); TOP = .32
SHOW = [(0, "Cuneus", [4, 5], "alpha", "alpha, visual cortex, 8 s"), (5, "Thalamus", [4, 5], "alpha", "alpha, thalamus, 4 s"), (6, "Global signal", [1, 2], "theta", "theta, global signal, 4 s")]          # signal, name, bands of the scalp map (9-13 Hz, 3-7 Hz), name of the band, name of the scalp map in the file
def info(ch):
    import warnings; i = mne.create_info(ch, 250., "eeg", verbose="ERROR")
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); i.set_montage(mne.channels.make_standard_montage("standard_1020"))
    return i
def head(ax, v, inf, post):
    mne.viz.plot_topomap(v, inf, axes=ax, show=False, cmap=MAP, vlim=(-TOP, TOP), contours=0, sensors=False, outlines="head", extrapolate="head", res=300)
    for a in ax.lines: a.set_linewidth(.7); a.set_color(SOFT)
    xy = mne.viz.topomap._get_pos_outlines(inf, None, sphere=None)[0]; big = np.isin(np.arange(len(v)), post); ax.scatter(*xy[~big].T, s=1.5, color=INK, lw=0, zorder=5); ax.scatter(*xy[big].T, s=5, color=INK, lw=0, zorder=5)
def patterns(name="fig_patterns"):
    key = "ds003768" if name.endswith("ds003768") else "neurobolt"; rel = "_relative" if name.endswith("relative") else ""; J = load("patterns"); M, D = J["maps"][key], np.array(J["delay_s"]); lo = np.array(J["band_low_hz"]); inf = info(J["channels"]); post = [J["channels"].index(c) for c in J["posterior"]]; sim = J["numbers"][key]["model_vs_real"]["rel" if rel else "raw"]
    x = np.r_[D - .4, D[-1] + .4]; y = np.r_[lo, lo[-1] + 2]; W, H = 7.0, 3.62; f = plt.figure(figsize=(W, H)); left, wide, gap, tall = .95, 1.16, .16, 1.27; ys = (2.08, .46); R = lambda a: np.array(a) / 1000; x0 = left + 3 * (wide + gap) + .08; w = .64
    for r, (arm, row) in enumerate((("model", "Predicted by\nCABLE"), ("measured", "Measured\nfMRI"))):
        for c, (s, lab, bins, band, sc) in enumerate(SHOW):
            ax = f.add_axes([(left + c * (wide + gap)) / W, ys[r] / H, wide / W, tall / H]); A = M[arm + rel]; q, t, lim = R(A["posterior_r1000"][s]), np.array(A["posterior_t10"][s]) / 10, A["posterior_t_limit"][s]
            ax.pcolormesh(x, y, q, cmap=MAP, vmin=-TOP, vmax=TOP, lw=0, rasterized=True); ax.pcolormesh(x, y, np.where(np.abs(t) >= lim, np.nan, 1.), cmap=ListedColormap(["white"]), alpha=.7, lw=0, rasterized=True)
            ax.set_yscale("function", functions=(lambda v: np.sqrt(np.maximum(v, 0)), np.square)); ax.set_ylim(1, 45); ax.set_xlim(x[0], x[-1]); ax.minorticks_off()
            ax.set_yticks([2, 5, 11, 20, 40], ["delta  2", "theta  5", "alpha  11", "beta  20", "40"] if c == 0 else [""] * 5); ax.set_xticks([5, 10, 15, 20, 25], None if r else [""] * 5); ax.tick_params(length=2)
            for k in ("top", "right"): ax.spines[k].set_visible(True)
            k = int(np.argmin(np.abs(D - A["scalp"][sc]["delay_s"]))); at = (D[k - 1] - .4, lo[bins[0]])
            for col, lw, ls in (("white", 1.8, "-"), (INK, .9, (0, (2.2, 1.4)))): ax.add_patch(Rectangle(at, 2.4, 2 * len(bins), fill=False, ec=col, lw=lw, ls=ls, zorder=5))
            if r == 0: ax.set_title(lab, loc="left", pad=4)
            else: ax.text(1, 1.03, f"r = {sim[J['signals'][s]]['group'][0]:.2f} with {'abc'[c]}".replace("0.", "."), transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5)
            ax.axvline(D[0] + .4, color=INK, lw=.9, ls=(0, (3, 2)), zorder=4)      # shorter delays than this lie outside the model
            if c == 0: ax.text((.1 - left) / wide, .5, row, transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=8.5, fontweight="bold", linespacing=1.15); ax.set_ylabel("EEG frequency (Hz)"); ax.yaxis.set_label_coords((.36 - left) / wide, .5)
            if c == 1 and r: ax.set_xlabel("delay of the fMRI after the EEG (s)", labelpad=2)
            tag(ax, "abcdefgh"[4 * r + c], x=-.035, y=1.02)
        for c, (s, lab, bins, band, sc) in enumerate(SHOW):
            ax = f.add_axes([(x0 + c * (w + .02)) / W, (ys[r] + (.2 if r == 0 else .44)) / H, w / W, w / H]); v = M[arm + rel]["scalp"][sc]; head(ax, np.array(v["r"]), inf, post); ax.set_xlim(-.125, .125); ax.set_ylim(-.125, .125)
            if r == 0:
                for up, word in ((1.29, lab), (1.1, f"{band}, {v['delay_s']:.0f} s")): ax.text(.5, up, word, transform=ax.transAxes, ha="center", va="baseline", fontsize=7)
        f.text(x0 / W, (ys[r] + tall + 4 / 72) / H, "Scalp, at the dashed boxes" if r == 0 else "", fontsize=8.5, va="baseline"); f.text((x0 - .04) / W, (ys[r] + tall * 1.02) / H, "abcdefgh"[4 * r + 3], fontsize=10, fontweight="bold", ha="right", va="bottom")
    cx = f.add_axes([(x0 + .16) / W, .5 / H, 1.64 / W, .075 / H]); cb = f.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(-TOP, TOP), MAP), cax=cx, orientation="horizontal"); cb.outline.set_visible(False); cb.set_ticks([-.3, 0, .3], labels=["\u2212.3", "0", ".3"]); cx.tick_params(length=2)
    cx.text(0, 1.6, "fMRI lower", transform=cx.transAxes, fontsize=7, ha="left", va="bottom"); cx.text(1, 1.6, "fMRI higher", transform=cx.transAxes, fontsize=7, ha="right", va="bottom"); cx.set_xlabel("when EEG power is high (r)", labelpad=1); save(f, name)
def row(name="fig_patterns", key="neurobolt"):
    J = load("patterns"); M, D = J["maps"][key], np.array(J["delay_s"]); lo = np.array(J["band_low_hz"]); sim = J["numbers"][key]["model_vs_real"]["raw"]; R = lambda a: np.array(a) / 1000
    x, y = np.r_[D - .4, D[-1] + .4], np.r_[lo, lo[-1] + 2]; W, H = 7.1, 2.16; f = plt.figure(figsize=(W, H)); left, wide, gap, pair, tall, low = .8, .835, .07, .33, 1.16, .5; at = left
    for c, (s, lab, *_) in enumerate(SHOW):
        for k, arm in enumerate(("model", "measured")):
            ax = f.add_axes([at / W, low / H, wide / W, tall / H]); A = M[arm]; q, t, lim = R(A["posterior_r1000"][s]), np.array(A["posterior_t10"][s]) / 10, A["posterior_t_limit"][s]
            im = ax.pcolormesh(x, y, q, cmap=MAP, vmin=-TOP, vmax=TOP, lw=0, rasterized=True); ax.pcolormesh(x, y, np.where(np.abs(t) >= lim, np.nan, 1.), cmap=ListedColormap(["white"]), alpha=.7, lw=0, rasterized=True)
            ax.set_yscale("function", functions=(lambda v: np.sqrt(np.maximum(v, 0)), np.square)); ax.set_ylim(1, 45); ax.set_xlim(x[0], x[-1]); ax.minorticks_off(); ax.set_yticks([2, 5, 11, 20, 40], ["2", "5", "11", "20", "40"] if c + k == 0 else [""] * 5); ax.set_xticks([5, 15, 25]); ax.tick_params(length=2)
            for e in ("top", "right"): ax.spines[e].set_visible(True)
            ax.axvline(D[0] + .4, color=INK, lw=.9, ls=(0, (3, 2)), zorder=4); ax.text(0, 1.03, "predicted" if k == 0 else "measured", transform=ax.transAxes, fontsize=7.5, color=SOFT, va="bottom")      # shorter delays than the line lie outside the model
            if k == 0: ax.text(0, 1.17, lab, transform=ax.transAxes, fontsize=8.5, va="bottom"); ax.text(-.06, 1.17, f"({'abc'[c]})", transform=ax.transAxes, fontsize=9, ha="right", va="bottom")
            else: ax.text(1, 1.19, f"r = {sim[J['signals'][s]]['group'][0]:.2f}", transform=ax.transAxes, fontsize=7.5, ha="right", va="bottom")
            if c + k == 0: ax.set_ylabel("EEG frequency (Hz)")
            if c == 1 and k == 0: ax.text(1.04, -.27, "delay of the fMRI after the EEG (s)", transform=ax.transAxes, ha="center", va="top", fontsize=8)
            at += wide + (gap if k == 0 else pair)
    cx = f.add_axes([(at - pair + .1) / W, (low + .1) / H, .075 / W, (tall - .2) / H]); cb = f.colorbar(im, cax=cx); cb.outline.set_visible(False); cb.set_ticks([-.3, 0, .3], labels=["\u22120.3", "0", "0.3"]); cx.tick_params(length=2, labelsize=7, pad=1.5); cx.set_title("r", fontsize=8, pad=4); save(f, name)
if __name__ == "__main__":
    for k in sys.argv[3:] or ["fig_patterns", "fig_patterns_scalp", "fig_patterns_ds003768", "fig_patterns_relative"]: row(k) if k == "fig_patterns" else patterns(k)
