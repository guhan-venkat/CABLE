"""Two tables: the five primary tests (claims.tex, main text) and the tests behind the other claims (tests.tex, appendix): on whom, what had been seen, what was expected, and the result.   python3 make_claims.py   (plain Python)
When each test was fixed, what had been seen and what was expected is copied from ../../PROTOCOL.md (parts and entries named in the comments) and ../../results/expectations.tsv; the results come from ../../results/numbers.json."""
import json, os
from decimal import Decimal, ROUND_HALF_UP
HERE = os.path.dirname(os.path.abspath(__file__)); N = json.load(open(os.path.join(HERE, "../../results/numbers.json"))); H = N["Holm, five primary tests"]
def r(x, d=3): return Decimal(str(x)).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP)
def n(x, d=3): q = r(x, d); return ("$-$" if q < 0 else "") + f"{abs(q):.{d}f}"
def f(k, sign=1, d=3):
    v = N[k]; lo, hi = sorted((sign * v["low"], sign * v["high"])); return f"{n(sign * v['mean'], d)} ({n(lo, d)} to {n(hi, d)})", str(v['up'] if sign > 0 else v['n'] - v['up'])
def ex(a, lo, hi, star=""): return f"{a} ({lo} to {hi})".replace("-", "$-$") + star
def holm(k): p = H[k]; return "$p<0.001$" if p < .001 else f"$p={n(p, 3 if p < .01 else 2)}$"
g = N["gaps 42 s, first version"]; gap = (f"{n(g['diff'])} ({n(g['lo'])} to {n(g['hi'])})", str(g['better'])); NO = "not prespecified"; S = "$^\\ast$"
D8 = {s: (f"{N[f'best delay, resampled/{s}/body out'][0]:.1f}", N[f"delay/{s}/body out"]["share_at_volume"]) for s in ("ds003768", "natview", "neurobolt")}      # delays from the middle of the EEG window to the middle of the volume
nets = [N[f"cable-{m}/{s}"] for s in ("ds003768", "natview", "ds000116", "neurobolt") for m in ("siren", "sparcnet", "unebolt")]; sig = sum(v["low"] > 0 for v in nets); a = N["cable-siren/natview"]
assert sig == 11 and a["low"] < 0 and all(v["mean"] > 0 for v in nets)
ROWS = [
 ("Primary tests, Penn State data", [
  ("CABLE minus MEL network, rest (" + holm("P0") + ")", "32", "an earlier version", ex("0.03", "0", "0.07"), f("cable-mel/ds003768")),                                    # part C, P0
  ("Alertness term, rest (" + holm("P1") + ")", "32", "an earlier version", ex("0.010", "0", "0.02"), f("alertness term, rest", d=4)),
  ("Alertness term, sleep runs (" + holm("P2") + ")", "28", "their resting runs", ex("0.02", "0", "0.05"), f("alertness term, sleep")),
  ("Another run of the participant added, first version of the rule (" + holm("P3") + ")", "25", "an earlier version", ex("0.05", "0.02", "0.09"), f("own fMRI: one other resting run, first version")),
  ("Missing volumes: EEG added to fMRI, first version of the rule (" + holm("P4") + ")", "32", "an earlier version", ex("0.18", "0.10", "0.26"), gap)]),
 ("Accuracy (section~\\ref{sec:lead})", [
  ("CABLE minus MEL network: NATVIEW", "22", "earlier versions on signals of the cortex in the film runs; a simpler linear model on runs of every kind; the single linear model on all runs", ex("0.05", "0.01", "0.08"), f("cable-mel/natview")),                                                                                       # part M, M0
  ("\\quad oddball data", "17", "an earlier version", ex("0.03", "0", "0.07"), f("cable-mel/ds000116")),                                                       # part K, P0
  ("\\quad UCL, new site", "16", "CABLE's own accuracy", ex("0.05", "0", "0.10"), f("cable-mel/h1")),                                                                                                                       # part H, H1
  ("\\quad oddball data, new site", "17", "scores within the set; 0.18 for an earlier version trained on the development data", ex("0.04", "0", "0.08"), f("cable-mel/k2a")),                                                                                       # part K, K2a
  ("CABLE minus SIREN, SPaRCNet and UnEBOLT, each data set", "93", "as in the rows above; CABLE was designed on 17", "Penn State, development: ahead of UnEBOLT, others within 0.03" + S + "; NATVIEW 0.05 (0 to 0.09); oddball data 0.03 to 0.08", (f"interval above zero in {sig} of {len(nets)}; SIREN in NATVIEW {n(a['mean'])} ({n(a['low'])} to {n(a['high'])}). An earlier version of CABLE, Penn State data: 0.026 (0.013 to 0.039), 0.055, 0.065", None)),   # parts B, K, M
  ("CABLE minus the best network of each set", "93", "the scores above", NO, f("cable-best network of the set/all")),
  ("\\quad regional signals, three networks trained on them", "93", "aligned features only", ex("0.022", "0.008", "0.035"), f("six/cable-best network/93")),                                                       # part Y
  ("CABLE in 64 regions, folds of BOLDFlow ($r$)", "22", "scores in other folds", ex("0.42", "0.40", "0.44"), (f"{n(N['five/CABLE']['as_boldflow'], 2)}", None))]),                                         # part W, W1
 ("Features and model (section~\\ref{sec:features})", [
  ("Aligned features minus own input, first runs, SIREN and SPaRCNet", "54", "own input in all, the exchange in 17", ex("0.03", "0.01", "0.05", S), ("0.015 (0.002 to 0.027)", "35")),                                       # part D, D1; expectations.tsv
  ("\\quad final runs, three networks", "93", "the final runs of 54 of them", ex("0.027", "0.018", "0.036", S), f("exchange/three networks, features/93")),     # parts D, N, U
  ("Linear model minus three networks, same features, first runs", "54", "the exchange in 17 of them", ex("0", "-0.02", "0.02"), ("0.019 (0.013 to 0.024)", "45")),
  ("\\quad final runs", "93", "the final runs of 54 of them", ex("0.009", "0.005", "0.014", S), f("exchange/three networks, linear minus network/93")),
  ("Effect of features minus effect of model, three data sets", "71", "two of the three sets", ex("0.014", "0.003", "0.025", S), f("exchange/three networks, features minus model/71")),                                       # part V, V6
  ("Aligned features minus Morlet energies, two models", "54", "the exchange in 17; close versions of three of the four combinations of model and input", ex("0.045", "0.03", "0.06", S), f("exchange/2x2 features/54")),    # part D, D2
  ("\\quad linear model only, NATVIEW and oddball data", "39", "the linear model on the aligned features; MEL ridge and MEL network on the Morlet energies", ex("0.030", "0.010", "0.050", S), f("exchange/linear model, features minus Morlet/39")),    # parts D, N, U
  ("Regional signals: linear model minus SIREN, aligned features", "54", "the same models trained on the signals as measured", ex("0.02", "0.005", "0.035"), f("six/linear-siren_m01/54")),                                       # part V, V7
  ("Change in $r$ with ten times as many weights: twelve networks", "54", "networks of one size", ex("0", "-0.004", "0.003"), f("size slope per tenfold weights/maps", d=4)),                                                 # part O, O2
  ("\\quad SIREN on the EEG, three widths", str(N["size on the voltage/slope per tenfold weights/all"]["n"]), "the usual width", ex("0.004", "-0.004", "0.012"), f("size on the voltage/slope per tenfold weights/all")),                                                 # part AA
  ("Whitening, own past minus training set's matrices", "93", "part of figure~\\ref{fig:features}(c)", ex("0.009", "0.004", "0.014", S), f("grid/whitening own-common/four sets")),                     # part V, V2
  ("\\quad other recordings minus training set's", "49", "the other kinds of whitening", ex("0.010", "0.003", "0.017"), f("other recordings/othw-popw/whole")),              # part Z
  ("\\quad other recordings minus one other participant's", "49", "the other kinds of whitening", ex("0.022", "0.012", "0.032"), f("other recordings/othw-strw/whole")),
  ("Left-out sets, aligned features: linear model minus MEL network", "119", "the same comparison in earlier runs (99 participants, other cleaning)", ex("0.02", "0", "0.05"), f("test/left-out sets, linear minus one hidden layer"))]),                 # part F, F1
 ("Signals of the body (section~\\ref{sec:shared})", [
  ("$r$ left with the prediction from heart rate and movement held constant (an earlier, weaker control than in table~\\ref{tab:body}): Penn State, oddball data", "32, 17", "the design participants; for the oddball data the Penn State result", "at least 80\\% (Penn State)", ("75\\%, 72\\%", None)),                                       # part C; entries 20, 77
  ("$r$ left in volumes with little movement, same sets", "23, 17", "as above", "at least 90\\% (Penn State)", ("95\\%, 86\\%", None)),
  ("$r$ lost when the body signals are removed from the prediction only: Penn State, NATVIEW, oddball, development data", "92", "the loss when removed from both time courses", "a smaller loss than when removed from both time courses", (", ".join(f"{100 * N['share of r lost/semi-partial/' + s][0]:.0f}\\%" for s in ("ds003768", "natview", "ds000116", "neurobolt")), None)),
  ("CABLE minus best network, body signals out", "92", "a coarser regression", ex("0.045", "0.035", "0.055"), f("body2 CABLE-best network/body/four sets")),         # part V, V1
  ("\\quad single linear model minus best network, both trained on fMRI without them", str(N["trained without the body, one_new-best network/71"]["n"]), "the same models trained on the signals as measured", ex("0.045", "0.025", "0.060"), f("trained without the body, one_new-best network/71")),      # part AC
  ("\\quad body signals removed from the prediction only", "92", "the results above", NO, f("semi-partial, CABLE-best network/four sets")),
  ("Best delay without the body signals: Penn State, NATVIEW, development data", "75", "the delays for the signals as measured", "4 to 10~s in every set", (f"{D8['ds003768'][0]}~s, {D8['natview'][0]}~s, {D8['neurobolt'][0]}~s", None)),        # part V, V8; counted to the middle of the volume, 1 s later than in the log
  ("\\quad cuneus, global signal also removed", "75", "as above", "5 to 10~s", ("3.7~s in each", None)),
  ("\\quad $r$ at the time of the volume, as a share of the best", "75", "as above", "at most 60\\%", (", ".join(f"{100 * D8[s][1]:.0f}\\%" for s in ("ds003768", "natview", "neurobolt")), None)),
  ("EEG added to all body signals: CABLE", "71", "all scores", NO, f("EEG added to all body signals, cable/71")),
  ("\\quad single linear model, NATVIEW", "22", "all scores", NO, f("EEG added to all body signals, one/natview"))]),
 ("Heart rate and missing volumes (sections~\\ref{sec:hr} and~\\ref{sec:gaps})", [
  ("Mean of four networks minus the heart-rate baseline", "93", "all scores", NO, f("mean of the networks-curve/93")),
  ("CABLE minus the heart-rate baseline: four data sets", "93", "all scores", NO, f("cable-curve/all")),
  ("\\quad two new sites, one training set", "33", "all scores", NO, f("cable-curve/both sites, trained on the NeuroBOLT data")),
  ("Heart rate added to the EEG", "43", "heart rate in 27 of them", ex("0.025", "0.005", "0.05"), f("heart gain/43 people of the locked test")),                   # part G, G1; entry 43
  ("\\quad oddball data", "17", "scores with the EEG alone", ex("0.02", "0", "0.04"), f("heart gain/ds000116")),                                                                                                            # part K, G2
  ("Missing volumes: EEG and heart rate added to fMRI, NATVIEW", "22", "scores without fMRI", ex("0.13", "0.08", "0.20"), f("gap both-fMRI alone/natview/gap20")),
  ("\\quad oddball data", "17", "scores without fMRI", ex("0.20", "0.10", "0.28"), f("gap both-fMRI alone/ds000116/gap20")),    # part J, J1; part K, J1
  ("\\quad heart rate added, first version of the rule, UCL", "16", "the same gaps without heart rate", ex("0.015", "0", "0.03"), ("$-$0.011 ($-$0.037 to 0.014)", "6"))]),                      # part G, G3; expectations.tsv
 ("The start of a scan (section~\\ref{sec:limits} and \\ref{app:further})", [
  ("Fixed minus running averages", "92", "the design participants", ex("0.008", "0", "0.016"), ("$-$0.001 ($-$0.004 to 0.002)", "41")),                                       # part R; entry 108
  ("\\quad first 3 min", "92", "the design participants", ex("0.03", "0.01", "0.06"), ("0.008 ($-$0.001 to 0.017)", "50"))]),
 ("EEG from outside the scanner (section~\\ref{sec:limits})", [
  ("Checkerboard, $r$ in the cuneus", "21", "the response to the checkerboard in the EEG and in the fMRI, each alone; earlier versions on the film runs; a simpler linear model on runs of every kind", ex("0.25", "0", "0.5"), ("0.11 (0.02 to 0.20)", "14")),                      # outside/results/results.json, scores / rest out
  ("\\quad $r$, mean over the seven signals", "21", "as above", "0.10", ("0.01 ($-$0.04 to 0.06)", "10"))])]
def body(rows_):
    out = []
    for title, rows in rows_:
        if title: out.append((r"\addlinespace" if out else "") + r"\multicolumn{6}{@{}l}{\emph{" + title + r"}} \\*")
        for a_, who, seen, expected, (res, up) in rows: out.append(f"{a_} & {who} & {seen} & {expected} & " + (res + f" & {up}" if up else r"\multicolumn{2}{@{\hspace{3pt}}>{\raggedright\arraybackslash}p{4.4cm}@{}}{" + res + "}") + r" \\")
    return "\n".join(out)
def table(name, label, caption, rows_, place, size):
    open(os.path.join(HERE, name), "w").write(r"""% made by make_claims.py from the result files
\begin{table}[""" + place + r"""]
\caption{""" + caption + r"""}
\label{""" + label + r"""}
\fontsize{""" + size + r"""}\selectfont
\setlength{\tabcolsep}{2.7pt}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{4.7cm}c>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}p{2.75cm}lc@{}}
\toprule
Test & Partici- & Seen before & Expected difference & Difference found & Above \\
 & pants & & & (95\% interval) & \\
\midrule
""" + body(rows_) + "\n" + r"""\bottomrule
\end{tabular}
\end{table}
""")
table("claims.tex", "tab:claims", "The five primary tests, all in the Penn State data. Differences are mean differences in $r$ with 95\\% intervals; ``above'' is the number of participants with a difference above zero. ``Seen before'': what we knew of these participants when the test was written down; ``an earlier version'' means the scores of an earlier version of CABLE. ``Expected difference'': value and range written into the log before the scores were computed. ``The rule'' sets how far the weights are adapted to a participant's own fMRI; its first version was replaced later (\\ref{app:own}). $p$: sign-flip test, corrected by Holm's method over the five tests.", [("", ROWS[0][1])], "tbp", "8.5}{10.2")
HEAD = r"""\toprule
Test & Partici- & Seen before & Expected difference & Difference found & Above \\
 & pants & & & (95\% interval) & \\
\midrule
"""
open(os.path.join(HERE, "tests.tex"), "w").write(r"""% made by make_claims.py from the result files
\begingroup
\fontsize{8}{9.4}\selectfont
\setlength{\tabcolsep}{2.6pt}
\begin{longtable}{@{}>{\raggedright\arraybackslash}p{4.7cm}c>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}p{2.75cm}lc@{}}
\caption{The tests behind the other claims of this paper, laid out like table~\ref{tab:claims}. Intervals are uncorrected. ``First runs'' and ``final runs'': before and after the second round of tuning (section~\ref{sec:features}). $^\ast$Prespecified in part: for some of the participants only, for an earlier version of a model, or with some of the scores known.}
\label{tab:tests}\\
""" + HEAD + r"""\endfirsthead
\multicolumn{6}{@{}l}{\emph{Table~\thetable, continued}} \\
""" + HEAD + r"""\endhead
\bottomrule
\endfoot
""" + body(ROWS[1:]) + "\n" + r"""\end{longtable}
\endgroup
""")
if __name__ == "__main__":
    t = {l.split("\t")[1]: l.split("\t") for l in open(os.path.join(HERE, "../../results/expectations.tsv")).read().split("\n")[1:] if l}
    for k, v in {"SIREN and SPaRCNet: CABLE's features minus the EEG (all components at equal size, first runs)": "0.015 [0.002, 0.027], 35 up", "Linear model minus three networks on CABLE's features (equal size, first runs)": "0.019 [0.013, 0.024], 45 up", "Whole scan (primary)": "-0.001 [-0.004, 0.002], 41 up", "First three minutes": "0.008 [-0.001, 0.017], 50 up"}.items(): assert t[k][4] == v, (k, t[k])
    assert t["Gain from heart rate in gaps of 42 s, UCL; five NeuroBOLT people"][4].startswith("-0.011 [-0.037, 0.014], 6 up"); print(body(ROWS))
