"""The tables of the paper that hold results, straight from results/numbers.json and results/people.json (written by ../paper_numbers.py).   python3 make_tables.py      (plain Python)
main_result.tex, body.tex, sources.tex, sizes.tex, heart_controls.tex, own.tex, connectivity.tex and regions.tex beside this file; claims.tex by make_claims.py; data.tex, published.tex, networks.tex, members.tex, versions.tex and earlier.tex are written by hand"""
import json, os, statistics as st
from decimal import Decimal, ROUND_HALF_UP
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.environ.get("RESULTS", os.path.join(HERE, "../../results")) + "/"
J = lambda f: json.load(open(R + f)); m = st.mean; N = J("numbers.json"); P = J("people.json"); FONT = r"\fontsize{9}{11}\selectfont"
def n(x, d=2): s = f"{abs(x):.{d}f}"; return ("$-$" if x < 0 and float(s) != 0 else "") + s
def write(name, s): open(os.path.join(HERE, name), "w").write("% made by make_tables.py from the result files\n" + s)
SETS = ("ds003768", "natview", "ds000116", "neurobolt"); D = "$^\\dagger$"; B2 = P["body2"]; bold = lambda s: f"\\textbf{{{s}}}"
def half(d): k = len(d); return Q[k - 1] * st.stdev(d) / k ** .5
Q = {15: 2.1314, 16: 2.1199, 20: 2.0860, 21: 2.0796, 31: 2.0395, 32: 2.0369, 91: 1.9864, 92: 1.9861}       # two-sided 95% quantiles of t

# ------------------------------------------------------------------ accuracy in held-out participants and at new sites
T = P["tests"]; NB = "both sites, trained on the NeuroBOLT data"
for a in ("ucl_new", "ds000116_new"): T[a]["heart"] = B2[a]["as measured"]["heart"]
for t in SETS + ("ucl_new", "ds000116_new"): T[t]["best"] = max((T[t][k] for k in ("siren", "mel", "sparcnet", "unebolt", "neurobolt") if k in T[t]), key=m)      # the network with the highest mean in the data set or at the site
for k_, s_ in (("cable-best network of the set/all", SETS), ("cable-best network/both sites, trained on the NeuroBOLT data", ("ucl_new", "ds000116_new"))):
    d_ = [a - b for t in s_ for a, b in zip(T[t]["cable"], T[t]["best"])]; assert abs(N[k_]["mean"] - m(d_)) < 2e-5 and N[k_]["up"] == sum(x > 0 for x in d_), (k_, N[k_], m(d_))      # the same numbers as in the text
ROWS = [("cable", "CABLE"), ("one", "Single linear model" + D), ("raw", "Linear model without alignment" + D), None, ("siren", "SIREN"), ("mel", "MEL network"), ("sparcnet", "SPaRCNet"), ("unebolt", "UnEBOLT"), ("neurobolt", "NeuroBOLT"), ("best", "Best network of each set" + D), ("ensemble", "Network ensemble" + D), None,
        ("ridge", "MEL ridge (linear)" + D), ("loud", "Mean EEG power"), ("curve", "Heart-rate baseline" + D), ("heart", "Trained heart-rate model" + D)]
def pooled(k, sets):
    d = [a - b for t in sets for a, b in zip(T[t]["cable"], T[t][k])]; return d
body = []
for r in ROWS:
    if r is None: body.append(r"\addlinespace"); continue
    k, name = r; b = bold if k == "cable" else (lambda s: s); v = lambda t: b(n(m(T[t][k]))) if k in T[t] else "--"; four = [("", ""), ("", "")]
    for q, (sets, key) in enumerate(((SETS, f"cable-{k}/all"), (("ucl_new", "ds000116_new"), f"cable-{k}/{NB}"))):
        if k == "cable": continue
        if any(k not in T[t] for t in sets): four[q] = ("--", ""); continue
        d = pooled(k, sets); four[q] = (f"{n(m(d), 3)} $\\pm$ {half(d):.3f}", str(sum(x > 0 for x in d)))
        if key in N: assert abs(N[key]["mean"] - m(d)) < 2e-5 and N[key]["up"] == sum(x > 0 for x in d) and abs((N[key]["high"] - N[key]["low"]) / 2 - half(d)) < 2e-4, (key, N[key], m(d))      # the same numbers as in the text
    body.append(" & ".join([b(name)] + [v(t) for t in SETS] + list(four[0]) + [v("ucl_new"), v("ds000116_new")] + list(four[1])) + r" \\")
AB = {t: N[f"EEG added to all body signals/{t}"] for t in SETS}; body += [r"\addlinespace", " & ".join(["Body signals alone" + D] + [n(AB[t]["body_alone"]) for t in SETS] + ["--", "", "--", "--", "--", ""]) + r" \\", " & ".join([r"\quad with CABLE added" + D] + [n(AB[t].get("cable", AB[t]["one"])) + ("" if "cable" in AB[t] else r"$^\ddagger$") for t in SETS] + ["--", "", "--", "--", "--", ""]) + r" \\"]
write("main_result.tex", r"""\begin{table}[tb]
\caption{Accuracy in held-out participants. Left: models trained on other participants of the same data set. Right: models trained on the development data alone and tested at two new sites. $r$ is the mean over seven signals and over participants. ``CABLE minus model'' gives the mean difference in $r$ with half the width of its 95\% interval; ``above'' is the number of participants in whom CABLE was more accurate. ``Best network of each set'': the network with the highest mean in the column. NeuroBOLT is compared on the development data only (section~\ref{sec:networks}), where CABLE was 0.117 $\pm$ 0.020 more accurate (22 of 22). $^\dagger$Not prespecified (the comparison with the MEL ridge was prespecified for the Penn State and development data). The averages over data sets summarize comparisons that were mostly prespecified, some of them for an earlier version of CABLE (table~\ref{tab:tests}). In the development data the body signals include muscle and eye channels, which carry some EEG. $^\ddagger$The single linear model.}
\label{tab:main}
""" + FONT + r"""
\setlength{\tabcolsep}{2.1pt}
\begin{tabular}{@{}l""" + "c" * 4 + "cc" + "cc" + "cc" + r"""@{}}
\toprule
 & \multicolumn{4}{c}{Held-out participants, $r$} & \multicolumn{2}{c}{CABLE minus model} & \multicolumn{2}{c}{New sites, $r$} & \multicolumn{2}{c}{CABLE minus model} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(l){10-11}
 & Penn & NAT- & Odd- & Develop- & mean & above & UCL & Odd- & mean & above \\
Model & State & VIEW & ball & ment & & & & ball & & \\
\emph{Participants} & 32 & 22 & 17 & 22 & 93 & of 93 & 16 & 17 & 33 & of 33 \\
\midrule
""" + "\n".join(body) + "\n" + r"""\bottomrule
\end{tabular}
\end{table}
"""); print("\n".join(body))

# ------------------------------------------------------------------ appendix: the comparison after body signals had been regressed out
MOD = [("cable", "CABLE"), ("one", "Single linear model"), ("siren", "SIREN"), ("mel", "MEL network"), ("sparcnet", "SPaRCNet"), ("unebolt", "UnEBOLT")]; SITES = SETS + ("ucl_new", "ds000116_new"); out = []
SAME = lambda tag, t: N[f"CABLE-best network of the same block/{tag}/{t}"] if tag in ("body", "body+g7") else N[f"body2 CABLE-best network/{tag}/{t}"]
for tag, title in (("as measured", "Signals as measured"), ("other|body", "Body signals of another participant regressed out"), ("body", "Body signals regressed out"), ("semi|body", "Body signals removed from the prediction only"), ("body+g7", "Body signals and global signal regressed out (six regions)")):
    out.append(r"\addlinespace" * bool(out) + r"\multicolumn{7}{@{}l}{\emph{" + title + r"}} \\")
    for k, name in MOD: out.append(r"\quad " + " & ".join([(bold if k == "cable" else str)(name)] + [(bold if k == "cable" else str)(n(m(B2[t][tag][k]))) for t in SITES]) + r" \\")
    lead2 = [SAME(tag, t) for t in SITES]; out.append(r"\quad CABLE minus best network & " + " & ".join(n(v["mean"], 3) for v in lead2) + r" \\"); out.append(r"\quad\quad 95\% interval & " + " & ".join(f"{n(v['low'], 3 if abs(v['low']) >= .0005 else 4)} to {n(v['high'], 3)}" for v in lead2) + r" \\")
    if tag == "as measured": out.append(r"\quad Body signals alone$^\dagger$ & " + " & ".join(n(m(B2[t][tag]["all"])) if "all" in B2[t][tag] else "--" for t in SITES) + r" \\")
write("body.tex", r"""\begin{table}[!htbp]
\caption{Accuracy before and after signals of the body had been regressed out of the measured and of the predicted time courses, scan by scan. In NATVIEW 21 participants had scans that were long enough, so its values for the signals as measured differ from those in table~\ref{tab:main}. Best network: the one with the highest mean in the same block and column; in the second and fourth blocks, the one with the highest mean for the signals as measured. The last block does not rank the models for regional signals (table~\ref{tab:regions} does), because all had been trained on signals that contain the global signal. ``Body signals alone'': a linear model trained on all signals listed in section~\ref{sec:body}; at the new sites, whose training data hold other signals, there is none. In the development data its muscle and eye channels also carry some EEG. $^\dagger$Not prespecified. The difference from the best network in the first and the fourth block was not prespecified either.}
\label{tab:body}
\fontsize{8}{9.2}\selectfont
\setlength{\tabcolsep}{2pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & Penn State & NATVIEW & Oddball & Development & UCL, & Oddball, \\
 & & & & & new site & new site \\
\emph{Participants} & 32 & 21 & 17 & 22 & 16 & 17 \\
\midrule
""" + "\n".join(out) + "\n" + r"""\bottomrule
\end{tabular}
\end{table}
"""); print("\n".join(out))

# ------------------------------------------------------------------ table 4: EEG, heart rate and fMRI in the same model
C = ["ds003768", "sleep", "natview", "ds000116", "neurobolt", "ucl"]; H = {s: N[f"heart input/{s}"] for s in C}; A = N["heart rate alone, validation people added"]; L = {s: N.get(f"later/{s}") for s in C}; G = {s: N.get(f"gap/{s}/gap20") for s in C}; M = {s: [m(m(P["gaps"][s][f"motion{c}"][i]) for c in (1, 2, 3)) for i in range(4)] if s in P["gaps"] else None for s in C}      # from the unrounded values: .59502 in NATVIEW is 0.60
row = lambda name, v: r"\quad " + name + " & " + " & ".join("" if x is None else n(x) for x in v) + r" \\"
src = [r"\multicolumn{7}{@{}l}{\emph{Held-out participant, no fMRI}} \\", row("EEG", [H[s][0] for s in C]), row("heart rate", [A[s] for s in C]), row("EEG and heart rate", [H[s][1] for s in C]), row("the same, output 6.4~s later", [L[s] and L[s]["later_h"] for s in C]),
       r"\addlinespace\multicolumn{7}{@{}l}{\emph{Every second stretch of 20 volumes (40 to 43~s) missing}} \\"] + [row(a, [G[s] and G[s][i] for s in C]) for i, a in enumerate(("fMRI alone", "fMRI and EEG", "fMRI and heart rate", "fMRI, EEG and heart rate"))] + [r"\addlinespace\multicolumn{7}{@{}l}{\emph{Volumes missing in patterns of other participants' head movement}} \\"] + [row(a, [M[s] and M[s][i] for s in C]) for i, a in enumerate(("fMRI alone", "fMRI and EEG", "fMRI and heart rate", "fMRI, EEG and heart rate"))]
write("sources.tex", r"""\begin{table}[!htbp]
\caption{EEG, heart rate and surrounding fMRI in one model ($r$ in participants who took no part in the training). Upper block: only EEG and heartbeats from before a volume were used, except in its last row, where the output waited for a further 6.4~s of both. Lower blocks: volumes were hidden, 20 in a row or in patterns taken from the head movement of other participants (mean of three patterns), and estimated from what was left, in NATVIEW with the single linear model; $r$ was computed over the hidden volumes of a scan. All models here were trained on the validation participants as well, so the values for EEG alone lie up to 0.014 above those of table~\ref{tab:main} (at UCL 0.04, because two data sets were used for training). fMRI: the measured volumes around the missing ones. UCL: trained on the development and Penn State data. The heart-rate input had been chosen on the development data and the resting runs of the Penn State data. The sleep runs were evaluated only for the first three rows.}
\label{tab:sources}
""" + FONT + r"""
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \multicolumn{2}{c}{Penn State} & & & & \\
\cmidrule(lr){2-3}
 & rest & sleep & NAT- & Odd- & Develop- & UCL, \\
 & & & VIEW & ball & ment & new site \\
\emph{Participants} & 32 & 28 & 22 & 17 & 22 & 16 \\
\midrule
""" + "\n".join(src) + "\n" + r"""\bottomrule
\end{tabular}
\end{table}
"""); print("\n".join(src))

# ------------------------------------------------------------------ appendix: networks of different size
Z = J("sizes.json")["tests"]; A_, B_ = Z["54 people, all seven signals"], Z["136 people, whole sets left out, all seven signals"]; q4 = lambda x: n(x, 3 if abs(x) >= .0005 else 4); pm = lambda t: f"{n(t['mean'], 3)} ({q4(t['low'])} to {q4(t['high'])})"; big = lambda w: f"{w:,}".replace(",", "{,}")
x0, y0 = A_["maps_0x0"], B_["maps_0x0"]
rows = [f"Linear model & -- & {n(A_['maps_est']['r'], 3)} & & {n(B_['maps_est']['r'], 3)} & & {n(A_['morlet_est']['r'], 3)} \\\\", f"no hidden layer & {big(x0['weights'])} & {n(x0['r'], 3)} & {pm(x0['minus the linear model'])} & {n(y0['r'], 3)} & {pm(y0['minus the linear model'])} & {n(A_['morlet_0x0']['r'], 3)} \\\\"]
for d in (1, 2, 4):
    for w in (64, 256, 1024, 2048):
        k = f"{d}x{w}"; x = A_["maps_" + k]; y = B_["maps_" + k]; rows.append((r"\addlinespace" + "\n" if w == 64 else "") + f"{d} {'layer' if d == 1 else 'layers'} of {big(w)} & {big(x['weights'])} & {n(x['r'], 3)} & {pm(x['minus the linear model'])} & {n(y['r'], 3)} & {pm(y['minus the linear model'])} & {n(A_['morlet_' + k]['r'], 3)} \\\\")
extra = ""
if os.path.exists(R + "size_voltage.json"):                                                                   # SIREN on the EEG itself at three widths (part AA of the protocol)
    V = J("size_voltage.json"); who = [(s, p) for s in V["sets"] for p in V["r"]["1"][s]]; val = lambda w: [V["r"][w][s][p] for s, p in who]
    q = {48: 2.0106, 49: 2.0106, 70: 1.9944, 71: 1.9944}[len(who)]; extra = "\n" + r"\midrule" + "\n" + rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{SIREN on the EEG itself, {len(who)} participants of {'the Penn State and oddball data' if len(V['sets']) == 2 else 'the Penn State, NATVIEW and oddball data'}, one training; difference from the usual width}}}} \\" + "\n"
    for w, name in (("0.25", "a quarter of the width"), ("1", "usual width"), ("4", "four times the width")):
        d = [a - b for a, b in zip(val(w), val("1"))]; h = q * st.stdev(d) / len(d) ** .5 if w != "1" else 0; extra += f"{name} & {big(V['weights'][w])} & {n(m(val(w)), 3)} & " + ("" if w == "1" else pm(dict(mean=m(d), low=m(d) - h, high=m(d) + h))) + " & & & \\\\\n"
    extra = extra.rstrip("\n")
write("sizes.tex", r"""\begin{table}[!htbp]
\caption{Fully connected networks of different size. $r$ in the 54 held-out participants of the development and Penn State data and in the 136 participants of six data sets, each predicted by models trained on other data sets (section~\ref{sec:sites}). Difference: network minus linear model on the same features, with its 95\% interval. The network without a hidden layer is a linear model trained like the others. Weights: for the aligned features (800 inputs); with Morlet energies (1{,}040 inputs) there are more.}
\label{tab:sizes}
""" + FONT + r"""
\setlength{\tabcolsep}{2.8pt}
\begin{tabular}{@{}lrclclc@{}}
\toprule
 & & \multicolumn{4}{c}{Aligned features} & Morlet energies \\
\cmidrule(lr){3-6}\cmidrule(l){7-7}
Network & Weights & \multicolumn{2}{c}{54 participants, difference} & \multicolumn{2}{c}{data sets left out, difference} & 54 participants \\
\midrule
""" + "\n".join(rows) + extra + r"""
\bottomrule
\end{tabular}
\end{table}
"""); print(rows[:3])

# ------------------------------------------------------------------ appendix: what the gain from heart rate depends on
F = {}
def walk(x, pre=""):
    for a, b in x.items():
        if isinstance(b, dict): walk(b, pre + str(a) + " / ")
        elif isinstance(b, list) and len(b) == 5: F[pre + str(a)] = b
walk(json.load(open(os.path.join(HERE, "../../heartcheck/results/refute.json")))["pooled"])
up = lambda x: float(Decimal(str(x)).quantize(Decimal(".001"), ROUND_HALF_UP)); g = lambda k: [n(up(x), 3) for x in F[k][:3]]      # these values were saved with four digits
E = json.load(open(os.path.join(HERE, "heart_rows.json"))); body = "\n".join(r"\addlinespace" if c is None else "{} & {} & {} to {} & {} ".format(c[0], *g(c[1]), F[c[1]][3]) + r"\\" for c in E)
write("heart_controls.tex", r"""\begin{table}[!htbp]
\caption{What the gain from heart rate depends on: change in $r$ when heart rate and the spread of the beat intervals were added to the EEG, in the 43 participants of the test (UCL, NATVIEW and five participants of the development data). Refitted rows use the single linear model. Head displacement was known in 38 participants.}
\label{tab:heart}
""" + FONT + r"""
\begin{tabular}{@{}lccc@{}}
\toprule
 & Gain in $r$ & 95\% interval & Participants with a gain \\
\midrule
""" + body + "\n" + r"""\bottomrule
\end{tabular}
\end{table}
"""); print(body)

# ------------------------------------------------------------------ appendix: a participant's own fMRI
K7 = J("final/known_neurobolt.json")["other1"]["r"]; d7 = [a - b for a, b in zip(K7["fin"], K7["population"])]; h7 = 2.4469 * st.stdev(d7) / len(d7) ** .5
TD = json.load(open(os.path.join(HERE, "../../twoday/results/twoday.json")))["day 2 predicted from day 1"]["day - pop"]; ow = lambda k: (N["r/own fMRI: " + k], N["own fMRI: " + k])
def kn(f, k):      # known fMRI, final version of the rule, with heart rate: [r without, r with], gain
    r_ = J(f"final/{f}.json")[k]["r"]; a_, b_ = r_["population"], r_["fin"]; d_ = [y - x for x, y in zip(a_, b_)]; return [m(a_), m(b_)], dict(mean=m(d_), low=m(d_) - half(d_), high=m(d_) + half(d_), up=sum(x > 0 for x in d_), n=len(d_))
t_ = kn("known_ucl", "first8")[1]; o_ = N["own fMRI: UCL, first 8 min"]; assert abs(t_["mean"] - o_["mean"]) < 1e-6 and abs(t_["low"] - o_["low"]) < 2e-5      # the same as the program behind the text
SL3 = [x for x in J("own_sleep.json") if x["task"] == "other" and x["amount"] == 3 and x["arm"] == "full"][0]
OWN = [("First three minutes of the scan", "UCL", *kn("known_ucl", "first3")), ("First eight minutes of the scan", "UCL", *ow("UCL, first 8 min")), ("One other run of the day", "Penn State, rest", *ow("one other resting run, final version")), ("One other run of the day", "NATVIEW", *ow("NATVIEW, one other run")), ("One other run of the day", "Oddball", *kn("known_ds000116", "other1")), ("Three other runs of the day", "NATVIEW", *ow("NATVIEW, three other runs")), ("Five other runs of the day", "Oddball", *kn("known_ds000116", "other5")),
       ("One other scan", "Development", [m(K7["population"]), m(K7["fin"])], dict(mean=m(d7), low=m(d7) - h7, high=m(d7) + h7, up=sum(x > 0 for x in d7), n=len(d7))),
       ("Three other sleep runs$^\\ast$", "Penn State", [SL3["ref"], SL3["r"]], dict(mean=SL3["diff"], low=SL3["lo"], high=SL3["hi"], up=SL3["better"], n=SL3["people"])),
       ("All runs of another day (45 min)$^\\ast$", "NATVIEW", [TD["b"], TD["a"]], dict(mean=TD["diff"][0], low=TD["diff"][1], high=TD["diff"][2], up=TD["better"], n=TD["people"]))]
rows = [f"{a} & {b} & {t['n']} & {n(r[0])} & {n(r[1])} & {n(t['mean'], 3)} & {n(t['low'], 3)} to {n(t['high'], 3)} & {t['up']} \\\\" for a, b, r, t in OWN]
write("own.tex", r"""\begin{table}[!htbp]
\caption{What a participant's own fMRI adds. $r$ in the rest of the scan or in the other scans of the participant, predicted from EEG and heart rate. ``Without'': with the weights of the training participants; ``with'': with weights adapted to the participant's own fMRI by equation~(\ref{eq:personal}). The rule was chosen on the development and Penn State data. It replaces a first version, with one fixed $v$, that had brought no significant gain in two tests: from another run of the participant in the Penn State data (table~\ref{tab:claims}) and from heart rate in the missing volumes at UCL (table~\ref{tab:tests}). Because the second result was one reason for the change, the values for UCL here and those for missing volumes at UCL in table~\ref{tab:sources} are not an independent test. The rows marked $^\ast$ used the first version of the rule and no heart rate, and $r$ is that of CABLE without heart rate. In NATVIEW the single linear model was used, except in the last row. ``Better'': number of participants with a gain.}
\label{tab:own}
""" + FONT + r"""
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llcccccc@{}}
\toprule
Own fMRI & Data & Participants & \multicolumn{2}{c}{$r$} & Gain & 95\% interval & Better \\
 & & & without & with & & & \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""); print("\n".join(rows))

# ------------------------------------------------------------------ functional connectivity
SPLIT = J("five/connect_held_all.json") if os.path.exists(R + "five/connect_held_all.json") else None
line = lambda name, f: f"{name} & " + " & ".join(f(s) for s in SETS) + " & " + f("93") + r" \\"
rows = [line("\\emph{Participants}", lambda s: str(N[f"connect/template/{s}"]["n"]))] + [line(l, lambda s, k=k: n(N[f"connect/{k}/{s}"]["mean"])) for k, l in (("template", "Baseline: mean of the training participants, no EEG"), ("CABLE", "CABLE"), ("UnEBOLT", "UnEBOLT"))] + [r"\addlinespace"] + [line(l, lambda s, k=k: n(N[f"connect/{k}/{s}"]["mean"])) for k, l in (("CABLE beyond template", "CABLE, beyond the baseline"), ("UnEBOLT beyond template", "UnEBOLT, beyond the baseline"))]
rows.insert(1, r"\midrule")
write("connectivity.tex", r"""\begin{table}[!htbp]
\caption{Functional connectivity in held-out participants: correlation between the 1{,}485 pairwise correlations of 55 cortical regions in the predicted and in the measured scan. Baseline: the mean connectivity of the training scans, the same for every test participant of a fold. ``Beyond the baseline'': the baseline was regressed out of the predicted and of the measured connectivity. The comparison on the folds of BOLDFlow (table~\ref{tab:published}) was prespecified; for the comparison in the four data sets we cannot show that our expectations preceded the scores (\ref{app:tests}).}
\label{tab:connectivity}
""" + FONT + r"""
\begin{tabular}{@{}lccccc@{}}
\toprule
 & Penn State & NATVIEW & Oddball & Development & All \\
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ------------------------------------------------------------------ appendix: every model trained on the regional signals (part Y; CABLE's features: part V7)
S6 = P["exchange"]["six"]; Y6 = {t: J(f"y/own_{t}.json")["r"] for t in SETS}; own = lambda k: {t: [m(v) for _, v in sorted(Y6[t][k].items())] for t in SETS} if all(k in Y6[t] for t in SETS) else None; ca = own("cable"); rows = []
def line6(name, src, v):
    if v is None: return f"{name} & {src} & \\multicolumn{{7}}{{l}}{{(not complete)}} \\\\"
    d = [a - b for t in SETS for a, b in zip(ca[t], v[t])]; al = [x for t in SETS for x in v[t]]; b = bold if name == "CABLE" else str
    return " & ".join([b(name), src] + [b(n(m(v[t]))) for t in SETS] + [b(n(m(al)))] + (["", ""] if name == "CABLE" else [f"{n(m(d), 3)} $\\pm$ {half(d):.3f}", str(sum(x > 0 for x in d))])) + r" \\"
rows = [line6("CABLE", "aligned features", ca), line6("Linear model", "aligned features", S6["maps_est"]), line6("", "Morlet energies", own("morlet_est")), r"\addlinespace", line6("MEL network", "aligned features", S6["maps_mlp"]), line6("", "Morlet energies", own("morlet_mlp")), line6("SIREN", "aligned features", S6["siren_m01"]), line6("", "EEG", own("siren")), line6("SPaRCNet", "aligned features", S6["sparcnet_m01"]), line6("", "EEG", own("sparcnet"))]
write("regions.tex", r"""\begin{table}[!htbp]
\caption{Regional signals. Every model listed was trained and scored on the six regional signals after the global signal had been regressed out of them; UnEBOLT and NeuroBOLT, never the best network of a set, were not trained again. $r$ is the mean over regions and participants. ``CABLE minus model'': mean difference over the 93 participants with half the width of its 95\% interval; ``above'': number of participants in whom CABLE was more accurate. The comparison of CABLE with the best network of each set on its own input was prespecified (table~\ref{tab:tests}); the other differences were not. Bold marks CABLE, not the highest value.}
\label{tab:regions}
""" + FONT + r"""
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llccccccc@{}}
\toprule
 & & Penn & NAT- & Odd- & Develop- & All & \multicolumn{2}{c}{CABLE minus model} \\
\cmidrule(l){8-9}
Model & Input & State & VIEW & ball & ment & & mean & above \\
\emph{Participants} & & 32 & 22 & 17 & 22 & 93 & 93 & of 93 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""); print("\n".join(rows))

# ------------------------------------------------------------------ each signal on its own
rows = []
for j, g in enumerate(["cuneus", "Heschl's gyrus", "middle frontal gyrus", "precuneus", "putamen", "thalamus", "global signal"]):
    v = N[f"one signal/CABLE-best network/{g}"]; rows.append(" & ".join([g[0].upper() + g[1:]] + [x for s in SETS for x in (bold(n(N[f"one signal/r/{s}"]["cable"][j])), n(N[f"one signal/r/{s}"]["network"][j]), n(N[f"one signal/r/{s}"]["curve"][j]))] + [f"{n(v['mean'], 3)} $\\pm$ {(v['high'] - v['low']) / 2:.3f}", str(v["up"])]) + r" \\")
assert P["best"] == dict(ds003768="siren", natview="siren", ds000116="mel", neurobolt="mel")
write("signals.tex", r"""\begin{table}[!htbp]
\caption{Accuracy for each signal in held-out participants, as mean $r$ of CABLE (C), of the best network of the data set (N: SIREN in the Penn State data and NATVIEW, the MEL network in the other two) and of the heart-rate baseline (H). C minus N: mean difference over the 93 participants with half the width of its 95\% interval; ``above'': number of participants in whom CABLE was more accurate. Bold marks CABLE, not the highest value. Not prespecified.}
\label{tab:signals}
\fontsize{8.5}{10.5}\selectfont
\setlength{\tabcolsep}{2.9pt}
\begin{tabular}{@{}l""" + "ccc" * 4 + r"""cc@{}}
\toprule
 & \multicolumn{3}{c}{Penn State (32)} & \multicolumn{3}{c}{NATVIEW (22)} & \multicolumn{3}{c}{Oddball (17)} & \multicolumn{3}{c}{Development (22)} & C minus N & above \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}
Signal""" + " & C & N & H" * 4 + r""" & (93) & of 93 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""); print("\n".join(rows))
