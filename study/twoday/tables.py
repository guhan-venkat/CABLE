"""Markdown tables of REPORT.md, straight from the result file.   python tables.py results/twoday.json"""
import json, sys
o = json.load(open(sys.argv[1])); T = ["day 2 predicted from day 1", "day 1 predicted from day 2", "both directions"]; f = lambda v: f"{v:+.3f}"
P = lambda p: "< .0001" if p < 1e-4 else (f"{p:.4f}" if p < .01 else f"{p:.3f}").lstrip("0")
def row(name, v): return f"| {name} | {v['people']} | {v['a']:.3f} | {v['b']:.3f} | {f(v['diff'][0])} | {f(v['diff'][1])} to {f(v['diff'][2])} | {P(v['p'])} | {v['better']} of {v['people']} |"
H = "| Comparison | People | r, first | r, second | Difference | 95% interval | p | Better |\n|---|---|---|---|---|---|---|---|"
for t in T:
    b = o[t]; print(f"\n### {t}\n{H}")
    for k, v in b.items():
        if isinstance(v, dict) and "diff" in v and "|" not in k: print(row(k.replace(" - ", " against "), v))
for t in T:
    print(f"\n### by task, {t}\n{H}")
    for k, v in o[t].items():
        if isinstance(v, dict) and "diff" in v and "|" in k: print(row(k.replace(" - ", " against ").replace(" | ", ", "), v))
print("\n### motion and pulse regressed out"); [print(f"\n{t}\n{H}\n" + "\n".join(row(k.replace(" - ", " against "), v) for k, v in b.items())) for t, b in o["after motion and pulse are regressed out"].items()]
print("\n### levels"); [print(t, {a: [v["r"], v["p"], v["people"]] for a, v in o[t]["levels"].items()}) for t in T[:2]]
print("\n### signals, day against pop"); [print(t, o[t]["day - pop"]["signals"], "| same - daym", o[t]["same - daym"]["signals"]) for t in T]
print("\n### days between"); [print(t, o[t]["gain against days between"]["rho"], o[t]["gain against days between"]["p"], o[t]["gain against days between"]["table"]) for t in T]
print("\n### share of the same-day gain"); [print(t, o[t]["share of the same-day gain that the other day gives"]) for t in T]
print("\n### stability of the personal part"); [print(t, {k: [v["r"], v["p"], v["people"]] for k, v in o[t]["agreement of the personal part with the same day"].items()}) for t in T[:2]]
print("\n### wrong target", o["wrong_target"]); print("\n### people: r day, r pop"); [print(t, o[t]["day - pop"]["each"]) for t in T]
