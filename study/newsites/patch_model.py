"""My copy of the model code: ../model/cablea.py with one line changed, so that `ZS:a+b>c` knows `to` (fit on the training people without the
people who stop the networks: every sixth person of every training set, third, ninth, ... in sorted order, as in ../lodo/lodo.py).
With `tv` nothing changes.   python patch_model.py SRC/cablea.py OUT/cablea.py"""
import sys; from pathlib import Path
old = '''        if kind == "ZS": out = {"_".join(parts[1]): ([i for i in al if of[i] in parts[0]], [i for i in al if of[i] in parts[1]])}
'''
new = '''        if kind == "ZS":
            stop = {u for d in parts[0] for j, u in enumerate(sorted({x for x in subs if x.startswith(d + ":")})) if j % 6 == 2} if val == "to" else set()
            out = {"_".join(parts[1]): ([i for i in al if of[i] in parts[0] and subs[i] not in stop], [i for i in al if of[i] in parts[1]])}
'''
s = Path(sys.argv[1]).read_text(); assert s.count(old) == 1, "the line to change is not there exactly once"
Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True); Path(sys.argv[2]).write_text(s.replace(old, new)); print("wrote", sys.argv[2])
