"""nets.py with the width of SIREN as an option (Part AA): every hidden layer times --width; and nets_tune.py that knows the option.

    python make_nets_w.py FOLDER        writes FOLDER/nets.py and FOLDER/nets_tune.py
Without --width, or with --width 1, the two programs do what they did: the option is taken out again, so settings and checksums of finished runs agree.
Predictions are made in smaller batches when the network is wide (memory); nothing else changes."""
import sys; from pathlib import Path
here, out = Path(__file__).resolve().parent, Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
def change(name, pairs):
    s = (here / name).read_text()
    for a, b in pairs: assert s.count(a) == 1, (name, a, s.count(a)); s = s.replace(a, b)
    (out / name).write_text(s)
change("nets.py", [
    ("def __init__(s, ch, length, drop):\n        super().__init__(); s.front = nn.Sequential(Sine(ch, 256, True), Sine(256, 256, False), nn.Linear(256, 64)); w, p = (64, 64, 128, 256, 256), 4 if length > 1000 else 2; s.out = 256 * (length // p ** 4)",
     "def __init__(s, ch, length, drop, k=1.):\n        z = lambda n: int(round(n * k)); super().__init__(); s.front = nn.Sequential(Sine(ch, z(256), True), Sine(z(256), z(256), False), nn.Linear(z(256), z(64))); w, p = [z(n) for n in (64, 64, 128, 256, 256)], 4 if length > 1000 else 2; s.out = z(256) * (length // p ** 4)"),
    ("else: s.body = Siren(ch, length, a.drop); k = s.body.out", "else: s.body = Siren(ch, length, a.drop, getattr(a, 'width', 1.)); k = s.body.out"),
    ("torch.from_numpy(idx).cuda().split(512)", "torch.from_numpy(idx).cuda().split(512 if getattr(D.a, 'width', 1.) <= 1 else 64)"),
    ('add("--epochs", type=int, default=100)', 'add("--width", type=float, default=1., help="SIREN: every hidden layer times this"); add("--epochs", type=int, default=100)'),
    ("    return a\n\n\nif __name__", "    if a.width == 1.: del a.width\n    return a\n\n\nif __name__")])
change("nets_tune.py", [
    ('KEYS = ("lr", "wd", "drop", "batch", "scale", "sched", "rate", "rw", "input", "epochs")', 'KEYS = ("lr", "wd", "drop", "batch", "scale", "sched", "rate", "rw", "input", "epochs", "width")'),
    ("mk = (a.batch, a.drop, a.rate, a.rw, a.input, a.win)", "mk = (a.batch, a.drop, a.rate, a.rw, a.input, a.win, a.width)")])
