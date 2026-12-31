"""A check after the fact, NOT part of the locked test: the networks of H3 again, with their stopping people scored six times as often.
Why: one epoch of H3 has about 1,150 steps, one epoch of the familiar sets (part D) about 190. The networks of part D were best after 800 to 1,300 steps, so in H3
the first chance to stop comes late, and 10 of the 30 networks were best at that first chance. This could make the networks look worse than they are.
What changes: every epoch is cut into PARTS = 6 pieces, and the stopping people are scored after each piece. Seeds, shuffles, steps and settings stay, so each training is the same
one as before, looked at more often; every sixth score must equal the stored one (checked by fine_check.py). Patience is 5 whole epochs as before (--patience 30), --epochs 600.
Written down before any result of it (12/29 16:02 UTC): the networks gain 0 to +.005 on the test people, and the linear estimator stays ahead by +.02 to +.03.
If its lead falls below +.01, the low end of the locked range, the text on H3 has to say that the lead depends on how often the networks may stop.
    python nets_fine.py (arguments of nets.py) --epochs 600 --patience 30"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nets
PARTS, whole = 6, nets.Data.batches


def batches(s, a, rng):
    if getattr(s, "owner", None) is not rng: s.owner, s.left = rng, []                      # a new run (or the warm-up) brings its own generator
    if not s.left: b = whole(s, a, rng); s.left = [b[i * len(b) // PARTS:(i + 1) * len(b) // PARTS] for i in range(PARTS)]
    return s.left.pop(0)


if __name__ == "__main__": nets.Data.batches = batches; nets.queue(nets.options())
