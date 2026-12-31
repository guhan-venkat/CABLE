"""Raw .set file of a run: from the disk when it is there, else from the public bucket into memory (/dev/shm). The disk of the machine is slower than the network.
Checked against the size and the MD5 sums behind the bucket's ETag (parts of 8 MiB)."""
import hashlib, os, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
B = "https://fcp-indi.s3.amazonaws.com/"; P = "data/Projects/NATVIEW_EEGFMRI/"; M = 8 << 20; LIST = "/data/list/all.tsv"
def entry(rel):
    for l in open(LIST):
        k, s, e, _ = l.rstrip("\n").split("\t")
        if k == P + rel: return k, int(s), e
    raise FileNotFoundError(rel)
def part(k, a, b):
    for t in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(B + urllib.parse.quote(k), headers={"Range": f"bytes={a}-{b}"}), timeout=120) as r: x = r.read()
            assert len(x) == b - a + 1; return x
        except Exception:
            if t == 7: raise
            time.sleep(1 + 2 * t)
def get(rel, root="/data/raw/", ram="/dev/shm/"):
    """path of the file, and whether it has to be deleted after use"""
    k, s, e = entry(rel)
    if os.path.exists(root + rel) and os.path.getsize(root + rel) == s: return root + rel, False
    d = f"{ram}{os.getpid()}_{os.path.basename(rel)}"; f = os.open(d, os.O_CREAT | os.O_RDWR | os.O_TRUNC); os.ftruncate(f, s)
    def one(o): x = part(k, o, min(s, o + 4 * M) - 1); os.pwrite(f, x, o); return [hashlib.md5(x[i:i + M]).digest() for i in range(0, len(x), M)]
    try:
        with ThreadPoolExecutor(6) as ex: H = [h for q in ex.map(one, range(0, s, 4 * M)) for h in q]
        tag = f"{hashlib.md5(b''.join(H)).hexdigest()}-{len(H)}" if "-" in e else None
        assert tag is None or tag == e, (rel, tag, e)
    except Exception: os.close(f); os.remove(d); raise
    os.close(f); return d, True
if __name__ == "__main__":
    import sys
    t = time.time(); d, tmp = get(sys.argv[1], root="/nowhere/"); print(d, os.path.getsize(d), round(time.time() - t, 1), "s")
    if tmp: os.remove(d)
