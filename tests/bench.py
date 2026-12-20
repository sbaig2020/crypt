"""Benchmark linguistic_codec and crypto_engine.  Run: .venv/bin/python tests/bench.py"""
import math, os, statistics, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import crypto_engine as ce
import linguistic_codec as lc
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

SIZES = [0, 1000, 10_000, 100_000]


def t(f, *a):
    s = time.perf_counter(); r = f(*a); return r, time.perf_counter() - s


def slope(xs, ys):
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if x > 0 and y > 0]
    mx = statistics.mean(p[0] for p in pts); my = statistics.mean(p[1] for p in pts)
    return sum((a - mx) * (b - my) for a, b in pts) / sum((a - mx) ** 2 for a, _ in pts)


def main():
    priv = X25519PrivateKey.generate(); pub = priv.public_key()
    print(f"{'size':>8} {'enc s':>9} {'dec s':>9} {'words':>8} {'chars':>9} {'chr/B':>6} {'encrypt s':>10} {'decrypt s':>10}")
    rows = []
    for n in SIZES:
        data = os.urandom(n)
        ct, te = t(ce.encrypt, pub, data); pt, td = t(ce.decrypt, priv, ct)
        assert pt == data
        txt, enc = t(lc.encode, ct)
        out, dec = t(lc.decode, txt)
        assert out == ct
        words = sum(1 for x in lc._TOKEN.findall(txt) if x not in ",.!?")
        print(f"{n:>8} {enc:9.4f} {dec:9.4f} {words:8d} {len(txt):9d} {len(txt)/max(n,1):6.2f} {te:10.5f} {td:10.5f}")
        rows.append((n, enc, dec))
    r = [x for x in rows if x[0] >= 1000]
    print(f"log-log slope (>=1KB): encode={slope([x[0] for x in r], [x[1] for x in r]):.2f} "
          f"decode={slope([x[0] for x in r], [x[2] for x in r]):.2f}  (1.0 = linear)")


if __name__ == "__main__":
    main()
