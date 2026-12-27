"""Benchmark linguistic_codec and crypto_engine (v2 hybrid).  Run: .venv/bin/python tests/bench.py"""
import math, os, statistics, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import crypto_engine as ce
import linguistic_codec as lc
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ed448, mldsa, mlkem, padding, rsa, x448

SIZES = [0, 1000, 10_000, 100_000]


def t(f, *a):
    s = time.perf_counter(); r = f(*a); return r, time.perf_counter() - s


def med(f, n):
    return statistics.median(t(f)[1] for _ in range(n))


def slope(xs, ys):
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if x > 0 and y > 0]
    mx = statistics.mean(p[0] for p in pts); my = statistics.mean(p[1] for p in pts)
    return sum((a - mx) * (b - my) for a, b in pts) / sum((a - mx) ** 2 for a, _ in pts)


def new_keys():
    return (ce.EncPrivate(x448.X448PrivateKey.generate(), mlkem.MLKEM1024PrivateKey.generate()),
            ce.SignPrivate(ed448.Ed448PrivateKey.generate(), mldsa.MLDSA87PrivateKey.generate()))


def rsa_baseline(reps=20, keygens=3):
    """RSA-OAEP-3072 (SHA-256) via cryptography: keygen, encrypt/decrypt of a 32-byte key, ciphertext size."""
    oaep = padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None)
    kg = [t(rsa.generate_private_key, 65537, 3072)[1] for _ in range(keygens)]
    key = rsa.generate_private_key(65537, 3072)
    pub, secret = key.public_key(), os.urandom(32)
    ct = pub.encrypt(secret, oaep)
    assert key.decrypt(ct, oaep) == secret
    return dict(keygen_s=statistics.median(kg), encrypt_s=med(lambda: pub.encrypt(secret, oaep), reps),
                decrypt_s=med(lambda: key.decrypt(ct, oaep), reps), ciphertext_bytes=len(ct))


def pq_baseline(reps=20, keygens=5):
    """Same measurements for v2: keygen (encryption / signing bundle), encrypt/decrypt of a 32-byte message."""
    kg_e = statistics.median(t(lambda: ce.EncPrivate(x448.X448PrivateKey.generate(), mlkem.MLKEM1024PrivateKey.generate()))[1] for _ in range(keygens))
    kg_s = statistics.median(t(lambda: ce.SignPrivate(ed448.Ed448PrivateKey.generate(), mldsa.MLDSA87PrivateKey.generate()))[1] for _ in range(keygens))
    priv, sk = new_keys(); pub = priv.public(); spub = sk.public(); m = os.urandom(32)
    ct, ct_s = ce.encrypt(pub, m), ce.encrypt(pub, m, signer=sk)
    out = dict(keygen_enc_s=kg_e, keygen_sign_s=kg_s,
               encrypt_s=med(lambda: ce.encrypt(pub, m), reps), decrypt_s=med(lambda: ce.decrypt(priv, ct), reps),
               encrypt_signed_s=med(lambda: ce.encrypt(pub, m, signer=sk), reps),
               decrypt_verify_s=med(lambda: ce.decrypt(priv, ct_s, spub), reps),
               blob_bytes=len(ct), blob_signed_bytes=len(ct_s))
    return out


def main():
    priv, sk = new_keys(); pub, spub = priv.public(), sk.public()
    for label, signer, ver in (("unsigned", None, None), ("signed", sk, spub)):
        print(f"--- {label}")
        print(f"{'size':>8} {'enc s':>9} {'dec s':>9} {'words':>8} {'chars':>9} {'chr/B':>6} {'encrypt s':>10} {'decrypt s':>10}")
        rows = []
        for n in SIZES:
            data = os.urandom(n)
            ct, te = t(lambda: ce.encrypt(pub, data, signer=signer)); pt, td = t(ce.decrypt, priv, ct, ver)
            assert pt.message == data and pt.verified == (signer is not None)
            txt, enc = t(lc.encode, ct)
            out, dec = t(lc.decode, txt)
            assert out == ct
            words = sum(1 for x in lc._TOKEN.findall(txt) if x not in ",.!?")
            print(f"{n:>8} {enc:9.4f} {dec:9.4f} {words:8d} {len(txt):9d} {len(txt)/max(n,1):6.2f} {te:10.5f} {td:10.5f}")
            rows.append((n, enc, dec))
        r = [x for x in rows if x[0] >= 1000]
        print(f"log-log slope (>=1KB): encode={slope([x[0] for x in r], [x[1] for x in r]):.2f} "
              f"decode={slope([x[0] for x in r], [x[2] for x in r]):.2f}  (1.0 = linear)")
    print("--- v2 hybrid vs RSA-OAEP-3072 (32-byte payload)")
    print("v2 :", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in pq_baseline().items()})
    print("rsa:", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rsa_baseline().items()})


if __name__ == "__main__":
    main()
