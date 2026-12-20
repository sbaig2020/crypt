"""Heavy evaluation for the paper: scaling, length leakage, output statistics.

Run on a machine with several cores:  python eval/heavy.py [--quick]  (--quick: fewer samples, still runs the 1 MiB rows)
Writes eval/results/heavy.json and prints a summary.
"""
import collections
import json
import math
import os
import re
import statistics
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import crypto_engine as ce  # noqa: E402
import linguistic_codec as lc  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ed448, mldsa, mlkem, x448  # noqa: E402
from tests.bench import pq_baseline, rsa_baseline  # noqa: E402

QUICK = "--quick" in sys.argv
WORD = re.compile(r"[A-Za-z]+")
_PRIV = ce.EncPrivate(x448.X448PrivateKey.generate(), mlkem.MLKEM1024PrivateKey.generate())
_PUB = _PRIV.public()
_SIGN = ce.SignPrivate(ed448.Ed448PrivateKey.generate(), mldsa.MLDSA87PrivateKey.generate())
_VERIFY = _SIGN.public()


def _timed(f, *a):
    t = time.perf_counter()
    r = f(*a)
    return r, time.perf_counter() - t


def scaling():
    """Unsigned and signed rows: blob size, words, and timings of every stage."""
    rows = []
    for signed in (False, True):
        signer, ver = (_SIGN, _VERIFY) if signed else (None, None)
        for n in [0, 1_000, 10_000, 100_000, 1 << 20]:
            reps = 2 if n >= 100_000 else 5
            msg = os.urandom(n)
            enc_t, dec_t, cd_e, cd_d = [], [], [], []
            for _ in range(reps):
                blob, t1 = _timed(lambda: ce.encrypt(_PUB, msg, signer=signer))
                text, t2 = _timed(lc.encode, blob)
                back, t3 = _timed(lc.decode, text)
                res, t4 = _timed(ce.decrypt, _PRIV, back, ver)
                assert res.message == msg and res.verified == signed
                enc_t.append(t1); cd_e.append(t2); cd_d.append(t3); dec_t.append(t4)
            words = len(WORD.findall(text))
            rows.append(dict(signed=signed, bytes=n, blob=len(blob), words=words, chars=len(text),
                             bits_per_word=8 * len(blob) / words, chars_per_byte=len(text) / max(n, 1),
                             encrypt_s=statistics.median(enc_t), encode_s=statistics.median(cd_e),
                             decode_s=statistics.median(cd_d), decrypt_s=statistics.median(dec_t)))
            print(rows[-1], flush=True)
    return rows


def baseline():
    """v2 vs RSA-OAEP-3072 on a 32-byte payload: keygen, encrypt, decrypt, size."""
    res = dict(v2=pq_baseline(), rsa_oaep_3072=rsa_baseline())
    print(res, flush=True)
    return res


def _sizes(args):
    length, samples = args
    msg = b"a" * length
    sizes = collections.Counter()
    words = collections.Counter()
    for _ in range(samples):
        blob = ce.encrypt(_PUB, msg)
        sizes[len(blob)] += 1
        words[len(WORD.findall(lc.encode(blob)))] += 1
    return length, dict(sizes), dict(words)


def _mutual_information(dists):
    """I(L; S) in bits for uniform prior over the keys of dists (each a Counter of S)."""
    nl = len(dists)
    joint = {}
    for l, d in dists.items():
        tot = sum(d.values())
        for s, c in d.items():
            joint[(l, s)] = c / tot / nl
    ps = collections.Counter()
    for (l, s), p in joint.items():
        ps[s] += p
    return sum(p * math.log2(p / ((1 / nl) * ps[s])) for (l, s), p in joint.items() if p > 0)


def _null_mi(dists, reps=20, seed=0):
    """MI after shuffling length labels: the estimator's bias when there is no leak."""
    import random
    rng = random.Random(seed)
    labels, values = [], []
    for l, d in dists.items():
        for s, c in d.items():
            labels += [l] * c
            values += [s] * c
    out = []
    for _ in range(reps):
        rng.shuffle(values)
        sh = collections.defaultdict(collections.Counter)
        for l, s in zip(labels, values):
            sh[l][s] += 1
        out.append(_mutual_information(sh))
    return statistics.mean(out), max(out)


def _chi2_p(chi2, dof):
    """Upper-tail p-value via the Wilson-Hilferty normal approximation."""
    z = ((chi2 / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof))
    return 0.5 * math.erfc(z / math.sqrt(2))


def leakage(pool):
    samples = 500 if QUICK else 4000
    lengths = list(range(0, 29)) + list(range(29, 93, 4)) + [100, 150, 200, 400, 800, 1600, 3200]
    res = dict(pool.map(lambda_sizes_wrap, [(l, samples) for l in lengths]))
    out = {}
    for name, ls in {"short(need<=min)": range(0, 28),  # need = 5 + len <= 32
                     "mid(min<need<=max)": range(29, 93, 4),
                     "all": lengths}.items():
        ls = list(ls)
        b = {l: res[l][0] for l in ls}
        w = {l: res[l][1] for l in ls}
        nb, nw = _null_mi(b), _null_mi(w)
        out[name] = dict(
            mi_bytes=_mutual_information(b), mi_bytes_null_mean=nb[0], mi_bytes_null_max=nb[1],
            mi_words=_mutual_information(w), mi_words_null_mean=nw[0], mi_words_null_max=nw[1],
            max_possible=math.log2(len(ls)))
    print(out, flush=True)
    return dict(per_length={l: {"sizes": res[l][0], "words": res[l][1]} for l in lengths},
                mutual_information=out, samples_per_length=samples)


def lambda_sizes_wrap(a):
    l, s, w = _sizes(a)
    return l, (s, w)


def _word_stats(seed_and_n):
    _, n = seed_and_n
    cnt = collections.Counter()
    first = collections.Counter()
    for _ in range(n):
        text = lc.encode(ce.encrypt(_PUB, os.urandom(16)))
        ws = [w.lower() for w in WORD.findall(text)]
        cnt.update(ws)
        first[" ".join(ws[:3])] += 1
    return cnt, first


def output_stats(pool):
    per = 200 if QUICK else 2500
    parts = pool.map(_word_stats, [(i, per) for i in range(8)])
    cnt, first = collections.Counter(), collections.Counter()
    for c, f in parts:
        cnt.update(c); first.update(f)
    total = sum(cnt.values())
    ent = -sum(c / total * math.log2(c / total) for c in cnt.values())
    content = {w: c for w, c in cnt.items() if w in lc._WORD2CAT}
    per_cat = {}
    for cat, words in lc._CATS.items():
        cs = [content.get(w, 0) for w in words]
        tot = sum(cs)
        exp = tot / len(words)
        chi2 = sum((c - exp) ** 2 / exp for c in cs) if exp else float("nan")
        per_cat[cat] = dict(n=tot, chi2=chi2, dof=len(words) - 1, p=_chi2_p(chi2, len(words) - 1))
    top_first = first.most_common(5)
    res = dict(tokens=total, unigram_entropy_bits=ent, vocab_used=len(cnt),
               per_category_uniformity=per_cat, most_common_first3=top_first,
               distinct_first3=len(first), messages=8 * per)
    print(res, flush=True)
    return res


def _fuzz(seed):
    import random
    rng = random.Random(seed)
    for _ in range(2000 if QUICK else 20000):
        n = rng.choice([0, 1, 2, 3, rng.randrange(256), rng.randrange(4096)])
        d = rng.randbytes(n)
        assert lc.decode(lc.encode(d)) == d
    return seed


def fuzz(pool):
    t = time.perf_counter()
    seeds = pool.map(_fuzz, range(16))
    return dict(seeds=len(seeds), roundtrips=len(seeds) * (2000 if QUICK else 20000),
                seconds=time.perf_counter() - t)


if __name__ == "__main__":
    results = {"cpu_count": os.cpu_count(), "python": sys.version.split()[0], "quick": QUICK}
    results["scaling"] = scaling()
    results["baseline_vs_rsa"] = baseline()
    with Pool() as pool:
        results["leakage"] = leakage(pool)
        results["output_stats"] = output_stats(pool)
        results["fuzz"] = fuzz(pool)
        print(results["fuzz"], flush=True)
    os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
    path = os.path.join(os.path.dirname(__file__), "results", "heavy.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=1, default=str)
    print("wrote", path)
