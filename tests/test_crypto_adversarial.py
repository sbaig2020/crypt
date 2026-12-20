"""Adversarial tests for crypto_engine (v2 hybrid). Run: .venv/bin/python -m unittest tests.test_crypto_adversarial -v"""
import base64
import hashlib
import os
import secrets
import shutil
import stat
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric import ec, ed448, ed25519, mldsa, mlkem, rsa, x448
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

import crypto_engine as ce

KEM = 56 + 1568  # ct_x || ct_m
OVERHEAD = KEM + 16  # plus the AEAD tag
SIGLEN = 32 + 114 + 4627
MIN_BLOB = OVERHEAD + 1 + 4


def new_enc():
    return ce.EncPrivate(x448.X448PrivateKey.generate(), mlkem.MLKEM1024PrivateKey.generate())


def new_sign():
    return ce.SignPrivate(ed448.Ed448PrivateKey.generate(), mldsa.MLDSA87PrivateKey.generate())


PRIV = new_enc()
PUB = PRIV.public()
SIGN = new_sign()
SIGN2 = new_sign()
LOW_ORDER = ["00" * 56, "01" + "00" * 55]  # X448 identity and a zero-order point


def dec(priv, blob, verify=None):
    return ce.decrypt(priv, blob, verify)


def ct_len(msg, **kw):
    return len(ce.encrypt(PUB, msg, **kw))


def open_inner(priv, blob):
    """Test helper: AEAD-open a blob and return its raw inner plaintext (flag, sig, len, message, padding)."""
    ct_x, ct_m, body = blob[:56], blob[56:KEM], blob[KEM:]
    ss_x = priv.x.exchange(x448.X448PublicKey.from_public_bytes(ct_x))
    pub = priv.public()
    aead, nonce = ce._kdf(priv.m.decapsulate(ct_m), ss_x, ct_x, pub.x.public_bytes_raw(), ct_m, pub.m.public_bytes_raw())
    return aead.decrypt(nonce, body, ct_x + ct_m)


def seal(pub, make_inner):
    """Test helper: a fresh encapsulation to `pub` whose inner plaintext is make_inner(ct_x, ct_m)."""
    eph = x448.X448PrivateKey.generate()
    ct_x = eph.public_key().public_bytes_raw()
    ss_m, ct_m = pub.m.encapsulate()
    aead, nonce = ce._kdf(ss_m, eph.exchange(pub.x), ct_x, pub.x.public_bytes_raw(), ct_m, pub.m.public_bytes_raw())
    return ct_x + ct_m + aead.encrypt(nonce, make_inner(ct_x, ct_m), ct_x + ct_m)


def signed_inner(pub, message, fp_key, ed_key, ml_key):
    """Inner builder signing with arbitrary (possibly mismatched) keys."""
    def make(ct_x, ct_m):
        data = ce._sig_data(pub.fingerprint(), ct_x, ct_m, message)
        return (b"\x01" + fp_key.public().fingerprint() + ed_key.ed.sign(data)
                + ml_key.ml.sign(data, context=b"lingcrypt-v2 sig") + len(message).to_bytes(4, "big") + message)
    return make


class BitFlipAndTamper(unittest.TestCase):
    def _regions(self, msg, **kw):
        blob = ce.encrypt(PUB, msg, **kw)
        self.assertEqual(dec(PRIV, blob).message, msg)
        return blob

    def _must_fail(self, bad, what):
        try:
            out = dec(PRIV, bad)
        except ce.DecryptionError:
            return
        except Exception as e:  # noqa
            self.fail(f"{what}: wrong exception {type(e).__name__}: {e}")
        self.fail(f"{what}: tampered ciphertext accepted, returned {out!r}")

    def test_every_byte_every_region(self):
        for kw in ({}, {"signer": SIGN}):
            blob = self._regions(b"hello world", **kw)
            for i in range(len(blob)):
                b = bytearray(blob)
                b[i] ^= 1 << (i % 8)
                self._must_fail(bytes(b), f"byte {i}")

    def test_every_bit_of_ct_x_and_tag_and_body_head(self):
        blob = self._regions(b"x" * 10)
        spots = list(range(56)) + list(range(KEM, KEM + 40)) + list(range(len(blob) - 24, len(blob)))
        for i in spots:
            for bit in range(8):
                b = bytearray(blob)
                b[i] ^= 1 << bit
                self._must_fail(bytes(b), f"byte {i} bit {bit}")

    def test_regions_named(self):
        blob = self._regions(b"abc")
        for name, i in (("ct_x", 0), ("ct_x_last", 55), ("ct_m", 56), ("ct_m_last", KEM - 1),
                        ("body", KEM), ("tag", len(blob) - 1)):
            b = bytearray(blob)
            b[i] ^= 0x80
            self._must_fail(bytes(b), name)

    def test_empty_and_long_messages(self):
        for msg in (b"", os.urandom(300)):
            blob = self._regions(msg)
            for i in (0, 60, KEM + 3, len(blob) - 1):
                b = bytearray(blob)
                b[i] ^= 1
                self._must_fail(bytes(b), i)

    def test_truncation_every_length_region(self):
        blob = ce.encrypt(PUB, b"truncate me")
        for n in list(range(0, MIN_BLOB + 3)) + list(range(KEM - 2, KEM + 20)) + [len(blob) - 1, len(blob) - 16]:
            exp = ce.CryptoError if n < MIN_BLOB else ce.DecryptionError
            with self.assertRaises(exp, msg=f"len {n}") as cm:
                dec(PRIV, blob[:n])
            if n < MIN_BLOB:
                self.assertNotIsInstance(cm.exception, ce.DecryptionError)

    def test_extension(self):
        blob = ce.encrypt(PUB, b"extend me")
        for n in (1, 2, 15, 16, 17, 64, 129):
            for ext in (b"\x00" * n, os.urandom(n)):
                with self.assertRaises(ce.DecryptionError, msg=f"+{n}"):
                    dec(PRIV, blob + ext)
                with self.assertRaises(ce.CryptoError, msg=f"prefix +{n}"):
                    dec(PRIV, ext + blob)

    def test_wrong_private_key(self):
        blob = ce.encrypt(PUB, b"secret")
        for _ in range(5):
            with self.assertRaises(ce.DecryptionError):
                dec(new_enc(), blob)

    def test_swap_parts_between_messages(self):
        a, b = ce.encrypt(PUB, b"aaaa"), ce.encrypt(PUB, b"bbbb")
        for bad in (a[:56] + b[56:], a[:KEM] + b[KEM:], b[:56] + a[56:KEM] + a[KEM:], a[:56] + b[56:KEM] + a[KEM:]):
            with self.assertRaises(ce.DecryptionError):
                dec(PRIV, bad)

    def test_non_bytes_input_raises_cryptoerror(self):
        for bad in (None, "str", 5, [1, 2]):
            with self.assertRaises(ce.CryptoError, msg=repr(bad)):
                dec(PRIV, bad)

    def test_bytearray_memoryview_ok(self):
        blob = ce.encrypt(PUB, b"mv")
        self.assertEqual(dec(PRIV, bytearray(blob)).message, b"mv")
        self.assertEqual(dec(PRIV, memoryview(blob)).message, b"mv")

    def test_wrong_key_object_types_are_cryptoerror(self):
        blob = ce.encrypt(PUB, b"x")
        for bad in (PRIV.x, PUB, SIGN, None, "p"):
            with self.assertRaises(ce.CryptoError, msg=repr(bad)):
                dec(bad, blob)
        for bad in (PRIV.x.public_key(), PRIV, SIGN, None, "p"):
            with self.assertRaises(ce.CryptoError, msg=repr(bad)):
                ce.encrypt(bad, b"x")
        for bad in (SIGN.ed, SIGN.public(), PRIV, "s"):
            with self.assertRaises(ce.CryptoError, msg=repr(bad)):
                ce.encrypt(PUB, b"x", signer=bad)
        for bad in (SIGN, SIGN.ed, PUB, "v"):
            with self.assertRaises(ce.CryptoError, msg=repr(bad)):
                dec(PRIV, blob, bad)


class HybridIndependence(unittest.TestCase):
    """Both secrets feed the key: knowing only one half of the private bundle must not decrypt."""

    def test_correct_x448_wrong_mlkem(self):
        blob = ce.encrypt(PUB, b"hybrid")
        with self.assertRaises(ce.DecryptionError):
            dec(ce.EncPrivate(PRIV.x, mlkem.MLKEM1024PrivateKey.generate()), blob)

    def test_correct_mlkem_wrong_x448(self):
        blob = ce.encrypt(PUB, b"hybrid")
        with self.assertRaises(ce.DecryptionError):
            dec(ce.EncPrivate(x448.X448PrivateKey.generate(), PRIV.m), blob)

    def test_both_correct(self):
        self.assertEqual(dec(ce.EncPrivate(PRIV.x, PRIV.m), ce.encrypt(PUB, b"hybrid")).message, b"hybrid")

    def test_kdf_depends_on_each_input(self):
        base = [os.urandom(32), os.urandom(56), os.urandom(56), os.urandom(56), os.urandom(1568), os.urandom(1568)]
        k0 = ce._kdf(*base)

        def okm(args):
            return hashlib.shake_256(ce.SUITE + ce._lp(*args)).digest(44)
        self.assertEqual(okm(base)[32:], k0[1])
        for i in range(6):
            alt = list(base)
            alt[i] = bytes([alt[i][0] ^ 1]) + alt[i][1:]
            self.assertNotEqual(okm(alt), okm(base), i)
            self.assertNotEqual(ce._kdf(*alt)[1], k0[1], i)

    def test_kdf_fields_are_length_prefixed(self):
        a = ce._kdf(b"ab", b"c", b"", b"", b"", b"")[1]
        b = ce._kdf(b"a", b"bc", b"", b"", b"", b"")[1]
        self.assertNotEqual(a, b)


class KdfBinding(unittest.TestCase):
    """Frozen vector: changes to SUITE, field order, AAD, padding or the wire format show up here."""
    FROZEN_SHA256 = "878cf3a5d14a01687862e07e029ab9b66649eb9322d202fd6ed06a7149c2d00a"
    FROZEN_OKM = "13017413a44547fa7fb0a668856588923e61e6eac55a8a917e2a0a0447145fafca6fb8eacf4f66a0914b5330"
    SS = bytes(range(32))
    CT = bytes((i * 7) % 256 for i in range(1568))

    def rcpt(self):
        return ce.EncPrivate(x448.X448PrivateKey.from_private_bytes(bytes(range(56, 112))),
                             mlkem.MLKEM1024PrivateKey.from_seed_bytes(bytes(range(64))))

    def pinned(self):
        eph = x448.X448PrivateKey.from_private_bytes(bytes(range(56)))
        return (mock.patch.object(ce, "_x_generate", lambda: eph),
                mock.patch.object(ce, "_kem_encaps", lambda pk: (self.SS, self.CT)),
                mock.patch.object(ce, "_kem_decaps", lambda sk, ct: self.SS),
                mock.patch.object(ce.secrets, "randbelow", lambda n: 7),
                mock.patch.object(ce.os, "urandom", lambda n: bytes(range(n))))

    def test_frozen_vector(self):
        rcpt = self.rcpt()
        p = self.pinned()
        with p[0], p[1], p[2], p[3], p[4]:
            blob = ce.encrypt(rcpt.public(), b"frozen vector", 32, 96)
            self.assertEqual(dec(rcpt, blob).message, b"frozen vector")
        self.assertEqual(hashlib.sha256(blob).hexdigest(), self.FROZEN_SHA256)
        self.assertEqual(len(blob), KEM + 16 + ce.padme(max(5 + 13, 32 + 7)))

    def test_vector_matches_independent_computation(self):
        rcpt = self.rcpt()
        p = self.pinned()
        with p[0], p[1], p[3], p[4]:
            blob = ce.encrypt(rcpt.public(), b"frozen vector", 32, 96)
        lp = lambda *f: b"".join(len(x).to_bytes(4, "big") + x for x in f)  # noqa: E731
        eph = x448.X448PrivateKey.from_private_bytes(bytes(range(56)))
        ct_x = eph.public_key().public_bytes_raw()
        ss_x = eph.exchange(rcpt.x.public_key())
        okm = hashlib.shake_256(
            b"lingcrypt-v2/X448+MLKEM1024/SHAKE256/ChaCha20Poly1305"
            + lp(self.SS, ss_x, ct_x, rcpt.x.public_key().public_bytes_raw(), self.CT,
                 rcpt.m.public_key().public_bytes_raw())).digest(44)
        self.assertEqual(okm.hex(), self.FROZEN_OKM)
        need = 1 + 4 + 13
        inner = b"\x00" + (13).to_bytes(4, "big") + b"frozen vector" + bytes(range(ce.padme(39) - need))
        self.assertEqual(blob, ct_x + self.CT + ChaCha20Poly1305(okm[:32]).encrypt(okm[32:], inner, ct_x + self.CT))

    def test_frozen_fingerprints_and_signed_data(self):
        self.assertEqual(self.rcpt().public().fingerprint().hex(),
                         "1a930c4d982cacbca83dd1f07fc9b250f1cf45eefc7fb5a2f49c0c3493f7b600")
        sk = ce.SignPrivate(ed448.Ed448PrivateKey.from_private_bytes(bytes(range(57))),
                            mldsa.MLDSA87PrivateKey.from_seed_bytes(bytes(range(32))))
        self.assertEqual(sk.public().fingerprint().hex(),
                         "c7bf8fa2dbcc51dc3c7cb232699d68d81759f92046b90d21a492a5c186794f78")
        self.assertEqual(hashlib.sha256(ce._sig_data(b"R" * 32, b"x", b"y", b"msg")).hexdigest(),
                         "357fae244e83f42eb95947002de80a1eb1c3e74b1257a6ae76a06c6f350b7c5b")

    def test_suite_label(self):
        self.assertEqual(ce.SUITE, b"lingcrypt-v2/X448+MLKEM1024/SHAKE256/ChaCha20Poly1305")

    def test_key_nonce_unique_across_encryptions(self):
        seen = set()
        for _ in range(300):
            blob = ce.encrypt(PUB, b"m")
            ct_x, ct_m = blob[:56], blob[56:KEM]
            ss_x = PRIV.x.exchange(x448.X448PublicKey.from_public_bytes(ct_x))
            pub = PRIV.public()
            _, nonce = ce._kdf(PRIV.m.decapsulate(ct_m), ss_x, ct_x, pub.x.public_bytes_raw(), ct_m, pub.m.public_bytes_raw())
            self.assertEqual(len(nonce), 12)
            self.assertNotIn((ct_x, ct_m, nonce), seen)
            seen.add((ct_x, ct_m, nonce))

    def test_demo_keystream_reuse_if_randomness_repeats(self):
        """Characterisation: if ephemeral key AND encapsulation both repeat (RNG failure, VM fork), key and
        nonce repeat -> two-time pad. Nothing here is nonce-misuse resistant."""
        eph = x448.X448PrivateKey.generate()
        ss, ct = PUB.m.encapsulate()
        with mock.patch.object(ce, "_x_generate", lambda: eph), mock.patch.object(ce, "_kem_encaps", lambda pk: (ss, ct)):
            c1 = ce.encrypt(PUB, b"A" * 20, 40, 40)
            c2 = ce.encrypt(PUB, b"B" * 20, 40, 40)
        o = KEM + 1 + 4
        x = bytes(a ^ b for a, b in zip(c1[o:o + 20], c2[o:o + 20]))
        self.assertEqual(x, bytes(a ^ b for a, b in zip(b"A" * 20, b"B" * 20)))

    def test_ephemeral_and_encapsulation_fresh(self):
        blobs = [ce.encrypt(PUB, b"x") for _ in range(200)]
        self.assertEqual(len({b[:56] for b in blobs}), 200)
        self.assertEqual(len({b[56:KEM] for b in blobs}), 200)


class EphemeralKeyAttacks(unittest.TestCase):
    def test_low_order_and_special_points(self):
        for hx in LOW_ORDER:
            for tail in (os.urandom(KEM - 56 + 64), b"\x00" * (KEM - 56 + 64), os.urandom(KEM + 200)):
                with self.assertRaises(ce.DecryptionError, msg=hx):
                    dec(PRIV, bytes.fromhex(hx) + tail[:len(tail)])

    def test_replace_ct_x_on_valid_ciphertext(self):
        blob = ce.encrypt(PUB, b"hi")
        for hx in LOW_ORDER:
            with self.assertRaises(ce.DecryptionError, msg=hx):
                dec(PRIV, bytes.fromhex(hx) + blob[56:])

    def test_encrypt_to_low_order_recipient(self):
        for hx in LOW_ORDER:
            try:
                x = x448.X448PublicKey.from_public_bytes(bytes.fromhex(hx))
            except ValueError:
                continue
            with self.assertRaises(ce.CryptoError, msg=hx):
                ce.encrypt(ce.EncPublic(x, PUB.m), b"x")


class LengthParams(unittest.TestCase):
    def test_bad_range_rejected(self):
        for mn, mx in [(0, 10), (-1, 10), (-5, -1), (10, 5), (0, 0), (5, -1)]:
            with self.assertRaises(ce.CryptoError, msg=(mn, mx)):
                ce.encrypt(PUB, b"x", mn, mx)

    def test_min_eq_max_fixed_length(self):
        lens = {ct_len(os.urandom(secrets.randbelow(20)), min_len=40, max_len=40) for _ in range(100)}
        self.assertEqual(lens, {OVERHEAD + ce.padme(40)})

    def test_min_below_header_roundtrip(self):
        for mn, mx in [(1, 1), (1, 3), (2, 2), (3, 3), (4, 4), (1, 100)]:
            for m in (b"", b"a", b"abc"):
                self.assertEqual(dec(PRIV, ce.encrypt(PUB, m, mn, mx)).message, m)

    def test_empty_message_defaults(self):
        for _ in range(30):
            blob = ce.encrypt(PUB, b"")
            self.assertEqual(dec(PRIV, blob).message, b"")
            self.assertTrue(OVERHEAD + 32 <= len(blob) <= OVERHEAD + 96)

    def test_boundary_sizes_roundtrip(self):
        for n in (0, 1, 26, 27, 28, 90, 91, 92, 95, 96, 97, 1000, 100_000):
            m = os.urandom(n)
            self.assertEqual(dec(PRIV, ce.encrypt(PUB, m)).message, m, n)

    def test_huge_params_raise_cryptoerror(self):
        for mn, mx in [(2**70, 2**70), (1, 2**70), (2**62, 2**62), (2**63, 2**63)]:
            with self.assertRaises(ce.CryptoError, msg=(mn, mx)):
                ce.encrypt(PUB, b"x", mn, mx)

    def test_non_int_params_raise_cryptoerror(self):
        for mn, mx in [(1.5, 10), (1, 10.5), (None, 10), ("1", "2"), (1, None)]:
            with self.assertRaises(ce.CryptoError, msg=(mn, mx)):
                ce.encrypt(PUB, b"x", mn, mx)

    def test_non_bytes_message_raises_cryptoerror(self):
        for m in ("str", None, 5):
            with self.assertRaises(ce.CryptoError, msg=repr(m)):
                ce.encrypt(PUB, m)

    def test_lying_len_uses_real_byte_length(self):
        class Big(bytes):  # claims 4 GiB, holds 0 bytes: the cap and header use the real byte length
            def __len__(self):
                return 2**32
        self.assertEqual(ce.decrypt(PRIV, ce.encrypt(PUB, Big())).message, b"")

    def test_padding_is_random_not_zero(self):
        blob = ce.encrypt(PUB, b"", 192, 192)  # padme(192) == 192
        self.assertEqual(len(blob), OVERHEAD + 192)
        self.assertNotEqual(blob[KEM:], ce.encrypt(PUB, b"", 192, 192)[KEM:])
        inner = open_inner(PRIV, blob)
        self.assertEqual(len(inner), 192)
        self.assertNotEqual(inner[5:], b"\x00" * 187)

    def test_bool_and_over_limit_params_rejected(self):
        for mn, mx in [(True, 10), (1, True), (1, ce.MAX_PAD + 1)]:
            with self.assertRaises(ce.CryptoError, msg=(mn, mx)):
                ce.encrypt(PUB, b"x", mn, mx)

    def test_message_over_limit_rejected(self):
        with mock.patch.object(ce, "MAX_MESSAGE", 10):
            ce.encrypt(PUB, b"x" * 10)
            with self.assertRaises(ce.CryptoError):
                ce.encrypt(PUB, b"x" * 11)

    def test_codec_max_bytes_covers_largest_blob(self):
        import linguistic_codec as lc
        top = ce.padme(max(1 + SIGLEN + 4 + ce.MAX_MESSAGE, ce.MAX_PAD))
        self.assertLessEqual(OVERHEAD + top, lc.MAX_BYTES)


class PaddingDistribution(unittest.TestCase):
    N = 4000

    def _hist(self, msg, n=None, **kw):
        h = {}
        for _ in range(n or self.N):
            L = ct_len(msg, **kw) - OVERHEAD
            h[L] = h.get(L, 0) + 1
        return h

    @staticmethod
    def _expected(lo=32, hi=96):
        """Exact distribution of padme(R) for R uniform on [lo, hi]."""
        e = {}
        for r in range(lo, hi + 1):
            e[ce.padme(r)] = e.get(ce.padme(r), 0) + 1 / (hi - lo + 1)
        return e

    def test_padme_properties(self):
        prev = 0
        for L in range(1, 20000):
            p = ce.padme(L)
            self.assertGreaterEqual(p, L)
            self.assertGreaterEqual(p, prev)  # monotone
            self.assertLessEqual(p, L * 1.125 + 1 if L > 8 else L + 1)  # <= ~12% overhead
            prev = p

    def test_padme_matches_published_definition(self):
        # Nikitin et al., PETS 2019, Algorithm 1 (independent reference + known values)
        def ref(L):
            E = L.bit_length() - 1
            S = E.bit_length()  # floor(log2 E) + 1
            mask = (1 << max(E - S, 0)) - 1
            return (L + mask) & ~mask
        for L, want in {9: 10, 100: 104, 1000: 1024, 1025: 1088, 65537: 67584}.items():
            self.assertEqual(ce.padme(L), want, L)
        for L in range(2, 70000):
            self.assertEqual(ce.padme(L), ref(L), L)

    def test_small_message_distribution(self):
        h = self._hist(b"x" * 10)
        exp = self._expected()
        self.assertEqual(set(h), set(exp), sorted(h))
        chi2 = sum((h.get(k, 0) - self.N * q) ** 2 / (self.N * q) for k, q in exp.items())
        self.assertLess(chi2, 60, f"chi2={chi2:.1f} df={len(exp) - 1}")

    def test_in_range_message_stays_within_max(self):
        """need <= max_len must never exceed padme(max_len)."""
        for ml in (28, 40, 60, 91):  # need = 33..96 <= max
            h = self._hist(b"x" * ml, 1500)
            self.assertLessEqual(max(h), ce.padme(96), f"msg_len={ml} max padded size seen={max(h)}")

    def test_in_range_message_distribution(self):
        """need=45 > min_len: sizes are padme(max(need, R)), never below padme(need)."""
        h = self._hist(b"x" * 40, 3000)
        self.assertGreaterEqual(min(h), ce.padme(45))
        mean = sum(k * v for k, v in h.items()) / sum(h.values())
        r = [ce.padme(max(45, x)) for x in range(32, 97)]
        self.assertAlmostEqual(mean, sum(r) / len(r), delta=2.5)

    def test_length_independent_of_message_length_when_need_le_min(self):
        """need <= min_len: ciphertext length distribution does not depend on message length."""
        def mean(ml):
            h = self._hist(b"x" * ml, 3000)
            return sum(k * v for k, v in h.items()) / sum(h.values())
        a, b = mean(5), mean(27)  # need 10 and 32 (== min_len)
        self.assertAlmostEqual(a, b, delta=3, msg=f"mean(5)={a:.1f} mean(27)={b:.1f}")

    def test_message_above_min_leaks_only_padme_bucket(self):
        h = self._hist(b"x" * 87, 300)  # need 92 -> bucket 96, same as max
        self.assertEqual(set(h), {96})

    def test_oversize_message_size_is_exactly_padme_of_need(self):
        for ml in (200, 5000):
            self.assertEqual(set(self._hist(b"x" * ml, 100)), {ce.padme(ml + 5)})

    def test_same_bucket_messages_indistinguishable(self):
        # 200 and 202 byte messages (need 205, 207) share the 208 bucket; 1000 byte ones do not
        self.assertEqual(set(self._hist(b"x" * 200, 50)), set(self._hist(b"x" * 202, 50)))
        self.assertNotEqual(set(self._hist(b"x" * 200, 50)), set(self._hist(b"x" * 1000, 50)))


class GenerateKeypair(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.d, ignore_errors=True))
        self.priv = os.path.join(self.d, "k.priv")
        self.pub = os.path.join(self.d, "k.pub")

    def mode(self, p):
        return stat.S_IMODE(os.stat(p).st_mode)

    def test_fresh_roundtrip_and_mode(self):
        ce.generate_keypair(self.priv, self.pub)
        self.assertEqual(self.mode(self.priv), 0o600)
        priv, pub = ce.load_private_key(self.priv), ce.load_public_key(self.pub)
        self.assertEqual(ce.decrypt(priv, ce.encrypt(pub, b"m")).message, b"m")

    def test_fresh_mode_with_permissive_umask(self):
        old = os.umask(0)
        try:
            ce.generate_keypair(self.priv, self.pub)
        finally:
            os.umask(old)
        self.assertEqual(self.mode(self.priv), 0o600)

    def test_no_overwrite_priv_exists(self):
        open(self.priv, "w").write("old")
        with self.assertRaises(ce.CryptoError):
            ce.generate_keypair(self.priv, self.pub)
        self.assertEqual(open(self.priv).read(), "old")
        self.assertFalse(os.path.exists(self.pub))

    def test_no_overwrite_pub_exists(self):
        open(self.pub, "w").write("old")
        with self.assertRaises(ce.CryptoError):
            ce.generate_keypair(self.priv, self.pub)
        self.assertFalse(os.path.exists(self.priv))
        self.assertEqual(open(self.pub).read(), "old")

    def test_overwrite_0644_becomes_0600(self):
        open(self.priv, "w").write("old")
        os.chmod(self.priv, 0o644)
        ce.generate_keypair(self.priv, self.pub, overwrite=True)
        self.assertEqual(self.mode(self.priv), 0o600)
        ce.load_private_key(self.priv)

    def test_overwrite_0644_never_world_readable_with_key_bytes(self):
        """A fresh file is created and fchmod'ed to 0600 while still empty."""
        open(self.priv, "w").write("old")
        os.chmod(self.priv, 0o644)
        seen = []
        real = os.fchmod

        def spy(fd, m):
            st = os.fstat(fd)
            seen.append((m, st.st_size))
            return real(fd, m)
        with mock.patch("os.fchmod", spy):
            ce.generate_keypair(self.priv, self.pub, overwrite=True)
        self.assertIn((0o600, 0), seen)
        self.assertTrue(all(size == 0 for _, size in seen), seen)
        self.assertEqual(self.mode(self.priv), 0o600)
        self.assertEqual(self.mode(self.pub), 0o644)

    def test_same_path_for_priv_and_pub(self):
        p = os.path.join(self.d, "same")
        for a, b in ((p, p), (p, p + "/../same")):
            with self.assertRaises(ce.CryptoError):
                ce.generate_keypair(a, b)
        os.symlink(p, p + ".lnk")
        with self.assertRaises(ce.CryptoError):  # different names, same file via symlink
            ce.generate_keypair(p, p + ".lnk", overwrite=True)
        self.assertFalse(os.path.lexists(p))

    def test_failed_pub_write_leaves_no_orphan_private_key(self):
        bad_pub = os.path.join(self.d, "missing_dir", "k.pub")
        with self.assertRaises(ce.CryptoError):
            ce.generate_keypair(self.priv, bad_pub)
        self.assertFalse(os.path.exists(self.priv), "orphan private key left after failed generate_keypair")

    def test_oserror_is_wrapped(self):
        """Unwritable target -> CryptoError, not a raw OSError."""
        with self.assertRaises(ce.CryptoError):
            ce.generate_keypair(os.path.join(self.d, "nodir", "k.priv"), self.pub)

    def test_dangling_symlink_not_followed_without_overwrite(self):
        """overwrite=False must not write through a dangling symlink (os.path.exists is False for it)."""
        target = os.path.join(self.d, "target")
        os.symlink(target, self.priv)
        with self.assertRaises(ce.CryptoError):
            ce.generate_keypair(self.priv, self.pub)
        self.assertFalse(os.path.exists(target), "private key written through symlink to attacker-chosen target")
        self.assertFalse(os.path.exists(self.pub))

    def test_overwrite_refuses_directory(self):
        os.mkdir(self.priv)
        with self.assertRaises(ce.CryptoError):
            ce.generate_keypair(self.priv, self.pub, overwrite=True)
        self.assertTrue(os.path.isdir(self.priv))
        self.assertFalse(os.path.exists(self.pub))

    def test_overwrite_symlink_replaces_link_not_target(self):
        """overwrite=True with priv_path a symlink: chmod/truncate hit the link target."""
        target = os.path.join(self.d, "victim")
        open(target, "w").write("victim data")
        os.chmod(target, 0o644)
        os.symlink(target, self.priv)
        ce.generate_keypair(self.priv, self.pub, overwrite=True)
        self.assertEqual(open(target).read(), "victim data", "symlink target was truncated/overwritten")

    def test_keypairs_are_distinct(self):
        a, b = os.path.join(self.d, "a"), os.path.join(self.d, "b")
        ce.generate_keypair(a, a + ".pub")
        ce.generate_keypair(b, b + ".pub")
        self.assertNotEqual(open(a, "rb").read(), open(b, "rb").read())


P = ser.Encoding.PEM
PK8, SPKI, NOENC = ser.PrivateFormat.PKCS8, ser.PublicFormat.SubjectPublicKeyInfo, ser.NoEncryption()


def priv_pem(*keys, enc=NOENC):
    return b"".join(k.private_bytes(P, PK8, enc) for k in keys)


def pub_pem(*keys):
    return b"".join(k.public_key().public_bytes(P, SPKI) if hasattr(k, "public_key") else k.public_bytes(P, SPKI)
                    for k in keys)


class KeyBundles(unittest.TestCase):
    LOADERS = {
        "enc_pub": ce.load_public_key, "enc_priv": ce.load_private_key,
        "sign_pub": ce.load_sign_public_key, "sign_priv": ce.load_sign_private_key,
    }

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(lambda: shutil.rmtree(self.d, ignore_errors=True))

    def w(self, name, data):
        p = os.path.join(self.d, name)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def good(self):
        return {
            "enc_pub": pub_pem(PRIV.x, PRIV.m), "enc_priv": priv_pem(PRIV.x, PRIV.m),
            "sign_pub": pub_pem(SIGN.ed, SIGN.ml), "sign_priv": priv_pem(SIGN.ed, SIGN.ml),
        }

    def bad(self):
        g = self.good()
        x25 = X25519PrivateKey.generate()
        rk = rsa.generate_private_key(65537, 2048)
        e25 = ed25519.Ed25519PrivateKey.generate()
        p256 = ec.generate_private_key(ec.SECP256R1())
        out = {
            "empty": b"", "garbage": os.urandom(200), "text": b"hello", "nul": b"\x00" * 64,
            "header_only": b"-----BEGIN PRIVATE KEY-----\n-----END PRIVATE KEY-----\n",
            "bad_b64": b"-----BEGIN PUBLIC KEY-----\n!!!!\n-----END PUBLIC KEY-----\n",
            "trailing_garbage_pub": g["enc_pub"] + b"junk\n",
            "leading_garbage_priv": b"note\n" + g["enc_priv"],
            # missing block
            "only_x448_pub": pub_pem(PRIV.x), "only_mlkem_pub": pub_pem(PRIV.m),
            "only_x448_priv": priv_pem(PRIV.x), "only_mlkem_priv": priv_pem(PRIV.m),
            "only_ed448_pub": pub_pem(SIGN.ed), "only_mldsa_priv": priv_pem(SIGN.ml),
            # extra / duplicate
            "enc_pub_plus_ed25519": g["enc_pub"] + pub_pem(e25),
            "enc_priv_plus_x25519": g["enc_priv"] + priv_pem(x25),
            "dup_x448_pub": pub_pem(PRIV.x, PRIV.x), "dup_mlkem_priv": priv_pem(PRIV.m, PRIV.m),
            "triple_pub": g["enc_pub"] + pub_pem(PRIV.x), "enc_and_sign_pub": g["enc_pub"] + g["sign_pub"],
            "dup_ed448_pub": pub_pem(SIGN.ed, SIGN.ed), "dup_mldsa_priv": priv_pem(SIGN.ml, SIGN.ml),
            # wrong types
            "x25519_pub_pair": pub_pem(x25, PRIV.m), "x25519_priv_pair": priv_pem(x25, PRIV.m),
            "rsa_pub_pair": pub_pem(rk, PRIV.m), "rsa_priv_pair": priv_pem(rk, SIGN.ml),
            "ed25519_pub_pair": pub_pem(e25, SIGN.ml), "ed25519_priv_pair": priv_pem(e25, SIGN.ml),
            "p256_pair": pub_pem(p256, PRIV.m), "p256_sec1": p256.private_bytes(P, ser.PrivateFormat.TraditionalOpenSSL, NOENC),
            "x448_ed448_mix": pub_pem(PRIV.x, SIGN.ed),
            # swapped public/private and mixed
            "pub_priv_mix": pub_pem(PRIV.x) + priv_pem(PRIV.m),
            "der_pub": PRIV.x.public_key().public_bytes(ser.Encoding.DER, SPKI),
            "truncated_priv": g["enc_priv"][:len(g["enc_priv"]) // 2],
            "truncated_pub": g["enc_pub"][:len(g["enc_pub"]) // 2],
        }
        # unknown OID inside an otherwise valid-looking block
        der = PRIV.x.public_key().public_bytes(ser.Encoding.DER, SPKI)
        bad = der.replace(bytes.fromhex("2b656f"), bytes.fromhex("2b6570"))  # X448 OID 1.3.101.111 -> Ed25519 OID
        out["x448_oid_swapped"] = b"-----BEGIN PUBLIC KEY-----\n" + base64.encodebytes(bad) + b"-----END PUBLIC KEY-----\n"
        return out

    def test_good_bundles_load_with_right_loader_only(self):
        for gname, data in self.good().items():
            p = self.w(gname, data)
            for lname, loader in self.LOADERS.items():
                if lname == gname:
                    self.assertTrue(loader(p))
                else:  # signing bundle as encryption key and vice versa, public as private, ...
                    with self.assertRaises(ce.CryptoError, msg=f"{gname} via {lname}"):
                        loader(p)

    def test_everything_bad_is_cryptoerror_never_other(self):
        for name, data in self.bad().items():
            p = self.w(name, data)
            for lname, loader in self.LOADERS.items():
                try:
                    loader(p)
                except ce.CryptoError:
                    continue
                except Exception as e:  # noqa
                    self.fail(f"{name} via {lname}: {type(e).__module__}.{type(e).__name__}: {e}")
                self.fail(f"{name} via {lname}: accepted")

    def test_loaded_types(self):
        g = self.good()
        k = ce.load_private_key(self.w("a", g["enc_priv"]))
        self.assertIsInstance(k, ce.EncPrivate)
        self.assertIsInstance(k.x, x448.X448PrivateKey)
        self.assertIsInstance(k.m, mlkem.MLKEM1024PrivateKey)
        self.assertIsInstance(ce.load_public_key(self.w("b", g["enc_pub"])).m, mlkem.MLKEM1024PublicKey)
        s = ce.load_sign_private_key(self.w("c", g["sign_priv"]))
        self.assertIsInstance(s.ed, ed448.Ed448PrivateKey)
        self.assertIsInstance(s.ml, mldsa.MLDSA87PrivateKey)

    def test_block_order_does_not_matter(self):
        pub = ce.load_public_key(self.w("rev", pub_pem(PRIV.m, PRIV.x)))
        self.assertEqual(pub.fingerprint(), PUB.fingerprint())
        self.assertEqual(dec(PRIV, ce.encrypt(pub, b"order")).message, b"order")

    def test_missing_dir_unreadable_nonstr_paths(self):
        for p in (os.path.join(self.d, "nope"), self.d, "", None, "a\x00b", 12345 + 10**9):
            for f in self.LOADERS.values():
                try:
                    f(p)
                except ce.CryptoError:
                    continue
                except Exception as e:  # noqa
                    self.fail(f"{f.__name__}({p!r}): {type(e).__name__}: {e}")
                self.fail(f"{f.__name__}({p!r}) succeeded")
        p = self.w("noperm", self.good()["enc_priv"])
        os.chmod(p, 0)
        if os.geteuid() != 0:
            with self.assertRaises(ce.CryptoError):
                ce.load_private_key(p)

    def test_oversized_key_file(self):
        with self.assertRaises(ce.CryptoError):
            ce.load_public_key(self.w("big", b"x" * ((1 << 20) + 1)))

    def test_fingerprint_properties(self):
        fp = PUB.fingerprint()
        self.assertEqual(len(fp), 32)
        self.assertEqual(fp, PRIV.public().fingerprint())
        self.assertNotEqual(fp, SIGN.public().fingerprint())
        self.assertNotEqual(fp, ce.EncPublic(PUB.x, new_enc().m.public_key()).fingerprint())
        self.assertNotEqual(fp, ce.EncPublic(new_enc().x.public_key(), PUB.m).fingerprint())
        lp = ce._lp(PUB.x.public_bytes_raw(), PUB.m.public_bytes_raw())
        self.assertEqual(fp, hashlib.shake_256(b"lingcrypt-v2 fp" + lp).digest(32))
        s = ce.fp_str(fp)
        self.assertEqual(s.replace(" ", ""), fp.hex())
        self.assertEqual(len(s.split()), 8)


class Passphrase(unittest.TestCase):
    PW = b"correct horse"

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(lambda: shutil.rmtree(self.d, ignore_errors=True))
        self.priv, self.pub = os.path.join(self.d, "p.priv"), os.path.join(self.d, "p.pub")
        # 14 is the lowest log2_n the loader accepts; keeps the suite fast
        patcher = mock.patch.object(ce, "SCRYPT_LOG2_N", 14)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _der(self):
        lines = open(self.priv, "rb").read().strip().split(b"\n")
        return bytearray(base64.b64decode(b"".join(lines[1:-1])))

    def _write(self, der):
        b64 = base64.b64encode(bytes(der))
        body = b"\n".join(b64[i:i + 64] for i in range(0, len(b64), 64))
        open(self.priv, "wb").write(b"-----BEGIN LINGCRYPT ENCRYPTED PRIVATE KEY-----\n" + body
                                    + b"\n-----END LINGCRYPT ENCRYPTED PRIVATE KEY-----\n")

    def test_defaults(self):
        # setUp lowers log2_n for speed, so read the shipped constants from source
        src = open(ce.__file__).read()
        self.assertIn("SCRYPT_LOG2_N, SCRYPT_R, SCRYPT_P = 17, 8, 1", src)

    def test_enc_keypair_correct_wrong_missing(self):
        fp = ce.generate_keypair(self.priv, self.pub, passphrase=self.PW)
        data = open(self.priv, "rb").read()
        self.assertEqual(data.count(b"BEGIN LINGCRYPT ENCRYPTED PRIVATE KEY"), 1)
        self.assertNotIn(b"PRIVATE KEY-----\nMII", data)
        pub = ce.load_public_key(self.pub)
        self.assertEqual(pub.fingerprint(), fp)
        priv = ce.load_private_key(self.priv, self.PW)
        self.assertEqual(dec(priv, ce.encrypt(pub, b"pp")).message, b"pp")
        with self.assertRaises(ce.PassphraseRequired):
            ce.load_private_key(self.priv)
        for wrong in (b"wrong", b"correct horse ", b"x"):
            with self.assertRaises(ce.CryptoError) as cm:
                ce.load_private_key(self.priv, wrong)
            self.assertNotIsInstance(cm.exception, ce.PassphraseRequired)
            self.assertIn("wrong passphrase or corrupt key", str(cm.exception))

    def test_sign_keypair_passphrase(self):
        fp = ce.generate_sign_keypair(self.priv, self.pub, passphrase=self.PW)
        self.assertEqual(ce.load_sign_public_key(self.pub).fingerprint(), fp)
        with self.assertRaises(ce.PassphraseRequired):
            ce.load_sign_private_key(self.priv)
        with self.assertRaises(ce.CryptoError):
            ce.load_sign_private_key(self.priv, b"nope")
        s = ce.load_sign_private_key(self.priv, self.PW)
        self.assertEqual(s.public().fingerprint(), fp)

    def test_no_plaintext_key_material_in_file(self):
        ce.generate_keypair(self.priv, self.pub, passphrase=self.PW)
        data = open(self.priv, "rb").read()
        self.assertNotIn(b"BEGIN PRIVATE KEY", data)
        k = ce.load_private_key(self.priv, self.PW)
        pem = k.x.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption())
        for blob in (k.x.private_bytes_raw(), k.m.private_bytes_raw(), pem.split(b"\n")[1]):
            self.assertNotIn(blob, data)
            self.assertNotIn(base64.b64encode(blob), data)
        self.assertNotIn(self.PW, data)

    def test_tampering_any_region_rejected(self):
        ce.generate_keypair(self.priv, self.pub, passphrase=self.PW)
        der = self._der()
        # magic | salt 5..21 | params 21..24 | nonce 24..36 | ciphertext
        for name, idx in (("salt", 5), ("log2_n", 21), ("r", 22), ("p", 23), ("nonce", 24),
                          ("ct-first", 36), ("ct-mid", len(der) // 2), ("tag", len(der) - 1), ("magic", 0)):
            bad = bytearray(der)
            bad[idx] ^= 0x01
            self._write(bad)
            with self.assertRaises(ce.CryptoError, msg=name):
                ce.load_private_key(self.priv, self.PW)
        self._write(der[:-1])  # truncated
        with self.assertRaises(ce.CryptoError):
            ce.load_private_key(self.priv, self.PW)
        self._write(der)  # the untouched file still opens
        ce.load_private_key(self.priv, self.PW)

    def test_out_of_range_params_rejected(self):
        ce.generate_keypair(self.priv, self.pub, passphrase=self.PW)
        der = self._der()
        for idx, val in ((21, 13), (21, 21), (21, 255), (22, 0), (22, 17), (23, 0), (23, 5)):
            bad = bytearray(der)
            bad[idx] = val
            self._write(bad)
            with self.assertRaises(ce.CryptoError, msg=(idx, val)) as cm:
                ce.load_private_key(self.priv, self.PW)
            self.assertIn("out of the accepted range", str(cm.exception))

    def test_legacy_pkcs8_encrypted_rejected(self):
        k = ce.EncPrivate(x448.X448PrivateKey.generate(), mlkem.MLKEM1024PrivateKey.generate())
        enc = ser.BestAvailableEncryption(self.PW)
        open(self.priv, "wb").write(b"".join(
            x.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, enc) for x in (k.x, k.m)))
        with self.assertRaises(ce.CryptoError) as cm:
            ce.load_private_key(self.priv, self.PW)
        self.assertNotIsInstance(cm.exception, ce.PassphraseRequired)
        self.assertIn("unsupported encrypted-key format", str(cm.exception))

    def test_passphrase_ignored_for_unencrypted_key(self):
        ce.generate_keypair(self.priv, self.pub)
        self.assertIsInstance(ce.load_private_key(self.priv, b"unused"), ce.EncPrivate)

    def test_bad_passphrase_values_at_keygen(self):
        for bad in (b"", "str", 5, []):
            with self.assertRaises(ce.CryptoError, msg=repr(bad)):
                ce.generate_keypair(self.priv, self.pub, passphrase=bad)
            self.assertFalse(os.path.lexists(self.priv) or os.path.lexists(self.pub))

    def test_error_does_not_leak_passphrase(self):
        ce.generate_keypair(self.priv, self.pub, passphrase=self.PW)
        for pw in (None, b"secretguess"):
            with self.assertRaises(ce.CryptoError) as cm:
                ce.load_private_key(self.priv, pw)
            self.assertNotIn("secretguess", str(cm.exception))
            self.assertNotIn("secretguess", str(cm.exception.__cause__))


class Signatures(unittest.TestCase):
    MSG = b"signed apple"

    def signed(self, msg=None, pub=PUB, signer=SIGN):
        return ce.encrypt(pub, self.MSG if msg is None else msg, signer=signer)

    def test_valid_verify(self):
        r = dec(PRIV, self.signed(), SIGN.public())
        self.assertEqual((r.message, r.signer_fp, r.verified), (self.MSG, SIGN.public().fingerprint(), True))

    def test_signed_without_verify_reports_unverified(self):
        r = dec(PRIV, self.signed())
        self.assertEqual((r.message, r.signer_fp, r.verified), (self.MSG, SIGN.public().fingerprint(), False))

    def test_unsigned_result(self):
        r = dec(PRIV, ce.encrypt(PUB, b"plain"))
        self.assertEqual((r.message, r.signer_fp, r.verified), (b"plain", None, False))

    def test_unsigned_with_verify_is_error(self):
        with self.assertRaisesRegex(ce.DecryptionError, "not signed"):
            dec(PRIV, ce.encrypt(PUB, b"plain"), SIGN.public())

    def test_wrong_verify_key(self):
        with self.assertRaisesRegex(ce.DecryptionError, "signature verification failed"):
            dec(PRIV, self.signed(), SIGN2.public())

    def test_both_signatures_are_required(self):
        """fp matches S1 but one of the two signatures comes from another key: must fail."""
        for ed_key, ml_key in ((SIGN2, SIGN), (SIGN, SIGN2)):
            blob = seal(PUB, signed_inner(PUB, self.MSG, SIGN, ed_key, ml_key))
            with self.assertRaisesRegex(ce.DecryptionError, "signature verification failed"):
                dec(PRIV, blob, SIGN.public())
            self.assertFalse(dec(PRIV, blob).verified)
        ok = seal(PUB, signed_inner(PUB, self.MSG, SIGN, SIGN, SIGN))  # helper itself produces valid messages
        self.assertTrue(dec(PRIV, ok, SIGN.public()).verified)

    def test_half_matching_verify_bundle_rejected(self):
        blob = self.signed()
        for v in (ce.SignPublic(SIGN.ed.public_key(), SIGN2.ml.public_key()),
                  ce.SignPublic(SIGN2.ed.public_key(), SIGN.ml.public_key())):
            with self.assertRaises(ce.DecryptionError):
                dec(PRIV, blob, v)

    def test_tampered_signature_bytes_inside(self):
        blob = self.signed()
        inner = open_inner(PRIV, blob)
        self.assertEqual(inner[0], 1)
        regions = {"fp": 1, "fp_last": 32, "ed": 33, "ed_last": 33 + 113, "mldsa": 33 + 114, "mldsa_mid": 33 + 114 + 2000,
                   "mldsa_last": 33 + 114 + 4626}
        for name, i in regions.items():
            bad = bytearray(inner)
            bad[i] ^= 1
            forged = seal(PUB, lambda ct_x, ct_m, bad=bytes(bad): bad)
            with self.assertRaisesRegex(ce.DecryptionError, "signature verification failed", msg=name):
                dec(PRIV, forged, SIGN.public())
            self.assertEqual(dec(PRIV, forged).message, self.MSG)  # without --verify nothing is checked

    def test_tampered_message_inside(self):
        inner = bytearray(open_inner(PRIV, self.signed()))
        inner[1 + SIGLEN + 4] ^= 1  # first message byte
        forged = seal(PUB, lambda a, b: bytes(inner))
        with self.assertRaisesRegex(ce.DecryptionError, "signature verification failed"):
            dec(PRIV, forged, SIGN.public())

    def test_forwarding_attack_to_other_recipient(self):
        """A decrypts a message signed for A and re-encrypts the same inner (with the signature) to B."""
        a, b = new_enc(), new_enc()
        blob_a = self.signed(pub=a.public())
        self.assertTrue(dec(a, blob_a, SIGN.public()).verified)
        inner = open_inner(a, blob_a)
        forwarded = seal(b.public(), lambda ct_x, ct_m: inner)
        self.assertEqual(dec(b, forwarded).message, self.MSG)  # decrypts fine ...
        with self.assertRaisesRegex(ce.DecryptionError, "signature verification failed"):
            dec(b, forwarded, SIGN.public())  # ... but the signature is bound to A and A's ciphertext
        self.assertFalse(dec(b, forwarded).verified)

    def test_replay_to_same_recipient_new_ciphertext(self):
        inner = open_inner(PRIV, self.signed())
        replay = seal(PUB, lambda ct_x, ct_m: inner)
        with self.assertRaisesRegex(ce.DecryptionError, "signature verification failed"):
            dec(PRIV, replay, SIGN.public())

    def test_unknown_flag_and_short_payloads(self):
        for inner in (b"\x02" + b"\x00\x00\x00\x00" + b"p" * 40, b"\xff" * 50):
            with self.assertRaises(ce.DecryptionError):
                dec(PRIV, seal(PUB, lambda a, b, i=inner: i))
        short_signed = b"\x01" + b"\x00" * 100  # flag says signed but there is no room for signatures
        with self.assertRaises(ce.DecryptionError):
            dec(PRIV, seal(PUB, lambda a, b: short_signed + b"\x00" * 40))
        bad_len = b"\x00" + (10**6).to_bytes(4, "big") + b"short" + b"\x00" * 30
        with self.assertRaises(ce.DecryptionError):
            dec(PRIV, seal(PUB, lambda a, b: bad_len))

    def test_signed_blob_flip_anywhere_fails(self):
        blob = self.signed()
        for i in range(0, len(blob), 53):
            b = bytearray(blob)
            b[i] ^= 1
            with self.assertRaises(ce.DecryptionError, msg=i):
                dec(PRIV, bytes(b), SIGN.public())

    def test_signed_data_binds_recipient_and_ciphertext(self):
        d = ce._sig_data(PUB.fingerprint(), b"x" * 56, b"m" * 1568, b"msg")
        for alt in (ce._sig_data(new_enc().public().fingerprint(), b"x" * 56, b"m" * 1568, b"msg"),
                    ce._sig_data(PUB.fingerprint(), b"y" * 56, b"m" * 1568, b"msg"),
                    ce._sig_data(PUB.fingerprint(), b"x" * 56, b"n" * 1568, b"msg"),
                    ce._sig_data(PUB.fingerprint(), b"x" * 56, b"m" * 1568, b"msh")):
            self.assertNotEqual(d, alt)

    def test_signature_context_is_used(self):
        """An ML-DSA signature with another context must not verify."""
        def make(ct_x, ct_m):
            data = ce._sig_data(PUB.fingerprint(), ct_x, ct_m, b"m")
            return (b"\x01" + SIGN.public().fingerprint() + SIGN.ed.sign(data) + SIGN.ml.sign(data, context=b"other")
                    + (1).to_bytes(4, "big") + b"m")
        with self.assertRaises(ce.DecryptionError):
            dec(PRIV, seal(PUB, make), SIGN.public())

    def test_signed_message_lengths(self):
        for n in (0, 1, 100, 5000):
            m = os.urandom(n)
            self.assertEqual(dec(PRIV, ce.encrypt(PUB, m, signer=SIGN), SIGN.public()).message, m)


class SizeTable(unittest.TestCase):
    def test_unsigned_apple(self):
        sizes = {len(ce.encrypt(PUB, b"apple")) for _ in range(300)}
        self.assertTrue(all(OVERHEAD + 32 <= s <= OVERHEAD + 96 for s in sizes), sorted(sizes))
        self.assertTrue(all((s - OVERHEAD) == ce.padme(s - OVERHEAD) for s in sizes))
        self.assertGreater(len(sizes), 3)

    def test_signed_apple(self):
        need = 1 + SIGLEN + 4 + 5
        sizes = {len(ce.encrypt(PUB, b"apple", signer=SIGN)) for _ in range(20)}
        self.assertEqual(sizes, {OVERHEAD + ce.padme(need)})
        self.assertEqual(SIGLEN, 4773)  # 32 fp + 114 Ed448 + 4627 ML-DSA-87

    def test_fixed_overheads(self):
        self.assertEqual(KEM, 1624)
        self.assertEqual(len(ce.encrypt(PUB, b"", 1, 1)), OVERHEAD + 5)


if __name__ == "__main__":
    unittest.main()
