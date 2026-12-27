"""Attacker-style tests for the v2 hybrid scheme. Run: .venv/bin/python -m unittest tests.test_pq_attacks -v"""
import array
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric import ed448, mldsa, mlkem, x448

import crypto_engine as ce
from linguistic_codec import encode

X, M, KEM = 56, 1568, 56 + 1568
PYTHON = sys.executable


def new_enc():
    return ce.EncPrivate(x448.X448PrivateKey.generate(), mlkem.MLKEM1024PrivateKey.generate())


def new_sign():
    return ce.SignPrivate(ed448.Ed448PrivateKey.generate(), mldsa.MLDSA87PrivateKey.generate())


A, B, C = new_enc(), new_enc(), new_enc()
S1, S2 = new_sign(), new_sign()
MSG = b"attack at dawn"


def pem_priv(k):
    return k.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption())


def pem_pub(k):
    return k.public_bytes(ser.Encoding.PEM, ser.PublicFormat.SubjectPublicKeyInfo)


def flip(b, i, mask=1):
    return b[:i] + bytes([b[i] ^ mask]) + b[i + 1:]


def fails(tc, priv, blob, verify=None):
    with tc.assertRaises(ce.CryptoError):
        ce.decrypt(priv, blob, verify)


def seal(pub, inner):
    """Build a validly authenticated blob around an arbitrary inner payload."""
    eph = x448.X448PrivateKey.generate()
    ct_x = eph.public_key().public_bytes_raw()
    ss_x = eph.exchange(pub.x)
    ss_m, ct_m = pub.m.encapsulate()
    aead, nonce = ce._kdf(ss_m, ss_x, ct_x, pub.x.public_bytes_raw(), ct_m, pub.m.public_bytes_raw())
    return ct_x + ct_m + aead.encrypt(nonce, inner, ct_x + ct_m)


class Malleability(unittest.TestCase):
    def test_every_region_flip(self):
        blob = ce.encrypt(A.public(), MSG)
        n = len(blob)
        idx = sorted({0, 1, 55, 56, 57, KEM - 1, KEM, KEM + 1, n - 17, n - 16, n - 1}
                     | set(range(0, n, 97)))
        for i in idx:
            for mask in (1, 0x80, 0xFF):
                with self.subTest(i=i, mask=mask):
                    fails(self, A, flip(blob, i, mask))

    def test_truncate_extend(self):
        blob = ce.encrypt(A.public(), MSG)
        for cut in (1, 2, 15, 16, 17, 100, len(blob) - KEM - 1, len(blob) - KEM, len(blob) - X, len(blob) - 1):
            with self.subTest(cut=cut):
                fails(self, A, blob[:-cut] if cut < len(blob) else b"")
        for extra in (b"\x00", b"\x00" * 16, os.urandom(64)):
            fails(self, A, blob + extra)
        fails(self, A, b"")
        fails(self, A, b"\x00" * (KEM + 21))
        fails(self, A, blob[1:])
        fails(self, A, b"\x00" + blob)

    def test_splice_regions(self):
        b1, b2 = ce.encrypt(A.public(), b"one"), ce.encrypt(A.public(), b"two")
        self.assertEqual(ce.decrypt(A, b1).message, b"one")
        x1, m1, t1 = b1[:X], b1[X:KEM], b1[KEM:]
        x2, m2, t2 = b2[:X], b2[X:KEM], b2[KEM:]
        for name, blob in {"ctx1+ctm2": x1 + m2 + t1, "ctx2+ctm1": x2 + m1 + t1,
                           "ctx1+ctm2+tail2": x1 + m2 + t2, "ctx2+ctm1+tail2": x2 + m1 + t2,
                           "ctx1+ctm1+tail2": x1 + m1 + t2, "swap tail only": x2 + m2 + t1,
                           "tag swap": b1[:-16] + b2[-16:]}.items():
            with self.subTest(name):
                fails(self, A, blob)

    def test_replay_decrypts(self):
        """Expected (replay protection out of scope): identical blob decrypts every time."""
        blob = ce.encrypt(A.public(), MSG)
        for _ in range(3):
            self.assertEqual(ce.decrypt(A, blob).message, MSG)

    def test_cross_recipient(self):
        blob = ce.encrypt(A.public(), MSG)
        fails(self, B, blob)
        # mix recipients' KEM parts: ct_x from A's message, ct_m from B's
        bB = ce.encrypt(B.public(), MSG)
        fails(self, A, blob[:X] + bB[X:KEM] + blob[KEM:])
        fails(self, B, blob[:X] + bB[X:KEM] + blob[KEM:])
        fails(self, B, bB[:X] + blob[X:KEM] + bB[KEM:])


class HybridIndependence(unittest.TestCase):
    def test_half_keys_always_fail(self):
        for _ in range(8):
            blob = ce.encrypt(A.public(), MSG)
            fails(self, ce.EncPrivate(A.x, B.m), blob)  # right X448, wrong ML-KEM
            fails(self, ce.EncPrivate(B.x, A.m), blob)  # wrong X448, right ML-KEM

    def test_mlkem_broken_attacker_knows_ss_m(self):
        seen = {}
        orig = ce._kem_encaps

        def spy(pk):
            ss, ct = orig(pk)
            seen["ss_m"] = ss
            return ss, ct

        with mock.patch.object(ce, "_kem_encaps", spy):
            blob = ce.encrypt(A.public(), MSG)
        ss_m = seen["ss_m"]
        att = ce.EncPrivate(x448.X448PrivateKey.generate(), A.m)  # attacker has ML-KEM secret entirely
        fails(self, att, blob)
        with mock.patch.object(ce, "_kem_decaps", lambda sk, ct: ss_m):
            fails(self, ce.EncPrivate(x448.X448PrivateKey.generate(), B.m), blob)
        # direct key derivation with ss_x guessed
        ct_x, ct_m, body = blob[:X], blob[X:KEM], blob[KEM:]
        pub = A.public()
        for guess in (b"\x00" * 56, os.urandom(56), b"", ss_m):
            aead, nonce = ce._kdf(ss_m, guess, ct_x, pub.x.public_bytes_raw(), ct_m, pub.m.public_bytes_raw())
            with self.assertRaises(InvalidTag):
                aead.decrypt(nonce, body, ct_x + ct_m)

    def test_x448_broken_attacker_knows_ss_x(self):
        eph = x448.X448PrivateKey.generate()
        with mock.patch.object(ce, "_x_generate", lambda: eph):
            blob = ce.encrypt(A.public(), MSG)
        ss_x = eph.exchange(A.x.public_key())  # attacker knows ephemeral secret -> ss_x
        att = ce.EncPrivate(A.x, B.m)  # even holding the whole X448 key
        fails(self, att, blob)
        ct_x, ct_m, body = blob[:X], blob[X:KEM], blob[KEM:]
        pub = A.public()
        for guess in (b"\x00" * 32, os.urandom(32), b"", ss_x):
            aead, nonce = ce._kdf(guess, ss_x, ct_x, pub.x.public_bytes_raw(), ct_m, pub.m.public_bytes_raw())
            with self.assertRaises(InvalidTag):
                aead.decrypt(nonce, body, ct_x + ct_m)

    def test_mismatched_private_bundle_loads_as_third_identity(self):
        """Concern: X448 from A + ML-KEM from B loads silently (no pairing check); it is just a new identity."""
        mixed = ce.EncPrivate(A.x, B.m)
        self.assertNotEqual(mixed.public().fingerprint(), A.public().fingerprint())
        self.assertNotEqual(mixed.public().fingerprint(), B.public().fingerprint())
        self.assertEqual(ce.decrypt(mixed, ce.encrypt(mixed.public(), MSG)).message, MSG)
        fails(self, mixed, ce.encrypt(A.public(), MSG))
        fails(self, mixed, ce.encrypt(B.public(), MSG))


class Signatures(unittest.TestCase):
    def setUp(self):
        self.pub = A.public()
        self.blob_unsigned = ce.encrypt(self.pub, MSG)

    def _forge(self, ed=None, ml=None, fp=None, data=None, message=MSG):
        """Re-seal a signed payload with replaced signature components (attacker holding A's decryption key)."""
        signed = ce.encrypt(self.pub, message, signer=S1)
        inner = ce.decrypt  # noqa
        ct_x, ct_m, body = signed[:X], signed[X:KEM], signed[KEM:]
        ss_x = A.x.exchange(x448.X448PublicKey.from_public_bytes(ct_x))
        aead, nonce = ce._kdf(A.m.decapsulate(ct_m), ss_x, ct_x, A.x.public_key().public_bytes_raw(), ct_m,
                              A.m.public_key().public_bytes_raw())
        inn = aead.decrypt(nonce, body, ct_x + ct_m)
        f, e, m, rest = inn[1:33], inn[33:147], inn[147:4774], inn[4774:]
        new = b"\x01" + (fp or f) + (ed or e) + (ml or m) + rest
        return ct_x + ct_m + aead.encrypt(nonce, new, ct_x + ct_m)

    def test_baseline(self):
        r = ce.decrypt(A, ce.encrypt(self.pub, MSG, signer=S1), S1.public())
        self.assertTrue(r.verified)
        self.assertEqual(r.signer_fp, S1.public().fingerprint())

    def test_stripped_or_wrong_signatures(self):
        sp = S1.public()
        other = ce.encrypt(self.pub, b"other", signer=S1)  # signature over different data (other blob)
        grab = lambda blob: (ce.decrypt.__globals__ and None)
        d = ce._sig_data(self.pub.fingerprint(), b"\0" * 56, b"\0" * 1568, MSG)
        cases = {
            "ed zero": dict(ed=b"\0" * 114),
            "ml zero": dict(ml=b"\0" * 4627),
            "both zero": dict(ed=b"\0" * 114, ml=b"\0" * 4627),
            "ed other key": dict(ed=S2.ed.sign(d)),
            "ml other key": dict(ml=S2.ml.sign(d, context=ce._SIG_CTX)),
            "ed from other data": dict(ed=S1.ed.sign(b"x")),
            "ml from other data": dict(ml=S1.ml.sign(b"x", context=ce._SIG_CTX)),
            "ml wrong ctx": dict(ml=S1.ml.sign(d, context=b"nope")),
            "ed only valid (swap ml from S2)": dict(ml=S2.ml.sign(d, context=ce._SIG_CTX)),
        }
        for name, kw in cases.items():
            with self.subTest(name):
                fails(self, A, self._forge(**kw), sp)
        del other, grab

    def test_signer_fp_swap(self):
        """Attacker signatures (S2) with the victim S1's fp: rejected."""
        blob = self._forge(fp=S1.public().fingerprint())  # sigs are S1's, fp swapped to S1 -> still valid
        self.assertTrue(ce.decrypt(A, blob, S1.public()).verified)  # sanity: untouched fp passes
        sign2 = ce.encrypt(self.pub, MSG, signer=S2)
        # victim verification of an S2-signed message with S1 key fails
        fails(self, A, sign2, S1.public())
        # S2 message with fp rewritten to S1: build via AEAD
        ct_x, ct_m, body = sign2[:X], sign2[X:KEM], sign2[KEM:]
        ss_x = A.x.exchange(x448.X448PublicKey.from_public_bytes(ct_x))
        aead, nonce = ce._kdf(A.m.decapsulate(ct_m), ss_x, ct_x, A.x.public_key().public_bytes_raw(), ct_m,
                              A.m.public_key().public_bytes_raw())
        inn = aead.decrypt(nonce, body, ct_x + ct_m)
        spoof = b"\x01" + S1.public().fingerprint() + inn[33:]
        fails(self, A, ct_x + ct_m + aead.encrypt(nonce, spoof, ct_x + ct_m), S1.public())
        # without --verify: claims S1, verified False (expected: unauthenticated claim)
        r = ce.decrypt(A, ct_x + ct_m + aead.encrypt(nonce, spoof, ct_x + ct_m))
        self.assertFalse(r.verified)
        self.assertEqual(r.signer_fp, S1.public().fingerprint())

    def test_surreptitious_forwarding(self):
        """A decrypts a message signed for A, re-encrypts the plaintext to B with the same signature bytes."""
        blob = ce.encrypt(A.public(), MSG, signer=S1)
        ct_x, ct_m, body = blob[:X], blob[X:KEM], blob[KEM:]
        ss_x = A.x.exchange(x448.X448PublicKey.from_public_bytes(ct_x))
        aead, nonce = ce._kdf(A.m.decapsulate(ct_m), ss_x, ct_x, A.x.public_key().public_bytes_raw(), ct_m,
                              A.m.public_key().public_bytes_raw())
        inner = aead.decrypt(nonce, body, ct_x + ct_m)
        fwd = seal(B.public(), inner)  # same inner (sig + message), re-encrypted to B
        self.assertEqual(ce.decrypt(B, fwd).message, MSG)  # decrypts; claims S1 but unverified
        fails(self, B, fwd, S1.public())
        # and a fresh blob that doesn't change recipient: original still verifies at A
        self.assertTrue(ce.decrypt(A, blob, S1.public()).verified)

    def test_type_confusion(self):
        for bad in (A.public(), B.public(), A, S1):
            with self.subTest(type(bad).__name__):
                with self.assertRaises(ce.CryptoError):
                    ce.decrypt(A, self.blob_unsigned, bad)
        with self.assertRaises(ce.CryptoError):
            ce.encrypt(self.pub, MSG, signer=S1.public())
        with self.assertRaises(ce.CryptoError):
            ce.encrypt(S1.public(), MSG)
        with self.assertRaises(ce.CryptoError):
            ce.decrypt(S1, self.blob_unsigned)

    def test_unsigned_with_verify(self):
        with self.assertRaises(ce.DecryptionError):
            ce.decrypt(A, self.blob_unsigned, S1.public())

    def test_claimed_flag_but_no_sig(self):
        for n in (0, 1, 4, 100, ce._SIG_LEN - 1, ce._SIG_LEN + 3):
            with self.subTest(n=n):
                with self.assertRaises(ce.CryptoError):
                    ce.decrypt(A, seal(self.pub, b"\x01" + b"\0" * n))

    def test_message_substitution_under_signature(self):
        """Attacker with A's key swaps message but keeps signature: verify fails."""
        fails(self, A, self._forge(message=b"attack at noon"), None) if False else None
        signed = ce.encrypt(self.pub, MSG, signer=S1)
        ct_x, ct_m, body = signed[:X], signed[X:KEM], signed[KEM:]
        ss_x = A.x.exchange(x448.X448PublicKey.from_public_bytes(ct_x))
        aead, nonce = ce._kdf(A.m.decapsulate(ct_m), ss_x, ct_x, A.x.public_key().public_bytes_raw(), ct_m,
                              A.m.public_key().public_bytes_raw())
        inn = bytearray(aead.decrypt(nonce, body, ct_x + ct_m))
        off = 1 + ce._SIG_LEN + 4
        inn[off] ^= 1  # flip first message byte
        fails(self, A, ct_x + ct_m + aead.encrypt(nonce, bytes(inn), ct_x + ct_m), S1.public())


class KeyFiles(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)

    def w(self, name, data):
        p = os.path.join(self.d.name, name)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def pub_pems(self, k=A):
        return pem_pub(k.x.public_key()), pem_pub(k.m.public_key())

    def priv_pems(self, k=A):
        return pem_priv(k.x), pem_priv(k.m)

    def test_baseline_either_order(self):
        px, pm = self.pub_pems()
        for order in ((px, pm), (pm, px)):
            ce.load_public_key(self.w("p.pem", b"".join(order)))
        sx, sm = self.priv_pems()
        k = ce.load_private_key(self.w("s.pem", sm + sx))
        self.assertEqual(ce.decrypt(k, ce.encrypt(A.public(), MSG)).message, MSG)

    def test_junk_and_structure(self):
        px, pm = self.pub_pems()
        cases = {
            "three blocks": px + pm + px,
            "one block": px,
            "empty": b"",
            "leading junk": b"# comment\n" + px + pm,
            "trailing junk": px + pm + b"junk",
            "inter junk": px + b"\ncomment\n" + pm,
            "whitespace ok?": b"\n  \n" + px + b"\n\n" + pm + b"\n \t\n",
            "CRLF": (px + pm).replace(b"\n", b"\r\n"),
            "dup x": px + px,
            "dup m": pm + pm,
            "NUL": px + pm + b"\x00",
        }
        for name, data in cases.items():
            with self.subTest(name):
                p = self.w("p.pem", data)
                try:
                    ce.load_public_key(p)
                except ce.CryptoError:
                    pass  # either clean accept or CryptoError is fine; anything else fails the test

    def test_strict_rejections(self):
        px, pm = self.pub_pems()
        sx, sm = self.priv_pems()
        for name, data in {"3 blocks": px + pm + px, "1 block": px, "dup": px + px, "junk": b"x" + px + pm,
                           "private in public file": sx + sm, "x only priv + pub m": sx + pm,
                           "random bytes": os.urandom(500)}.items():
            with self.subTest(name):
                with self.assertRaises(ce.CryptoError):
                    ce.load_public_key(self.w("p.pem", data))
        for name, data in {"public in private file": px + pm, "mixed priv+pub": sx + pm, "3 blocks": sx + sm + sx,
                           "sign key in enc file": pem_priv(S1.ed) + pem_priv(S1.ml)}.items():
            with self.subTest(name):
                with self.assertRaises(ce.CryptoError):
                    ce.load_private_key(self.w("s.pem", data))
        with self.assertRaises(ce.CryptoError):
            ce.load_sign_public_key(self.w("p.pem", px + pm))
        with self.assertRaises(ce.CryptoError):
            ce.load_sign_private_key(self.w("s.pem", sx + sm))
        for bad in ("/nonexistent/x", self.d.name, "a\x00b", 12345, None):
            with self.assertRaises(ce.CryptoError):
                ce.load_public_key(bad)

    def test_mismatched_pair_from_two_bundles_loads(self):
        """Concern: no consistency check; X448 from A + ML-KEM from B loads without error."""
        k = ce.load_private_key(self.w("s.pem", pem_priv(A.x) + pem_priv(B.m)))
        self.assertIsInstance(k, ce.EncPrivate)
        fails(self, k, ce.encrypt(A.public(), MSG))
        pk = ce.load_public_key(self.w("p.pem", pem_pub(A.x.public_key()) + pem_pub(B.m.public_key())))
        self.assertEqual(ce.decrypt(k, ce.encrypt(pk, MSG)).message, MSG)  # = consistent third identity

    def test_public_loader_bundle_roundtrip(self):
        px, pm = self.pub_pems()
        pub = ce.load_public_key(self.w("p.pem", px + pm))
        self.assertEqual(pub.fingerprint(), A.public().fingerprint())

    # ---- scrypt-wrapped ----
    def wrapped(self, **p):
        px, pm = self.priv_pems()
        with mock.patch.object(ce, "SCRYPT_LOG2_N", p.get("n", 14)), mock.patch.object(ce, "SCRYPT_R", p.get("r", 8)), \
                mock.patch.object(ce, "SCRYPT_P", p.get("p", 1)):
            return ce._wrap_bundle(px + pm, b"pw")

    def test_wrapped_roundtrip_and_wrong_pw(self):
        p = self.w("w.pem", self.wrapped())
        self.assertIsInstance(ce.load_private_key(p, b"pw"), ce.EncPrivate)
        with self.assertRaises(ce.CryptoError):
            ce.load_private_key(p, b"pW")
        with self.assertRaises(ce.PassphraseRequired):
            ce.load_private_key(p)
        with self.assertRaises(ce.CryptoError):
            ce.load_private_key(p, b"")
        with self.assertRaises(ce.CryptoError):  # wrong key kind with right pw: sign loader on enc keys
            ce.load_sign_private_key(p, b"pw")

    def test_wrapped_every_byte_flip(self):
        blob = self.wrapped()
        lines = blob.split(b"\n")
        import base64
        der = base64.b64decode(b"".join(lines[1:-2]))
        for i in range(len(der)):
            bad = flip(der, i)
            b64 = base64.b64encode(bad)
            pem = (b"-----BEGIN LINGCRYPT ENCRYPTED PRIVATE KEY-----\n"
                   + b"\n".join(b64[j:j + 64] for j in range(0, len(b64), 64))
                   + b"\n-----END LINGCRYPT ENCRYPTED PRIVATE KEY-----\n")
            with self.subTest(i=i):
                with self.assertRaises(ce.CryptoError):
                    ce.load_private_key(self.w("w.pem", pem), b"pw")

    def test_wrapped_text_corruption(self):
        blob = self.wrapped()
        for name, data in {"truncated": blob[:-40], "no end": blob[:blob.rindex(b"-----END")],
                           "bad b64": blob.replace(b"A", b"!", 1) if b"A" in blob[40:] else blob + b"!",
                           "plus extra block": blob + blob, "empty body": b"-----BEGIN LINGCRYPT ENCRYPTED PRIVATE KEY-----\n"
                           b"-----END LINGCRYPT ENCRYPTED PRIVATE KEY-----\n"}.items():
            with self.subTest(name):
                with self.assertRaises(ce.CryptoError):
                    ce.load_private_key(self.w("w.pem", data), b"pw")

    def test_wrapped_param_boundaries(self):
        for kw in (dict(n=14, r=8, p=2), dict(n=14, r=1, p=1)):
            with self.subTest(**kw):
                k = ce.load_private_key(self.w("w.pem", self.wrapped(**kw)), b"pw")
                self.assertIsInstance(k, ce.EncPrivate)
        # upper bound (18, 8, 2) must pass the range check; stub the KDF to avoid GiBs of RAM
        import base64
        der = base64.b64decode(b"".join(self.wrapped().split(b"\n")[1:-2]))
        der = der[:21] + bytes([18, 8, 2]) + der[24:]
        pem = (b"-----BEGIN LINGCRYPT ENCRYPTED PRIVATE KEY-----\n" + base64.b64encode(der)
               + b"\n-----END LINGCRYPT ENCRYPTED PRIVATE KEY-----\n")
        with mock.patch.object(ce, "_scrypt_key", side_effect=ValueError("reached")) as m:
            with self.assertRaises(ce.CryptoError):
                ce.load_private_key(self.w("w.pem", pem), b"pw")
        self.assertEqual(m.call_args[0][2:], (18, 8, 2))

    def test_wrapped_in_range_params_memoryerror_escapes(self):
        """Regression: (20, 1, 1) used to pass the range check and leak MemoryError; now rejected as CryptoError."""
        import base64
        der = base64.b64decode(b"".join(self.wrapped().split(b"\n")[1:-2]))
        der = der[:21] + bytes([20, 1, 1]) + der[24:]
        pem = (b"-----BEGIN LINGCRYPT ENCRYPTED PRIVATE KEY-----\n" + base64.b64encode(der)
               + b"\n-----END LINGCRYPT ENCRYPTED PRIVATE KEY-----\n")
        with self.assertRaises(ce.CryptoError):
            ce.load_private_key(self.w("w.pem", pem), b"pw")
        # an in-range header whose KDF still fails for lack of memory maps to CryptoError, not MemoryError
        path = self.w("w.pem", self.wrapped())
        with mock.patch.object(ce, "_scrypt_key", side_effect=MemoryError("Not enough memory to derive key")):
            with self.assertRaises(ce.CryptoError):
                ce.load_private_key(path, b"pw")

    def test_wrapped_param_outside(self):
        import base64
        good = self.wrapped()
        der = base64.b64decode(b"".join(good.split(b"\n")[1:-2]))
        for off, val in [(21, 13), (21, 19), (22, 9), (23, 3), (21, 21), (21, 0), (21, 255), (22, 0), (22, 17), (22, 255), (23, 0), (23, 5), (23, 255)]:
            bad = der[:off] + bytes([val]) + der[off + 1:]
            b64 = base64.b64encode(bad)
            pem = (b"-----BEGIN LINGCRYPT ENCRYPTED PRIVATE KEY-----\n" + b64 + b"\n-----END LINGCRYPT ENCRYPTED PRIVATE KEY-----\n")
            with self.subTest(off=off, val=val):
                with self.assertRaises(ce.CryptoError):
                    ce.load_private_key(self.w("w.pem", pem), b"pw")

    def test_wrapped_reject_is_before_kdf(self):
        """An out-of-range params header must not run scrypt (DoS)."""
        import base64
        der = base64.b64decode(b"".join(self.wrapped().split(b"\n")[1:-2]))
        bad = der[:21] + bytes([30, 8, 1]) + der[24:]
        pem = (b"-----BEGIN LINGCRYPT ENCRYPTED PRIVATE KEY-----\n" + base64.b64encode(bad)
               + b"\n-----END LINGCRYPT ENCRYPTED PRIVATE KEY-----\n")
        with mock.patch.object(ce, "_scrypt_key", side_effect=AssertionError("kdf ran")):
            with self.assertRaises(ce.CryptoError):
                ce.load_private_key(self.w("w.pem", pem), b"pw")

    def test_passphrase_types(self):
        for bad in ("str", 5, b"", bytearray()):
            with self.subTest(repr(bad)):
                with self.assertRaises(ce.CryptoError):
                    ce.generate_keypair(os.path.join(self.d.name, "a"), os.path.join(self.d.name, "b"), passphrase=bad)


class Exceptions(unittest.TestCase):
    def test_bad_inputs_encrypt(self):
        pub = A.public()
        for kw in (dict(min_len=0), dict(min_len=-1), dict(min_len=True), dict(min_len=1.5), dict(max_len=None),
                   dict(min_len=10, max_len=5), dict(max_len=(1 << 20) + 1), dict(min_len="1")):
            with self.subTest(kw):
                with self.assertRaises(ce.CryptoError):
                    ce.encrypt(pub, MSG, **kw)
        for m in ("str", 5, None, [1], object()):
            with self.assertRaises(ce.CryptoError):
                ce.encrypt(pub, m)
        for p in (None, A, S1.public(), object()):
            with self.assertRaises(ce.CryptoError):
                ce.encrypt(p, MSG)

    def test_bad_inputs_decrypt(self):
        for b in ("s", 5, None, [1], object()):
            with self.assertRaises(ce.CryptoError):
                ce.decrypt(A, b)
        for p in (None, A.public(), S1, object()):
            with self.assertRaises(ce.CryptoError):
                ce.decrypt(p, b"x" * 2000)

    def test_bytes_subclasses_and_views(self):
        class Lie(bytes):
            def __len__(self):
                return 0

            def __getitem__(self, k):
                return b"\x00"

        class Wild(bytes):
            def __bytes__(self):
                return b"hijack"

        blob = ce.encrypt(A.public(), MSG)
        for m in (Lie(MSG), Wild(MSG), bytearray(MSG), memoryview(MSG), memoryview(bytearray(MSG))[::1]):
            with self.subTest(type(m).__name__):
                try:
                    ce.decrypt(A, ce.encrypt(A.public(), m))
                except ce.CryptoError:
                    pass
        for b in (Lie(blob), Wild(blob), bytearray(blob), memoryview(blob)):
            with self.subTest("dec" + type(b).__name__):
                try:
                    ce.decrypt(A, b)
                except ce.CryptoError:
                    pass
        # 2-D / non-contiguous memoryviews
        mv = memoryview(bytearray(64)).cast("B", shape=[8, 8])
        try:
            ce.encrypt(A.public(), mv)
        except ce.CryptoError:
            pass
        try:
            ce.encrypt(A.public(), memoryview(bytearray(MSG * 4))[::2])
        except ce.CryptoError:
            pass

    def test_max_message_cap_bypass_via_memoryview(self):
        """Regression: the cap used len(memoryview) = item count; now the byte length is checked."""
        arr = array.array("I", [7] * 300)  # 1200 bytes, 300 items
        with mock.patch.object(ce, "MAX_MESSAGE", 500):
            with self.assertRaises(ce.CryptoError):
                ce.encrypt(A.public(), bytes(arr))  # 1200 bytes: rejected as bytes
            with self.assertRaises(ce.CryptoError):
                ce.encrypt(A.public(), memoryview(arr))  # BUG: actually accepted (1200 B > cap 500)

    def test_lying_len_bypasses_cap(self):
        class Lie(bytes):
            def __len__(self):
                return 0

        with mock.patch.object(ce, "MAX_MESSAGE", 5):
            with self.assertRaises(ce.CryptoError):
                ce.encrypt(A.public(), MSG)
            with self.assertRaises(ce.CryptoError):  # cap is evaluated on the real byte length
                ce.encrypt(A.public(), Lie(MSG))

    def test_low_order_points(self):
        zero = x448.X448PublicKey.from_public_bytes(b"\0" * 56)
        with self.assertRaises(ce.CryptoError):
            ce.encrypt(ce.EncPublic(zero, A.m.public_key()), MSG)
        for pt in (b"\0" * 56, b"\x01" + b"\0" * 55, b"\xff" * 56, bytes([0xfe] + [0xff] * 27 + [0xfe] + [0xff] * 27)):
            blob = pt + ce.encrypt(A.public(), MSG)[X:]
            fails(self, A, blob)

    def test_encpublic_with_bad_fields_escapes(self):
        """Hand-built bundles with wrong field types are rejected with CryptoError at construction."""
        for args in ((None, None), (A.m.public_key(), A.x.public_key())):
            with self.assertRaises(ce.CryptoError):
                ce.EncPublic(*args)
        with self.assertRaises(ce.CryptoError):
            ce.SignPrivate(A.x, A.m)

    def test_authenticated_inner_oddities(self):
        pub = A.public()
        L = lambda n: n.to_bytes(4, "big")
        inners = {
            "flag2": b"\x02" + L(0),
            "flag255": b"\xff" * 10,
            "len too big": b"\x00" + L(0xFFFFFFFF) + b"abc",
            "len max-1": b"\x00" + L(0xFFFFFFFE) + b"abc",
            "len off by one": b"\x00" + L(4) + b"abc",
            "len 2^31": b"\x00" + L(1 << 31),
            "short hdr": b"\x00\x00\x00",
            "only flag": b"\x00",
            "signed huge len": b"\x01" + b"\0" * ce._SIG_LEN + L(0xFFFFFFFF),
            "signed short": b"\x01" + b"\0" * (ce._SIG_LEN + 3),
            "signed garbage sig, ok len": b"\x01" + os.urandom(ce._SIG_LEN) + L(2) + b"hi",
        }
        for name, inner in inners.items():
            blob = seal(pub, inner)
            for v in (None, S1.public()):
                with self.subTest(name, verify=v is not None):
                    try:
                        ce.decrypt(A, blob, v)
                    except ce.CryptoError:
                        pass
        # exact-fit edge
        self.assertEqual(ce.decrypt(A, seal(pub, b"\x00" + L(3) + b"abc")).message, b"abc")
        self.assertEqual(ce.decrypt(A, seal(pub, b"\x00" + L(0))).message, b"")

    def test_random_garbage(self):
        for n in (0, 1, KEM, KEM + 20, KEM + 21, KEM + 22, 5000):
            for _ in range(3):
                fails(self, A, os.urandom(n))

    def test_padme_and_len_hiding(self):
        sizes = {len(ce.encrypt(A.public(), b"x" * 5, min_len=64, max_len=64)) for _ in range(3)}
        self.assertEqual(len(sizes), 1)


class CLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.TemporaryDirectory()
        d = cls.d.name
        with mock.patch.object(ce, "SCRYPT_LOG2_N", 14):
            for name, k in (("a", A), ("b", B)):
                for fn, pems in (("priv", pem_priv(k.x) + pem_priv(k.m)), ("pub", pem_pub(k.x.public_key()) + pem_pub(k.m.public_key()))):
                    with open(os.path.join(d, f"{name}_{fn}.pem"), "wb") as f:
                        f.write(pems)
            with open(os.path.join(d, "a_priv_pw.pem"), "wb") as f:
                f.write(ce._wrap_bundle(pem_priv(A.x) + pem_priv(A.m), b"hunter2"))
        for name, k in (("s1", S1), ("s2", S2)):
            with open(os.path.join(d, f"{name}_pub.pem"), "wb") as f:
                f.write(pem_pub(k.ed.public_key()) + pem_pub(k.ml.public_key()))
        with open(os.path.join(d, "sig_text.txt"), "w") as f:
            f.write(encode(ce.encrypt(A.public(), b"signed secret", signer=S1)))
        with open(os.path.join(d, "unsig_text.txt"), "w") as f:
            f.write(encode(ce.encrypt(A.public(), b"unsigned secret")))
        with open(os.path.join(d, "enc_as_sign_text.txt"), "w") as f:
            f.write(encode(ce.encrypt(A.public(), b"secret")))

    @classmethod
    def tearDownClass(cls):
        cls.d.cleanup()

    def run_cli(self, *args, env=None):
        e = {k: v for k, v in os.environ.items() if k != "LINGCRYPT_PASSPHRASE"}
        e.update(env or {})
        return subprocess.run([PYTHON, os.path.join(ROOT, "main.py"), *args], cwd=self.d.name, env=e,
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=120)

    def test_verify_failure_no_plaintext(self):
        for txt, ver, why in (("sig_text.txt", "s2_pub.pem", "wrong signer"), ("unsig_text.txt", "s1_pub.pem", "unsigned"),
                              ("sig_text.txt", "a_pub.pem", "type confusion")):
            with self.subTest(why):
                r = self.run_cli("decrypt", "--priv", "a_priv.pem", "--verify", ver, "-f", txt)
                self.assertEqual(r.returncode, 1)
                self.assertEqual(r.stdout, b"")
                self.assertNotIn(b"secret", r.stderr)
                self.assertTrue(r.stderr.startswith(b"error:"), r.stderr)

    def test_signed_without_verify_warns_on_stderr(self):
        r = self.run_cli("decrypt", "--priv", "a_priv.pem", "-f", "sig_text.txt")
        self.assertEqual(r.returncode, 0)
        self.assertEqual(r.stdout, b"signed secret")
        self.assertIn(b"NOT checked", r.stderr)
        self.assertIn(b"claims signer", r.stderr)

    def test_verify_success(self):
        r = self.run_cli("decrypt", "--priv", "a_priv.pem", "--verify", "s1_pub.pem", "-f", "sig_text.txt")
        self.assertEqual((r.returncode, r.stdout), (0, b"signed secret"))
        self.assertIn(b"verified sender", r.stderr)

    def test_wrong_recipient_clean_error(self):
        r = self.run_cli("decrypt", "--priv", "b_priv.pem", "-f", "unsig_text.txt")
        self.assertEqual((r.returncode, r.stdout), (1, b""))
        self.assertNotIn(b"Traceback", r.stderr)

    def test_passphrase_paths(self):
        for env in ({}, {"LINGCRYPT_PASSPHRASE": "wrong"}):
            r = self.run_cli("decrypt", "--priv", "a_priv_pw.pem", "-f", "unsig_text.txt", env=env)
            self.assertEqual((r.returncode, r.stdout), (1, b""), r.stderr)
            self.assertNotIn(b"Traceback", r.stderr)
            self.assertTrue(r.stderr.startswith(b"error:"))
        r = self.run_cli("decrypt", "--priv", "a_priv_pw.pem", "-f", "unsig_text.txt", env={"LINGCRYPT_PASSPHRASE": "hunter2"})
        self.assertEqual((r.returncode, r.stdout), (0, b"unsigned secret"))

    def test_garbage_ciphertext_cli(self):
        for data in (b"", b"hello world.", b"\xff\xfe", b"\x00" * 100):
            r = subprocess.run([PYTHON, os.path.join(ROOT, "main.py"), "decrypt", "--priv", "a_priv.pem"], cwd=self.d.name,
                               input=data, capture_output=True, timeout=60)
            self.assertEqual((r.returncode, r.stdout), (1, b""), data)
            self.assertNotIn(b"Traceback", r.stderr)


if __name__ == "__main__":
    unittest.main()
