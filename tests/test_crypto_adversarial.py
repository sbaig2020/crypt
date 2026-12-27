"""Adversarial tests for crypto_engine. Run: .venv/bin/python -m unittest tests.test_crypto_adversarial -v"""
import os
import secrets
import stat
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa, x448
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey

import crypto_engine as ce

PRIV = X25519PrivateKey.generate()
PUB = PRIV.public_key()
MIN_BLOB = 32 + 16 + 4

LOW_ORDER = [
    "00" * 32,
    "01" + "00" * 31,
    "e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800",
    "5f9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f1157",
    "ecff" + "ff" * 29 + "7f",
    "edff" + "ff" * 29 + "7f",
    "eeff" + "ff" * 29 + "7f",
    "cdeb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b880",
    "4c9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f11d7",
    "d9" + "ff" * 30 + "ff",
    "daff" + "ff" * 29 + "ff",
    "dbff" + "ff" * 29 + "ff",
    "ff" * 32,
    "80" + "00" * 31,
]


def ct_len(msg, **kw):
    return len(ce.encrypt(PUB, msg, **kw))


class BitFlipAndTamper(unittest.TestCase):
    def _all_bit_flips(self, msg, **kw):
        blob = ce.encrypt(PUB, msg, **kw)
        self.assertEqual(ce.decrypt(PRIV, blob), msg)
        for i in range(len(blob) * 8):
            b = bytearray(blob)
            b[i // 8] ^= 1 << (i % 8)
            try:
                out = ce.decrypt(PRIV, bytes(b))
            except ce.DecryptionError:
                continue
            except Exception as e:  # noqa
                self.fail(f"bit {i}: wrong exception {type(e).__name__}: {e}")
            self.fail(f"bit {i}: flipped ciphertext accepted, returned {out!r}")

    def test_flip_every_bit_default(self):
        self._all_bit_flips(b"hello world")

    def test_flip_every_bit_empty(self):
        self._all_bit_flips(b"")

    def test_flip_every_bit_fixed_small(self):
        self._all_bit_flips(b"x" * 10, min_len=20, max_len=20)

    def test_flip_every_bit_long(self):
        self._all_bit_flips(os.urandom(300))

    def test_truncation_every_length(self):
        blob = ce.encrypt(PUB, b"truncate me")
        for n in range(len(blob)):
            exp = ce.CryptoError if n < MIN_BLOB else ce.DecryptionError
            with self.assertRaises(exp, msg=f"len {n}") as cm:
                ce.decrypt(PRIV, blob[:n])
            if n < MIN_BLOB:
                self.assertNotIsInstance(cm.exception, ce.DecryptionError)

    def test_extension_every_length(self):
        blob = ce.encrypt(PUB, b"extend me")
        for n in range(1, 130):
            for ext in (b"\x00" * n, os.urandom(n)):
                with self.assertRaises(ce.DecryptionError, msg=f"+{n}"):
                    ce.decrypt(PRIV, blob + ext)
                with self.assertRaises(ce.CryptoError, msg=f"prefix +{n}"):
                    ce.decrypt(PRIV, ext + blob)

    def test_wrong_private_key(self):
        blob = ce.encrypt(PUB, b"secret")
        for _ in range(20):
            with self.assertRaises(ce.DecryptionError):
                ce.decrypt(X25519PrivateKey.generate(), blob)

    def test_swap_body_between_messages(self):
        a, b = ce.encrypt(PUB, b"aaaa"), ce.encrypt(PUB, b"bbbb")
        with self.assertRaises(ce.DecryptionError):
            ce.decrypt(PRIV, a[:32] + b[32:])

    def test_non_bytes_input_raises_cryptoerror(self):
        """Non-bytes blob -> CryptoError."""
        for bad in (None, "str", 5, [1, 2]):
            with self.assertRaises(ce.CryptoError, msg=repr(bad)):
                ce.decrypt(PRIV, bad)

    def test_bytearray_memoryview_ok(self):
        blob = ce.encrypt(PUB, b"mv")
        self.assertEqual(ce.decrypt(PRIV, bytearray(blob)), b"mv")
        self.assertEqual(ce.decrypt(PRIV, memoryview(blob)), b"mv")


class EphemeralKeyAttacks(unittest.TestCase):
    def test_low_order_and_special_points(self):
        for hx in LOW_ORDER:
            blob = bytes.fromhex(hx) + os.urandom(48)
            for tail in (os.urandom(48), b"\x00" * 48, os.urandom(200)):
                with self.assertRaises(ce.DecryptionError, msg=hx):
                    ce.decrypt(PRIV, bytes.fromhex(hx) + tail)

    def test_replace_eph_on_valid_ciphertext(self):
        blob = ce.encrypt(PUB, b"hi")
        for hx in LOW_ORDER:
            with self.assertRaises(ce.DecryptionError, msg=hx):
                ce.decrypt(PRIV, bytes.fromhex(hx) + blob[32:])

    def test_top_bit_malleability_blocked(self):
        """X25519 ignores bit 255; salt/AAD binding must still reject the alias."""
        blob = ce.encrypt(PUB, b"hi")
        b = bytearray(blob)
        b[31] ^= 0x80
        with self.assertRaises(ce.DecryptionError):
            ce.decrypt(PRIV, bytes(b))

    def test_encrypt_to_low_order_recipient(self):
        """Low-order recipient key (loadable from a crafted PEM) -> CryptoError."""
        for hx in LOW_ORDER[:3]:
            pub = X25519PublicKey.from_public_bytes(bytes.fromhex(hx))
            with self.assertRaises(ce.CryptoError, msg=hx):
                ce.encrypt(pub, b"x")


class LengthParams(unittest.TestCase):
    def test_bad_range_rejected(self):
        for mn, mx in [(0, 10), (-1, 10), (-5, -1), (10, 5), (0, 0), (5, -1)]:
            with self.assertRaises(ce.CryptoError, msg=(mn, mx)):
                ce.encrypt(PUB, b"x", mn, mx)

    def test_min_eq_max_fixed_length(self):
        lens = {ct_len(os.urandom(secrets.randbelow(20)), min_len=40, max_len=40) for _ in range(200)}
        self.assertEqual(lens, {32 + 40 + 16})

    def test_min_below_header_roundtrip(self):
        for mn, mx in [(1, 1), (1, 3), (2, 2), (3, 3), (4, 4), (1, 100)]:
            for m in (b"", b"a", b"abc"):
                self.assertEqual(ce.decrypt(PRIV, ce.encrypt(PUB, m, mn, mx)), m)

    def test_empty_message_defaults(self):
        for _ in range(50):
            blob = ce.encrypt(PUB, b"")
            self.assertEqual(ce.decrypt(PRIV, blob), b"")
            self.assertTrue(32 + 32 + 16 <= len(blob) <= 32 + 96 + 16)

    def test_boundary_sizes_roundtrip(self):
        for n in (0, 1, 27, 28, 29, 91, 92, 93, 95, 96, 97, 1000, 100_000):
            m = os.urandom(n)
            self.assertEqual(ce.decrypt(PRIV, ce.encrypt(PUB, m)), m, n)

    def test_huge_params_raise_cryptoerror(self):
        """CryptoError, never OverflowError/MemoryError."""
        for mn, mx in [(2**70, 2**70), (1, 2**70), (2**62, 2**62), (2**63, 2**63)]:
            with self.assertRaises(ce.CryptoError, msg=(mn, mx)):
                ce.encrypt(PUB, b"x", mn, mx)

    def test_non_int_params_raise_cryptoerror(self):
        """Wrong types -> CryptoError, not TypeError."""
        for mn, mx in [(1.5, 10), (1, 10.5), (None, 10), ("1", "2"), (1, None)]:
            with self.assertRaises(ce.CryptoError, msg=(mn, mx)):
                ce.encrypt(PUB, b"x", mn, mx)

    def test_non_bytes_message_raises_cryptoerror(self):
        """Wrong types -> CryptoError, not TypeError."""
        for m in ("str", None, 5):
            with self.assertRaises(ce.CryptoError, msg=repr(m)):
                ce.encrypt(PUB, m)

    def test_message_ge_4gib_header_overflow(self):
        """Over-limit size -> CryptoError (simulated size, no alloc)."""
        class Big(bytes):
            def __len__(self):
                return 2**32
        with self.assertRaises(ce.CryptoError):
            ce.encrypt(PUB, Big())

    def test_padding_is_random_not_zero(self):
        blob = ce.encrypt(PUB, b"", 192, 192)  # padme(192) == 192
        self.assertEqual(len(blob), 32 + 192 + 16)
        # 2 encryptions of the same message differ everywhere
        self.assertNotEqual(blob[32:], ce.encrypt(PUB, b"", 192, 192)[32:])

    def test_bool_and_over_limit_params_rejected(self):
        for mn, mx in [(True, 10), (1, True), (1, ce.MAX_PAD + 1)]:
            with self.assertRaises(ce.CryptoError, msg=(mn, mx)):
                ce.encrypt(PUB, b"x", mn, mx)

    def test_message_over_limit_rejected(self):
        with mock.patch.object(ce, "MAX_MESSAGE", 10):
            ce.encrypt(PUB, b"x" * 10)
            with self.assertRaises(ce.CryptoError):
                ce.encrypt(PUB, b"x" * 11)


class PaddingDistribution(unittest.TestCase):
    N = 6000

    def _hist(self, msg, n=None, **kw):
        h = {}
        for _ in range(n or self.N):
            L = ct_len(msg, **kw) - 32 - 16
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
        for ml in (29, 40, 60, 91, 92):  # need = 33..96 <= max
            h = self._hist(b"x" * ml, 1500)
            self.assertLessEqual(max(h), ce.padme(96), f"msg_len={ml} max padded size seen={max(h)}")

    def test_in_range_message_distribution(self):
        """need=44 > min_len: sizes are padme(max(need, R)), never below padme(need)."""
        h = self._hist(b"x" * 40, 3000)
        self.assertGreaterEqual(min(h), ce.padme(44))
        mean = sum(k * v for k, v in h.items()) / sum(h.values())
        r = [ce.padme(max(44, x)) for x in range(32, 97)]
        self.assertAlmostEqual(mean, sum(r) / len(r), delta=2.5)

    def test_length_independent_of_message_length_when_need_le_min(self):
        """need <= min_len: ciphertext length distribution does not depend on message length."""
        def mean(ml):
            h = self._hist(b"x" * ml, 3000)
            return sum(k * v for k, v in h.items()) / sum(h.values())
        a, b = mean(5), mean(28)  # need 9 and 32 (== min_len)
        self.assertAlmostEqual(a, b, delta=3, msg=f"mean(5)={a:.1f} mean(28)={b:.1f}")

    def test_message_above_min_leaks_only_padme_bucket(self):
        h = self._hist(b"x" * 88, 300)  # need 92 -> bucket 96, same as max
        self.assertEqual(set(h), {96})

    def test_oversize_message_size_is_exactly_padme_of_need(self):
        for ml in (200, 5000):
            self.assertEqual(set(self._hist(b"x" * ml, 100)), {ce.padme(ml + 4)})

    def test_same_bucket_messages_indistinguishable(self):
        # 200 and 204 byte messages (need 204, 208) share the 208 bucket; 1000 byte ones do not
        self.assertEqual(set(self._hist(b"x" * 200, 50)), set(self._hist(b"x" * 204, 50)))
        self.assertNotEqual(set(self._hist(b"x" * 200, 50)), set(self._hist(b"x" * 1000, 50)))


class KeyFiles(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.d, ignore_errors=True))

    def w(self, name, data):
        p = os.path.join(self.d, name)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def pems(self):
        P = ser.Encoding.PEM
        pk, pu = ser.PrivateFormat.PKCS8, ser.PublicFormat.SubjectPublicKeyInfo
        none = ser.NoEncryption()
        out = {}
        for name, k in [("ed25519", ed25519.Ed25519PrivateKey.generate()),
                        ("rsa", rsa.generate_private_key(65537, 2048)),
                        ("p256", ec.generate_private_key(ec.SECP256R1())),
                        ("x448", x448.X448PrivateKey.generate())]:
            out[name + "_priv"] = k.private_bytes(P, pk, none)
            out[name + "_pub"] = k.public_key().public_bytes(P, pu)
        out["p256_sec1"] = ec.generate_private_key(ec.SECP256R1()).private_bytes(P, ser.PrivateFormat.TraditionalOpenSSL, none)
        out["x25519_enc_priv"] = PRIV.private_bytes(P, pk, ser.BestAvailableEncryption(b"pw"))
        out["x25519_priv"] = PRIV.private_bytes(P, pk, none)
        out["x25519_pub"] = PUB.public_bytes(P, pu)
        out["x25519_der_priv"] = PRIV.private_bytes(ser.Encoding.DER, pk, none)
        out["x25519_der_pub"] = PUB.public_bytes(ser.Encoding.DER, pu)
        return out

    def bad_blobs(self):
        P = self.pems()
        good = P["x25519_priv"]
        goodpub = P["x25519_pub"]
        b = {k: v for k, v in P.items() if k not in ("x25519_priv", "x25519_pub")}
        b.update({
            "empty": b"", "garbage": os.urandom(200), "text": b"hello",
            "header_only": b"-----BEGIN PRIVATE KEY-----\n-----END PRIVATE KEY-----\n",
            "truncated_priv": good[:len(good) // 2], "truncated_pub": goodpub[:len(goodpub) // 2],
            "bad_b64": b"-----BEGIN PRIVATE KEY-----\n!!!!\n-----END PRIVATE KEY-----\n",
            "nul": b"\x00" * 64,
        })
        der = ser.load_pem_private_key(P["ed25519_priv"], None).private_bytes(
            ser.Encoding.DER, ser.PrivateFormat.PKCS8, ser.NoEncryption())
        bad = der.replace(bytes.fromhex("2b6570"), bytes.fromhex("2b6571"))  # unknown OID
        import base64
        b["unknown_oid_priv"] = b"-----BEGIN PRIVATE KEY-----\n" + base64.encodebytes(bad) + b"-----END PRIVATE KEY-----\n"
        spki = ser.load_pem_public_key(P["ed25519_pub"]).public_bytes(ser.Encoding.DER, ser.PublicFormat.SubjectPublicKeyInfo)
        bad = spki.replace(bytes.fromhex("2b6570"), bytes.fromhex("2b6571"))
        b["unknown_oid_pub"] = b"-----BEGIN PUBLIC KEY-----\n" + base64.encodebytes(bad) + b"-----END PUBLIC KEY-----\n"
        return b

    def test_load_private_rejects_everything_bad(self):
        for name, data in self.bad_blobs().items():
            try:
                ce.load_private_key(self.w(name, data))
            except ce.CryptoError:
                continue
            except Exception as e:  # noqa
                self.fail(f"{name}: {type(e).__module__}.{type(e).__name__}: {e}")
            self.fail(f"{name}: accepted")

    def test_load_public_rejects_everything_bad(self):
        for name, data in self.bad_blobs().items():
            try:
                ce.load_public_key(self.w(name, data))
            except ce.CryptoError:
                continue
            except Exception as e:  # noqa
                self.fail(f"{name}: {type(e).__module__}.{type(e).__name__}: {e}")
            self.fail(f"{name}: accepted")

    def test_swapped_pem_roles(self):
        P = self.pems()
        with self.assertRaises(ce.CryptoError):
            ce.load_private_key(self.w("pub", P["x25519_pub"]))
        with self.assertRaises(ce.CryptoError):
            ce.load_public_key(self.w("priv", P["x25519_priv"]))

    def test_good_keys_load(self):
        P = self.pems()
        self.assertIsInstance(ce.load_private_key(self.w("a", P["x25519_priv"])), X25519PrivateKey)
        self.assertIsInstance(ce.load_public_key(self.w("b", P["x25519_pub"])), X25519PublicKey)

    def test_missing_dir_unreadable_nonstr_paths(self):
        for p in (os.path.join(self.d, "nope"), self.d, "", None, "a\x00b", 12345 + 10**9):
            for f in (ce.load_private_key, ce.load_public_key):
                try:
                    f(p)
                except ce.CryptoError:
                    continue
                except Exception as e:  # noqa
                    self.fail(f"{f.__name__}({p!r}): {type(e).__name__}: {e}")
                self.fail(f"{f.__name__}({p!r}) succeeded")
        p = self.w("noperm", self.pems()["x25519_priv"])
        os.chmod(p, 0)
        if os.geteuid() != 0:
            with self.assertRaises(ce.CryptoError):
                ce.load_private_key(p)

    def test_error_message_does_not_leak_key_material(self):
        p = self.w("enc", self.pems()["x25519_enc_priv"])
        with self.assertRaises(ce.CryptoError) as cm:
            ce.load_private_key(p)
        self.assertNotIn("pw", str(cm.exception.__cause__ or "").replace("password", "").replace("Password", ""))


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
        self.assertEqual(ce.decrypt(priv, ce.encrypt(pub, b"m")), b"m")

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


class NonceDerivation(unittest.TestCase):
    def test_key_nonce_unique_across_encryptions(self):
        seen = set()
        for _ in range(3000):
            blob = ce.encrypt(PUB, b"m")
            eph = blob[:32]
            shared = PRIV.exchange(X25519PublicKey.from_public_bytes(eph))
            aead, nonce = ce._aead(shared, eph, ce._raw(PUB))
            self.assertEqual(len(nonce), 12)
            self.assertNotIn((eph, nonce), seen)
            seen.add((eph, nonce))

    def test_nonce_depends_on_eph_and_recipient(self):
        e1, e2 = os.urandom(32), os.urandom(32)
        s = os.urandom(32)
        r = ce._raw(PUB)
        self.assertNotEqual(ce._aead(s, e1, r)[1], ce._aead(s, e2, r)[1])
        self.assertNotEqual(ce._aead(s, e1, r)[1], ce._aead(s, e1, os.urandom(32))[1])

    def test_demo_keystream_reuse_if_ephemeral_repeats(self):
        """Characterisation (passes): if the ephemeral key ever repeats (RNG failure, VM snapshot/fork),
        key AND nonce repeat -> two-time pad. Nothing in the design is nonce-misuse resistant."""
        fixed = X25519PrivateKey.generate()
        # the random bit 255 would split repeats in two classes (different salt); pin it to model the full repeat
        with mock.patch.object(X25519PrivateKey, "generate", staticmethod(lambda: fixed)), \
                mock.patch.object(ce.secrets, "randbits", lambda k: 0):
            c1 = ce.encrypt(PUB, b"A" * 20, 40, 40)
            c2 = ce.encrypt(PUB, b"B" * 20, 40, 40)
        x = bytes(a ^ b for a, b in zip(c1[32 + 4:32 + 24], c2[32 + 4:32 + 24]))
        self.assertEqual(x, bytes(a ^ b for a, b in zip(b"A" * 20, b"B" * 20)))

    def test_ephemeral_key_not_clamped_alias_reuse(self):
        """Each ciphertext uses a fresh ephemeral key."""
        ephs = {ce.encrypt(PUB, b"x")[:32] for _ in range(2000)}
        self.assertEqual(len(ephs), 2000)


if __name__ == "__main__":
    unittest.main()
