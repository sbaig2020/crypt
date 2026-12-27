"""Run:  .venv/bin/python -m unittest -v test_system"""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from cryptography.hazmat.primitives.asymmetric import ed448, mldsa, x448

import crypto_engine as ce
import linguistic_codec as lc
from main import main as cli

HERE = os.path.dirname(os.path.abspath(__file__))


def _keys(tmp):
    priv, pub = os.path.join(tmp, "private.pem"), os.path.join(tmp, "public.pem")
    ce.generate_keypair(priv, pub)
    return ce.load_private_key(priv), ce.load_public_key(pub)


def _seal(pub, s):
    return lc.encode(ce.encrypt(pub, s.encode("utf-8")))


def _open(priv, text):
    return ce.decrypt(priv, lc.decode(text)).message.decode("utf-8")


def _swap_word(text, n):
    """Replace the n-th category word by its neighbour in the same category (valid text, different bits)."""
    a, b = [m.span() for m in re.finditer(r"[A-Za-z]+", text) if m.group().lower() in lc._WORD2CAT][n]
    cat, i = lc._WORD2CAT[text[a:b].lower()]
    return text[:a] + lc._CATS[cat][i ^ 1] + text[b:]


class RequiredProperties(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.priv, cls.pub = _keys(cls._tmp.name)
        cls.outputs = [_seal(cls.pub, "apple") for _ in range(5)]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_1_five_outputs_differ_and_vary_in_length(self):
        self.assertEqual(len(set(self.outputs)), 5)
        words = [len(re.findall(r"[A-Za-z]+", o)) for o in self.outputs]
        self.assertGreater(len(set(words)), 1, words)  # P(all equal) ~ 1e-7

    def test_2_all_five_decrypt_to_apple(self):
        for o in self.outputs:
            self.assertEqual(_open(self.priv, o), "apple")

    def test_3_changing_any_single_word_fails(self):
        text = self.outputs[0]
        spans = [m.span() for m in re.finditer(r"[A-Za-z]+", text)]
        checked = 0
        for a, b in spans:
            w = text[a:b].lower()
            if w not in lc._WORD2CAT:  # function word
                continue
            cat, i = lc._WORD2CAT[w]
            repl = lc._CATS[cat][(i + 1) % len(lc._CATS[cat])]
            bad = text[:a] + repl + text[b:]
            with self.assertRaises((lc.CodecError, ce.CryptoError), msg=bad):
                _open(self.priv, bad)
            checked += 1
        self.assertGreater(checked, 20)

    def test_3b_authentication_failure_is_reported(self):
        blob = bytearray(ce.encrypt(self.pub, b"apple"))
        blob[40] ^= 1
        with self.assertRaises(ce.DecryptionError):
            ce.decrypt(self.priv, bytes(blob))
        # a same-category word swap breaks the codec check; a re-encoded flipped blob reaches (and fails) auth
        with self.assertRaises(lc.CodecError):
            lc.decode(_swap_word(self.outputs[1], 5))
        with self.assertRaises(ce.DecryptionError):
            ce.decrypt(self.priv, lc.decode(lc.encode(bytes(blob))))

    def test_3c_function_words_and_punctuation_are_authenticated(self):
        text = self.outputs[0]
        spans = [m.span() for m in re.finditer(r"[A-Za-z]+|[,.!?]", text)]
        words, puncts = sorted(lc._LITERALS), sorted(lc._PUNCT)
        checked = 0
        for a, b in spans:
            tok = text[a:b].lower()
            if tok in lc._LITERALS:
                alts = [w for w in words if w != tok]
            elif tok in lc._PUNCT:
                alts = [c for c in puncts if c != tok]
            else:
                continue
            for alt in alts + [""]:
                with self.assertRaises((lc.CodecError, ce.DecryptionError), msg=(tok, alt)):
                    _open(self.priv, text[:a] + alt + text[b:])
                checked += 1
        self.assertGreater(checked, 50)


class MoreChecks(unittest.TestCase):
    def test_wrong_private_key(self):
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            _, pub = _keys(t1)
            other, _ = _keys(t2)
            with self.assertRaises(ce.DecryptionError):
                _open(other, _seal(pub, "secret"))

    def test_universal_input(self):
        samples = ["", "apple", "hello, world!", "Ünïcödé — naïve café", "🍎🔐 emoji 😀",
                   "line1\nline2\ttab", "日本語のテキスト", "x" * 500, '{"json": [1, 2, null]}']
        with tempfile.TemporaryDirectory() as t:
            priv, pub = _keys(t)
            for s in samples:
                self.assertEqual(_open(priv, _seal(pub, s)), s)

    def test_padding_hides_length(self):
        with tempfile.TemporaryDirectory() as t:
            _, pub = _keys(t)
            sizes = {len(ce.encrypt(pub, b"hi", 32, 96)) for _ in range(300)}
            self.assertGreater(len(sizes), 10)
            self.assertTrue(all(1640 + ce.padme(32) <= s <= 1640 + ce.padme(96) for s in sizes))

    def test_codec_roundtrip_all_small_lengths(self):
        for n in range(0, 150):
            d = os.urandom(n)
            self.assertEqual(lc.decode(lc.encode(d)), d)

    def test_codec_edge_bytes(self):
        for d in (b"\x00" * 40, b"\xff" * 40, b"\x00", b"\xff"):
            self.assertEqual(lc.decode(lc.encode(d)), d)

    def test_codec_rejects_garbage(self):
        good = lc.encode(os.urandom(30))
        zero = "The %s %s %s." % (lc._CATS["NOUN"][0], lc._CATS["IV"][0], lc._CATS["ADV"][0])
        for bad in ["", "hello world", "123", good[:-1], good + " " + zero,  # extra sentence
                    good.replace(".", "", 1), zero]:
            with self.assertRaises(lc.CodecError, msg=bad):
                lc.decode(bad)

    def test_codec_ignores_case_and_whitespace(self):
        d = os.urandom(20)
        t = lc.encode(d)
        self.assertEqual(lc.decode(t.upper().replace(" ", "\n  ")), d)

    def test_every_template_decodes(self):
        seen = set()
        for _ in range(400):
            d = os.urandom(8)
            t = lc.encode(d)
            seen.update(lc._BY_SKEL[tuple(lc._classify(x.lower()) for x in re.findall(r"[A-Za-z]+|[,.!?]", s))][1]
                        for s in re.findall(r"[^.!?]+[.!?]", t))
            self.assertEqual(lc.decode(t), d)
        self.assertGreater(len(seen), 4)


class EngineProperties(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.priv, cls.pub = _keys(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_ephemeral_key_tampering_fails(self):
        blob = ce.encrypt(self.pub, b"apple")
        for bit in range(56 * 8):  # every bit of the X448 ephemeral key
            bad = bytearray(blob)
            bad[bit // 8] ^= 1 << (bit % 8)
            with self.assertRaises(ce.DecryptionError, msg=bit):
                ce.decrypt(self.priv, bytes(bad))

    def test_kem_ciphertext_tampering_fails(self):
        blob = ce.encrypt(self.pub, b"apple")
        for i in range(56, 56 + 1568, 41):
            bad = bytearray(blob)
            bad[i] ^= 1 << (i % 8)
            with self.assertRaises(ce.DecryptionError, msg=i):
                ce.decrypt(self.priv, bytes(bad))

    def test_low_order_recipient_key(self):
        for hx in ("00" * 56, "01" + "00" * 55):
            try:
                x = x448.X448PublicKey.from_public_bytes(bytes.fromhex(hx))
            except ValueError:
                continue
            with self.assertRaises(ce.CryptoError):
                ce.encrypt(ce.EncPublic(x, self.pub.m), b"x")

    def test_small_messages_have_identical_size_distribution(self):
        lo, hi = ce.DEFAULT_MIN_LEN, ce.DEFAULT_MAX_LEN
        ovh = 56 + 1568 + 16
        # exhaustive over the random choice R: same sizes for every message with need <= min_len
        for r in range(hi - lo + 1):
            with mock.patch.object(ce.secrets, "randbelow", lambda n, r=r: r):
                sizes = {len(ce.encrypt(self.pub, b"x" * k)) for k in (0, 1, lo - 5)}
            self.assertEqual(sizes, {ovh + ce.padme(lo + r)}, r)
        # and the real sampler stays inside [padme(min), padme(max)]
        for k in (1, lo - 5):
            sizes = [len(ce.encrypt(self.pub, b"x" * k)) - ovh for _ in range(100)]
            self.assertTrue(ce.padme(lo) <= min(sizes) and max(sizes) <= ce.padme(hi), (k, min(sizes), max(sizes)))

    def test_long_messages_size_is_padme_of_need(self):
        for k in (93, 200, 1000, 5000):
            sizes = {len(ce.encrypt(self.pub, b"x" * k)) for _ in range(10)}
            self.assertEqual(sizes, {56 + 1568 + 16 + ce.padme(5 + k)}, k)


class SignedRequiredProperties(unittest.TestCase):
    """The three required properties also hold for signed messages."""

    @classmethod
    def setUpClass(cls):
        cls.priv, cls.pub = _keys(tempfile.mkdtemp())
        cls.signer = ce.SignPrivate(ed448.Ed448PrivateKey.generate(), mldsa.MLDSA87PrivateKey.generate())
        cls.outputs = [lc.encode(ce.encrypt(cls.pub, b"apple", signer=cls.signer)) for _ in range(5)]

    def test_differ_decrypt_verify(self):
        self.assertEqual(len(set(self.outputs)), 5)
        for o in self.outputs:
            r = ce.decrypt(self.priv, lc.decode(o), self.signer.public())
            self.assertEqual((r.message, r.verified), (b"apple", True))

    def test_changing_any_sampled_word_fails(self):
        text = self.outputs[0]
        spans = [m.span() for m in re.finditer(r"[A-Za-z]+", text) if m.group().lower() in lc._WORD2CAT]
        for a, b in spans[::97]:
            cat, i = lc._WORD2CAT[text[a:b].lower()]
            bad = text[:a] + lc._CATS[cat][(i + 1) % len(lc._CATS[cat])] + text[b:]
            with self.assertRaises((lc.CodecError, ce.CryptoError), msg=bad[:80]):
                _open(self.priv, bad)


class ReviewRegressions(unittest.TestCase):
    def test_force_failure_keeps_old_keypair(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as t:
            priv, pub = os.path.join(t, "private.pem"), os.path.join(t, "public.pem")
            ce.generate_keypair(priv, pub)
            old = open(priv, "rb").read(), open(pub, "rb").read()
            real = ce._write_new

            def fail_pub(path, data, mode):
                if ".pem.tmp-" in path and path.startswith(pub):
                    raise OSError(28, "No space left on device")
                return real(path, data, mode)
            with mock.patch.object(ce, "_write_new", fail_pub):
                with self.assertRaises(ce.CryptoError):
                    ce.generate_keypair(priv, pub, overwrite=True)
            self.assertEqual((open(priv, "rb").read(), open(pub, "rb").read()), old)
            self.assertEqual(sorted(os.listdir(t)), ["private.pem", "public.pem"])  # no temp files
            ce.generate_keypair(priv, pub, overwrite=True)
            self.assertNotEqual(open(priv, "rb").read(), old[0])
            self.assertEqual(oct(os.stat(priv).st_mode & 0o777), "0o600")

    def test_bom_is_ignored(self):
        d = os.urandom(10)
        self.assertEqual(lc.decode("\ufeff" + lc.encode(d)), d)

    def test_file_and_text_are_exclusive(self):
        r = subprocess.run([sys.executable, os.path.join(HERE, "main.py"), "encrypt", "-f", "x", "y"],
                           capture_output=True, text=True, stdin=subprocess.DEVNULL)
        self.assertEqual(r.returncode, 1)
        self.assertIn("not allowed with", r.stderr)


class CLI(unittest.TestCase):
    def run_cli(self, *args, stdin=None):
        return subprocess.run([sys.executable, os.path.join(HERE, "main.py"), *args],
                              input=stdin if stdin is not None else "", capture_output=True, text=True, encoding="utf-8", cwd=HERE)

    def test_end_to_end_and_errors(self):
        with tempfile.TemporaryDirectory() as t, tempfile.TemporaryDirectory() as t2:
            pub, priv = os.path.join(t, "public.pem"), os.path.join(t, "private.pem")
            self.assertEqual(self.run_cli("keygen", "--out-dir", t).returncode, 0)
            self.assertEqual(oct(os.stat(priv).st_mode & 0o777), "0o600")
            self.assertNotEqual(self.run_cli("keygen", "--out-dir", t).returncode, 0)  # no silent overwrite

            enc = self.run_cli("encrypt", "--pub", pub, "apple 🍎")
            self.assertEqual(enc.returncode, 0, enc.stderr)
            dec = self.run_cli("decrypt", "--priv", priv, stdin=enc.stdout)
            self.assertEqual(dec.stdout, "apple 🍎")

            blob = bytearray(lc.decode(enc.stdout))
            blob[40] ^= 1
            bad = self.run_cli("decrypt", "--priv", priv, stdin=lc.encode(bytes(blob)))
            self.assertEqual(bad.returncode, 1)
            self.assertTrue(bad.stderr.startswith("error:"))
            self.assertIn("authentication failed", bad.stderr)
            self.assertNotIn("Traceback", bad.stderr)

            self.run_cli("keygen", "--out-dir", t2)
            wrong = self.run_cli("decrypt", "--priv", os.path.join(t2, "private.pem"), stdin=enc.stdout)
            self.assertEqual(wrong.returncode, 1)
            self.assertIn("authentication failed", wrong.stderr)

            missing = self.run_cli("decrypt", "--priv", "/nonexistent.pem", "x")
            self.assertEqual(missing.returncode, 1)
            self.assertNotIn("Traceback", missing.stderr)


if __name__ == "__main__":
    unittest.main()
