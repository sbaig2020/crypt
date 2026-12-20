"""Subprocess end-to-end tests for main.py. stdlib only; keys live in temp dirs."""
import contextlib
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import main as cli_main  # noqa: E402  (in-process tests for the input size caps)
MAIN = os.path.join(ROOT, "main.py")
PY = sys.executable


def run(args, inp=None, env=None, cwd=None, timeout=120):
    e = dict(os.environ)
    e.update(env or {})
    if isinstance(inp, str):
        inp = inp.encode("utf-8")
    return subprocess.run([PY, MAIN, *args], input=inp if inp is not None else b"",
                          capture_output=True, env=e, cwd=cwd, timeout=timeout)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="crypt_e2e_")
        cls.kd = os.path.join(cls.tmp, "keys")
        r = run(["keygen", "--out-dir", cls.kd])
        assert r.returncode == 0, r.stderr
        cls.pub = os.path.join(cls.kd, "public.pem")
        cls.priv = os.path.join(cls.kd, "private.pem")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def enc(self, msg, how="stdin", extra=(), env=None):
        a = ["encrypt", "--pub", self.pub, *extra]
        if how == "stdin":
            r = run(a, msg, env)
        elif how == "arg":
            r = run(a + ["--", msg], env=env)
        else:
            p = os.path.join(self.tmp, "in.bin")
            with open(p, "wb") as f:
                f.write(msg if isinstance(msg, bytes) else msg.encode("utf-8"))
            r = run(a + ["-f", p], env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def dec(self, ct, how="stdin", priv=None, env=None):
        a = ["decrypt", "--priv", priv or self.priv]
        if how == "stdin":
            return run(a, ct, env)
        if how == "arg":
            return run(a + ["--", ct.decode() if isinstance(ct, bytes) else ct], env=env)
        p = os.path.join(self.tmp, "ct.txt")
        with open(p, "wb") as f:
            f.write(ct if isinstance(ct, bytes) else ct.encode())
        return run(a + ["-f", p], env=env)

    def assertCleanError(self, r):
        self.assertEqual(r.returncode, 1, (r.stdout, r.stderr))
        err = r.stderr.decode("utf-8", "replace")
        self.assertTrue(err.startswith("error: "), err)
        self.assertNotIn("Traceback", err)

    def rt(self, msg, enc_how="stdin", dec_how="stdin"):
        raw = msg if isinstance(msg, bytes) else msg.encode("utf-8")
        ct = self.enc(raw, enc_how)
        r = self.dec(ct, dec_how)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout, raw)


class RoundTrip(Base):
    CASES = {
        "word": "hello", "sentence": "The quick brown fox.", "punct": "!?.,;:'\"()[]{}",
        "trailing_nl": "abc\n", "trailing_nls": "abc\n\n\n", "only_nl": "\n",
        "crlf": "a\r\nb\r\n", "cr": "a\rb", "tabs": "a\tb\t\tc\t", "nul": "a\x00b\x00",
        "lead_dash": "-x", "help": "--help", "dashes": "--", "emoji": "hi \U0001F600\U0001F468\u200d\U0001F469\u200d\U0001F467",
        "rtl": "\u05e9\u05dc\u05d5\u05dd \u0645\u0631\u062d\u0628\u0627", "combining": "e\u0301a\u0308\u0323",
        "zwj": "a\u200db\u200cc\u2060d\ufeff", "ctrl": "\x01\x02\x1b[31m\x7f", "ff_vt": "a\x0b\x0cb",
        "spaces": "  lead and trail  ", "big_cp": "\U0010ffff\U00010000", "bom": "\ufeffbom",
        "u2028": "a\u2028b\u2029c\x85d",
    }

    def test_stdin(self):
        for k, v in self.CASES.items():
            with self.subTest(k):
                self.rt(v, "stdin", "stdin")

    def test_file_both_ways(self):
        for k, v in self.CASES.items():
            with self.subTest(k):
                self.rt(v, "file", "file")

    def test_positional(self):
        for k, v in self.CASES.items():
            if "\x00" in v:
                continue  # NUL cannot be in argv
            with self.subTest(k):
                self.rt(v, "arg", "stdin")

    def test_positional_without_double_dash_leading_dash(self):
        for m in ("-x", "--help", "-"):
            with self.subTest(m):
                r = run(["encrypt", "--pub", self.pub, m])
                if r.returncode != 0:
                    self.assertNotIn(b"Traceback", r.stderr)

    def test_empty(self):
        self.rt("", "stdin", "stdin")
        self.rt("", "file", "file")

    def test_empty_positional(self):
        r = run(["encrypt", "--pub", self.pub, ""])
        self.assertEqual(r.returncode, 0, r.stderr)
        d = self.dec(r.stdout)
        self.assertEqual(d.stdout, b"")

    def test_100kb_file(self):
        self.rt(("lorem ipsum \u00e9\U0001F600\n" * 8000)[:100 * 1024], "file", "file")

    def test_100kb_random_bytes_as_latin_text(self):
        self.rt("".join(chr(32 + (i * 7919) % 90) for i in range(100 * 1024)), "stdin", "stdin")

    def test_decrypt_positional(self):
        ct = self.enc("hello there")
        r = self.dec(ct.decode().strip(), "arg")
        self.assertEqual(r.stdout, b"hello there")

    def test_min_max_len(self):
        for lo, hi in ((1, 1), (5, 5), (200, 300)):
            with self.subTest((lo, hi)):
                ct = self.enc("x", extra=["--min-len", str(lo), "--max-len", str(hi)])
                self.assertEqual(self.dec(ct).stdout, b"x")

    def test_ciphertext_looks_like_english(self):
        ct = self.enc("hello").decode()
        self.assertRegex(ct, r"^[A-Za-z ,.!?\n]+$")

    def test_nondeterministic(self):
        self.assertNotEqual(self.enc("same"), self.enc("same"))

    def test_private_key_mode(self):
        self.assertEqual(os.stat(self.priv).st_mode & 0o777, 0o600)


class Mangled(Base):
    def setUp(self):
        self.msg = "mangle me \U0001F600 please, with some length to span several sentences"
        self.ct = self.enc(self.msg).decode()

    def ok(self, ct):
        r = self.dec(ct)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.decode(), self.msg)

    def test_fold_s(self):
        r = subprocess.run(["fold", "-s", "-w", "60"], input=self.ct.encode(), capture_output=True)
        self.ok(r.stdout)

    def test_fold_midword_w60_is_unsupported_but_clean(self):
        # plain `fold -w 60` splits words mid-token: not supported (README says use `fold -s`)
        r = subprocess.run(["fold", "-w", "60"], input=self.ct.encode(), capture_output=True)
        out = self.dec(r.stdout)
        if out.returncode != 0:
            self.assertCleanError(out)

    def test_fold_w1_breaks_words_expected_fail_is_clean(self):
        r = subprocess.run(["fold", "-w", "5"], input=self.ct.encode(), capture_output=True)
        out = self.dec(r.stdout)
        if out.returncode != 0:
            self.assertCleanError(out)

    def test_blank_lines(self):
        self.ok("\n\n" + self.ct.replace(". ", ".\n\n").replace("! ", "!\n\n") + "\n\n\n")

    def test_lowercase(self):
        self.ok(self.ct.lower())

    def test_uppercase(self):
        self.ok(self.ct.upper())

    def test_crlf_and_tabs(self):
        self.ok(self.ct.replace(" ", "\r\n"))
        self.ok(self.ct.replace(" ", "\t"))

    def test_leading_trailing_space(self):
        self.ok("   " + self.ct + "   \n")

    def test_tampered_word(self):
        words = self.ct.split(" ")
        for i in range(len(words)):
            w = words[i]
            if w.isalpha() and w.lower() not in ("the", "our", "a", "and", "while", "when"):
                break
        # swap with another category word to stay parsable
        other = None
        for j, w2 in enumerate(words):
            if j != i and w2.isalpha() and w2.lower() != w.lower():
                other = j
                break
        words[i], words[other] = words[other], words[i]
        r = self.dec(" ".join(words))
        self.assertNotEqual(r.stdout.decode(), self.msg)
        self.assertCleanError(r)

    def test_unknown_word(self):
        r = self.dec(self.ct.replace(" ", " zzzxqj ", 1))
        self.assertCleanError(r)

    def test_truncated(self):
        r = self.dec(self.ct[: len(self.ct) // 2])
        self.assertCleanError(r)

    def test_missing_last_sentence(self):
        parts = re.split(r"(?<=[.!?]) ", self.ct)
        r = self.dec(" ".join(parts[:-1]))
        self.assertCleanError(r)

    def test_extra_sentence(self):
        parts = re.split(r"(?<=[.!?]) ", self.ct)
        r = self.dec(" ".join(parts + parts[:1]))
        self.assertCleanError(r)

    def test_non_ascii_garbage(self):
        self.assertCleanError(self.dec("\u00e9\u00e9\u00e9 \U0001F600."))

    def test_garbage_english(self):
        self.assertCleanError(self.dec("This is not ciphertext at all."))

    def test_empty_stdin(self):
        self.assertCleanError(self.dec(b""))

    def test_whitespace_only_stdin(self):
        self.assertCleanError(self.dec(b"  \n\n"))

    def test_wrong_key(self):
        other = os.path.join(self.tmp, "other")
        self.assertEqual(run(["keygen", "--out-dir", other]).returncode, 0)
        self.assertCleanError(self.dec(self.ct, priv=os.path.join(other, "private.pem")))

    def test_wrong_key_does_not_leak_plaintext(self):
        other = os.path.join(self.tmp, "other2")
        run(["keygen", "--out-dir", other])
        r = self.dec(self.ct, priv=os.path.join(other, "private.pem"))
        self.assertEqual(r.stdout, b"")


class Keys(Base):
    def test_missing_pub(self):
        self.assertCleanError(run(["encrypt", "--pub", os.path.join(self.tmp, "nope.pem"), "x"]))

    def test_missing_priv(self):
        self.assertCleanError(run(["decrypt", "--priv", os.path.join(self.tmp, "nope.pem"), "x"]))

    def test_default_keys_missing_in_cwd(self):
        d = tempfile.mkdtemp(dir=self.tmp)
        self.assertCleanError(run(["encrypt", "x"], cwd=d))
        self.assertCleanError(run(["decrypt", "x"], cwd=d))

    def test_key_is_directory(self):
        d = os.path.join(self.tmp, "adir")
        os.mkdir(d)
        self.assertCleanError(run(["encrypt", "--pub", d, "x"]))
        self.assertCleanError(run(["decrypt", "--priv", d, "x"]))

    def test_garbage_key_file(self):
        p = os.path.join(self.tmp, "garbage.pem")
        with open(p, "wb") as f:
            f.write(b"not a key\xff\x00")
        self.assertCleanError(run(["encrypt", "--pub", p, "x"]))
        self.assertCleanError(run(["decrypt", "--priv", p, "x"]))

    def test_empty_key_file(self):
        p = os.path.join(self.tmp, "empty.pem")
        open(p, "w").close()
        self.assertCleanError(run(["encrypt", "--pub", p, "x"]))

    def test_swapped_keys(self):
        self.assertCleanError(run(["encrypt", "--pub", self.priv, "x"]))
        self.assertCleanError(run(["decrypt", "--priv", self.pub, "x"]))

    def test_non_x25519_key(self):
        try:
            from cryptography.hazmat.primitives import serialization
            from cryptography.hazmat.primitives.asymmetric import ed25519
        except ImportError:
            self.skipTest("no cryptography in this interpreter")
        k = ed25519.Ed25519PrivateKey.generate()
        p = os.path.join(self.tmp, "ed.pem")
        with open(p, "wb") as f:
            f.write(k.public_key().public_bytes(serialization.Encoding.PEM,
                                                serialization.PublicFormat.SubjectPublicKeyInfo))
        self.assertCleanError(run(["encrypt", "--pub", p, "x"]))

    def test_unreadable_key(self):
        if os.geteuid() == 0:
            self.skipTest("root")
        p = os.path.join(self.tmp, "unread.pem")
        shutil.copy(self.pub, p)
        os.chmod(p, 0)
        self.assertCleanError(run(["encrypt", "--pub", p, "x"]))

    def test_input_file_missing(self):
        self.assertCleanError(run(["encrypt", "--pub", self.pub, "-f", os.path.join(self.tmp, "nofile")]))

    def test_input_file_is_directory(self):
        self.assertCleanError(run(["encrypt", "--pub", self.pub, "-f", self.tmp]))

    def test_keygen_files(self):
        d = os.path.join(self.tmp, "kg")
        r = run(["keygen", "--out-dir", d])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(os.path.isfile(os.path.join(d, "public.pem")))

    def test_keygen_nested_out_dir_created(self):
        d = os.path.join(self.tmp, "a", "b", "c")
        self.assertEqual(run(["keygen", "--out-dir", d]).returncode, 0)

    def test_keygen_no_force(self):
        r = run(["keygen", "--out-dir", self.kd])
        self.assertCleanError(r)
        self.assertIn(b"--force", r.stderr)

    def test_keygen_partial_existing(self):
        d = os.path.join(self.tmp, "partial")
        os.mkdir(d)
        open(os.path.join(d, "public.pem"), "w").close()
        self.assertCleanError(run(["keygen", "--out-dir", d]))
        self.assertFalse(os.path.exists(os.path.join(d, "private.pem")))

    def test_keygen_force_changes_key(self):
        d = os.path.join(self.tmp, "forced")
        run(["keygen", "--out-dir", d])
        before = open(os.path.join(d, "private.pem"), "rb").read()
        r = run(["keygen", "--out-dir", d, "--force"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotEqual(before, open(os.path.join(d, "private.pem"), "rb").read())

    def test_keygen_out_dir_is_file(self):
        p = os.path.join(self.tmp, "afile")
        open(p, "w").close()
        self.assertCleanError(run(["keygen", "--out-dir", p]))

    def test_keygen_out_dir_unwritable(self):
        if os.geteuid() == 0:
            self.skipTest("root")
        d = os.path.join(self.tmp, "ro")
        os.mkdir(d, 0o500)
        try:
            self.assertCleanError(run(["keygen", "--out-dir", d]))
            self.assertCleanError(run(["keygen", "--out-dir", os.path.join(d, "sub")]))
        finally:
            os.chmod(d, 0o700)

    def test_keygen_force_privkey_is_dir(self):
        d = os.path.join(self.tmp, "pdir")
        os.makedirs(os.path.join(d, "private.pem"))
        self.assertCleanError(run(["keygen", "--out-dir", d, "--force"]))

    def test_keygen_does_not_touch_project(self):
        self.assertFalse(os.path.exists(os.path.join(ROOT, "private.pem")))


class Args(Base):
    def lens(self, *lens):
        return run(["encrypt", "--pub", self.pub, *lens, "x"])

    def test_zero_and_negative(self):
        for a in (["--min-len", "0"], ["--min-len", "-5"], ["--max-len", "0"], ["--max-len", "-1"]):
            with self.subTest(a):
                r = self.lens(*a)
                self.assertNotIn(b"Traceback", r.stderr)
                self.assertNotEqual(r.returncode, 0)

    def test_zero_is_exit1_error(self):
        self.assertCleanError(self.lens("--min-len", "0"))
        self.assertCleanError(self.lens("--min-len=-5"))

    def test_min_gt_max(self):
        self.assertCleanError(self.lens("--min-len", "50", "--max-len", "10"))

    def test_default_min_gt_custom_max(self):
        # default min 32 with --max-len 10 -> invalid range, must be a clean error
        self.assertCleanError(self.lens("--max-len", "10"))

    def test_non_integer(self):
        for v in ("abc", "1.5", ""):
            with self.subTest(v):
                r = self.lens("--min-len", v)
                self.assertNotEqual(r.returncode, 0)
                self.assertNotIn(b"Traceback", r.stderr)
                self.assertIn(b"error", r.stderr)

    def test_non_integer_exit_code_is_1(self):
        # all errors exit 1 (argparse's default would be 2)
        r = self.lens("--min-len", "abc")
        self.assertEqual(r.returncode, 1)
        self.assertIn(b"error: ", r.stderr)

    def test_huge_len(self):
        r = self.lens("--min-len", "99999999999999999999", "--max-len", "99999999999999999999")
        self.assertNotIn(b"Traceback", r.stderr)

    def test_large_but_valid_len(self):
        r = self.lens("--min-len", "100000", "--max-len", "100000")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_no_subcommand(self):
        r = run([])
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn(b"Traceback", r.stderr)

    def test_unknown_subcommand(self):
        r = run(["bogus"])
        self.assertNotIn(b"Traceback", r.stderr)
        self.assertEqual(r.returncode, 1)

    def test_help(self):
        self.assertEqual(run(["--help"]).returncode, 0)
        self.assertEqual(run(["encrypt", "--help"]).returncode, 0)


class BadInput(Base):
    def test_invalid_utf8_file(self):
        p = os.path.join(self.tmp, "bad.bin")
        with open(p, "wb") as f:
            f.write(b"ok \xff\xfe bad")
        self.assertCleanError(run(["encrypt", "--pub", self.pub, "-f", p]))

    def test_invalid_utf8_file_truncated_multibyte(self):
        p = os.path.join(self.tmp, "bad2.bin")
        with open(p, "wb") as f:
            f.write("é".encode()[:1])
        self.assertCleanError(run(["encrypt", "--pub", self.pub, "-f", p]))

    def test_non_utf8_stdin(self):
        for raw in (b"\xff\xfe", "caf\u00e9".encode("latin-1"), "hi".encode("utf-16"), b"\xed\xa0\x80"):
            with self.subTest(raw):
                self.assertCleanError(run(["encrypt", "--pub", self.pub], raw))

    def test_utf8_bom_file_preserved(self):
        self.rt(b"\xef\xbb\xbfbom", "file", "file")

    def test_lone_surrogate_in_argv(self):
        # bytes that decode via surrogateescape in argv
        r = subprocess.run([PY, MAIN, "encrypt", "--pub", self.pub, b"a\xffb"],
                           capture_output=True, stdin=subprocess.DEVNULL)
        self.assertCleanError(r)

    def test_lone_surrogate_utf8_encoded_stdin(self):
        # CESU-style encoding of a lone surrogate U+D800
        self.assertCleanError(run(["encrypt", "--pub", self.pub], b"a\xed\xa0\x80b"))

    def test_lone_surrogate_file(self):
        p = os.path.join(self.tmp, "sur.bin")
        with open(p, "wb") as f:
            f.write(b"a\xed\xa0\x80b")
        self.assertCleanError(run(["encrypt", "--pub", self.pub, "-f", p]))

    def test_crlf_via_stdin_exact(self):
        self.rt("a\r\nb\r\n", "stdin", "stdin")

    def test_cr_via_stdin_exact(self):
        self.rt("a\rb\r", "stdin", "stdin")

    def test_stdin_vs_file_equal(self):
        raw = "x\r\ny\rz\n"
        a = self.dec(self.enc(raw, "stdin")).stdout
        b = self.dec(self.enc(raw, "file")).stdout
        self.assertEqual(a, b)

    def test_decrypt_invalid_utf8_ciphertext_file(self):
        p = os.path.join(self.tmp, "ct_bad.bin")
        with open(p, "wb") as f:
            f.write(b"\xff\xfe\xfd")
        self.assertCleanError(run(["decrypt", "--priv", self.priv, "-f", p]))

    def test_decrypt_non_utf8_stdin(self):
        self.assertCleanError(run(["decrypt", "--priv", self.priv], b"\xff\xfe"))

    def test_invalid_utf8_message_text(self):
        r = run(["encrypt", "--pub", self.pub], b"ok \xff")
        self.assertCleanError(r)
        self.assertIn(b"input is not valid UTF-8", r.stderr)

    def _in_process(self, argv, stdin=b""):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), \
                mock.patch.object(sys, "stdin", io.TextIOWrapper(io.BytesIO(stdin))):
            return cli_main.main(argv), err.getvalue()

    def test_input_size_cap_stdin_and_file(self):
        p = os.path.join(self.tmp, "cap.bin")
        with mock.patch.object(cli_main, "MAX_INPUT", 100):
            for how, data in (("stdin", b"x" * 101), ("file", b"x" * 101)):
                with open(p, "wb") as f:
                    f.write(data)
                argv = ["encrypt", "--pub", self.pub] + (["-f", p] if how == "file" else [])
                rc, err = self._in_process(argv, data)
                self.assertEqual(rc, 1, how)
                self.assertTrue(err.startswith("error: ") and "larger than" in err, err)
            # decrypt has its own (larger) cap for the ciphertext text
            with mock.patch.object(cli_main, "MAX_TEXT", 100):
                rc, err = self._in_process(["decrypt", "--priv", self.priv], b"x" * 101)
                self.assertEqual(rc, 1)
                self.assertIn("larger than 100 bytes", err)
            # exactly at the cap is accepted (stdin capped via read(MAX+1))
            with open(p, "wb") as f:
                f.write(b"x" * 100)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(self._in_process(["encrypt", "--pub", self.pub, "-f", p])[0], 0)


class Streams(Base):
    def test_broken_pipe_encrypt_head(self):
        sh = (f'{PY} {MAIN} encrypt --pub {self.pub} -f {os.path.join(self.tmp, "big.txt")} | head -c 10 >/dev/null;'
              ' echo "rc=${PIPESTATUS[0]:-${pipestatus[1]}}"')
        with open(os.path.join(self.tmp, "big.txt"), "w") as f:
            f.write("word " * 20000)
        r = subprocess.run(["bash", "-c", sh.replace("${PIPESTATUS[0]:-${pipestatus[1]}}", "${PIPESTATUS[0]}")],
                           capture_output=True, timeout=120, stdin=subprocess.DEVNULL)
        self.assertNotIn(b"Traceback", r.stderr, r.stderr)
        self.assertNotIn(b"Exception ignored", r.stderr, r.stderr)
        self.assertNotIn(b"BrokenPipeError", r.stderr, r.stderr)
        self.assertEqual(r.stdout.strip(), b"rc=141")

    def test_broken_pipe_message_is_not_errno(self):
        with open(os.path.join(self.tmp, "big2.txt"), "w") as f:
            f.write("word " * 20000)
        r = subprocess.run(["bash", "-c",
                            f'{PY} {MAIN} encrypt --pub {self.pub} -f {self.tmp}/big2.txt | head -c 10 >/dev/null'],
                           capture_output=True, timeout=120, stdin=subprocess.DEVNULL)
        self.assertNotIn(b"Errno 32", r.stderr, r.stderr)

    def test_broken_pipe_decrypt(self):
        big = "w " * 50000
        ct = self.enc(big, "file")
        p = os.path.join(self.tmp, "bigct.txt")
        with open(p, "wb") as f:
            f.write(ct)
        r = subprocess.run(["bash", "-c", f'{PY} {MAIN} decrypt --priv {self.priv} -f {p} | head -c 5 >/dev/null'],
                           capture_output=True, timeout=120, stdin=subprocess.DEVNULL)
        self.assertNotIn(b"Traceback", r.stderr)
        self.assertNotIn(b"Errno 32", r.stderr, r.stderr)

    def test_sigint_no_traceback(self):
        import signal
        import time
        p = subprocess.Popen([PY, MAIN, "encrypt", "--pub", self.pub],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        time.sleep(2)  # let the interpreter start and block reading stdin
        p.send_signal(signal.SIGINT)
        try:
            _, err = p.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            self.fail("did not exit on SIGINT")
        self.assertEqual((p.returncode, err), (130, b""))

    def test_ascii_stdout_emoji_roundtrip(self):
        for env in ({"PYTHONIOENCODING": "ascii"}, {"LANG": "C", "LC_ALL": "C"},
                    {"PYTHONIOENCODING": "ascii", "PYTHONUTF8": "0", "LC_ALL": "C"}):
            with self.subTest(env):
                ct = self.enc("emoji \U0001F600 caf\u00e9", env=env)  # ciphertext is ASCII
                r = self.dec(ct, env=env)
                if r.returncode != 0:
                    self.assertCleanError(r)
                else:
                    self.assertEqual(r.stdout.decode("utf-8"), "emoji \U0001F600 caf\u00e9")

    def test_ascii_env_encrypt_emoji_stdin(self):
        env = {"PYTHONIOENCODING": "ascii"}
        r = run(["encrypt", "--pub", self.pub], "caf\u00e9 \U0001F600", env)
        if r.returncode != 0:
            self.assertCleanError(r)

    def test_c_locale_positional_emoji(self):
        env = {"LC_ALL": "C", "LANG": "C"}
        r = run(["encrypt", "--pub", self.pub, "--", "caf\u00e9 \U0001F600"], env=env)
        if r.returncode != 0:
            self.assertCleanError(r)
        else:
            d = run(["decrypt", "--priv", self.priv], r.stdout, env)
            self.assertEqual(d.stdout.decode("utf-8", "replace"), "caf\u00e9 \U0001F600")

    def test_c_locale_file_roundtrip(self):
        env = {"LC_ALL": "C", "LANG": "C"}
        ct = self.enc("caf\u00e9 \U0001F600\n", "file", env=env)
        r = self.dec(ct, "file", env=env)
        self.assertEqual(r.stdout.decode(), "caf\u00e9 \U0001F600\n")

    def test_stdout_closed(self):
        r = subprocess.run(["bash", "-c", f'{PY} {MAIN} encrypt --pub {self.pub} hi >&-'],
                           capture_output=True, timeout=60, stdin=subprocess.DEVNULL)
        self.assertNotIn(b"Traceback", r.stderr, r.stderr)


if __name__ == "__main__":
    unittest.main()
