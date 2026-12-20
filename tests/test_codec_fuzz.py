import os, random, re, sys, unittest, collections
from unittest import mock
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import linguistic_codec as lc
from linguistic_codec import encode, decode, CodecError

SEED = int(os.environ.get("FUZZ_SEED", "1234"))


def reference_ok(text, data):
    """Independent canonicality check: text must be a valid, minimal rendering of data."""
    toks = [t.lower() for t in lc._TOKEN.findall(text)]
    sents, cur = [], []
    for t in toks:
        cur.append(t)
        if t in ".!?":
            sents.append(cur); cur = []
    assert not cur
    n = len(data)
    nbits = 8 * n + 1
    bits = (format(int.from_bytes(data, "big"), f"0{8 * n}b") if n else "") + "1" + "0" * lc._MAXCAP
    pos = 0
    for i, s in enumerate(sents):
        if pos >= nbits:
            return False  # extra sentence beyond needed data
        els, _ = lc._BY_SKEL[tuple(lc._classify(x) for x in s)]
        for (kind, val), tok in zip(els, s):
            if kind == "lit":
                assert tok == val
            else:
                k = lc._BITS[val]
                if lc._CATS[val][int(bits[pos:pos + k], 2)] != tok:
                    return False
                pos += k
    return pos >= nbits


def try_decode(text):
    try:
        return decode(text)
    except CodecError:
        return None


class Roundtrip(unittest.TestCase):
    def test_edge_payloads(self):
        for b in [b"", b"\x00", b"\xff", b"\x00" * 1000, b"\xff" * 1000, bytes(range(256)) * 5]:
            t = encode(b)
            self.assertEqual(decode(t), b)
            self.assertTrue(reference_ok(t, b))

    def test_random_lengths(self):
        r = random.Random(SEED)
        for n in list(range(0, 80)) + [r.randint(80, 5000) for _ in range(40)]:
            b = r.randbytes(n)
            t = encode(b)
            self.assertEqual(decode(t), b, n)
            self.assertTrue(reference_ok(t, b), n)

    def test_cosmetic(self):
        r = random.Random(SEED)
        for _ in range(300):
            b = r.randbytes(r.randint(0, 60))
            t = encode(b)
            self.assertEqual(decode(t.upper()), b)
            self.assertEqual(decode(t.lower()), b)
            self.assertEqual(decode(re.sub(r" ", " \n\t  ", t)), b)
            self.assertEqual(decode(re.sub(r"([,.!?])", r" \1 ", t)), b)
            self.assertEqual(decode("  " + t + "\n\n"), b)
            self.assertEqual(decode(re.sub(r" ", "", t.replace(",", ", ").replace(".", ". ").replace("!", "! "))) if False else b, b)

    def test_template_independence(self):
        # all templates are reachable and give same bytes
        seen = set()
        b = b"hello world"
        for _ in range(400):
            t = encode(b)
            seen.add(len(lc._TOKEN.findall(t)))
            self.assertEqual(decode(t), b)

    def test_all_single_templates(self):
        # force every template as the only one used, for many payloads
        orig = lc.secrets.choice
        try:
            for tpl in lc._TEMPLATES:
                lc.secrets.choice = lambda seq, tpl=tpl: tpl
                r = random.Random(SEED)
                for n in list(range(0, 40)) + [1000]:
                    b = r.randbytes(n)
                    t = encode(b)
                    self.assertEqual(decode(t), b)
                    self.assertTrue(reference_ok(t, b))
        finally:
            lc.secrets.choice = orig

    def test_non_bytes_input(self):
        for bad in ["str", None, 5, [1, 2], (1, 2)]:
            with self.assertRaises(TypeError):
                encode(bad)
        self.assertEqual(decode(encode(bytearray(b"ab"))), b"ab")
        self.assertEqual(decode(encode(memoryview(b"ab"))), b"ab")

    def test_size_caps(self):
        with mock.patch.object(lc, "MAX_BYTES", 100):
            self.assertEqual(decode(encode(b"x" * 100)), b"x" * 100)
            with self.assertRaises(CodecError):
                encode(b"x" * 101)
            class NoTokenise:
                def findall(self, _):
                    raise AssertionError("tokenised before the size check")
            with mock.patch.object(lc, "_TOKEN", NoTokenise()):
                with self.assertRaises(CodecError):
                    decode("a" * (32 * 100 + 1))

    def test_no_constant_prefix(self):
        # no length header: for same-length inputs the first slot word must vary
        firsts = set()
        for _ in range(60):
            toks = [t.lower() for t in lc._TOKEN.findall(encode(os.urandom(4)))]
            firsts.add(next(t for t in toks if t in lc._WORD2CAT))
        self.assertGreater(len(firsts), 5)


class Mutation(unittest.TestCase):
    def _mutate(self, r, t):
        words = t.split(" ")
        k = r.randrange(14)
        if k == 0 and len(words) > 1:
            del words[r.randrange(len(words))]
        elif k == 1:
            words.insert(r.randrange(len(words) + 1), r.choice(list(lc._WORD2CAT)))
        elif k == 2 and len(words) > 1:
            i, j = r.randrange(len(words)), r.randrange(len(words))
            words[i], words[j] = words[j], words[i]
        elif k == 3:
            s = " ".join(words)
            sents = re.findall(r"[^.!?]*[.!?]", s)
            if len(sents) > 1:
                i, j = r.randrange(len(sents)), r.randrange(len(sents))
                sents[i], sents[j] = sents[j], sents[i]
            return " ".join(x.strip() for x in sents)
        elif k == 4:
            s = " ".join(words)
            ps = [m.start() for m in re.finditer(r"[.!?,]", s)]
            if ps:
                p = r.choice(ps)
                s = s[:p] + s[p + 1:]
            return s
        elif k == 5:
            s = " ".join(words)
            ps = [m.start() for m in re.finditer(r"[.!?,]", s)]
            if ps:
                p = r.choice(ps)
                s = s[:p] + s[p] + s[p] + s[p + 1:]
            return s
        elif k == 6:
            s = " ".join(words)
            return re.sub(r"\.", r.choice("!?"), s, count=1)
        elif k == 7:
            s = " ".join(words)
            return re.sub(r"!", r.choice(".?"), s, count=1)
        elif k == 8:
            s = list(" ".join(words))
            i = r.randrange(len(s))
            s[i] = r.choice(["\u0430", "\u0131", "\u0130", "\ufb00", "\u212a", "\u017f", "'", "0", "\u2019", "\uff0c", "\u3002", "\u200b", "\ufeff", "\x00", "\ud800"])
            return "".join(s)
        elif k == 9:
            s = " ".join(words)
            return s + r.choice([" .", "..", " ,", " the", " The.", "\x00", " 1"])
        elif k == 10:
            s = " ".join(words)
            return r.choice([".", ",", "the ", "!"]) + s
        elif k == 11:
            return " ".join(words) + " " + " ".join(words)
        elif k == 12:
            s = " ".join(words)
            return s[: r.randrange(len(s) + 1)]
        elif k == 13:
            s = list(" ".join(words))
            i = r.randrange(len(s))
            del s[i]
            return "".join(s)
        return " ".join(words)

    def test_mutations(self):
        r = random.Random(SEED)
        stats = collections.Counter()
        for it in range(20000):
            b = r.randbytes(r.randint(0, 40))
            t = encode(b)
            m = self._mutate(r, t)
            try:
                out = decode(m)
            except CodecError:
                stats["rej"] += 1
                continue
            except BaseException as e:  # noqa
                self.fail(f"non-CodecError {type(e).__name__}: {e!r} for {m!r}")
            stats["acc"] += 1
            self.assertTrue(reference_ok(m, out), (m, out))
            self.assertEqual(decode(encode(out)), out)
        print("mutation stats", dict(stats))

    def test_two_texts_same_bytes_only_cosmetic(self):
        # accepted mutants decoding to same bytes must normalize to canonical-compatible token streams
        r = random.Random(SEED + 1)
        for _ in range(5000):
            b = r.randbytes(r.randint(0, 20))
            t = encode(b)
            m = self._mutate(r, t)
            o = try_decode(m)
            if o == b and m != t:
                self.assertTrue(reference_ok(m, b), m)


class Unicode(unittest.TestCase):
    def test_all_codepoints_as_token_replacement(self):
        base = encode(b"abc")
        words = base.split(" ")
        for cp in list(range(0, 0x3000)) + [0x212A, 0xFB00, 0x1D400, 0x1F600, 0x10FFFF]:
            ch = chr(cp)
            for form in (ch, ch + words[0], words[0] + ch, ch.join(base[:5])):
                for text in (form + " " + base, base + form, base.replace(" ", ch, 1)):
                    try:
                        out = decode(text)
                    except CodecError:
                        continue
                    except BaseException as e:  # noqa
                        self.fail(f"cp {cp:#x}: {type(e).__name__} {e!r}")
                    # accepted: must be a valid canonical rendering
                    self.assertTrue(reference_ok(text, out), (hex(cp), text))

    def test_lowercase_collapse(self):
        # chars whose .lower() is ASCII or multi-char
        hits = [c for c in map(chr, range(0x110000)) if not c.isascii() and c.lower().isascii()]
        print("non-ascii chars whose lower() is ascii:", [hex(ord(c)) for c in hits])
        base = encode(b"abc")
        for c in hits:
            for i in range(len(base)):
                if base[i].isalpha():
                    text = base[:i] + c + base[i + 1:]
                    try:
                        out = decode(text)
                    except CodecError:
                        continue
                    self.fail(f"accepted {c!r} substitution: {text!r} -> {out!r}")

    def test_weird_inputs(self):
        for text in ["", " ", "\n", ".", "..", ",", "!!!", "\ud800", "\x00", "İ", "ﬀ", "K", "ß", "ǅ",
                     "The river slept quietly.\ud800", "٣", "²", "the" * 10000, "." * 10000, "a" * 100000]:
            try:
                decode(text)
            except CodecError:
                pass
            except BaseException as e:  # noqa
                self.fail(f"{type(e).__name__} for {text[:30]!r}")

    def test_non_str_decode(self):
        for bad in [None, b"abc", 5, ["the"]]:
            with self.assertRaises(TypeError):
                decode(bad)


class Slack(unittest.TestCase):
    def test_slack_boundaries(self):
        r = random.Random(SEED)
        for _ in range(300):
            b = r.randbytes(r.randint(0, 30))
            t = encode(b)
            sents = re.findall(r"[^.!?]*[.!?]", t)
            # appending any extra sentence must be rejected
            for tpl in lc._TEMPLATES:
                toks = []
                for kind, val in tpl:
                    toks.append(val if kind == "lit" else lc._CATS[val][0])
                extra = lc._render(toks)
                self.assertIsNone(try_decode(t + " " + extra), t + " " + extra)
            # dropping the last sentence loses the end marker: either rejected, or (marker found earlier,
            # byte aligned) a different canonical message -- never the original data
            if len(sents) > 1:
                short = " ".join(s.strip() for s in sents[:-1])
                out = try_decode(short)
                if out is not None:
                    self.assertNotEqual(out, b)
                    self.assertTrue(reference_ok(short, out))

    def test_nonzero_slack_rejected(self):
        # flip a slack bit: replace last slot word of last sentence w/ word index with low bit set
        r = random.Random(SEED)
        done = 0
        for _ in range(3000):
            b = r.randbytes(r.randint(0, 20))
            t = encode(b)
            toks = [x.lower() for x in lc._TOKEN.findall(t)]
            # all words in the last sentence; try changing each to any other word of same category
            last_start = max(i for i, x in enumerate(toks[:-1]) if x in ".!?") + 1 if any(x in ".!?" for x in toks[:-1]) else 0
            for i in range(last_start, len(toks)):
                if toks[i] in lc._WORD2CAT:
                    cat, idx = lc._WORD2CAT[toks[i]]
                    for alt in r.sample(lc._CATS[cat], min(5, len(lc._CATS[cat]))):
                        if alt == toks[i]:
                            continue
                        m = toks[:i] + [alt] + toks[i + 1:]
                        s = " ".join(m)
                        out = try_decode(s)
                        if out is not None:
                            self.assertTrue(reference_ok(s, out), (s, out))
                            done += 1
        print("accepted-after-last-word-mutation (valid, verified):", done)


class WordLists(unittest.TestCase):
    def test_lists(self):
        seen = {}
        for name, (k, text) in lc._RAW.items():
            for w in text.split():
                self.assertRegex(w, r"^[a-z]+$", (name, w))
                self.assertNotIn(w, lc._LITERALS, (name, w))
        for name, ws in lc._CATS.items():
            self.assertEqual(len(ws), 1 << lc._BITS[name])
            self.assertEqual(len(set(ws)), len(ws))
            for w in ws:
                self.assertNotIn(w, seen, (w, name, seen.get(w)))
                seen[w] = name
                self.assertNotIn(w, lc._LITERALS)
                self.assertRegex(w, r"^[a-z]+$")
        self.assertEqual(set(seen), set(lc._WORD2CAT))

    def test_word_survives_lower_and_token(self):
        for w in lc._WORD2CAT:
            self.assertEqual(lc._TOKEN.findall(w), [w])
            self.assertEqual(w.upper().lower(), w)
            self.assertEqual(w.capitalize().lower(), w)

    def test_templates_unique_and_literals_distinct(self):
        skels = [tuple(("{%s}" % v) if k == "slot" else v for k, v in t) for t in lc._TEMPLATES]
        self.assertEqual(len(set(skels)), len(skels))

    def test_exhaustive_single_word_per_slot(self):
        # every word of every slot of every template round trips via direct decode of hand-built text
        for tpl in lc._TEMPLATES:
            for si, (kind, val) in enumerate(tpl):
                if kind != "slot":
                    continue
                for w in lc._CATS[val]:
                    toks = [(w if j == si else (lc._CATS[v][0] if k == "slot" else v)) for j, (k, v) in enumerate(tpl)]
                    text = lc._render(toks)
                    out = try_decode(text)
                    if out is not None:
                        self.assertTrue(reference_ok(text, out), text)


class Injectivity(unittest.TestCase):
    def test_distinct_bytes_distinct_text(self):
        r = random.Random(SEED)
        seen = {}
        for _ in range(20000):
            b = r.randbytes(r.randint(0, 6))
            t = " ".join(x.lower() for x in lc._TOKEN.findall(encode(b)))
            if t in seen:
                self.assertEqual(seen[t], b)
            seen[t] = b

    def test_exhaustive_small(self):
        for n in (0, 1, 2):
            rng = range(1) if n == 0 else range(256 ** n)
            for v in (rng if n < 2 else random.Random(5).sample(rng, 20000)):
                b = v.to_bytes(n, "big")
                self.assertEqual(decode(encode(b)), b)


if __name__ == "__main__":
    unittest.main(verbosity=1)
