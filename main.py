#!/usr/bin/env python3
"""CLI: keygen / encrypt / decrypt.  Ciphertext is English sentences."""
import argparse
import getpass
import os
import sys
import unicodedata

import crypto_engine as ce
from linguistic_codec import MAX_BYTES, CodecError, decode, encode

MAX_INPUT = 1 << 20  # bytes of plaintext (stdin, -f file, positional text)
MAX_TEXT = 32 * MAX_BYTES  # ciphertext text is ~12x longer than the plaintext; same cap as the codec


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # exit 1 like every other error (argparse default is 2)
        self.print_usage(sys.stderr)
        self.exit(1, f"error: {message}\n")


def _read_input(args, limit) -> str:
    try:
        if args.file:
            with open(args.file, "rb") as f:
                raw = f.read(limit + 1)
        elif args.text is not None:
            raw = args.text.encode("utf-8")
        else:
            raw = sys.stdin.buffer.read(limit + 1)
        if len(raw) > limit:
            raise ce.CryptoError(f"input is larger than {limit} bytes")
        return raw.decode("utf-8")
    except UnicodeError:
        raise ce.CryptoError("input is not valid UTF-8") from None


def _pw(s):
    return unicodedata.normalize("NFKC", s).encode("utf-8")  # same bytes for the same typed passphrase on any OS


def _passphrase(prompt, confirm=False):
    """LINGCRYPT_PASSPHRASE, else a hidden prompt (only if a terminal is attached; stdin may carry the message)."""
    env = os.environ.get("LINGCRYPT_PASSPHRASE")
    if env:
        return _pw(env)
    if not (sys.stdin.isatty() or sys.stderr.isatty()):
        raise ce.CryptoError("passphrase needed: set LINGCRYPT_PASSPHRASE (no terminal to prompt on)")
    try:
        pw = getpass.getpass(prompt)
        if confirm and getpass.getpass("Repeat passphrase: ") != pw:
            raise ce.CryptoError("passphrases do not match")
    except EOFError:
        raise ce.CryptoError("passphrase needed: set LINGCRYPT_PASSPHRASE") from None
    if not pw:
        raise ce.CryptoError("empty passphrase")
    return _pw(pw)


def _load_private(loader, path):
    env = os.environ.get("LINGCRYPT_PASSPHRASE")
    try:
        return loader(path, _pw(env) if env else None)
    except ce.PassphraseRequired:
        return loader(path, _passphrase(f"Passphrase for {path}: "))


def cmd_keygen(a):
    name = "sign_" if a.sign else ""
    priv, pub = os.path.join(a.out_dir, name + "private.pem"), os.path.join(a.out_dir, name + "public.pem")
    pw = _passphrase("New passphrase: ", confirm=True) if a.passphrase else None
    os.makedirs(a.out_dir, exist_ok=True)
    gen = ce.generate_sign_keypair if a.sign else ce.generate_keypair
    fp = gen(priv, pub, a.force, pw)
    print(f"wrote {pub}\nwrote {priv}  (keep this secret)\nfingerprint: {ce.fp_str(fp)}")


def cmd_encrypt(a):
    msg = _read_input(a, MAX_INPUT).encode("utf-8")
    pub = ce.load_public_key(a.pub)
    signer = _load_private(ce.load_sign_private_key, a.sign_key) if a.sign_key else None
    print(encode(ce.encrypt(pub, msg, a.min_len, a.max_len, signer)))


def cmd_decrypt(a):
    priv = _load_private(ce.load_private_key, a.priv)  # fail on a bad key before touching the text
    verify = ce.load_sign_public_key(a.verify) if a.verify else None
    try:
        blob = decode(_read_input(a, MAX_TEXT))
    except CodecError as e:
        raise ce.CryptoError(f"ciphertext text is malformed or was altered: {e}") from e
    res = ce.decrypt(priv, blob, verify)
    try:
        text = res.message.decode("utf-8")
    except UnicodeDecodeError:
        raise ce.CryptoError("decrypted data is not valid UTF-8") from None
    if res.verified:
        print(f"verified sender {ce.fp_str(res.signer_fp)}", file=sys.stderr)
    elif res.signer_fp is not None:
        print(f"warning: message claims signer {ce.fp_str(res.signer_fp)}; signature NOT checked, sender unknown (use --verify)", file=sys.stderr)
    sys.stdout.buffer.write(text.encode("utf-8"))  # bytes: independent of the stdout encoding
    if sys.stdout.isatty() and not text.endswith("\n"):
        sys.stdout.buffer.write(b"\n")


def build_parser():
    p = _Parser(description="Asymmetric linguistic encryption (hybrid X448 + ML-KEM-1024, ChaCha20-Poly1305, optional Ed448 + ML-DSA-87 signatures).")
    sub = p.add_subparsers(dest="cmd", required=True)

    k = sub.add_parser("keygen", help="generate public.pem / private.pem (or sign_* with --sign)")
    k.add_argument("--out-dir", default=".")
    k.add_argument("--force", action="store_true", help="overwrite existing keys")
    k.add_argument("--sign", action="store_true", help="generate a signing keypair (sign_public.pem / sign_private.pem)")
    k.add_argument("--passphrase", action="store_true",
                   help="encrypt the private key (prompts twice, or reads LINGCRYPT_PASSPHRASE)")
    k.set_defaults(fn=cmd_keygen)

    def io(sp):
        g = sp.add_mutually_exclusive_group()
        g.add_argument("text", nargs="?", help="input text (default: stdin)")
        g.add_argument("-f", "--file", help="read input from a UTF-8 file, byte-exact")

    e = sub.add_parser("encrypt", help="encrypt text to English sentences")
    e.add_argument("--pub", default="public.pem")
    e.add_argument("--min-len", type=int, default=ce.DEFAULT_MIN_LEN,
                   help="min padded payload bytes (default %(default)s)")
    e.add_argument("--max-len", type=int, default=ce.DEFAULT_MAX_LEN,
                   help="max padded payload bytes (default %(default)s)")
    e.add_argument("--sign-key", help="sign the message with this sign_private.pem")
    io(e)
    e.set_defaults(fn=cmd_encrypt)

    d = sub.add_parser("decrypt", help="decrypt English sentences back to text")
    d.add_argument("--priv", default="private.pem")
    d.add_argument("--verify", help="require a valid signature from this sign_public.pem")
    io(d)
    d.set_defaults(fn=cmd_decrypt)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.fn(args)
        if sys.stdout:  # None when fd 1 was closed
            sys.stdout.flush()
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())  # silence the flush at exit
        return 141
    except (ce.CryptoError, CodecError, OSError, UnicodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
