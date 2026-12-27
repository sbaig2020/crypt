#!/usr/bin/env python3
"""CLI: keygen / encrypt / decrypt.  Ciphertext is English sentences."""
import argparse
import os
import sys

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


def cmd_keygen(a):
    priv, pub = os.path.join(a.out_dir, "private.pem"), os.path.join(a.out_dir, "public.pem")
    os.makedirs(a.out_dir, exist_ok=True)
    ce.generate_keypair(priv, pub, a.force)
    print(f"wrote {pub}\nwrote {priv}  (keep this secret)")


def cmd_encrypt(a):
    msg = _read_input(a, MAX_INPUT).encode("utf-8")
    blob = ce.encrypt(ce.load_public_key(a.pub), msg, a.min_len, a.max_len)
    print(encode(blob))


def cmd_decrypt(a):
    priv = ce.load_private_key(a.priv)  # fail on a bad key before touching the text
    try:
        blob = decode(_read_input(a, MAX_TEXT))
    except CodecError as e:
        raise ce.CryptoError(f"ciphertext text is malformed or was altered: {e}") from e
    try:
        text = ce.decrypt(priv, blob).decode("utf-8")
    except UnicodeDecodeError:
        raise ce.CryptoError("decrypted data is not valid UTF-8") from None
    sys.stdout.buffer.write(text.encode("utf-8"))  # bytes: independent of the stdout encoding
    if sys.stdout.isatty() and not text.endswith("\n"):
        sys.stdout.buffer.write(b"\n")


def build_parser():
    p = _Parser(description="Asymmetric linguistic encryption (X25519 + ChaCha20-Poly1305).")
    sub = p.add_subparsers(dest="cmd", required=True)

    k = sub.add_parser("keygen", help="generate public.pem / private.pem")
    k.add_argument("--out-dir", default=".")
    k.add_argument("--force", action="store_true", help="overwrite existing keys")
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
    io(e)
    e.set_defaults(fn=cmd_encrypt)

    d = sub.add_parser("decrypt", help="decrypt English sentences back to text")
    d.add_argument("--priv", default="private.pem")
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
