"""ECIES (X25519 + HKDF-SHA256 + ChaCha20-Poly1305) with random-length padding.

Only primitives from the `cryptography` package are used.  This is a simplified
ECIES, not RFC 9180 HPKE.

Wire format:  ephemeral_public_key (32) || ChaCha20-Poly1305(ciphertext || tag)
Plaintext:    len(4, big-endian) || message || random padding
The ephemeral public key is the AEAD associated data and part of the HKDF
salt, so tampering with any byte of the blob fails authentication.  Bit 255 of
the transmitted key is set randomly (X25519 ignores it, but a fixed 0 would be
a fingerprint); the exact transmitted bytes are what is authenticated.

Padding:  need = 4 + len(message);  R = min_len + randbelow(max_len - min_len + 1);
padded size = padme(max(need, R)), with padme the Padme function (Nikitin et al.,
PETS 2019).  Hence for every message with need <= min_len the size distribution
is identical (independent of the message length).  Messages with
min_len < need <= max_len get a size distribution that depends on need (the
size is never below padme(need)); messages with need > max_len leak exactly
their Padme bucket (overhead at most about 12%).
"""
import os
import secrets

from cryptography.exceptions import InternalError, InvalidTag, UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

_INFO = b"linguistic-ecies-v1"
_KEY_LEN = 32
_TAG_LEN = 16
_HDR = 4
DEFAULT_MIN_LEN = 32  # padded payload size range, bytes (before AEAD tag)
DEFAULT_MAX_LEN = 96
MAX_PAD = 1 << 20  # upper bound for min_len / max_len
MAX_MESSAGE = 1 << 20


class CryptoError(Exception):
    """Bad key, bad parameters or malformed ciphertext."""


class DecryptionError(CryptoError):
    """Authentication failed: wrong private key or tampered ciphertext."""


def _write_new(path, data, mode):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        with os.fdopen(fd, "wb") as f:
            os.fchmod(fd, mode)  # the umask may have cleared bits; done before any key byte is written
            f.write(data)
    except BaseException:  # incl. KeyboardInterrupt: never leave a truncated key file
        os.unlink(path)
        raise


def generate_keypair(priv_path: str, pub_path: str, overwrite: bool = False) -> None:
    if (os.path.abspath(priv_path) == os.path.abspath(pub_path)
            or os.path.realpath(priv_path) == os.path.realpath(pub_path)):
        raise CryptoError("private and public key paths are the same file")
    for p in (priv_path, pub_path):
        if os.path.lexists(p):  # lexists: a dangling symlink counts as existing
            if not overwrite:
                raise CryptoError(f"{p} already exists (use --force to overwrite)")
            if os.path.isdir(p) and not os.path.islink(p):
                raise CryptoError(f"{p} is a directory")
    priv = X25519PrivateKey.generate()
    priv_pem = priv.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    pub_pem = priv.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    try:
        if not overwrite:  # O_EXCL: fails if a name appeared since the check
            _write_new(priv_path, priv_pem, 0o600)
            try:
                _write_new(pub_path, pub_pem, 0o644)
            except BaseException:
                os.unlink(priv_path)  # no orphan private key
                raise
        else:  # temp files + rename: a failed write never destroys the old keypair
            tag = secrets.token_hex(6)
            tmp_priv, tmp_pub = f"{priv_path}.tmp-{tag}", f"{pub_path}.tmp-{tag}"
            try:
                _write_new(tmp_priv, priv_pem, 0o600)
                _write_new(tmp_pub, pub_pem, 0o644)
                os.replace(tmp_priv, priv_path)  # replaces a symlink itself, never its target
                os.replace(tmp_pub, pub_path)
            finally:
                for t in (tmp_priv, tmp_pub):
                    if os.path.lexists(t):
                        os.unlink(t)
    except OSError as e:
        raise CryptoError(f"cannot write key files: {e.strerror or e}") from e


def _load(path, loader, kind, cls):
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        raise CryptoError(f"cannot read {kind} key {path}: {e.strerror}") from e
    except (ValueError, TypeError) as e:  # NUL in path, non-path object
        raise CryptoError(f"invalid {kind} key path") from e
    try:
        key = loader(data)
    except TypeError as e:  # password=None given for an encrypted PEM
        raise CryptoError(f"{path} is passphrase-protected; passphrase-protected keys are not supported") from e
    except (ValueError, UnsupportedAlgorithm, InternalError) as e:
        raise CryptoError(f"{path} is not a valid PEM {kind} key") from e
    if not isinstance(key, cls):
        raise CryptoError(f"{path} is not an X25519 {kind} key")
    return key


def load_public_key(path: str) -> X25519PublicKey:
    return _load(path, serialization.load_pem_public_key, "public", X25519PublicKey)


def load_private_key(path: str) -> X25519PrivateKey:
    return _load(path, lambda b: serialization.load_pem_private_key(b, None), "private", X25519PrivateKey)


def _raw(pub: X25519PublicKey) -> bytes:
    return pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def _aead(shared: bytes, eph: bytes, recipient: bytes):
    okm = HKDF(hashes.SHA256(), _KEY_LEN + 12, eph + recipient, _INFO).derive(shared)
    return ChaCha20Poly1305(okm[:_KEY_LEN]), okm[_KEY_LEN:]  # key, nonce (key is single-use)


def padme(length: int) -> int:
    """Padme (Nikitin et al., PETS 2019): round up keeping only the top log2(log2 L) mantissa bits."""
    e = length.bit_length() - 1
    mask = (1 << max(e - e.bit_length(), 0)) - 1  # e - (floor(log2 e) + 1)
    return (length + mask) & ~mask


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def encrypt(pub: X25519PublicKey, message: bytes,
            min_len: int = DEFAULT_MIN_LEN, max_len: int = DEFAULT_MAX_LEN) -> bytes:
    if not (_is_int(min_len) and _is_int(max_len) and 0 < min_len <= max_len <= MAX_PAD):
        raise CryptoError(f"need integers with 0 < min_len <= max_len <= {MAX_PAD}")
    if not isinstance(message, (bytes, bytearray, memoryview)):
        raise CryptoError("message must be bytes")
    if len(message) > MAX_MESSAGE:
        raise CryptoError(f"message longer than {MAX_MESSAGE} bytes")
    message = bytes(message)
    need = _HDR + len(message)
    target = padme(max(need, min_len + secrets.randbelow(max_len - min_len + 1)))
    inner = len(message).to_bytes(_HDR, "big") + message + os.urandom(target - need)
    eph = X25519PrivateKey.generate()
    eph_raw = bytearray(_raw(eph.public_key()))
    eph_raw[31] = (eph_raw[31] & 0x7F) | (secrets.randbits(1) << 7)
    eph_raw, rcpt_raw = bytes(eph_raw), _raw(pub)
    try:
        shared = eph.exchange(pub)
    except ValueError as e:  # low-order recipient point
        raise CryptoError("invalid recipient public key") from e
    aead, nonce = _aead(shared, eph_raw, rcpt_raw)
    return eph_raw + aead.encrypt(nonce, inner, eph_raw)


def decrypt(priv: X25519PrivateKey, blob: bytes) -> bytes:
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise CryptoError("ciphertext must be bytes")
    blob = bytes(blob)
    if len(blob) < 32 + _TAG_LEN + _HDR:
        raise CryptoError("ciphertext too short")
    eph_raw, body = blob[:32], blob[32:]
    try:
        shared = priv.exchange(X25519PublicKey.from_public_bytes(eph_raw))  # bit 255 is masked here
        aead, nonce = _aead(shared, eph_raw, _raw(priv.public_key()))
        inner = aead.decrypt(nonce, body, eph_raw)
    except (InvalidTag, ValueError) as e:  # ValueError: low-order ephemeral point
        raise DecryptionError("authentication failed: wrong private key or ciphertext was altered") from e
    n = int.from_bytes(inner[:_HDR], "big")
    if _HDR + n > len(inner):
        raise DecryptionError("corrupt payload length")
    return inner[_HDR:_HDR + n]
