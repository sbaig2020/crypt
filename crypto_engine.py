"""Post-quantum hybrid public-key encryption (X448 + ML-KEM-1024) with optional hybrid signatures.

Only primitives from the `cryptography` package and hashlib.shake_256 are used; nothing is invented.

Encrypt:  eph X448 key -> ss_x, ct_x (56 B);  ML-KEM-1024 encapsulation -> ss_m, ct_m (1568 B)
          okm = SHAKE-256(SUITE || lp(ss_m) || lp(ss_x) || lp(ct_x) || lp(pk_x) || lp(ct_m) || lp(pk_m)).digest(44)
          key = okm[:32], nonce = okm[32:]  (single-use key)
Wire:     ct_x || ct_m || ChaCha20-Poly1305(inner, aad = ct_x || ct_m)
Inner:    flag (0 unsigned / 1 signed) || [signer_fp (32) || Ed448 sig (114) || ML-DSA-87 sig (4627)]
          || len(4, big-endian) || message || random padding
Signature (sign-then-encrypt): both sign  SUITE || lp(recipient fp) || lp(ct_x) || lp(ct_m) || lp(message),
          so a signature is bound to this ciphertext and this recipient (no forwarding to another recipient).
lp(x) = 4-byte big-endian length || x.

The result is secure if either X448 or ML-KEM-1024 holds (both secrets are hashed into the key);
a signed message needs both Ed448 and ML-DSA-87 to verify.

Padding: need = size of the inner plaintext without padding;  R = min_len + randbelow(max_len - min_len + 1);
padded inner size = padme(max(need, R)), with padme the Padme function (Nikitin et al., PETS 2019).
"""
import base64
import binascii
import hashlib
import os
import re
import secrets
from dataclasses import dataclass

from cryptography.exceptions import InternalError, InvalidSignature, InvalidTag, UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed448, mldsa, mlkem, x448
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

SUITE = b"lingcrypt-v2/X448+MLKEM1024/SHAKE256/ChaCha20Poly1305"
_FP_LABEL = b"lingcrypt-v2 fp"
_SIG_CTX = b"lingcrypt-v2 sig"
_X_LEN, _M_LEN = 56, 1568
_KEM_LEN = _X_LEN + _M_LEN
_FP_LEN, _ED_SIG, _DSA_SIG = 32, 114, 4627
_SIG_LEN = _FP_LEN + _ED_SIG + _DSA_SIG
_TAG_LEN = 16
_HDR = 4
DEFAULT_MIN_LEN = 32  # padded inner size range, bytes (before AEAD tag)
DEFAULT_MAX_LEN = 96
MAX_PAD = 1 << 20  # upper bound for min_len / max_len
MAX_MESSAGE = 1 << 20
_MAX_KEYFILE = 1 << 20


class CryptoError(Exception):
    """Bad key, bad parameters or malformed ciphertext."""


class DecryptionError(CryptoError):
    """Authentication failed: wrong private key, tampered ciphertext or bad signature."""


class PassphraseRequired(CryptoError):
    """The private key file is encrypted and no passphrase was given."""


def _lp(*fields: bytes) -> bytes:
    return b"".join(len(f).to_bytes(4, "big") + f for f in fields)


def _raw(pub) -> bytes:
    return pub.public_bytes_raw()


def _fp_of(*pubs) -> bytes:
    return hashlib.shake_256(_FP_LABEL + _lp(*(_raw(p) for p in pubs))).digest(_FP_LEN)


def fp_str(fp: bytes) -> str:
    """Fingerprint as space-separated hex groups of 8 digits."""
    h = fp.hex()
    return " ".join(h[i:i + 8] for i in range(0, len(h), 8))


# ---- key bundles: two keys each; a file holds both as concatenated PEM blocks ----

def _check_fields(obj, *types):
    for v, t in zip((getattr(obj, f) for f in obj.__dataclass_fields__), types):
        if not isinstance(v, t):
            raise CryptoError(f"{type(obj).__name__} needs {', '.join(t.__name__ for t in types)}")


@dataclass(frozen=True)
class EncPublic:
    x: x448.X448PublicKey
    m: mlkem.MLKEM1024PublicKey

    def __post_init__(self):
        _check_fields(self, x448.X448PublicKey, mlkem.MLKEM1024PublicKey)

    def fingerprint(self) -> bytes:
        return _fp_of(self.x, self.m)


@dataclass(frozen=True)
class EncPrivate:
    x: x448.X448PrivateKey
    m: mlkem.MLKEM1024PrivateKey

    def __post_init__(self):
        _check_fields(self, x448.X448PrivateKey, mlkem.MLKEM1024PrivateKey)

    def public(self) -> EncPublic:
        return EncPublic(self.x.public_key(), self.m.public_key())


@dataclass(frozen=True)
class SignPublic:
    ed: ed448.Ed448PublicKey
    ml: mldsa.MLDSA87PublicKey

    def __post_init__(self):
        _check_fields(self, ed448.Ed448PublicKey, mldsa.MLDSA87PublicKey)

    def fingerprint(self) -> bytes:
        return _fp_of(self.ed, self.ml)


@dataclass(frozen=True)
class SignPrivate:
    ed: ed448.Ed448PrivateKey
    ml: mldsa.MLDSA87PrivateKey

    def __post_init__(self):
        _check_fields(self, ed448.Ed448PrivateKey, mldsa.MLDSA87PrivateKey)

    def public(self) -> SignPublic:
        return SignPublic(self.ed.public_key(), self.ml.public_key())


@dataclass(frozen=True)
class Decrypted:
    message: bytes
    signer_fp: "bytes | None"
    verified: bool


# Each kind: (bundle class, (key class A, key class B), is_private).  Order of A, B is the field order.
_ENC_PUB = (EncPublic, (x448.X448PublicKey, mlkem.MLKEM1024PublicKey), False)
_ENC_PRIV = (EncPrivate, (x448.X448PrivateKey, mlkem.MLKEM1024PrivateKey), True)
_SIGN_PUB = (SignPublic, (ed448.Ed448PublicKey, mldsa.MLDSA87PublicKey), False)
_SIGN_PRIV = (SignPrivate, (ed448.Ed448PrivateKey, mldsa.MLDSA87PrivateKey), True)

_PEM_BLOCK = re.compile(rb"-----BEGIN ([A-Z0-9 ]+)-----.*?-----END \1-----", re.S)
_PUB_LABELS = {b"PUBLIC KEY"}
_PRIV_LABELS = {b"PRIVATE KEY"}

# Passphrase-protected private file: one PEM block whose DER is
# magic || salt16 || log2_n || r || p || nonce12 || ChaCha20-Poly1305(scrypt(pw), pem_bundle, aad=header).
# (PKCS#8 PBES2 in `cryptography` is stuck at 2048 PBKDF2 rounds, hence this wrapper.)
_WRAP_LABEL = b"LINGCRYPT ENCRYPTED PRIVATE KEY"
_WRAP_MAGIC = b"lcpk1"
_WRAP_HDR = len(_WRAP_MAGIC) + 16 + 3 + 12
SCRYPT_LOG2_N, SCRYPT_R, SCRYPT_P = 17, 8, 1  # ~128 MiB, ~0.3 s; tests may lower these
_SCRYPT_LIMITS = ((14, 18), (1, 8), (1, 2))  # accepted on load: at most 256 MiB and 2x the default CPU work


def _scrypt_key(passphrase, salt, log2_n, r, p):
    return Scrypt(salt, 32, 2 ** log2_n, r, p).derive(bytes(passphrase))


def _wrap_bundle(plain_pem, passphrase):
    hdr = (_WRAP_MAGIC + os.urandom(16) + bytes([SCRYPT_LOG2_N, SCRYPT_R, SCRYPT_P]) + os.urandom(12))
    salt, nonce = hdr[5:21], hdr[-12:]
    key = _scrypt_key(passphrase, salt, SCRYPT_LOG2_N, SCRYPT_R, SCRYPT_P)
    der = hdr + ChaCha20Poly1305(key).encrypt(nonce, plain_pem, hdr)
    b64 = base64.b64encode(der)
    lines = b"\n".join(b64[i:i + 64] for i in range(0, len(b64), 64))
    return b"-----BEGIN " + _WRAP_LABEL + b"-----\n" + lines + b"\n-----END " + _WRAP_LABEL + b"-----\n"


def _unwrap_bundle(block, path, passphrase):
    bad = CryptoError(f"cannot decrypt {path}: wrong passphrase or corrupt key")
    body = b"".join(block.split(b"\n")[1:-1])
    try:
        der = base64.b64decode(body, validate=True)
    except (binascii.Error, ValueError):
        raise bad from None
    if len(der) < _WRAP_HDR + 16 or not der.startswith(_WRAP_MAGIC):
        raise bad
    if passphrase is None:
        raise PassphraseRequired(f"{path} is passphrase-protected: passphrase required")
    hdr = der[:_WRAP_HDR]
    salt, params, nonce = hdr[5:21], hdr[21:24], hdr[24:]
    if any(not lo <= v <= hi for v, (lo, hi) in zip(params, _SCRYPT_LIMITS)):
        raise CryptoError(f"{path}: key-derivation parameters out of the accepted range")
    try:
        key = _scrypt_key(passphrase, salt, *params)
        return ChaCha20Poly1305(key).decrypt(nonce, der[_WRAP_HDR:], hdr)
    except (InvalidTag, ValueError, TypeError, InternalError, MemoryError, OverflowError):
        raise bad from None


def _load_bundle(path, kind, label, passphrase=None):
    bundle_cls, classes, private = kind
    try:
        with open(path, "rb") as f:
            data = f.read(_MAX_KEYFILE + 1)
    except OSError as e:
        raise CryptoError(f"cannot read {label} key {path}: {e.strerror}") from e
    except (ValueError, TypeError) as e:  # NUL in path, non-path object
        raise CryptoError(f"invalid {label} key path") from e
    if len(data) > _MAX_KEYFILE:
        raise CryptoError(f"{path} is too large to be a {label} key")
    blocks = list(_PEM_BLOCK.finditer(data))
    if not blocks or _PEM_BLOCK.sub(b"", data).strip():
        raise CryptoError(f"{path} is not a valid PEM {label} key")
    if private and len(blocks) == 1 and blocks[0].group(1) == _WRAP_LABEL:
        data = _unwrap_bundle(blocks[0].group(0), path, passphrase)
        blocks = list(_PEM_BLOCK.finditer(data))
        if not blocks or _PEM_BLOCK.sub(b"", data).strip():
            raise CryptoError(f"{path} is not a valid PEM {label} key")
    if len(blocks) != 2:
        raise CryptoError(f"{path} must contain exactly 2 PEM blocks ({classes[0].__name__}, "
                          f"{classes[1].__name__}), found {len(blocks)}")
    found = {}
    for m in blocks:
        lab = m.group(1)
        if lab == b"ENCRYPTED PRIVATE KEY":
            raise CryptoError(f"{path}: PKCS#8 encrypted keys are an unsupported encrypted-key format; regenerate the key")
        if lab not in (_PRIV_LABELS if private else _PUB_LABELS):
            raise CryptoError(f"{path} is not a {label} key file (PEM block {lab.decode()})")
        try:
            if private:
                key = serialization.load_pem_private_key(m.group(0), None)
            else:
                key = serialization.load_pem_public_key(m.group(0))
        except CryptoError:
            raise
        except (ValueError, TypeError, UnsupportedAlgorithm, InternalError) as e:
            raise CryptoError(f"{path} is not a valid PEM {label} key") from e
        for c in classes:
            if isinstance(key, c):
                if c in found:
                    raise CryptoError(f"{path} contains a duplicate {c.__name__}")
                found[c] = key
                break
        else:
            raise CryptoError(f"{path} contains an unexpected key type ({type(key).__name__}); "
                              f"need {classes[0].__name__} + {classes[1].__name__}")
    return bundle_cls(*(found[c] for c in classes))


def load_public_key(path) -> EncPublic:
    return _load_bundle(path, _ENC_PUB, "encryption public")


def load_private_key(path, passphrase=None) -> EncPrivate:
    return _load_bundle(path, _ENC_PRIV, "encryption private", passphrase)


def load_sign_public_key(path) -> SignPublic:
    return _load_bundle(path, _SIGN_PUB, "signing public")


def load_sign_private_key(path, passphrase=None) -> SignPrivate:
    return _load_bundle(path, _SIGN_PRIV, "signing private", passphrase)


# ---- key generation (hardened file writing shared by both keypair kinds) ----

def _write_new(path, data, mode):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        with os.fdopen(fd, "wb") as f:
            os.fchmod(fd, mode)  # the umask may have cleared bits; done before any key byte is written
            f.write(data)
    except BaseException:  # incl. KeyboardInterrupt: never leave a truncated key file
        os.unlink(path)
        raise


def _pems(keys, private, passphrase):
    if private:
        if passphrase is not None and (not isinstance(passphrase, (bytes, bytearray)) or not passphrase):
            raise CryptoError("passphrase must be non-empty bytes")
        pem = b"".join(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                       serialization.NoEncryption()) for k in keys)
        return pem if passphrase is None else _wrap_bundle(pem, passphrase)
    return b"".join(k.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
                    for k in keys)


def _write_pair(priv_path, pub_path, priv_pem, pub_pem, overwrite):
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


def _generate(priv_path, pub_path, overwrite, passphrase, make):
    if (os.path.abspath(priv_path) == os.path.abspath(pub_path)
            or os.path.realpath(priv_path) == os.path.realpath(pub_path)):
        raise CryptoError("private and public key paths are the same file")
    for p in (priv_path, pub_path):
        if os.path.lexists(p):  # lexists: a dangling symlink counts as existing
            if not overwrite:
                raise CryptoError(f"{p} already exists (use --force to overwrite)")
            if os.path.isdir(p) and not os.path.islink(p):
                raise CryptoError(f"{p} is a directory")
    privs, pubs = make()
    priv_pem = _pems(privs, True, passphrase)
    _write_pair(priv_path, pub_path, priv_pem, _pems(pubs, False, None), overwrite)


def generate_keypair(priv_path, pub_path, overwrite=False, passphrase=None) -> bytes:
    """Write an X448 + ML-KEM-1024 keypair; returns the public bundle's fingerprint."""
    k = EncPrivate(x448.X448PrivateKey.generate(), mlkem.MLKEM1024PrivateKey.generate())
    _generate(priv_path, pub_path, overwrite, passphrase,
              lambda: ((k.x, k.m), (k.x.public_key(), k.m.public_key())))
    return k.public().fingerprint()


def generate_sign_keypair(priv_path, pub_path, overwrite=False, passphrase=None) -> bytes:
    """Write an Ed448 + ML-DSA-87 signing keypair; returns the public bundle's fingerprint."""
    k = SignPrivate(ed448.Ed448PrivateKey.generate(), mldsa.MLDSA87PrivateKey.generate())
    _generate(priv_path, pub_path, overwrite, passphrase,
              lambda: ((k.ed, k.ml), (k.ed.public_key(), k.ml.public_key())))
    return k.public().fingerprint()


# ---- primitives (module-level so tests can pin randomness) ----

def _x_generate():
    return x448.X448PrivateKey.generate()


def _kem_encaps(pk):
    return pk.encapsulate()


def _kem_decaps(sk, ct):
    return sk.decapsulate(ct)


def _kdf(ss_m, ss_x, ct_x, pk_x, ct_m, pk_m):
    okm = hashlib.shake_256(SUITE + _lp(ss_m, ss_x, ct_x, pk_x, ct_m, pk_m)).digest(44)
    return ChaCha20Poly1305(okm[:32]), okm[32:]  # key is single-use


def _sig_data(rcpt_fp, ct_x, ct_m, message):
    return SUITE + _lp(rcpt_fp, ct_x, ct_m, message)


def padme(length: int) -> int:
    """Padme (Nikitin et al., PETS 2019): round up keeping only the top log2(log2 L) mantissa bits."""
    e = length.bit_length() - 1
    mask = (1 << max(e - e.bit_length(), 0)) - 1  # e - (floor(log2 e) + 1)
    return (length + mask) & ~mask


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def encrypt(pub: EncPublic, message: bytes, min_len: int = DEFAULT_MIN_LEN,
            max_len: int = DEFAULT_MAX_LEN, signer: "SignPrivate | None" = None) -> bytes:
    if not (_is_int(min_len) and _is_int(max_len) and 0 < min_len <= max_len <= MAX_PAD):
        raise CryptoError(f"need integers with 0 < min_len <= max_len <= {MAX_PAD}")
    if not isinstance(pub, EncPublic):
        raise CryptoError("recipient key must be an encryption public key bundle")
    if signer is not None and not isinstance(signer, SignPrivate):
        raise CryptoError("signer must be a signing private key bundle")
    if not isinstance(message, (bytes, bytearray, memoryview)):
        raise CryptoError("message must be bytes")
    message = bytes(message)  # before the cap: len() of a memoryview counts items, not bytes
    if len(message) > MAX_MESSAGE:
        raise CryptoError(f"message longer than {MAX_MESSAGE} bytes")
    eph = _x_generate()
    ct_x = _raw(eph.public_key())
    try:
        ss_x = eph.exchange(pub.x)
    except ValueError as e:  # low-order recipient point
        raise CryptoError("invalid recipient public key") from e
    ss_m, ct_m = _kem_encaps(pub.m)
    aead, nonce = _kdf(ss_m, ss_x, ct_x, _raw(pub.x), ct_m, _raw(pub.m))
    head = b"\x00"
    if signer is not None:
        data = _sig_data(pub.fingerprint(), ct_x, ct_m, message)
        head = b"\x01" + signer.public().fingerprint() + signer.ed.sign(data) + signer.ml.sign(data, context=_SIG_CTX)
    need = len(head) + _HDR + len(message)
    target = padme(max(need, min_len + secrets.randbelow(max_len - min_len + 1)))
    inner = head + len(message).to_bytes(_HDR, "big") + message + os.urandom(target - need)
    return ct_x + ct_m + aead.encrypt(nonce, inner, ct_x + ct_m)


def decrypt(priv: EncPrivate, blob: bytes, verify: "SignPublic | None" = None) -> Decrypted:
    if not isinstance(priv, EncPrivate):
        raise CryptoError("private key must be an encryption private key bundle")
    if verify is not None and not isinstance(verify, SignPublic):
        raise CryptoError("verify key must be a signing public key bundle")
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise CryptoError("ciphertext must be bytes")
    blob = bytes(blob)
    if len(blob) < _KEM_LEN + _TAG_LEN + 1 + _HDR:
        raise CryptoError("ciphertext too short")
    ct_x, ct_m, body = blob[:_X_LEN], blob[_X_LEN:_KEM_LEN], blob[_KEM_LEN:]
    pub = priv.public()
    try:
        ss_x = priv.x.exchange(x448.X448PublicKey.from_public_bytes(ct_x))
        ss_m = _kem_decaps(priv.m, ct_m)  # implicit rejection: a wrong ct/key gives a pseudorandom secret
        aead, nonce = _kdf(ss_m, ss_x, ct_x, _raw(pub.x), ct_m, _raw(pub.m))
        inner = aead.decrypt(nonce, body, ct_x + ct_m)
    except (InvalidTag, ValueError) as e:  # ValueError: low-order ephemeral point
        raise DecryptionError("authentication failed: wrong private key or ciphertext was altered") from e
    flag, rest = inner[0], inner[1:]
    if flag not in (0, 1):
        raise DecryptionError("unknown payload format")
    sig = None
    if flag == 1:
        if len(rest) < _SIG_LEN + _HDR:
            raise DecryptionError("corrupt payload length")
        sig, rest = rest[:_SIG_LEN], rest[_SIG_LEN:]
    elif verify is not None:
        raise DecryptionError("message is not signed")
    n = int.from_bytes(rest[:_HDR], "big")
    if _HDR + n > len(rest):
        raise DecryptionError("corrupt payload length")
    message = rest[_HDR:_HDR + n]
    if sig is None:
        return Decrypted(message, None, False)
    signer_fp, ed_sig, dsa_sig = sig[:_FP_LEN], sig[_FP_LEN:_FP_LEN + _ED_SIG], sig[_FP_LEN + _ED_SIG:]
    if verify is None:
        return Decrypted(message, signer_fp, False)
    if signer_fp != verify.fingerprint():
        raise DecryptionError("signature verification failed")
    data = _sig_data(pub.fingerprint(), ct_x, ct_m, message)
    try:
        verify.ed.verify(ed_sig, data)
        verify.ml.verify(dsa_sig, data, context=_SIG_CTX)
    except (InvalidSignature, ValueError) as e:
        raise DecryptionError("signature verification failed") from e
    return Decrypted(message, signer_fp, True)
