# crypt: post-quantum hybrid public-key encryption whose ciphertext is English sentences

Hybrid X448 + ML-KEM-1024 key encapsulation, ChaCha20-Poly1305, optional hybrid
Ed448 + ML-DSA-87 signatures and random-length padding, followed by a lossless
bytes-to-English codec. Python 3, standard library plus `cryptography` (tested with 51.0.1, built
against an OpenSSL with ML-KEM/ML-DSA) only. This is "v2"; the old X25519 format is gone and
old ciphertexts and keys are not readable.

## Usage

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python main.py keygen --out-dir keys                 # keys/public.pem, keys/private.pem (0600)
.venv/bin/python main.py keygen --out-dir keys --sign          # keys/sign_public.pem, keys/sign_private.pem
.venv/bin/python main.py keygen --out-dir keys2 --passphrase   # private key encrypted (prompts twice)

.venv/bin/python main.py encrypt --pub keys/public.pem "attack at dawn" > msg.txt
.venv/bin/python main.py encrypt --pub keys/public.pem --sign-key keys/sign_private.pem "signed" > signed.txt
.venv/bin/python main.py decrypt --priv keys/private.pem -f msg.txt
.venv/bin/python main.py decrypt --priv keys/private.pem --verify keys/sign_public.pem -f signed.txt
echo "from stdin" | .venv/bin/python main.py encrypt --pub keys/public.pem
```

- Each key file holds two concatenated PEM blocks (X448 + ML-KEM-1024, or Ed448 +
  ML-DSA-87). Both must be present, exactly once; anything else is rejected.
- `keygen` prints the fingerprint of the public bundle (SHAKE-256, 8 groups of 8 hex
  digits). Compare it out of band with the key's owner before trusting a key.
- `--passphrase` encrypts the private file (a scrypt + ChaCha20-Poly1305 wrapper, see Format). The
  passphrase comes from `LINGCRYPT_PASSPHRASE` (for scripts; empty counts as unset),
  otherwise from a hidden prompt when a terminal is attached. With no terminal and no
  variable the command fails with a clean error instead of waiting.
- `decrypt` of a signed message without `--verify` prints the plaintext and writes
  `warning: message claims signer <fp>; signature NOT checked, sender unknown (use --verify)`
  to stderr (the fingerprint is an unauthenticated claim until `--verify` passes). With a
  successful `--verify` it writes `verified sender <fp>`. A failing `--verify`, or
  `--verify` on an unsigned message, is an error and prints nothing to stdout.
- Input comes from the positional argument, `-f FILE` (byte-exact) or stdin.
- Put `--` before text that starts with `-`: `main.py encrypt --pub p.pem -- "-x"`.
- `keygen` refuses to overwrite existing files unless `--force` is given.
- `--min-len` / `--max-len` set the padding range (default 32..96 bytes, limit 1 MiB).
- Plaintext limit is 1 MiB. Errors print `error: ...` and exit 1; Ctrl-C exits 130.
- To wrap the ciphertext for e-mail or chat, use `fold -s -w 72`. Folding in the
  middle of a word (plain `fold -w`) breaks the words and decryption fails.
  Case, line breaks and extra whitespace are ignored by the decoder.

Tests: `.venv/bin/python -m unittest discover -s . -p 'test*.py' -t .`
Benchmark: `.venv/bin/python tests/bench.py` (includes an RSA-OAEP-3072 baseline row)

## Size

The post-quantum material is large: the KEM ciphertext alone is 1568 bytes, an
ML-DSA-87 signature 4627 bytes. The codec turns that into English at roughly 4 bits per
word, so even a one-word message is a long text. Measured for the message `apple`
(default padding 32..96 bytes):

| message  | overhead bytes (blob minus padded inner) | blob size | words (codec) |
|----------|------------------------------------------|-----------|---------------|
| unsigned | 56 + 1568 + 16 = 1640 (+ 5 inner header) | 1672..1736 | about 2600..2700 |
| signed   | 1640 + 4778 (flag, fp, 2 signatures, length) | 6504 (fixed) | about 10100 |

For a signed message the padded inner size is `padme(4783 + len)`, which has 256-byte
granularity at that size, so the default 32..96 range no longer hides the length of short
messages inside a 256-byte step (messages up to about 80 bytes all give the same size).

## Design

Wire format: `ct_x (56) || ct_m (1568) || ChaCha20-Poly1305(inner) || tag (16)`, with
`ct_x` the ephemeral X448 public key and `ct_m` the ML-KEM-1024 ciphertext.
Inner plaintext: `flag (1) || [signer_fp (32) || Ed448 sig (114) || ML-DSA-87 sig (4627)] ||
len (4, big-endian) || message || random padding`; the flag is 0 (unsigned) or 1 (signed).

- Hybrid KEM. Per message: a fresh X448 ephemeral key gives `ss_x`; an ML-KEM-1024
  encapsulation to the recipient gives `ss_m` and `ct_m`. Key and nonce are
  `SHAKE-256(SUITE || lp(ss_m) || lp(ss_x) || lp(ct_x) || lp(pk_x) || lp(ct_m) || lp(pk_m))`
  squeezed to 44 bytes (32 key, 12 nonce; the key is single-use). `SUITE` is
  `lingcrypt-v2/X448+MLKEM1024/SHAKE256/ChaCha20Poly1305` and `lp(x)` is a 4-byte
  big-endian length followed by `x`. Both shared secrets are inputs to the same hash, and
  so are both ciphertexts and both recipient public keys.
- `ct_x || ct_m` is the AEAD associated data, so tampering with any byte of the blob
  fails authentication. ML-KEM decapsulation uses implicit rejection (a modified `ct_m`
  yields an unrelated secret), which also ends in an AEAD failure.
- Why hybrid: the key stays secret if either X448 (classical, ECDH) or ML-KEM-1024
  (post-quantum, NIST FIPS 203, security category 5) is unbroken. That covers a quantum
  attacker who breaks X448, and a future cryptanalytic break of the young ML-KEM lattice
  assumption. Keys are 256-bit and the AEAD is a 256-bit cipher, so Grover's algorithm
  leaves about 128-bit security for the symmetric part.
- Signatures (optional, sign-then-encrypt). The sender signs
  `SUITE || lp(recipient fingerprint) || lp(ct_x) || lp(ct_m) || lp(message)` with Ed448
  and ML-DSA-87 (context `lingcrypt-v2 sig`), and both must verify. The signature
  therefore belongs to one ciphertext and one recipient. It prevents: forwarding (a
  recipient who decrypts a signed message cannot re-encrypt the same signature to a third
  party and have it verify there), replay of the inner payload in a new ciphertext, and
  substituting a different message under an old signature. Signing keys are separate from
  encryption keys. The signature sits inside the encryption, so an outsider cannot see who
  signed or whether a message is signed except by size.
  A recipient still must obtain the sender's signing key fingerprint over a trusted channel;
  there is no PKI.
- Padding: `need` is the inner plaintext size without padding, `R = min_len +
  randbelow(max_len - min_len + 1)`, padded size = `padme(max(need, R))` (Padme, Nikitin et
  al., PETS 2019).
- Fingerprint of a public bundle: `SHAKE-256("lingcrypt-v2 fp" || lp(raw key 1) || lp(raw key 2))`,
  32 bytes, keys in the order X448, ML-KEM-1024 (or Ed448, ML-DSA-87).
- Private keys: PKCS#8 PEM. With a passphrase the whole two-block PEM bundle is wrapped in one
  `LINGCRYPT ENCRYPTED PRIVATE KEY` PEM block: DER = `"lcpk1" || salt(16) || log2_n || r || p ||
  nonce(12) || ChaCha20-Poly1305(key, bundle, aad = everything before the ciphertext)`, with
  `key = scrypt(passphrase, salt, N=2^17, r=8, p=1)` (~128 MiB memory, ~0.3 s to unlock). Loading
  accepts only 14 <= log2_n <= 18, 1 <= r <= 8, 1 <= p <= 2 (at most 256 MiB), so a crafted key file cannot exhaust memory. PKCS#8 `ENCRYPTED PRIVATE KEY`
  (PBES2, only 2048 PBKDF2 rounds in the `cryptography` API) is neither written nor accepted.
- Only `cryptography` primitives (X448, ML-KEM-1024, Ed448, ML-DSA-87, ChaCha20-Poly1305) and
  `hashlib.shake_256` are used; no home-made primitives, only the composition above.
- Codec: the stream is `data || check`, where `check` is the first bits of
  `SHAKE-256("linguistic-codec-v2" || data)`. It is poured into grammar-template slots
  until at least `8n + 32` bits are placed, so the slack after the data is between 32
  and 32 + (capacity of the last sentence) bits. Each slot is a word from a
  power-of-two list (4 to 8 bits per word); template choice is random and cosmetic.
  There is no length header, so the first words carry no constant pattern, and the
  slack is pseudorandom, so the last words carry no frequency fingerprint (the earlier
  `1`-then-zeros padding made index-0 words such as "river" and "ancient" heavily
  over-represented at the end of every message).
  The decoder tries each byte count `n'` whose slack lies in that range and accepts
  the unique one whose tail equals the hash prefix. No match is rejected; several
  matches are rejected as ambiguous, and the encoder redraws templates until its own
  text decodes uniquely (probability about 2^-32 per wrong candidate). Appended or
  dropped sentences and any changed slack word are rejected. Overhead is the 32 check
  bits (about 6 words) plus up to one sentence of slack.
  The check uses no key: an observer who knows the scheme can recompute it. It removes
  the frequency fingerprint and detects accidents, but it is not steganography.

## Security properties and limits

- No public-key scheme is unconditionally unbreakable. Only a one-time pad has that property
  and it needs a pre-shared key as long as the message. Everything here rests on standard
  assumptions (X448 / ML-KEM-1024 / Ed448 / ML-DSA-87 / SHAKE-256 / ChaCha20-Poly1305) that
  could fail; the hybrid design means one of the two KEM assumptions failing alone is not
  enough to read a message (confidentiality, in the random-oracle model for SHAKE-256),
  and both signature assumptions must fail to forge one.
- This composition is a custom hybrid, not a standardized one (not RFC 9180 HPKE, not
  a NIST-approved hybrid mode). It has not been audited; the primitives are standard.
- Probabilistic: the same message encrypts differently every time.
- Length hiding, stated exactly: for all unsigned messages with `5 + len <= min_len` the
  ciphertext size distribution is identical (independent of the length). For `min_len <
  need <= max_len` the distribution depends on the length (the size is never below its
  Padme bucket). Messages with `need > max_len` leak exactly their Padme bucket (overhead up
  to about 12%). Signed messages have a 4778-byte header, so with the defaults all of them
  that are up to about 80 bytes long give the same size (see Size above).
- Tamper-evident: any change to a word or punctuation mark (content words, function
  words, the ephemeral key) is rejected. Usually the codec's keyless 32-bit check
  fires first; an attacker who recomputes that check (it is public) is still
  stopped by the AEAD authentication, which is the actual security guarantee.
- Sender authentication only with signatures and only when the recipient passes `--verify`.
  Without a signature anyone who has your public key can create valid messages to you.
  A signed message decrypted without `--verify` is flagged on stderr but its signature
  is not checked.
- No forward secrecy for the recipient key: whoever obtains the private key (both halves
  of the bundle) can decrypt all past messages. The ephemeral X448 key and the
  encapsulation randomness protect only against a later compromise of the sender.
- Signatures are not deniable. The recipient can show a third party the message, the KEM
  ciphertexts, its own public-key fingerprint and the signatures; anyone with the
  sender's public key can verify them. So a signed message is proof of authorship of
  that ciphertext. What the binding prevents is re-using the signature for a different
  ciphertext or recipient.
- No replay protection: an identical ciphertext can be delivered again and decrypts
  (and verifies) again. Put a timestamp or message ID inside the message if freshness
  matters.
- Randomness: the ephemeral X448 key and the ML-KEM encapsulation both come from the
  system RNG. If its state is ever duplicated (a cloned VM snapshot, a broken fork), two
  messages can share a key and nonce. Hybridisation does not help against that.
- `keygen --force` replaces the two files one after the other; a crash in between can
  leave a new private file next to the old public file (the printed fingerprint shows it).
- Passphrases are Unicode-normalised (NFKC) before use, so the same typed passphrase
  works on every OS.
- Not steganographic: uniform word choice is statistically distinguishable from natural
  English, and the ephemeral key is not Elligator-encoded, so the text is recognisable as
  random-looking data to a determined observer. It only looks like prose.
- Decoding is case- and whitespace-insensitive, so the same bytes have several text
  renderings (case, whitespace, template choice). bytes-to-text itself is lossless.
- Passphrase-protected keys are only as strong as the passphrase (scrypt makes each
  offline guess cost ~128 MiB and ~0.3 s, but cannot rescue a weak one); an unencrypted
  key file relies on file mode 0600. Passphrases from `LINGCRYPT_PASSPHRASE` are visible to same-user processes and in the environment.
- Side channels (timing, cache, fault) depend on the OpenSSL implementation behind
  `cryptography`; Python does not give constant-time guarantees for the surrounding code,
  and secrets are not zeroised from memory.
- Terminal output of `decrypt` is not sanitised: a message may contain escape sequences.
  Redirect to a file if you do not trust the sender.
- Decryption failures do not distinguish between a wrong key and a modified ciphertext;
  signature failures are reported separately, but only after the message has authenticated
  with your own key.
