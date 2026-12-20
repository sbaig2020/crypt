# crypt: public-key encryption whose ciphertext is English sentences

X25519 ECIES with random-length padding, followed by a lossless bytes-to-English
codec. Python 3, standard library plus `cryptography` only.

## Usage

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python main.py keygen --out-dir keys          # keys/public.pem, keys/private.pem (0600)
.venv/bin/python main.py encrypt --pub keys/public.pem "attack at dawn" > msg.txt
.venv/bin/python main.py decrypt --priv keys/private.pem -f msg.txt
echo "from stdin" | .venv/bin/python main.py encrypt --pub keys/public.pem
```

- Input comes from the positional argument, `-f FILE` (byte-exact) or stdin.
- Put `--` before text that starts with `-`: `main.py encrypt --pub p.pem -- "-x"`.
- `keygen` refuses to overwrite existing files unless `--force` is given.
- `--min-len` / `--max-len` set the padding range (default 32..96 bytes, limit 1 MiB).
- Plaintext limit is 1 MiB. Errors print `error: ...` and exit 1; Ctrl-C exits 130.
- To wrap the ciphertext for e-mail or chat, use `fold -s -w 72`. Folding in the
  middle of a word (plain `fold -w`) breaks the words and decryption fails.
  Case, line breaks and extra whitespace are ignored by the decoder.

Tests: `.venv/bin/python -m unittest discover -s . -p 'test*.py' -t .`
Benchmark: `.venv/bin/python tests/bench.py`

## Design

Wire format: `ephemeral_public_key (32) || ChaCha20-Poly1305(len(4) || message || padding) || tag (16)`.

- Fresh X25519 ephemeral key per message. Key and nonce come from
  `HKDF-SHA256(shared, salt = eph_pub || recipient_pub, info = "linguistic-ecies-v1")`
  (44 bytes: 32 key, 12 nonce; the key is single-use). The 32 transmitted
  ephemeral bytes are also the AEAD associated data.
- Bit 255 of the ephemeral key is set randomly (X25519 ignores it; a constant 0
  would be a fingerprint). It is authenticated like every other byte.
- Padding: `need = 4 + len(message)`, `R = min_len + randbelow(max_len - min_len + 1)`,
  padded size = `padme(max(need, R))` (Padme, Nikitin et al., PETS 2019).
- Codec: the ciphertext bits plus a single `1` end marker (then zeros to the end of
  the last sentence) are poured into grammar-template slots. Each slot is a word from
  a power-of-two list (4 to 8 bits per word); template choice is random and
  cosmetic. There is no length header, so the first words carry no constant pattern.
  The decoder takes the last `1` as the marker and rejects any text with a
  different number of sentences than the encoder would emit.

## Security properties and limits

- Probabilistic: the same message encrypts differently every time.
- Length hiding, stated exactly: for all messages with `4 + len <= min_len` the
  ciphertext size distribution is identical (independent of the length). For
  `min_len < 4 + len <= max_len` the distribution depends on the length (the size
  is never below its Padme bucket). Messages with `4 + len > max_len` leak exactly
  their Padme bucket (overhead up to about 12%), i.e. their length to within ~12%.
- Tamper-evident: any change to the ciphertext (including the ephemeral key, the
  function words and the punctuation) is rejected by the codec or by authentication.
- No sender authentication: ECIES only authenticates "someone with the public key".
  Anyone who has your public key can create valid messages to you. Add signatures if
  you need to know who wrote a message.
- Not steganographic: uniform word choice is statistically distinguishable from
  natural English, and the ephemeral key is not Elligator-encoded, so the text is
  recognisable as random-looking data to a determined observer. It only looks like prose.
- Decoding is case- and whitespace-insensitive, so the same bytes have several text
  renderings (case, whitespace, template choice). bytes-to-text itself is lossless.
- No forward secrecy for the recipient key: whoever obtains the private key can
  decrypt all past messages.
- The private key is stored unencrypted (file mode 0600); passphrase-protected keys
  are not supported.
- Terminal output of `decrypt` is not sanitised: a message may contain escape
  sequences. Redirect to a file if you do not trust the sender.
- Simplified ECIES, not RFC 9180 HPKE. Main differences: no HPKE labelled
  extract/expand or suite identifiers, no KEM/KDF/AEAD ids in the key schedule,
  nonce derived from HKDF instead of a base nonce plus sequence number, no
  `info`/context parameter or PSK/auth modes, and a random bit 255 in the
  encapsulated key.
