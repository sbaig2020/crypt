"""Lossless bytes <-> English sentences codec.

Bit stream layout:  data bits (8n) | check bits, poured into grammar-template slots.
The check is the first bits of SHAKE-256("linguistic-codec-v2" || data), so the
slack after the data is pseudorandom, not zeros (zeros would make index-0 words a
frequency fingerprint at the end of every message).  There is no length header (a
header would make the first words near-constant): the decoder instead tries every
byte count n' whose slack s = T - 8n' (T = total slot bits) satisfies
CHECK_BITS <= s < CHECK_BITS + capacity(last sentence), and accepts the unique n'
whose tail equals the first s bits of the hash.  Zero matches -> CodecError, more
than one -> CodecError("ambiguous"); the encoder redraws templates until exactly
one candidate (its own) passes, so encode output always decodes uniquely.
Every slot holds a word from a fixed-size (power of two) category list, so a word
is exactly k bits.  Template choice is random and purely cosmetic: each template
has a unique skeleton (function words + slot categories), so the decoder recovers
the template from the surface text and never needs it as data.

bytes -> text is injective (lossless).  text -> bytes is many-to-one only over
case, whitespace and the cosmetic template choice.  The check needs no key, so an
observer who knows the scheme can recompute it: this removes the frequency
fingerprint and gives integrity against accidents, nothing more.
"""
import hashlib
import re
import secrets


class CodecError(ValueError):
    """Text is not a valid encoding."""


_LITERALS = {"the", "every", "one", "our", "when", "and", "while"}
_PUNCT = {",", ".", "!", "?"}
CHECK_BITS = 32
_DOMAIN = b"linguistic-codec-v2"
# Largest input: 1 MiB message + 4-byte header, Padme growth (<= 12.5%), 48 bytes of ECIES overhead.
MAX_BYTES = (1 << 20) + (1 << 17) + 4096

# name: (bits per word, words).  Lists are deduplicated globally in this order
# and cut to exactly 2**bits entries.
_RAW = {
    "PREP": (4, """near behind beside beyond under above across around inside
        outside toward through along between against beneath"""),
    "NOUN": (8, """river mountain garden window mirror lantern bridge forest ocean desert island
        harbor village castle tower market street kitchen library museum theater station airport
        farm meadow valley canyon glacier volcano lake pond stream waterfall cave cliff beach
        shore dune orchard vineyard field barn cottage cabin palace temple church chapel
        monastery fortress dungeon cellar attic balcony porch fountain statue painting portrait
        poem novel letter message secret story legend riddle puzzle melody song symphony drum
        guitar violin piano flute trumpet harp whistle bell clock compass map telescope
        microscope engine rocket ship boat canoe sailor captain pilot driver farmer baker butcher
        tailor painter sculptor writer teacher student doctor nurse judge soldier knight wizard
        witch dragon unicorn giant dwarf fairy ghost angel prince princess king queen emperor
        merchant traveler stranger neighbor child baby elder hunter fisherman shepherd miner
        carpenter blacksmith weaver potter jeweler gardener cook waiter guard thief pirate rebel
        spy detective scientist engineer inventor explorer artist dancer singer actor clown
        magician tiger lion eagle falcon sparrow raven owl swan heron crane wolf fox bear rabbit
        deer horse donkey camel elephant monkey dolphin whale shark turtle lizard snake spider
        beetle butterfly bee ant frog salmon trout apple orange lemon cherry peach pear plum
        grape melon berry banana carrot potato onion pepper tomato bread cheese butter honey
        sugar salt soup cake cookie candle blanket pillow carpet curtain table chair bench ladder
        bucket basket bottle jar kettle spoon knife hammer needle thread rope chain anchor sword
        shield arrow spear helmet crown ring necklace coin treasure key lock door gate fence wall
        roof stairs floor ceiling storm thunder lightning rainbow shadow sunrise sunset moon star
        comet planet galaxy cloud breeze blizzard flood drought harvest winter summer autumn
        morning evening midnight journey adventure mystery dream memory promise question answer
        lesson trouble victory battle festival wedding parade circus carnival machine robot wagon
        carriage bicycle train tunnel road path trail"""),
    "TV": (8, """praised followed greeted watched rescued chased carried guarded painted visited
        remembered forgot admired betrayed blessed built buried captured cherished chose cleaned
        climbed collected comforted conquered cooked covered crossed crushed cursed defeated
        defended delivered described destroyed discovered doubted dragged drew dropped embraced
        encouraged enjoyed entertained examined explored fed fetched fixed folded forgave found
        framed freed gathered gave grabbed guided hauled healed heard helped hid hired hugged
        hunted imitated inspired invited joined judged kicked kissed knew lifted loved mended met
        missed moved nursed observed offered opened paid pardoned pinched planted pulled punished
        pushed questioned raised reached recognized rejected released repaired rewarded robbed
        rowed ruined saved scolded searched seized sent served shaped shared shielded showed
        silenced smelled soothed spared steered stopped stirred studied surprised taught tasted
        teased thanked threatened tickled touched trained trapped trusted tugged turned
        understood unlocked warned washed welcomed whipped wrapped wounded abandoned accepted
        accused adopted advised allowed amazed announced annoyed answered applauded arrested
        assisted attacked avoided baked battered bothered bribed brushed bumped burned bought
        called calmed caught challenged changed checked chewed claimed coached combed compared
        confused connected consoled convinced copied corrected counted crowned cured damaged
        dared decorated delayed deserved dismissed disturbed dressed dried dumped earned emptied
        enchanted exchanged excused exposed fancied fascinated filled fooled forced formed
        frightened fulfilled grasped tracked tamed tossed traded traced twisted unveiled upset
        valued vexed wanted weighed wiped wished won worried yanked yielded zapped boosted
        braved bundled buttered cheered chopped clasped clutched coaxed crafted dazzled
        drenched dusted engaged fetched flattered gripped grilled hauled hoisted hurled
        interrupted jolted launched lured measured mocked nudged outsmarted overtook parked
        patrolled peeled polished pounded prodded quoted rattled rescued ridiculed rocked
        sheltered shoved snatched spotted squeezed stroked tackled tipped tormented trimmed
        unwrapped wrecked"""),
    "IV": (7, """slept waited wandered laughed cried smiled sighed danced whispered shouted
        yawned shivered trembled hesitated paused rested stumbled tumbled drifted floated sank
        vanished appeared arrived departed returned lingered hummed glowed shimmered blossomed
        withered flourished thrived struggled panicked rejoiced celebrated complained protested
        wept sneezed coughed snored dreamed wondered gasped giggled grinned frowned sulked
        marched strolled galloped sprinted crawled leaped jumped hopped skipped swam dove
        soared fluttered hovered glided tiptoed paced lurked loitered idled bloomed faded
        flickered sparkled shone burst exploded collapsed crumbled melted froze boiled bubbled
        sizzled rumbled thundered roared howled barked purred chirped buzzed rustled creaked
        groaned echoed persisted retreated advanced surrendered triumphed succeeded failed
        prospered suffered recovered awoke relaxed meditated prayed worshipped bowed knelt sat
        stood yelled sang fidgeted blinked flinched squirmed squealed trudged ambled lounged
        slumbered stirred shuddered swayed tottered wavered vibrated bellowed murmured muttered
        grumbled sobbed shrieked cheered"""),
    "ADJ": (8, """ancient quiet clever brave gentle fierce humble proud lonely cheerful gloomy
        golden silver crimson scarlet azure emerald amber ivory ebony purple violet orange
        yellow green blue gray white black pale bright dark dim shiny dull smooth rough soft
        hard sharp blunt heavy light tall short narrow wide deep shallow thick thin round square
        crooked straight tiny huge giant little massive slender plump frail sturdy fragile
        mighty weak strong swift slow rapid sluggish lively sleepy restless patient eager
        anxious calm nervous bold timid shy curious careful careless honest sly cunning wise
        foolish silly serious playful solemn merry jolly grumpy kind cruel generous selfish
        loyal faithful mysterious ordinary strange familiar famous obscure hidden open closed
        empty crowded busy idle wealthy poor fancy plain elegant clumsy graceful awkward noisy
        silent loud hushed fragrant sweet bitter sour salty spicy bland juicy crispy crunchy
        tender warm cool cold hot frozen icy burning damp dry wet muddy dusty sandy rocky grassy
        leafy woody stormy cloudy sunny foggy windy snowy rainy misty gleaming glowing
        sparkling flickering shimmering faded rusty broken polished ragged tattered velvet
        wooden stone iron copper bronze marble crystal wild tame domestic feral distant nearby
        remote local foreign native royal noble common modern primitive vintage fresh stale
        ripe raw cooked baked roasted toasted frosty cozy snug roomy cramped spacious vast
        endless eternal fleeting brief lasting sudden gradual steady wobbly shaky stable
        radiant dazzling dreary vivid subtle gaudy lavish frugal thrifty reckless daring
        cautious wary vigilant drowsy weary exhausted lazy diligent tireless stubborn flexible
        rigid supple nimble agile lumbering hasty prompt tardy early late recent former hollow
        solid liquid tangled twisted knotted braided woven stitched painted carved sculpted
        savage tranquil jagged lofty humid arid barren fertile lush"""),
    "ADV": (7, """quietly slowly quickly happily sadly gently roughly bravely boldly calmly
        eagerly carefully carelessly cheerfully clumsily cleverly closely coldly cruelly
        curiously dearly deeply delicately dimly eerily elegantly endlessly fiercely firmly
        fondly foolishly freely gladly gracefully greedily hastily heavily honestly hungrily
        innocently joyfully keenly kindly lazily lightly loudly madly meekly merrily mildly
        nervously noisily openly patiently playfully politely proudly randomly rapidly rarely
        readily reluctantly restlessly rudely safely secretly shyly silently sleepily smoothly
        softly solemnly soundly steadily stubbornly suddenly swiftly tenderly thoughtfully
        tightly timidly tirelessly warmly wearily wildly wisely wistfully abruptly absently
        angrily anxiously awkwardly badly blindly brightly briskly broadly casually cautiously
        cheaply clearly constantly continually courageously daily dutifully easily eventually
        faintly faithfully frankly gloomily gratefully grimly hesitantly hopefully hotly humbly
        impatiently instantly intently jealously lovingly mournfully mysteriously neatly
        obediently oddly officially passionately peacefully perfectly powerfully promptly
        reverently ruthlessly sharply sincerely slyly sternly strangely strictly sweetly tensely
        truly urgently vaguely violently vividly willingly zealously"""),
}

_TEMPLATE_TEXT = [
    "The {ADJ} {NOUN} {TV} the {ADJ} {NOUN}.",
    "The {NOUN} {IV} {ADV}.",
    "Every {NOUN} {TV} one {ADJ} {NOUN} {PREP} the {NOUN}.",
    "{ADV}, the {ADJ} {NOUN} {IV} {PREP} the {NOUN}.",
    "When the {NOUN} {IV}, the {ADJ} {NOUN} {TV} the {NOUN}.",
    "Our {ADJ} {NOUN} {TV} the {NOUN}, and the {NOUN} {IV} {ADV}.",
    "The {ADJ} {NOUN} {IV} {ADV} while the {NOUN} {TV} the {ADJ} {NOUN}.",
    "{ADV}, our {NOUN} {TV} the {ADJ} {NOUN}!",
]


def _build():
    seen = set(_LITERALS)
    cats, bits = {}, {}
    for name, (k, text) in _RAW.items():
        words = []
        for w in text.split():
            if w not in seen:
                seen.add(w)
                words.append(w)
        if len(words) < 1 << k:
            raise RuntimeError(f"{name}: need {1 << k} words, have {len(words)}")
        cats[name], bits[name] = words[: 1 << k], k
    word2cat = {w: (n, i) for n, ws in cats.items() for i, w in enumerate(ws)}
    templates, by_skel = [], {}
    for t in _TEMPLATE_TEXT:
        els = [("slot", s) if s else ("lit", w.lower())
               for s, w in re.findall(r"\{(\w+)\}|([A-Za-z]+|[,.!?])", t)]
        skel = tuple("{%s}" % v if k == "slot" else v for k, v in els)
        assert skel not in by_skel, "ambiguous template"
        cap = sum(bits[v] for k, v in els if k == "slot")
        by_skel[skel] = (els, cap)
        templates.append(els)
    return cats, bits, word2cat, templates, by_skel


_CATS, _BITS, _WORD2CAT, _TEMPLATES, _BY_SKEL = _build()
_MAXCAP = max(cap for _, cap in _BY_SKEL.values())
_TOKEN = re.compile(r"[A-Za-z]+|[,.!?]|\S")


def _render(toks):
    s = ""
    for t in toks:
        s += t if t in _PUNCT else (" " + t if s else t)
    return s[0].upper() + s[1:]


def _tag(data, nbits):
    """First nbits bits of the hash check for data, as a bit string."""
    n = -(-nbits // 8)
    h = hashlib.shake_256(_DOMAIN + data).digest(n)
    return format(int.from_bytes(h, "big"), f"0{8 * n}b")[:nbits] if n else ""


def _passing(bits, cap_last):
    """All byte strings data' whose check matches the tail of bits (len T, last sentence capacity cap_last).
    Shared by encode and decode so they cannot disagree."""
    T = len(bits)
    hi = CHECK_BITS + cap_last
    lo_n = max(0, (T - hi) // 8 + 1)
    hi_n = min((T - CHECK_BITS) // 8, MAX_BYTES)
    if hi_n < lo_n:
        return []
    raw = int(bits + "0" * (-T % 8), 2).to_bytes((T + 7) // 8, "big")  # converted once, sliced per candidate
    return [d for d in (raw[:n] for n in range(lo_n, hi_n + 1)) if bits[8 * len(d):] == _tag(d, T - 8 * len(d))]


def encode(data) -> str:
    """bytes -> English sentences."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"encode() needs bytes, bytearray or memoryview, not {type(data).__name__}")
    data = bytes(data)
    n = len(data)
    if n > MAX_BYTES:
        raise CodecError("input too large")
    target = 8 * n + CHECK_BITS
    bits = (format(int.from_bytes(data, "big"), f"0{8 * n}b") if n else "") + _tag(data, CHECK_BITS + _MAXCAP)
    while True:
        pos, out, cap = 0, [], 0
        while pos < target or not out:
            toks, cap = [], 0
            for kind, val in secrets.choice(_TEMPLATES):
                if kind == "lit":
                    toks.append(val)
                    continue
                k = _BITS[val]
                toks.append(_CATS[val][int(bits[pos:pos + k], 2)])
                pos += k
                cap += k
            out.append(_render(toks))
        if len(_passing(bits[:pos], cap)) == 1:  # else another n' also passes (~2^-CHECK_BITS): redraw
            return " ".join(out)


def _classify(tok):
    if tok in _LITERALS or tok in _PUNCT:
        return tok
    if tok in _WORD2CAT:
        return "{%s}" % _WORD2CAT[tok][0]
    raise CodecError(f"unrecognised word or symbol: {tok!r}")


def decode(text: str) -> bytes:
    """English sentences -> bytes.  Raises CodecError on anything non-canonical."""
    if not isinstance(text, str):
        raise TypeError(f"decode() needs str, not {type(text).__name__}")
    if len(text) > 32 * MAX_BYTES:
        raise CodecError("text too large")
    text = text.removeprefix("\ufeff")  # BOM added by some editors
    toks = [t.lower() for t in _TOKEN.findall(text)]
    if not toks:
        raise CodecError("empty ciphertext text")
    parts, last_cap, sent = [], 0, []
    for t in toks:
        sent.append(t)
        if t not in (".", "!", "?"):
            continue
        hit = _BY_SKEL.get(tuple(_classify(x) for x in sent))
        if hit is None:
            raise CodecError("sentence does not match any known structure")
        els, last_cap = hit
        for (kind, val), tok in zip(els, sent):
            if kind == "slot":
                parts.append(format(_WORD2CAT[tok][1], f"0{_BITS[val]}b"))
        sent = []
    if sent:
        raise CodecError("incomplete final sentence")
    found = _passing("".join(parts), last_cap)
    if not found:
        raise CodecError("integrity check failed / not a valid encoding")
    if len(found) > 1:
        raise CodecError("ambiguous encoding")
    return found[0]
