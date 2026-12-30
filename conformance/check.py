"""A second, minimal reader of Varvo segments, written independently of the Rust code.

    python3 conformance/check.py

Decodes every `segments/*.vv` by the format and compares the result with the `.json` beside it.
Anything it had to guess is a spec bug. The kit's store uses embeddings of 4 dimensions, int8.
"""
import json
import pathlib
import struct
import sys

DIMS, ENC = 4, 2  # the kit's MANIFEST: int8 embeddings of 4 dimensions (pointer records use it)
SYNC = b"RCD1"


def crc32c(*parts):
    c = 0xFFFFFFFF
    for b in parts:
        for x in b:
            c ^= x
            for _ in range(8):
                c = (c >> 1) ^ (0x82F63B78 & -(c & 1))
    return c ^ 0xFFFFFFFF


class Unreadable(Exception):
    """Checksums pass but the content is invalid: the segment is refused."""


u16 = lambda b, o: struct.unpack_from("<H", b, o)[0]
u32 = lambda b, o: struct.unpack_from("<I", b, o)[0]
u64 = lambda b, o: struct.unpack_from("<Q", b, o)[0]
i64 = lambda b, o: struct.unpack_from("<q", b, o)[0]
f32 = lambda b, o: struct.unpack_from("<f", b, o)[0]
hx = lambda b: b.hex()


def embedding(b, o, dims, enc):
    """(json, length) of an embedding at o."""
    if enc == 2:
        return {"encoding": "int8", "scale": f32(b, o), "values": list(struct.unpack_from(f"<{dims}b", b, o + 4))}, 4 + dims
    if enc == 1:
        return {"encoding": "float16", "bits": list(struct.unpack_from(f"<{dims}H", b, o))}, 2 * dims
    raise Unreadable("embedding encoding")


def strings(v):
    out, o = [], 0
    while o < len(v):
        n = u32(v, o)
        out.append(v[o + 4:o + 4 + n].decode())
        o += 4 + n
    if o != len(v):
        raise Unreadable("string list")
    return out


def body(b):
    """Body: tagged fields."""
    seen, out, o = set(), {"text": None, "provenance": None, "keep": None, "links": None}, 0
    while o < len(b):
        tag, n = u16(b, o), u32(b, o + 2)
        v = b[o + 6:o + 6 + n]
        if len(v) != n or tag in seen:
            raise Unreadable("field")
        seen.add(tag)
        if tag in (0x0001, 0x0007) and out["text"] is not None:
            raise Unreadable("two texts")
        if tag == 0x0001:
            out["text"] = v.decode()
        elif tag == 0x0007:
            # one zstd frame that declares its size
            if len(v) < 6 or v[:4] != b"\x28\xb5\x2f\xfd":
                raise Unreadable("text frame")
            data = unzstd(v, 1 << 26)
            if data is None:
                raise Skip("no zstd module (Python 3.14+, or the zstandard package)")
            out["text"] = data.decode()
        elif tag == 0x0003:
            out["provenance"] = v.decode()
        elif tag == 0x0004:
            if n % 16:
                raise Unreadable("links")
            out["links"] = [hx(v[i:i + 16]) for i in range(0, n, 16)]
        elif tag == 0x0005:
            out["keep"] = strings(v)
        elif tag in (0x0002, 0x0006, 0x4001, 0x4002) or tag >= 0x4000:
            pass  # known fields this checker doesn't compare, and optional ones
        else:
            raise Unreadable(f"unknown critical tag 0x{tag:04x}")
        o += 6 + n
    return out


def frame(b, o, limit):
    """The record's length if a valid record starts at o: sync, length, checksums, zero padding."""
    if o + 48 > limit or b[o:o + 4] != SYNC:
        return None
    n = u32(b, o + 4)
    if n < 48 or o + n > limit:
        return None
    r = b[o:o + n]
    pad = b[o + n:o + (n + 7) // 8 * 8]
    if len(pad) != (-n) % 8 or any(pad):
        return None
    if 2 <= r[8] <= 5:  # a small record: byte 8 is its kind
        ok = crc32c(r[0:40], r[44:48], r[48:]) == u32(r, 40)
    else:  # a version record: byte 8 is the low byte of header_len
        hl = u16(r, 8)
        if hl % 8 or hl < 160 or hl > n:
            return None
        ok = crc32c(r[0:152], r[156:hl]) == u32(r, 152) and crc32c(r[hl:]) == u32(r, 140)
    return n if ok else None


def record(r):
    if 2 <= r[8] <= 5:
        kind = r[8]
        o = {"source_kind": r[9], "trust": r[10], "memory_id": hx(r[12:28]), "time": i64(r, 28)}
        if kind == 2:
            o.update(kind="access", earlier=u32(r, 44))
        elif kind == 3:
            o.update(kind="note", text=r[48:48 + u32(r, 36)].decode(), conflict=bool(r[11] & 1))
        elif kind == 4:
            o.update(kind="tombstone", pointer_only=bool(r[11] & 1))
        else:
            # a bare pointer (no bytes after the header) reads the embedding from its home's record
            o.update(kind="pointer", home_cluster=u32(r, 44), embedding=embedding(r, 48, DIMS, ENC)[0] if len(r) > 48 else None)
        return o
    hl, dims, enc, blen = u16(r, 8), u16(r, 132), r[134], u32(r, 136)
    e, elen = embedding(r, hl, dims, enc)
    return {
        "kind": "version", "class": r[11], "level": r[12], "source_kind": r[13], "trust": r[14],
        "older_in_archive": bool(r[15] & 2), "memory_id": hx(r[16:32]), "version_id": hx(r[32:48]),
        "prev_version_id": hx(r[48:64]), "created_at": i64(r, 64), "first_seen": i64(r, 72),
        "last_access": [i64(r, 80 + 8 * k) for k in range(3)], "access_count": u32(r, 104), "strength": f32(r, 108),
        "expires_at": i64(r, 112), "model_hash": hx(r[120:128]), "cluster_no": u32(r, 128), "importance": r[135],
        "session_no": u64(r, 144), "embedding": e, "body": body(r[hl + elen:hl + elen + blen]),
    }


def segment(b):
    """The torn-write rule, and damage read past."""
    if b[:8] != b"\x89VRV\r\n\x1a\n" or crc32c(b[0:32]) != u32(b, 32) or crc32c(b[0:56]) != u32(b, 56):
        raise Unreadable("header")
    if b[13] or any(b[14:16]) or any(b[36:40]):
        raise Unreadable("header flags or reserved bytes")
    f = b[-32:]
    sealed = len(b) >= 96 and f[:4] == b"SEAL" and crc32c(f[:24]) == u32(f, 24) and u64(f, 8) == len(b) - 96
    limit = len(b) - 32 if sealed else len(b)
    o, records, damaged = 64, [], []
    while True:
        while (n := frame(b, o, limit)) is not None:
            r = record(b[o:o + n])
            r["offset"] = o
            records.append(r)
            o += (n + 7) // 8 * 8
        nxt = next((p for p in range(o + 8, limit, 8) if frame(b, p, limit) is not None), None)
        if nxt is None:
            break
        damaged.append([o, nxt - o])
        o = nxt
    if sealed and o != limit:
        damaged.append([o, limit - o])
        o = limit
    outcome = "damaged" if damaged else ("torn_tail" if o < limit else "read")
    return {"outcome": outcome, "sealed": sealed, "end": o, "damaged": damaged, "records": records}


def common(b, file_type):
    """The 40-byte common header, and a whole-file CRC32C at the end."""
    if b[:8] != b"\x89VRV\r\n\x1a\n" or b[12] not in (file_type if isinstance(file_type, tuple) else (file_type,)) or crc32c(b[0:32]) != u32(b, 32):
        raise Unreadable("common header")
    # no flag is defined in v0.1, so any set bit is unknown: refused, never read past (an
    # encrypted v0.2 file sets bit 7)
    if b[13] or any(b[14:16]) or any(b[36:40]):
        raise Unreadable("common header flags or reserved bytes")


def file_crc(b):
    if crc32c(b[:-4]) != u32(b, len(b) - 4):
        raise Unreadable("file crc")


def clock(b):
    common(b, 7)
    file_crc(b)
    return {"agent_time": i64(b, 40), "last_wall_time": i64(b, 48)}


def focus(b):
    common(b, 4)
    file_crc(b)
    n = u32(b, 40)
    return {"entries": [{"memory_id": hx(b[44 + 32 * k:60 + 32 * k]), "added_at": i64(b, 60 + 32 * k), "pinned_until": i64(b, 68 + 32 * k)} for k in range(n)]}


def centroids(b):
    common(b, 3)
    file_crc(b)
    dims, enc, n, o, out = u16(b, 48), b[50], u32(b, 51), 55, []
    for _ in range(n):
        e, elen = embedding(b, o + 8, dims, enc)
        out.append({"cluster_no": u32(b, o), "live_records": u32(b, o + 4), "centroid": e})
        o += 8 + elen
    return {"model_hash": hx(b[40:48]), "dims": dims, "encoding": {1: "float16", 2: "int8"}[enc], "clusters": out}


def places(b):
    common(b, 14)
    if crc32c(b[0:48]) != u32(b, 48) or u32(b, 52):
        raise Unreadable("places header")
    rows, archived = u32(b, 40), u32(b, 44)
    if len(b) != 56 + 36 * (rows + archived):
        raise Unreadable("places length")
    at = lambda i: 56 + 36 * i

    def checked(i):
        r = b[at(i):at(i) + 36]
        if crc32c(r[:32]) != u32(r, 32):
            raise Unreadable("places row")
        return r

    out = []
    for i in range(rows):
        r = checked(i)
        first, n = u32(r, 24), u32(r, 28)
        arch = [checked(rows + first + k) for k in range(n)]
        out.append({"memory_id": hx(r[:16]), "home": u32(r, 16), "pointer": u32(r, 20),
                    "archived": [{"version_id": hx(a[:16]), "level": a[16], "archive_no": u32(a, 20), "offset": u64(a, 24)} for a in arch]})
    return {"memories": out}


def fnv1a64(data):
    h = 0xcbf29ce484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def words(b):
    """The header, slot blocks, then the lists back to back. Every list is checked, and
    found again from its word the way a reader does: hash, then probe. File type 21 has
    compact slots and lists led by their length, 18 varint gaps between cluster numbers,
    12 u32s."""
    common(b, (12, 18, 21))
    kind = b[12]
    if crc32c(b[0:48]) != u32(b, 48) or u32(b, 52):
        raise Unreadable("words header")
    blocks, count = u32(b, 40), u32(b, 44)
    if blocks < 1 or 56 + 4096 * blocks > len(b):
        raise Unreadable("words blocks")
    slots = slot_blocks(b, 56, blocks, kind == 21)
    out, o, prev = {}, 56 + 4096 * blocks, None
    while o < len(b):
        word, k, p = list_head(b, o, kind == 21)
        if kind == 12:
            clusters = [u32(b, p + 4 * i) for i in range(k)]
            p += 4 * k
        else:
            clusters, nxt = [], 0
            for _ in range(k):
                gap, p = varint(b, p)
                clusters.append(nxt + gap)
                nxt += gap + 1
        lst = b[o:p + 4]
        if len(lst) != p + 4 - o or crc32c(lst[:-4]) != u32(lst, len(lst) - 4):
            raise Unreadable("words list")
        if kind == 21 and sum(varint(b, o)) != p + 4:
            raise Unreadable("words list length")
        if prev is not None and prev >= word.encode():
            raise Unreadable("words not sorted")
        out[word], prev, o = clusters, word.encode(), p + 4
    if len(out) != count or sum(1 for s in slots if s[1]) != count:
        raise Unreadable("words count")
    for word in out:
        probe(b, slots, word, compact=kind == 21)
    return {"words": out}


def list_head(b, o, compact):
    """A list's word, item count and where its items start. A compact list (types 20, 21)
    starts with the varint length of the rest, then a varint word length, the word and a
    varint count; older lists have a u32 word length, the word and a u32 count."""
    if compact:
        _, p = varint(b, o)
        n, p = varint(b, p)
        word = b[p:p + n].decode("utf-8")
        k, p = varint(b, p + n)
        return word, k, p
    n = u32(b, o)
    return b[o + 4:o + 4 + n].decode("utf-8"), u32(b, o + 4 + n), o + 8 + n


def probe(b, slots, word, base=0, compact=False):
    """Finds `word` from its slot as a reader does: FNV-1a hash, then the next slots until an
    empty one; a compact slot holds the hash's low 32 bits. Offsets in the slots are from
    `base`, the start of the file or section."""
    h = fnv1a64(word.encode())
    i, want = h % len(slots), h & 0xFFFFFFFF if compact else h
    while True:
        sh, at, _ = slots[i]
        if at == 0:
            raise Unreadable(f"{word!r} not found from its slot")
        if sh == want and list_head(b, base + at, compact)[0] == word:
            return
        i = (i + 1) % len(slots)


def slot_blocks(b, at, n, compact=False):
    """Slot blocks of 4096 bytes: 255 slots of (u64 hash, u32 offset, u32 length), or compact,
    511 of (u32 hash, u32 offset); then a CRC32C and zeros."""
    per, w = (511, 8) if compact else (255, 16)
    slots = []
    for k in range(n):
        blk = b[at + 4096 * k:at + 4096 * (k + 1)]
        if len(blk) != 4096 or crc32c(blk[:per * w]) != u32(blk, per * w) or any(blk[per * w + 4:]):
            raise Unreadable("slot block")
        slots += [(u32(blk, w * j), u32(blk, w * j + 4), 0) if compact else (u64(blk, w * j), u32(blk, w * j + 8), u32(blk, w * j + 12)) for j in range(per)]
    return slots


def index(b):
    """80-byte entries sorted by memory_id, then a file CRC."""
    common(b, 2)
    file_crc(b)
    n = u32(b, 44)
    if u32(b, 52) or len(b) != 64 + 80 * n + 4:
        raise Unreadable("index layout")
    out = []
    for i in range(n):
        e = b[64 + 80 * i:64 + 80 * (i + 1)]
        f = e[71]
        out.append({"memory_id": hx(e[:16]), "segment_no": u32(e, 16), "offset": u64(e, 24), "first_seen": i64(e, 32),
                    "last_access": [i64(e, 40), i64(e, 48), i64(e, 56)], "access_count": u32(e, 64), "class": e[68], "level": e[69],
                    "trust": e[70], "deleted": bool(f & 1), "pointer": bool(f & 2), "importance": (f >> 2) & 3, "expires_at": i64(e, 72)})
    return {"covered_through": [u32(b, 48), u64(b, 56)], "entries": out}


def vectors(b):
    """Rows of memory_id, segment, home, offset, norm and the embedding, padded to 8."""
    common(b, 10)
    file_crc(b)
    rows, dims, enc = u32(b, 44), struct.unpack_from("<H", b, 52)[0], b[54]
    elen = 4 + dims if enc == 2 else 2 * dims
    stride = (36 + elen + 7) // 8 * 8
    if b[55] or len(b) != 64 + stride * rows + 4:
        raise Unreadable("vectors layout")
    out = []
    for i in range(rows):
        o = 64 + stride * i
        emb, _ = embedding(b, o + 36, dims, enc)
        if any(b[o + 36 + elen:o + stride]):
            raise Unreadable("vectors padding")
        out.append({"memory_id": hx(b[o:o + 16]), "segment_no": u32(b, o + 16), "home": u32(b, o + 20), "offset": u64(b, o + 24),
                    "norm": round(f32(b, o + 32), 6), "embedding": emb})
    return {"covered": [u32(b, 48), u64(b, 56)], "dims": dims, "encoding": "int8" if enc == 2 else "float16", "rows": out}


def varint(b, o):
    """A LEB128 varint of at most 5 bytes: (value, next offset)."""
    x = 0
    for i in range(5):
        c = b[o + i]
        x |= (c & 0x7F) << (7 * i)
        if not c & 0x80:
            if (c == 0 and i) or x >= 1 << 32:
                raise Unreadable("varint")
            return x, o + i + 1
    raise Unreadable("varint")


def terms(b):
    """Entries, slot blocks, then each term's list of (entry, times); each term is
    found again from its slot. File types 17 and 20 pack a list's entries as varints: the gap
    from the previous entry number (minus one), then the times; 11 has u32 pairs. 20 has
    compact slots and lists led by their length."""
    common(b, (11, 17, 20))
    kind = b[12]
    if crc32c(b[0:68]) != u32(b, 68):
        raise Unreadable("terms header")
    n, blocks, count = u32(b, 44), u32(b, 52), u32(b, 64)
    ents = b[72:72 + 32 * n]
    if crc32c(ents) != u32(b, 72 + 32 * n) or u32(b, 76 + 32 * n):
        raise Unreadable("terms entries")
    entries = [{"memory_id": hx(ents[32 * i:32 * i + 16]), "segment_no": u32(ents, 32 * i + 16), "tokens": u32(ents, 32 * i + 20), "offset": u64(ents, 32 * i + 24)} for i in range(n)]
    at = 80 + 32 * n
    slots = slot_blocks(b, at, blocks, kind == 20)
    out, o = {}, at + 4096 * blocks
    while o < len(b):
        term, k, p = list_head(b, o, kind == 20)
        if kind == 11:
            lst = [[u32(b, p + 8 * j), u32(b, p + 4 + 8 * j)] for j in range(k)]
            p += 8 * k
        else:
            lst, nxt = [], 0
            for _ in range(k):
                gap, p = varint(b, p)
                times, p = varint(b, p)
                lst.append([nxt + gap, times])
                nxt += gap + 1
        if crc32c(b[o:p]) != u32(b, p):
            raise Unreadable("terms list")
        if kind == 20 and sum(varint(b, o)) != p + 4:
            raise Unreadable("terms list length")
        out[term] = lst
        o = p + 4
    if len(out) != count:
        raise Unreadable("terms count")
    for t in out:
        probe(b, slots, t, compact=kind == 20)
    return {"covered": [u32(b, 48), u64(b, 56)], "entries": entries, "terms": out}


def cache(b):
    """A header naming the index, vectors and terms sections."""
    common(b, 13)
    if crc32c(b[0:96]) != u32(b, 96) or u32(b, 44) or u32(b, 100):
        raise Unreadable("cache header")
    part = lambda k: b[u64(b, 48 + 16 * k):u64(b, 48 + 16 * k) + u64(b, 56 + 16 * k)]
    return {"cluster_no": u32(b, 40), "index": index(part(0)), "vectors": vectors(part(1)), "terms": terms(part(2))}


def locator(b):
    """Covered points, then four counted sections, then a file CRC. A file from an
    older store still holds memories, words and sessions; one written now leaves them empty."""
    common(b, 8)
    file_crc(b)
    o = 40

    def take(n):
        nonlocal o
        if o + n > len(b) - 4:
            raise Unreadable("locator truncated")
        o += n
        return o - n

    covered = []
    for _ in range(u32(b, take(4))):
        p = take(16)
        covered.append([u32(b, p), u32(b, p + 4), u64(b, p + 8)])
    p = take(12)
    archive = [u32(b, p), u64(b, p + 4)]
    mems = []
    for _ in range(u32(b, take(4))):
        p = take(28)
        arch = []
        for _ in range(u32(b, p + 24)):
            a = take(32)
            arch.append({"version_id": hx(b[a:a + 16]), "level": b[a + 16], "archive_no": u32(b, a + 20), "offset": u64(b, a + 24)})
        mems.append({"memory_id": hx(b[p:p + 16]), "home": u32(b, p + 16), "pointer": u32(b, p + 20), "archived": arch})
    terms = {}
    for _ in range(u32(b, take(4))):
        n = u32(b, take(4))
        t = b[take(n):o].decode()
        terms[t] = [u32(b, take(4)) for _ in range(u32(b, take(4)))]
    keys = []
    for _ in range(u32(b, take(4))):
        p = take(48)
        keys.append([hx(b[p:p + 32]), hx(b[p + 32:p + 48])])
    sessions = []
    for _ in range(u32(b, take(4))):
        p = take(12)
        sessions.append([u64(b, p), [hx(b[q:q + 16]) for q in (take(16) for _ in range(u32(b, p + 8)))]])
    if o != len(b) - 4:
        raise Unreadable("locator: bytes after the last section")
    return {"covered": covered, "archive_covered": archive, "memories": mems, "terms": terms, "cache_keys": keys, "sessions": sessions}


def unzstd(data, size):
    """A Zstandard frame's bytes, with whichever zstd this Python has; None if it has none."""
    try:
        from compression import zstd  # Python 3.14+
        return zstd.decompress(data)
    except ImportError:
        pass
    try:
        import zstandard
        return zstandard.ZstdDecompressor().decompress(data, max_output_size=size)
    except ImportError:
        return None


class Skip(Exception):
    pass


def archive(b):
    """Blocks back to back after the header, each a length pair, a CRC and a
    Zstandard frame of whole records (versions without their embedding)."""
    common(b, 6)
    o, blocks = 40, []
    while o < len(b):
        clen, raw = u32(b, o), u32(b, o + 4)
        if raw > 64 << 20 or o + 12 + clen > len(b):
            raise Unreadable("archive block size")
        if crc32c(b[o:o + 8], b[o + 12:o + 12 + clen]) != u32(b, o + 8):
            raise Unreadable("archive block crc")
        data = unzstd(b[o + 12:o + 12 + clen], raw)
        if data is None:
            raise Skip("no zstd module (Python 3.14+, or the zstandard package)")
        if len(data) != raw:
            raise Unreadable("archive block length")
        recs, p = [], 0
        while p < len(data):
            n = frame(data, p, len(data))
            if n is None:
                raise Unreadable("archive record")
            r = record(data[p:p + n])
            r["offset"] = p
            recs.append(r)
            p += (n + 7) // 8 * 8
        blocks.append({"records": recs})
        o += 12 + clen
    return {"blocks": blocks}


def journal(b):
    """Entries back to back after the header, each with a sync word, its
    length, a transaction id, a type and a CRC; reading stops at the first entry that fails."""
    common(b, 5)
    o, out = 40, []
    names = {1: "BEGIN", 2: "APPEND", 3: "CREATE_CLUSTER", 4: "SEAL", 5: "ARCHIVE", 6: "REPLACE_FILE", 7: "RETIRE", 8: "COMMIT", 9: "APPLIED", 10: "DRAIN", 11: "SWITCH_CLUSTERS"}

    def path(p, at):
        n = u32(p, at)
        return p[at + 4:at + 4 + n].decode(), at + 4 + n

    while o + 24 <= len(b):
        n = u32(b, o + 4)
        if b[o:o + 4] != b"JRN1" or n < 24 or o + n > len(b) or crc32c(b[o:o + n - 4]) != u32(b, o + n - 4):
            break
        tx, kind, p = u64(b, o + 8), b[o + 16], b[o + 20:o + n - 4]
        e = {"type": names.get(kind, kind), "tx_id": tx}
        if kind == 1:
            paths, at = [], 4
            for _ in range(u32(p, 0)):
                s, at = path(p, at)
                paths.append(s)
            e["paths"] = paths
        elif kind == 2:
            ln = u32(p, 16)
            rec = p[40:40 + ln]
            if crc32c(rec) != u32(p, 20):
                raise Unreadable("journal append crc")
            e.update(cluster_no=u32(p, 0), segment_no=u32(p, 4), offset=u64(p, 8), length=ln, version_id=hx(p[24:40]), record=record(rec[:frame(rec, 0, len(rec))]))
        elif kind == 3:
            e["cluster_no"] = u32(p, 0)
        elif kind == 4:
            e.update(cluster_no=u32(p, 0), segment_no=u32(p, 4), offset=u64(p, 8), footer=hx(p[16:48]))
        elif kind == 6:
            t, at = path(p, 0)
            f, at = path(p, at)
            e.update(tmp=t, path=f, crc=u32(p, at))
        elif kind == 7:
            e["path"] = path(p, 0)[0]
        elif kind == 10:
            e.update(inbox=hx(p[:16]), offset=u64(p, 16))
        out.append(e)
        o += n
    done = lambda t: sorted({e["tx_id"] for e in out if e["type"] == t})
    return {"entries": out, "read_through": o, "committed": done("COMMIT"), "applied": done("APPLIED")}


FILES = {"clock.vv": clock, "cache.vv": cache, "cache-packed.vv": cache, "cache-older.vv": cache, "archive.vv": archive, "journal.vv": journal, "locator.vv": locator, "locator-older.vv": locator, "focus.vv": focus, "centroids.vv": centroids, "places.vv": places, "words.vv": words, "words-packed.vv": words, "words-older.vv": words}


def main():
    failed = 0
    for p in sorted((pathlib.Path(__file__).parent / "files").glob("*.vv")):
        want = json.loads(p.with_suffix(".json").read_text())
        try:
            got = FILES[p.name](p.read_bytes())
        except Unreadable as e:
            got = {"refused": str(e)}
        except Skip as e:
            print("skip  files/" + p.name + f": {e}")
            continue
        failed += got != want
        print(("ok    " if got == want else "FAIL  ") + "files/" + p.name + ("" if got == want else f"\n  got  {json.dumps(got)[:300]}\n  want {json.dumps(want)[:300]}"))
    root = pathlib.Path(__file__).parent / "segments"
    for p in sorted(root.glob("*.vv")):
        want = json.loads(p.with_suffix(".json").read_text())
        try:
            got = segment(p.read_bytes())
        except Unreadable as e:
            got = {"outcome": "refuse", "reason": str(e)}
        same = got == want if want["outcome"] != "refuse" else got["outcome"] == "refuse"
        failed += not same
        print(("ok    " if same else "FAIL  ") + "segments/" + p.name + ("" if same else f"\n  got  {json.dumps(got)[:300]}\n  want {json.dumps(want)[:300]}"))
    print(f"{'all passed' if not failed else f'{failed} failed'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
