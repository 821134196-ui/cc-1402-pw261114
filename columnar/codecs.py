"""Byte-level block codecs for 64-bit integer columns.

Each codec operates on a *non-null* payload: the caller supplies a null bitmap
and a packed list of values belonging to the non-null rows. Every encoded
block is self-describing (codec id in the block header, see blocks.py), so a
column may choose a different codec per block.

All sizes are real on-disk byte counts, which is what the engine reports as
"bytes read" / "bytes decompressed".
"""

import struct

RAW = 0
RLE = 1
DICTIONARY = 2

_INT64 = struct.Struct("<q")
_UINT16 = struct.Struct("<H")
_UINT32 = struct.Struct("<I")


def _uvarint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _read_uvarint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


# ---------------------------------------------------------------- RAW ----

def raw_encode(values: list[int]) -> bytes:
    return b"".join(_INT64.pack(v) for v in values)


def raw_decode(payload: bytes, count: int) -> list[int]:
    return list(struct.unpack(f"<{count}q", payload[: count * 8]))


# ---------------------------------------------------------------- RLE ----
# Format: uvarint run_count, then per run [uvarint length, int64 value]

def rle_encode(values: list[int]) -> bytes:
    if not values:
        return _uvarint(0)
    runs: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(values)):
        if values[i] != values[start]:
            runs.append((i - start, values[start]))
            start = i
    runs.append((len(values) - start, values[start]))

    out = bytearray(_uvarint(len(runs)))
    for length, value in runs:
        out += _uvarint(length)
        out += _INT64.pack(value)
    return bytes(out)


def rle_decode(payload: bytes, count: int) -> list[int]:
    run_count, pos = _read_uvarint(payload, 0)
    out: list[int] = []
    for _ in range(run_count):
        length, pos = _read_uvarint(payload, pos)
        (value,) = _INT64.unpack_from(payload, pos)
        pos += 8
        out.extend([value] * length)
    assert len(out) == count
    return out


# --------------------------------------------------------- DICTIONARY ----
# Format: uvarint dict_size, dict_size * int64,
#         uvarint index_count, then one uint16 index per non-null value.

def dictionary_encode(values: list[int]) -> bytes:
    if not values:
        return _uvarint(0) + _uvarint(0)
    dictionary: list[int] = []
    index_of: dict[int, int] = {}
    indices: list[int] = []
    for v in values:
        idx = index_of.get(v)
        if idx is None:
            idx = len(dictionary)
            index_of[v] = idx
            dictionary.append(v)
        indices.append(idx)
    assert len(dictionary) <= 65536, "block dictionary exceeds uint16 index space"

    out = bytearray(_uvarint(len(dictionary)))
    out += b"".join(_INT64.pack(v) for v in dictionary)
    out += _uvarint(len(indices))
    out += b"".join(_UINT16.pack(i) for i in indices)
    return bytes(out)


def dictionary_decode(payload: bytes, count: int) -> list[int]:
    dict_size, pos = _read_uvarint(payload, 0)
    dictionary = list(struct.unpack_from(f"<{dict_size}q", payload, pos))
    pos += dict_size * 8
    index_count, pos = _read_uvarint(payload, pos)
    indices = struct.unpack_from(f"<{index_count}H", payload, pos)
    return [dictionary[i] for i in indices]


_CODECS = {
    RAW: (raw_encode, raw_decode),
    RLE: (rle_encode, rle_decode),
    DICTIONARY: (dictionary_encode, dictionary_decode),
}


def encode(codec: int, values: list[int]) -> bytes:
    return _CODECS[codec][0](values)


def decode(codec: int, payload: bytes, count: int) -> list[int]:
    return _CODECS[codec][1](payload, count)


def best_codec(values: list[int], block_size: int) -> int:
    """Pick the smallest real encoding for one block (raw is the baseline)."""
    candidates = {
        RAW: len(raw_encode(values)),
        RLE: len(rle_encode(values)),
        DICTIONARY: len(dictionary_encode(values)),
    }
    return min(candidates, key=candidates.get)
