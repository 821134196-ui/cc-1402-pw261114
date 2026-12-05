"""Compressed blocks, their decoded in-memory form, and the block cache."""

from dataclasses import dataclass
from collections import OrderedDict

from . import codecs
from .tri import Tri


def encode_bitmap(rows: int, nulls: set[int]) -> bytes:
    """1 = row is NULL. Last byte is padded with zero bits."""
    out = bytearray((rows + 7) // 8)
    for r in nulls:
        out[r >> 3] |= 1 << (r & 7)
    return bytes(out)


def decode_bitmap(buf: bytes, rows: int) -> set[int]:
    nulls: set[int] = set()
    for r in range(rows):
        if buf[r >> 3] & (1 << (r & 7)):
            nulls.add(r)
    return nulls


@dataclass(frozen=True)
class CompressedBlock:
    """One self-describing on-disk block.

    Header (6 bytes): uint16 codec, uint16 total row count, uint16 non-null
    count. Then the null bitmap, then the codec payload for the non-null
    values in row order.
    """

    codec: int
    rows: int
    nulls: frozenset[int]
    payload: bytes

    def to_bytes(self) -> bytes:
        header = (
            self.codec.to_bytes(2, "little")
            + self.rows.to_bytes(2, "little")
            + (self.rows - len(self.nulls)).to_bytes(2, "little")
        )
        bitmap = encode_bitmap(self.rows, set(self.nulls))
        return header + bitmap + self.payload

    @classmethod
    def from_values(cls, values: list[int | None], codec: int) -> "CompressedBlock":
        rows = len(values)
        nulls = frozenset(i for i, v in enumerate(values) if v is None)
        packed = [v for v in values if v is not None]
        return cls(codec, rows, nulls, codecs.encode(codec, packed))

    @classmethod
    def from_bytes(cls, blob: bytes) -> "CompressedBlock":
        codec = int.from_bytes(blob[0:2], "little")
        rows = int.from_bytes(blob[2:4], "little")
        # blob[4:6] is the non-null count; recomputed from the bitmap instead.
        bitmap_len = (rows + 7) // 8
        nulls = frozenset(decode_bitmap(blob[6 : 6 + bitmap_len], rows))
        payload = blob[6 + bitmap_len :]
        return cls(codec, rows, nulls, payload)

    @property
    def compressed_size(self) -> int:
        """Bytes actually stored (and "read" off disk) for this block."""
        return len(self.to_bytes())

    @property
    def decompressed_size(self) -> int:
        """Bytes the decoded values would occupy uncompressed (bitmap + int64)."""
        return (self.rows + 7) // 8 + self.rows * 8


@dataclass
class DecodedBlock:
    """Materialized block: tri-state values in row order."""

    values: list[Tri | int]  # Tri.NULL or Python int per row

    @classmethod
    def decode(cls, block: CompressedBlock) -> "DecodedBlock":
        packed = codecs.decode(block.codec, block.payload, block.rows - len(block.nulls))
        values: list[Tri | int] = []
        it = iter(packed)
        for r in range(block.rows):
            values.append(Tri.NULL if r in block.nulls else next(it))
        return cls(values)


class BlockCache:
    """LRU cache of decoded blocks, shared by every predicate in a query.

    Keyed by (column name, block index). A block decompressed for the first
    predicate is served from here to every later predicate that still has an
    unresolved row in that block — decompression work is paid at most once.
    """

    def __init__(self, capacity: int = 256):
        self.capacity = capacity
        self._entries: "OrderedDict[tuple[str, int], DecodedBlock]" = OrderedDict()
        self.evictions = 0

    def get_or_load(
        self,
        key: tuple[str, int],
        block: CompressedBlock,
        on_decompress: "callable | None" = None,
    ) -> tuple[DecodedBlock, bool]:
        """Return (decoded block, hit?). on_decompress runs only on a miss."""
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key], True
        decoded = DecodedBlock.decode(block)
        if on_decompress is not None:
            on_decompress(block)
        self._entries[key] = decoded
        if len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
            self.evictions += 1
        return decoded, False

    def __contains__(self, key: tuple[str, int]) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self.evictions = 0
