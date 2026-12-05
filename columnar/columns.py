"""Column: an ordered list of compressed blocks covering one nullable column."""

from dataclasses import dataclass, field

from .blocks import CompressedBlock
from .codecs import best_codec, RAW, RLE, DICTIONARY


@dataclass
class Column:
    name: str
    block_size: int
    blocks: list[CompressedBlock] = field(default_factory=list)

    @property
    def row_count(self) -> int:
        return sum(b.rows for b in self.blocks)

    def block_of_row(self, row: int) -> int:
        return row // self.block_size

    def compressed_size(self) -> int:
        return sum(b.compressed_size for b in self.blocks)

    def decompressed_size(self) -> int:
        return sum(b.decompressed_size for b in self.blocks)


def build_column(
    name: str,
    values: list[int | None],
    block_size: int = 64,
    codec: int | str = "auto",
) -> Column:
    """Build a column from row-order values, cutting fixed-size blocks.

    codec: RAW / RLE / DICTIONARY, or "auto" to pick the smallest real
    encoding independently for every block.
    """
    codec_map = {"raw": RAW, "rle": RLE, "dict": DICTIONARY, "dictionary": DICTIONARY}
    col = Column(name=name, block_size=block_size)
    for start in range(0, len(values), block_size):
        chunk = values[start : start + block_size]
        if codec == "auto":
            chosen = best_codec([v for v in chunk if v is not None], block_size)
        else:
            chosen = codec_map[codec] if isinstance(codec, str) else codec
        col.blocks.append(CompressedBlock.from_values(chunk, chosen))
    return col
