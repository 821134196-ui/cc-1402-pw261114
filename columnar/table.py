"""Table: named columns over a shared row range."""

from dataclasses import dataclass

from .columns import Column, build_column


@dataclass
class Table:
    name: str
    columns: dict[str, Column]

    @property
    def row_count(self) -> int:
        return next(iter(self.columns.values())).row_count

    def __getitem__(self, column_name: str) -> Column:
        return self.columns[column_name]

    def compressed_size(self) -> int:
        return sum(c.compressed_size() for c in self.columns.values())

    def decompressed_size(self) -> int:
        return sum(c.decompressed_size() for c in self.columns.values())


def build_table(
    name: str,
    data: dict[str, list[int | None]],
    block_size: int = 64,
    codecs: dict[str, int | str] | None = None,
) -> Table:
    """data maps column name -> row-order values (None means SQL NULL)."""
    if not data:
        raise ValueError("table needs at least one column")
    lengths = {len(v) for v in data.values()}
    if len(lengths) != 1:
        raise ValueError(f"columns have differing lengths: {lengths}")
    codecs = codecs or {}
    columns = {
        col_name: build_column(
            col_name, values, block_size=block_size, codec=codecs.get(col_name, "auto")
        )
        for col_name, values in data.items()
    }
    return Table(name=name, columns=columns)
