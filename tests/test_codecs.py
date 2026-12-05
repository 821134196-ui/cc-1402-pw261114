"""Round-trip tests for the real byte-level codecs and block serialization."""

import os
import random
import unittest

from columnar import blocks as block_mod
from columnar import codecs
from columnar.blocks import CompressedBlock, DecodedBlock, encode_bitmap, decode_bitmap
from columnar.codecs import RAW, RLE, DICTIONARY


class BitmapTests(unittest.TestCase):
    def test_roundtrip(self):
        for rows in range(0, 200):
            nulls = {r for r in range(rows) if r % 3 == 0}
            buf = encode_bitmap(rows, nulls)
            self.assertEqual(len(buf), (rows + 7) // 8)
            self.assertEqual(decode_bitmap(buf, rows), nulls)

    def test_empty_and_full(self):
        self.assertEqual(encode_bitmap(10, set()), b"\x00" + b"\x00")
        full = set(range(8))
        self.assertEqual(decode_bitmap(encode_bitmap(8, full), 8), full)


class CodecRoundTripTests(unittest.TestCase):
    def test_each_codec_on_various_data(self):
        rng = random.Random(42)
        samples = [
            [],
            [7],
            [1, 1, 1, 1, 1, 1],                       # run-friendly
            list(range(20)),                           # dictionary-friendly
            [rng.randint(-10_000, 10_000) for _ in range(300)],
            [-(2**63), 2**63 - 1, 0, -1],             # int64 extremes
        ]
        for codec in (RAW, RLE, DICTIONARY):
            for values in samples:
                payload = codecs.encode(codec, values)
                self.assertIsInstance(payload, bytes)
                decoded = codecs.decode(codec, payload, len(values))
                self.assertEqual(decoded, values, f"codec={codec}")

    def test_rle_is_smaller_for_runs(self):
        values = [42] * 500
        self.assertLess(len(codecs.rle_encode(values)), len(codecs.raw_encode(values)))

    def test_dictionary_is_smaller_for_low_cardinality(self):
        values = [i % 5 for i in range(500)]
        self.assertLess(
            len(codecs.dictionary_encode(values)),
            len(codecs.raw_encode(values)),
        )

    def test_best_codec_picks_smallest(self):
        self.assertEqual(codecs.best_codec([9] * 100, 100), RLE)
        rng = random.Random(1)
        high_card = [rng.randint(-10**9, 10**9) for _ in range(200)]
        self.assertEqual(codecs.best_codec(high_card, 200), RAW)


class BlockSerializationTests(unittest.TestCase):
    def test_block_bytes_roundtrip_with_nulls(self):
        values = [1, None, 2, None, None, 3, 7, None]
        for codec in (RAW, RLE, DICTIONARY):
            block = CompressedBlock.from_values(values, codec)
            blob = block.to_bytes()
            restored = CompressedBlock.from_bytes(blob)
            self.assertEqual(restored, block)
            decoded = DecodedBlock.decode(restored)
            from columnar.tri import Tri

            self.assertEqual(
                decoded.values,
                [1, Tri.NULL, 2, Tri.NULL, Tri.NULL, 3, 7, Tri.NULL],
            )

    def test_sizes_are_real_byte_counts(self):
        block = CompressedBlock.from_values([5] * 64, RLE)
        blob = block.to_bytes()
        self.assertEqual(block.compressed_size, len(blob))
        # 8 bitmap bytes + 64 int64 slots uncompressed
        self.assertEqual(block.decompressed_size, 8 + 64 * 8)
        self.assertLess(block.compressed_size, block.decompressed_size)

    def test_auto_column_uses_mixed_codecs_per_block(self):
        from columnar import build_column

        values = [1] * 64 + list(range(64)) + [random.Random(0).randint(-10**9, 10**9)
                                               for _ in range(64)]
        col = build_column("c", values, block_size=64, codec="auto")
        names = {b.codec for b in col.blocks}
        self.assertEqual(len(col.blocks), 3)
        self.assertIn(RLE, names)
        self.assertIn(RAW, names)


if __name__ == "__main__":
    unittest.main()
