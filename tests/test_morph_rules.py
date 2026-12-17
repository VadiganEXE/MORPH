import random
import unittest

from morph_rules import (
    MAGIC, baseline_size, decode_bundle, decode_expert, encode_bundle,
    encode_expert, pack_codes, unpack_codes,
)


class MorphExactnessTests(unittest.TestCase):
    def test_pack_round_trip_even_and_odd(self):
        for values in (bytes([0, 1, 15, 8]), bytes([2, 7, 9])):
            self.assertEqual(unpack_codes(pack_codes(values), len(values)), values)

    def test_random_matrix_exact_round_trip(self):
        rng = random.Random(42)
        codes = bytes(rng.randrange(16) for _ in range(31 * 37))
        scales = bytes(rng.randrange(256) for _ in range(37))
        record = encode_expert(codes, 31, 37, scales)
        self.assertEqual(decode_expert(record), (codes, scales))

    def test_periodic_matrix_with_noise_exact_round_trip(self):
        rng = random.Random(9)
        rows, cols = 64, 80
        values = bytearray(((r % 4) * 4 + (c % 4)) for r in range(rows) for c in range(cols))
        for _ in range(100):
            values[rng.randrange(len(values))] = rng.randrange(16)
        codes = bytes(values)
        scales = bytes(range(32))
        record = encode_expert(codes, rows, cols, scales)
        self.assertEqual(decode_expert(record), (codes, scales))
        self.assertLess(len(record), baseline_size(codes, scales))

    def test_bundle_round_trip(self):
        rng = random.Random(7)
        codes = bytes(rng.randrange(16) for _ in range(16 * 19))
        scales = bytes(range(10))
        record = encode_expert(codes, 16, 19, scales)
        blob = encode_bundle({"expert_a": record, "expert_b": record})
        self.assertEqual(blob[:8], MAGIC)
        decoded = decode_bundle(blob)
        self.assertEqual(decoded["expert_a"], (codes, scales))
        self.assertEqual(decoded["expert_b"], (codes, scales))

    def test_corrupt_header_rejected(self):
        with self.assertRaises(ValueError):
            decode_bundle(b"not a morph bundle")

    def test_invalid_code_rejected(self):
        with self.assertRaises(ValueError):
            pack_codes(bytes([16]))


if __name__ == "__main__":
    unittest.main()
