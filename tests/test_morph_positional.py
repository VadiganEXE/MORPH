import random
import unittest

from morph_positional import (
    MAGIC, decode_tensor, encode_tensor, native_integer_size,
)


class AdaptivePositionalTests(unittest.TestCase):
    def round_trip(self, values, rows, cols, metadata=b""):
        blob = encode_tensor(values, rows, cols, metadata)
        decoded, got_rows, got_cols, got_metadata = decode_tensor(blob)
        self.assertEqual(decoded, list(values))
        self.assertEqual((got_rows, got_cols, got_metadata),
                         (rows, cols, metadata))
        self.assertEqual(blob[:8], MAGIC)
        return blob

    def test_only_observed_signed_symbols_are_supported(self):
        values = [-5, -5, 0, 3, 3, 3, 12, -5]
        self.round_trip(values, 2, 4, b"scale-metadata")

    def test_periodic_equation_with_exact_exceptions(self):
        rows, cols = 64, 80
        values = [((r + c) & 1) for r in range(rows) for c in range(cols)]
        values[17 * cols + 23] = 9
        values[31 * cols + 40] = -4
        blob = self.round_trip(values, rows, cols)
        self.assertLess(len(blob), native_integer_size(values))

    def test_row_runs(self):
        rows, cols = 20, 32
        values = [0] * (rows * cols)
        for r in range(rows):
            for c in range(5, 20):
                values[r * cols + c] = 7
        self.round_trip(values, rows, cols)

    def test_random_integer_tensor_round_trip(self):
        rng = random.Random(123)
        values = [rng.randrange(-5, 6) for _ in range(97 * 113)]
        self.round_trip(values, 97, 113)

    def test_rejects_non_integer_input(self):
        with self.assertRaises(TypeError):
            encode_tensor([1, 2.5, 3, 4], 2, 2)

    def test_rejects_corrupt_header(self):
        with self.assertRaises(ValueError):
            decode_tensor(b"not a morph tensor")


if __name__ == "__main__":
    unittest.main()
