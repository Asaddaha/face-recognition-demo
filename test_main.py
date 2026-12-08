"""Tests for the face recognition demo (stdlib unittest, synthetic data)."""

import unittest

from main import DEMO_GALLERY, distance, format_result, parse_vector, verify


class TestDistance(unittest.TestCase):
    def test_identity_is_zero(self):
        self.assertEqual(distance([0.1, 0.2], [0.1, 0.2]), 0.0)

    def test_symmetric(self):
        self.assertAlmostEqual(
            distance([0.0, 0.0], [3.0, 4.0]),
            distance([3.0, 4.0], [0.0, 0.0]),
        )

    def test_known_value(self):
        self.assertAlmostEqual(distance([0.0, 0.0], [3.0, 4.0]), 5.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            distance([0.1], [0.1, 0.2])


class TestVerify(unittest.TestCase):
    def test_probe_near_alice_matches(self):
        probe = [0.22, 0.85, 0.41, 0.12, 0.66, 0.30, 0.52, 0.18]
        name, dist = verify(probe, DEMO_GALLERY)
        self.assertEqual(name, "Alice")
        self.assertLess(dist, 0.6)

    def test_stranger_no_match(self):
        probe = [0.05, 0.05, 0.95, 0.05, 0.05, 0.95, 0.05, 0.95]
        name, dist = verify(probe, DEMO_GALLERY)
        self.assertIsNone(name)
        self.assertGreaterEqual(dist, 0.6)

    def test_empty_gallery(self):
        self.assertEqual(verify([0.1] * 8, {}), (None, None))

    def test_exact_enrolled_matches_itself(self):
        name, dist = verify(DEMO_GALLERY["Bob"], DEMO_GALLERY)
        self.assertEqual(name, "Bob")
        self.assertEqual(dist, 0.0)


class TestHelpers(unittest.TestCase):
    def test_parse_vector(self):
        self.assertEqual(parse_vector("0.1, 0.2,0.3"), [0.1, 0.2, 0.3])

    def test_format_match_and_no_match(self):
        self.assertIn("MATCH: Alice", format_result("Alice", 0.12))
        self.assertIn("NO MATCH", format_result(None, 0.87))


if __name__ == "__main__":
    unittest.main()
