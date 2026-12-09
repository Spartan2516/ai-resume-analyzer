import unittest
from resume_analyzer import match_score


class MatchScoreTests(unittest.TestCase):
    def test_identical(self):
        self.assertEqual(match_score("Python SQL", "Python SQL"), 100.0)

    def test_disjoint(self):
        self.assertEqual(match_score("Python SQL", "Java React"), 0.0)

    def test_partial(self):
        self.assertAlmostEqual(match_score("Python SQL", "Python Java"), 50.0)

    def test_empty(self):
        with self.assertRaises(ValueError):
            match_score("", "Python")

    def test_no_tokens(self):
        with self.assertRaises(ValueError):
            match_score("!!!", "...")


if __name__ == "__main__":
    unittest.main()
