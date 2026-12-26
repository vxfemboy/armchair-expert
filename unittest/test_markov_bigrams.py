import unittest
from unittest.mock import patch

from spacy.tokens import Doc
from spacy.vocab import Vocab

from markov_engine import MarkovTrainer


class TestMarkovBigrams(unittest.TestCase):
    def test_window_preserves_order_and_offsets(self):
        doc = Doc(Vocab(), words=['before', 'a', 'b', 'a', 'c', 'd', 'e', 'after'])
        for span in (doc[1:1], doc[1:2], doc[1:-1]):
            for window in (0, 1, 4, 100):
                with self.subTest(length=len(span), window=window):
                    expected = [[a, b, b.i - a.i] for a in span for b in span
                                if 0 < abs(b.i - a.i) <= window]
                    with patch('markov_engine.MARKOV_WINDOW_SIZE', window):
                        self.assertEqual(MarkovTrainer.span_to_bigram(span), expected)


if __name__ == '__main__':
    unittest.main()
