import unittest
import tempfile
import os
import math
from src.language_model import CharacterNGramModel

class TestLanguageModel(unittest.TestCase):
    def test_training_and_counts(self):
        text = "abcabc"
        model = CharacterNGramModel(n=3, keep_spaces=False, alpha=0.1)
        model.train_on_text(text)
        
        # Text cleaned: "abcabc"
        # Ngrams: "abc" (2), "bca" (1), "cab" (1)
        # Contexts: "ab" (2), "bc" (1), "ca" (1)
        
        self.assertEqual(model.ngram_counts.get("abc", 0), 2)
        self.assertEqual(model.ngram_counts.get("bca", 0), 1)
        self.assertEqual(model.context_counts.get("ab", 0), 2)
        self.assertEqual(model.context_counts.get("bc", 0), 1)

    def test_log_likelihood(self):
        text = "abcabc"
        model = CharacterNGramModel(n=2, keep_spaces=False, alpha=1.0)
        model.train_on_text(text)
        
        # Cleaned: "abcabc" (length 6)
        # Ngrams: "ab" (2), "bc" (2), "ca" (1)
        # Contexts: "a" (2), "b" (2), "c" (1)
        # Vocabulary size = 26
        
        # Let's verify get_ngram_log_prob for "ab":
        # count("ab") = 2
        # count("a") = 2
        # P("b" | "a") = (2 + 1.0) / (2 + 1.0 * 26) = 3 / 28
        # log P("b" | "a") = log(3 / 28)
        expected_log_prob = math.log(3 / 28)
        self.assertAlmostEqual(model.get_ngram_log_prob("ab"), expected_log_prob)

        # Log likelihood of "ab" should be log P("b" | "a")
        ll = model.get_log_likelihood("ab")
        self.assertAlmostEqual(ll, expected_log_prob)

    def test_save_load(self):
        text = "sample text for language modeling"
        model = CharacterNGramModel(n=3, keep_spaces=True, alpha=0.01)
        model.train_on_text(text)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "model.json")
            model.save(filepath)
            
            loaded_model = CharacterNGramModel()
            loaded_model.load(filepath)
            
            self.assertEqual(loaded_model.n, model.n)
            self.assertEqual(loaded_model.keep_spaces, model.keep_spaces)
            self.assertEqual(loaded_model.alpha, model.alpha)
            self.assertEqual(loaded_model.ngram_counts, model.ngram_counts)
            self.assertEqual(loaded_model.context_counts, model.context_counts)

if __name__ == "__main__":
    unittest.main()
