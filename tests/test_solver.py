import unittest
from src.language_model import CharacterNGramModel
from src.cipher import generate_key, get_decryption_key, encrypt, decrypt
from src.solver import MCMCDecrypter

class TestSolver(unittest.TestCase):
    def setUp(self):
        # Create a simple language model trained on a small repetitive text
        self.lm = CharacterNGramModel(n=2, keep_spaces=True, alpha=0.1)
        self.train_text = "the quick brown fox jumps over the lazy dog the quick brown fox jumps over the lazy dog"
        self.lm.train_on_text(self.train_text)
        self.decrypter = MCMCDecrypter(self.lm)

    def test_key_pinning(self):
        pinned = {'a': 'b', 'c': 'd'}
        key = self.decrypter.generate_initial_key("", pinned)
        
        self.assertEqual(key['a'], 'b')
        self.assertEqual(key['c'], 'd')
        
        # Test propose_swap respects pinning
        for _ in range(20):
            new_key = self.decrypter.propose_swap(key, pinned)
            self.assertEqual(new_key['a'], 'b')
            self.assertEqual(new_key['c'], 'd')

    def test_invalid_key_pinning_does_not_crash(self):
        # Mappings with chars outside alphabet
        pinned = {'!': 'a', 'a': '1'}
        key = self.decrypter.generate_initial_key("", pinned)
        # '!' and '1' should not be in decryption_key keys or values
        self.assertNotIn('!', key)
        self.assertNotIn('1', key.values())

    def test_crack_simple(self):
        # We'll encrypt a small phrase using a known key, and run MCMC.
        # Since it's a test, we will run a small number of iterations
        # and verify that the best score is better than the initial score.
        plaintext = "the quick brown fox"
        enc_key = generate_key(keep_spaces=True)
        ciphertext = encrypt(plaintext, enc_key, keep_spaces=True)
        
        # Run MCMC
        gen = self.decrypter.crack_generator(
            ciphertext,
            iterations=500,
            initial_temp=0.5,
            cooling_rate=0.99,
            yield_interval=100
        )
        
        results = list(gen)
        # Verify generator yielded states
        self.assertGreater(len(results), 0)
        
        # Verify the best score is greater than or equal to the first score
        first_score = results[0]["score"]
        best_score = results[-1]["best_score"]
        self.assertGreaterEqual(best_score, first_score)

if __name__ == "__main__":
    unittest.main()
