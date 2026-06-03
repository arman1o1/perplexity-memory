import unittest
from src.utils import clean_text
from src.cipher import generate_key, get_decryption_key, encrypt, decrypt

class TestCipher(unittest.TestCase):
    def test_clean_text(self):
        text = "Hello, World! 123 @#$"
        cleaned_with_space = clean_text(text, keep_spaces=True)
        cleaned_no_space = clean_text(text, keep_spaces=False)
        
        self.assertEqual(cleaned_with_space, "hello world")
        self.assertEqual(cleaned_no_space, "helloworld")

    def test_key_generation(self):
        # Test 27 character key
        key27 = generate_key(keep_spaces=True)
        self.assertEqual(len(key27), 27)
        self.assertEqual(set(key27.keys()), set("abcdefghijklmnopqrstuvwxyz "))
        self.assertEqual(set(key27.values()), set("abcdefghijklmnopqrstuvwxyz "))
        
        # Test 26 character key
        key26 = generate_key(keep_spaces=False)
        self.assertEqual(len(key26), 26)
        self.assertEqual(set(key26.keys()), set("abcdefghijklmnopqrstuvwxyz"))
        self.assertEqual(set(key26.values()), set("abcdefghijklmnopqrstuvwxyz"))

    def test_encrypt_decrypt_roundtrip(self):
        plaintext = "this is a secret message"
        key = generate_key(keep_spaces=True)
        dec_key = get_decryption_key(key)
        
        ciphertext = encrypt(plaintext, key, keep_spaces=True)
        decrypted = decrypt(ciphertext, dec_key)
        
        self.assertEqual(decrypted, plaintext)
        self.assertNotEqual(ciphertext, plaintext)

if __name__ == "__main__":
    unittest.main()
