# Cryptographic Cipher Cracker via Perplexity Minimization

An AI-driven cryptographic cracker that decrypts monoalphabetic substitution ciphers without knowing the key. It utilizes a character-level N-gram language model trained on standard English text, and uses Markov Chain Monte Carlo (MCMC) / Simulated Annealing to search the space of possible decryption keys by minimizing perplexity (maximizing log-likelihood).

## Project Structure

* **src/**
  * `cipher.py`: Substitution cipher operations (encrypt, decrypt, key generation).
  * `language_model.py`: Character-level N-gram language model (2-gram to 5-gram) with Laplace smoothing and log-probability caching.
  * `main.py`: Command-line interface with train, encrypt, and crack modes, featuring a live terminal dashboard.
  * `solver.py`: MCMC and Simulated Annealing search engine with interactive key pinning.
  * `utils.py`: Text cleaning and preprocessing utilities.
* **tests/**
  * `test_cipher.py`: Unit tests for cipher operations.
  * `test_language_model.py`: Unit tests for language model calculations.
  * `test_solver.py`: Unit tests for key generation, pinning, and cracking.
* `requirements.txt`: Python package dependencies.
* `.gitignore`: Exclusions for temporary, local, and agent files.

## Setup and Installation

1. Clone this repository.
2. Initialize and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

The application is run through the CLI tool `src/main.py`.

### 1. Train the Language Model
Train the N-gram language model on a text corpus (e.g., `arthur-conan-doyle.tok.train.txt` from the parent directory):
```bash
python src/main.py train --corpus "path/to/corpus.txt" --model model.json -n 3
```

### 2. Encrypt a Plaintext
Encrypt a plaintext message using a random key aligned with your trained model's settings:
```bash
python src/main.py encrypt --text "your secret message here" --model model.json --out-file ciphertext.txt
```
To preserve spaces (recommended for easier cracking):
```bash
python src/main.py encrypt --text "your secret message here" --model model.json --preserve-spaces --out-file ciphertext.txt
```

### 3. Crack a Ciphertext
Crack a ciphertext file using MCMC / Simulated Annealing:
```bash
python src/main.py crack --file ciphertext.txt --model model.json --iterations 15000 --temp 1.0 --cooling 0.9995
```
Options:
* `--preserve-spaces`: Pins the space character to space, which significantly accelerates decryption.
* `--pin`: Pin specific mappings if you know them (e.g., `--pin "x:e,q:t"`).

## Testing

To run the automated unit tests:
```bash
python -m unittest discover -s tests
```
