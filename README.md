# Perplexity Memory – Cryptographic Cipher Cracker

[![CI](https://github.com/arman1o1/perplexity-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/perplexity-memory/actions/workflows/ci.yml)
[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A fast, zero-ML-framework monoalphabetic substitution cipher cracker that recovers plaintext without knowing the key. It trains a character-level N-gram language model with Laplace (add-alpha) smoothing and searches key space via Markov Chain Monte Carlo (MCMC) / Simulated Annealing to minimize perplexity (maximize log-likelihood).

## Features

- **Fast In-Place MCMC Engine**: Uses C-accelerated `str.translate()` with zero-allocation in-place swap/revert proposals and a regex-free `score_text()` hot path.
- **26- or 27-Character Alphabets**: Supports both letter-only (`a-z`) and space-included (`a-z` + space) models without corrupting repeated or leading/trailing encrypted spaces.
- **Reproducible & Multi-Restart Cracking**: Supports deterministic `--seed` runs, multi-restart search (`--restarts`), and validated bijective key pinning (`--pin`).
- **True Perplexity Reporting**: Computes and displays character-level perplexity ($\exp(-\text{LL}/N)$) alongside log-likelihood in both the live Rich terminal dashboard and `--no-dashboard` scripted mode.

## Project Structure

- `src/perplexity_memory/`
  - `utils.py`: Alphabet constants, corpus normalization (`clean_text`), and non-destructive ciphertext sanitization (`sanitize_ciphertext`).
  - `cipher.py`: Substitution key generation, bijection-checked inversion, and `str.translate`-backed `encrypt` / `decrypt`.
  - `language_model.py`: Character-level N-gram language model with add-alpha smoothing, fast `score_text()`, `perplexity()`, and JSON serialization.
  - `solver.py`: `MCMCDecrypter` with validated key pinning, multi-restarts, seeding, and streaming `crack_generator()` / `crack()`.
  - `cli.py`: `perplexity-memory` CLI (`train`, `encrypt`, `crack`) with Rich live dashboard and non-TTY fallback.
- `tests/`: Comprehensive `pytest` suite covering cipher operations, language model math, solver regressions, and CLI workflows.

## Installation

### Prerequisites
- Python 3.10 or higher
- [uv](https://github.com/astral-sh/uv) (recommended) or `pip`

### Setup with `uv`
```bash
git clone https://github.com/arman1o1/perplexity-memory.git
cd perplexity-memory
uv venv
uv pip install -e .
```

### Setup with `pip`
```bash
git clone https://github.com/arman1o1/perplexity-memory.git
cd perplexity-memory
pip install -e .
```

## Usage

You can invoke the installed CLI via `perplexity-memory` or `python -m perplexity_memory`.

### 1. Train the Language Model
```bash
perplexity-memory train --corpus path/to/corpus.txt --model model.json -n 3
```

### 2. Encrypt a Plaintext
```bash
perplexity-memory encrypt \
  --text "your secret message here" \
  --model model.json \
  --preserve-spaces \
  --seed 42 \
  --out-file ciphertext.txt
```

### 3. Crack a Ciphertext
```bash
perplexity-memory crack \
  --file ciphertext.txt \
  --model model.json \
  --iterations 15000 \
  --restarts 3 \
  --temp 1.0 \
  --cooling 0.9995 \
  --preserve-spaces
```

Useful options:
- `--preserve-spaces`: Pins the space character to space for faster convergence.
- `--pin "x:e,q:t"`: Pins known ciphertext-to-plaintext character mappings (enforces bijection).
- `--seed 42`: Makes cracking reproducible.
- `--restarts 3`: Runs multiple independent annealing chains and keeps the global best key.
- `--no-dashboard`: Runs cleanly in non-interactive shells or scripts.
- `--out-file decrypted.txt`: Writes the best recovered plaintext to a file.

## Development

```bash
uv pip install -e ".[dev]"
ruff check .
ruff format --check .
mypy src tests
pytest --cov=perplexity_memory --cov-report=term-missing
```

## License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.
