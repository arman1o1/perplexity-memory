"""End-to-end CLI tests for perplexity_memory.cli."""

from __future__ import annotations

from pathlib import Path

import pytest

from perplexity_memory import __version__
from perplexity_memory.cli import build_parser, main, parse_pin


def test_parse_pin_valid_and_invalid() -> None:
    assert parse_pin("") == {}
    assert parse_pin("X:E,q:t") == {"x": "e", "q": "t"}

    with pytest.raises(ValueError, match="Pin format"):
        parse_pin("invalid")
    with pytest.raises(ValueError, match="Pin format"):
        parse_pin("ab:c")
    with pytest.raises(ValueError, match="Duplicate ciphertext pin"):
        parse_pin("a:b,a:c")


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--version"])
    assert exc_info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_cli_end_to_end_train_encrypt_crack(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "the quick brown fox jumps over the lazy dog " * 30,
        encoding="utf-8",
    )
    model_path = tmp_path / "model.json"
    cipher_path = tmp_path / "cipher.txt"
    decrypted_path = tmp_path / "decrypted.txt"

    main(["train", "--corpus", str(corpus), "--model", str(model_path), "-n", "3"])
    assert model_path.is_file()

    main(
        [
            "encrypt",
            "--text",
            "the quick brown fox jumps over the lazy dog",
            "--model",
            str(model_path),
            "--preserve-spaces",
            "--seed",
            "42",
            "--out-file",
            str(cipher_path),
        ]
    )
    assert cipher_path.is_file()

    main(
        [
            "crack",
            "--file",
            str(cipher_path),
            "--model",
            str(model_path),
            "--iterations",
            "500",
            "--restarts",
            "2",
            "--preserve-spaces",
            "--seed",
            "42",
            "--no-dashboard",
            "--out-file",
            str(decrypted_path),
        ]
    )
    assert decrypted_path.is_file()
    assert len(decrypted_path.read_text(encoding="utf-8")) > 0


def test_cli_missing_corpus_exits_nonzero(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["train", "--corpus", str(tmp_path / "missing.txt")])
    assert exc_info.value.code == 1


def test_cli_missing_input_files_exit_nonzero(tmp_path: Path) -> None:
    from perplexity_memory.language_model import CharacterNGramModel

    model_path = tmp_path / "model.json"
    model = CharacterNGramModel(n=2, keep_spaces=True, alpha=0.1)
    model.train_on_text("the quick brown fox")
    model.save(model_path)

    with pytest.raises(SystemExit) as enc_exc:
        main(["encrypt", "--file", str(tmp_path / "missing.txt"), "--model", str(model_path)])
    assert enc_exc.value.code == 1

    with pytest.raises(SystemExit) as crack_exc:
        main(["crack", "--file", str(tmp_path / "missing.txt"), "--model", str(model_path)])
    assert crack_exc.value.code == 1
