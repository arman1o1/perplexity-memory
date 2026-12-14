"""Command-line interface for Perplexity Memory."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from perplexity_memory import __version__
from perplexity_memory.cipher import decrypt, encrypt, generate_key
from perplexity_memory.language_model import CharacterNGramModel
from perplexity_memory.solver import MCMCDecrypter
from perplexity_memory.utils import ALPHABET_26, ALPHABET_27, sanitize_ciphertext

console = Console()


def parse_pin(pin_str: str) -> dict[str, str]:
    """Parse ``'c:p,c2:p2'`` into a ``{ciphertext: plaintext}`` dict."""
    if not pin_str:
        return {}
    pins: dict[str, str] = {}
    for pair in pin_str.split(","):
        parts = pair.split(":")
        if len(parts) != 2 or len(parts[0]) != 1 or len(parts[1]) != 1:
            raise ValueError(
                "Pin format must be 'ciphertext:plaintext,ciphertext2:plaintext2' "
                "(e.g., 'x:e,q:t')."
            )
        c_char, p_char = parts[0].lower(), parts[1].lower()
        if c_char in pins and pins[c_char] != p_char:
            raise ValueError(f"Duplicate ciphertext pin for {c_char!r}.")
        pins[c_char] = p_char
    return pins


def make_dashboard(
    step: int,
    total_steps: int,
    restart: int,
    total_restarts: int,
    temp: float,
    current_score: float,
    best_score: float,
    best_perplexity: float,
    decrypted_preview: str,
    key_mapping: Mapping[str, str],
    pinned: Mapping[str, str],
    keep_spaces: bool,
) -> Panel:
    """Build a Rich dashboard panel showing solver stats, key map, and preview."""
    alphabet = ALPHABET_27 if keep_spaces else ALPHABET_26

    stats_table = Table.grid(expand=True)
    for _ in range(5):
        stats_table.add_column(ratio=1)

    stats_table.add_row(
        f"Iter: [cyan]{step}/{total_steps}[/cyan] (R{restart}/{total_restarts})",
        f"Temp: [magenta]{temp:.4f}[/magenta]",
        f"Cur LL: [yellow]{current_score:.2f}[/yellow]",
        f"Best LL: [green]{best_score:.2f}[/green]",
        f"Perplexity: [bold cyan]{best_perplexity:.2f}[/bold cyan]",
    )

    key_table = Table(
        title="Decryption Key Map (Ciphertext -> Plaintext)",
        title_style="bold magenta",
        show_header=True,
        header_style="bold cyan",
    )
    for char in alphabet:
        key_table.add_column("_" if char == " " else char, justify="center")

    row_cells = []
    for c in alphabet:
        p = key_mapping.get(c, "?")
        display_p = "_" if p == " " else p
        row_cells.append(f"[bold green]{display_p}[/bold green]" if c in pinned else display_p)
    key_table.add_row(*row_cells)

    preview = decrypted_preview[:500] + ("..." if len(decrypted_preview) > 500 else "")
    layout_content = Table.grid(padding=1)
    layout_content.add_row(Panel(stats_table, border_style="blue"))
    layout_content.add_row(key_table)
    layout_content.add_row(
        Panel(Text(preview), title="Best Decryption Preview", border_style="green")
    )

    return Panel(
        layout_content, title="MCMC Substitution Cipher Cracker", border_style="bold magenta"
    )


def handle_train(args: argparse.Namespace) -> int:
    corpus_path = Path(args.corpus)
    if not corpus_path.is_file():
        console.print(f"[red]Error: Corpus file not found at '{corpus_path}'.[/red]")
        return 1

    console.print(f"[bold green]Loading corpus from: {corpus_path}[/bold green]")
    text = corpus_path.read_text(encoding="utf-8")

    try:
        model = CharacterNGramModel(n=args.n, keep_spaces=args.keep_spaces, alpha=args.alpha)
    except ValueError as exc:
        console.print(f"[red]Error: {exc}[/red]")
        return 1

    console.print(f"Training character-level [cyan]{args.n}-gram[/cyan] model...")
    model.train_on_text(text)
    model.save(args.model)
    console.print(
        f"[bold green]Success![/bold green] Model saved to [cyan]{args.model}[/cyan] "
        f"with [magenta]{len(model.ngram_counts)}[/magenta] unique N-grams."
    )
    return 0


def handle_encrypt(args: argparse.Namespace) -> int:
    model_path = Path(args.model)
    if not model_path.is_file():
        console.print(
            f"[red]Error: Trained model file not found at '{model_path}'. "
            "Please run 'train' first.[/red]"
        )
        return 1

    model = CharacterNGramModel.from_file(model_path)

    text = args.text
    if not text:
        if args.file:
            input_path = Path(args.file)
            if not input_path.is_file():
                console.print(f"[red]Error: Input file not found at '{input_path}'.[/red]")
                return 1
            text = input_path.read_text(encoding="utf-8")
        else:
            console.print("Enter plaintext to encrypt (Ctrl+D / Ctrl+Z to finish):")
            text = sys.stdin.read()

    encrypt_spaces = model.keep_spaces and not args.preserve_spaces
    enc_key = generate_key(keep_spaces=encrypt_spaces, seed=args.seed)
    ciphertext = encrypt(text, enc_key, keep_spaces=model.keep_spaces)

    if args.out_file:
        Path(args.out_file).write_text(ciphertext, encoding="utf-8")
        console.print(f"[green]Ciphertext saved to [cyan]{args.out_file}[/cyan][/green]")
    else:
        console.print("\n[bold yellow]Ciphertext:[/bold yellow]")
        console.print(ciphertext)

    console.print("\n[bold magenta]Key Mapping (Plaintext -> Ciphertext):[/bold magenta]")
    alphabet = ALPHABET_27 if encrypt_spaces else ALPHABET_26
    mapping_str = ", ".join(f"'{p}': '{enc_key[p]}'" for p in alphabet)
    console.print(mapping_str)
    return 0


def handle_crack(args: argparse.Namespace) -> int:
    model_path = Path(args.model)
    if not model_path.is_file():
        console.print(
            f"[red]Error: Trained model file not found at '{model_path}'. "
            "Please run 'train' first.[/red]"
        )
        return 1

    model = CharacterNGramModel.from_file(model_path)

    raw_ciphertext = args.ciphertext
    if not raw_ciphertext:
        if args.file:
            input_path = Path(args.file)
            if not input_path.is_file():
                console.print(f"[red]Error: Input file not found at '{input_path}'.[/red]")
                return 1
            raw_ciphertext = input_path.read_text(encoding="utf-8")
        else:
            console.print("Enter ciphertext to crack (Ctrl+D / Ctrl+Z to finish):")
            raw_ciphertext = sys.stdin.read()

    ciphertext = sanitize_ciphertext(raw_ciphertext, keep_spaces=model.keep_spaces)
    if not ciphertext:
        console.print("[red]Error: Ciphertext is empty after sanitization.[/red]")
        return 1

    try:
        pinned = parse_pin(args.pin)
    except ValueError as exc:
        console.print(f"[red]Error: {exc}[/red]")
        return 1

    if args.preserve_spaces and model.keep_spaces:
        pinned[" "] = " "

    decrypter = MCMCDecrypter(model, seed=args.seed)
    total_steps = args.iterations * args.restarts
    use_dashboard = (not args.no_dashboard) and console.is_terminal

    best_key: dict[str, str] | None = None
    best_score = float("-inf")
    best_perplexity = float("inf")

    try:
        generator = decrypter.crack_generator(
            ciphertext,
            iterations=args.iterations,
            initial_temp=args.temp,
            cooling_rate=args.cooling,
            pinned_mappings=pinned,
            yield_interval=100,
            restarts=args.restarts,
            seed=args.seed,
        )

        if use_dashboard:
            console.print("[bold green]Starting MCMC Solver...[/bold green]")
            with Live(console=console, refresh_per_second=10) as live:
                for status in generator:
                    dashboard = make_dashboard(
                        step=status["step"],
                        total_steps=total_steps,
                        restart=status["restart"],
                        total_restarts=args.restarts,
                        temp=status["temp"],
                        current_score=status["score"],
                        best_score=status["best_score"],
                        best_perplexity=status["perplexity"],
                        decrypted_preview=status["decrypted"],
                        key_mapping=status["best_key"],
                        pinned=pinned,
                        keep_spaces=model.keep_spaces,
                    )
                    live.update(dashboard)
                    best_key = status["best_key"]
                    best_score = status["best_score"]
                    best_perplexity = status["perplexity"]
        else:
            for status in generator:
                best_key = status["best_key"]
                best_score = status["best_score"]
                best_perplexity = status["perplexity"]
    except ValueError as exc:
        console.print(f"[red]Error: {exc}[/red]")
        return 1
    except KeyboardInterrupt:
        console.print("\n[yellow]Cracking interrupted by user.[/yellow]")

    if best_key is not None:
        final_text = decrypt(ciphertext, best_key)
        if args.out_file:
            Path(args.out_file).write_text(final_text, encoding="utf-8")
            console.print(f"[green]Decrypted text saved to [cyan]{args.out_file}[/cyan][/green]")
        console.print("\n[bold green]=== Cracking Finished ===[/bold green]")
        console.print(
            f"Best Log-Likelihood: [green]{best_score:.2f}[/green] | "
            f"Perplexity: [cyan]{best_perplexity:.2f}[/cyan]"
        )
        console.print("[bold yellow]Decrypted Text:[/bold yellow]")
        console.print(final_text)

    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="perplexity-memory",
        description="Cryptographic Substitution Cipher Cracker via Perplexity Minimization.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser(
        "train", help="Train a character N-gram language model on English text."
    )
    train_parser.add_argument("--corpus", required=True, help="Path to training corpus text file.")
    train_parser.add_argument(
        "--model", default="model.json", help="Output path for trained model JSON."
    )
    train_parser.add_argument("-n", type=int, default=3, help="N-gram order (default: 3).")
    train_parser.add_argument(
        "--keep-spaces",
        action="store_true",
        default=True,
        help="Include spaces in language model (default).",
    )
    train_parser.add_argument(
        "--no-spaces",
        action="store_false",
        dest="keep_spaces",
        help="Exclude spaces from language model.",
    )
    train_parser.add_argument(
        "--alpha", type=float, default=0.01, help="Laplace smoothing alpha (default: 0.01)."
    )

    encrypt_parser = subparsers.add_parser(
        "encrypt", help="Encrypt plaintext with a random monoalphabetic substitution key."
    )
    encrypt_parser.add_argument("--text", help="Plaintext string to encrypt.")
    encrypt_parser.add_argument("--file", help="Path to file containing plaintext.")
    encrypt_parser.add_argument(
        "--model", default="model.json", help="Trained model JSON to align alphabet settings."
    )
    encrypt_parser.add_argument(
        "--preserve-spaces", action="store_true", help="Do not encrypt space characters."
    )
    encrypt_parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed.")
    encrypt_parser.add_argument("--out-file", help="Optional path to save ciphertext.")

    crack_parser = subparsers.add_parser(
        "crack", help="Crack a substitution ciphertext using MCMC / Simulated Annealing."
    )
    crack_parser.add_argument("--ciphertext", help="Ciphertext string to crack.")
    crack_parser.add_argument("--file", help="Path to file containing ciphertext.")
    crack_parser.add_argument("--model", default="model.json", help="Path to trained model JSON.")
    crack_parser.add_argument(
        "--iterations", type=int, default=10000, help="Iterations per restart (default: 10000)."
    )
    crack_parser.add_argument(
        "--restarts", type=int, default=1, help="Number of random restarts (default: 1)."
    )
    crack_parser.add_argument(
        "--temp", type=float, default=1.0, help="Initial temperature (default: 1.0)."
    )
    crack_parser.add_argument(
        "--cooling", type=float, default=0.9995, help="Cooling rate per step (default: 0.9995)."
    )
    crack_parser.add_argument(
        "--preserve-spaces", action="store_true", help="Pin space character to space."
    )
    crack_parser.add_argument(
        "--pin", default="", help="Locked mappings, e.g. 'x:e,q:t' (ciphertext:plaintext)."
    )
    crack_parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed.")
    crack_parser.add_argument(
        "--no-dashboard", action="store_true", help="Disable live Rich terminal dashboard."
    )
    crack_parser.add_argument("--out-file", help="Optional path to save decrypted output.")

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    handlers = {
        "train": handle_train,
        "encrypt": handle_encrypt,
        "crack": handle_crack,
    }
    exit_code = handlers[args.command](args)
    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
