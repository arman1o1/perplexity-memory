import argparse
import sys
import os
from typing import Dict

# Allow running directly as a script or as a module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.layout import Layout
from rich.text import Text

from src.utils import ALPHABET_26, ALPHABET_27, clean_text
from src.language_model import CharacterNGramModel
from src.cipher import generate_key, get_decryption_key, encrypt, decrypt
from src.solver import MCMCDecrypter

console = Console()

def parse_pin(pin_str: str) -> Dict[str, str]:
    """
    Parses pin string format: 'c:p,c2:p2' into a dictionary mapping ciphertext to plaintext.
    """
    if not pin_str:
        return {}
    pins = {}
    try:
        for pair in pin_str.split(','):
            c, p = pair.split(':')
            if len(c) != 1 or len(p) != 1:
                raise ValueError
            pins[c.lower()] = p.lower()
    except Exception:
        console.print("[red]Error: Pin format must be 'ciphertext:plaintext,ciphertext2:plaintext2' (e.g., 'x:e,q:t').[/red]")
        sys.exit(1)
    return pins

def handle_train(args):
    corpus_path = args.corpus
    if not os.path.exists(corpus_path):
        # Try finding in sibling directory
        sibling_path = os.path.join("..", "1.Language Modeling", os.path.basename(corpus_path))
        if os.path.exists(sibling_path):
            corpus_path = sibling_path
        else:
            console.print(f"[red]Error: Corpus file not found at '{args.corpus}' or '{sibling_path}'[/red]")
            sys.exit(1)
            
    console.print(f"[bold green]Loading corpus from: {corpus_path}[/bold green]")
    with open(corpus_path, 'r', encoding='utf-8') as f:
        text = f.read()
        
    model = CharacterNGramModel(n=args.n, keep_spaces=args.keep_spaces, alpha=args.alpha)
    console.print(f"Training character-level [cyan]{args.n}-gram[/cyan] model...")
    model.train_on_text(text)
    
    model.save(args.model)
    console.print(f"[bold green]Success![/bold green] Model saved to [cyan]{args.model}[/cyan] with [magenta]{len(model.ngram_counts)}[/magenta] unique N-grams.")

def handle_encrypt(args):
    if not os.path.exists(args.model):
        console.print(f"[red]Error: Trained model file not found at '{args.model}'. Please run 'train' first.[/red]")
        sys.exit(1)
        
    model = CharacterNGramModel()
    model.load(args.model)
    
    text = args.text
    if not text:
        if args.file:
            with open(args.file, 'r', encoding='utf-8') as f:
                text = f.read()
        else:
            console.print("Enter plaintext to encrypt (Ctrl+D / Ctrl+Z to finish):")
            text = sys.stdin.read()
            
    # Generate random key
    keep_spaces = model.keep_spaces and not args.preserve_spaces
    enc_key = generate_key(keep_spaces=keep_spaces)
    dec_key = get_decryption_key(enc_key)
    
    ciphertext = encrypt(text, enc_key, keep_spaces=model.keep_spaces)
    
    if args.out_file:
        with open(args.out_file, 'w', encoding='utf-8') as f:
            f.write(ciphertext)
        console.print(f"[green]Ciphertext saved to [cyan]{args.out_file}[/cyan][/green]")
    else:
        console.print("\n[bold yellow]Ciphertext:[/bold yellow]")
        console.print(ciphertext)
        
    console.print("\n[bold magenta]Key Mapping (Plaintext -> Ciphertext):[/bold magenta]")
    alphabet = ALPHABET_27 if keep_spaces else ALPHABET_26
    mapping_str = ", ".join(f"'{p}': '{enc_key[p]}'" for p in alphabet)
    console.print(mapping_str)

def make_dashboard(
    step: int,
    total_steps: int,
    temp: float,
    current_score: float,
    best_score: float,
    decrypted_preview: str,
    key_mapping: Dict[str, str],
    pinned: Dict[str, str],
    keep_spaces: bool
) -> Panel:
    """
    Constructs a layout dashboard with statistics, key mappings, and decrypted preview.
    """
    alphabet = ALPHABET_27 if keep_spaces else ALPHABET_26
    
    # 1. Stats Table
    stats_table = Table.grid(expand=True)
    stats_table.add_column(ratio=1)
    stats_table.add_column(ratio=1)
    stats_table.add_column(ratio=1)
    stats_table.add_column(ratio=1)
    
    stats_table.add_row(
        f"Iteration: [cyan]{step}/{total_steps}[/cyan]",
        f"Temp: [magenta]{temp:.4f}[/magenta]",
        f"Cur Score: [yellow]{current_score:.2f}[/yellow]",
        f"Best Score: [green]{best_score:.2f}[/green]"
    )
    
    # 2. Key Mapping Visualizer
    key_table = Table(title="Decryption Key Map (Ciphertext -> Plaintext)", title_style="bold magenta", show_header=True, header_style="bold cyan")
    
    # Add columns for each cipher letter
    for char in alphabet:
        display_char = "_" if char == " " else char
        key_table.add_column(display_char, justify="center")
        
    # First row: Plaintext decryptions
    row_cells = []
    for c in alphabet:
        p = key_mapping.get(c, "?")
        display_p = "_" if p == " " else p
        
        if c in pinned:
            row_cells.append(f"[bold green]{display_p}[/bold green]")
        else:
            row_cells.append(display_p)
            
    key_table.add_row(*row_cells)
    
    # 3. Text Preview Panel
    preview_content = Text(decrypted_preview[:500] + ("..." if len(decrypted_preview) > 500 else ""))
    
    # Assembly
    layout_content = Table.grid(padding=1)
    layout_content.add_row(Panel(stats_table, border_style="blue"))
    layout_content.add_row(key_table)
    layout_content.add_row(Panel(preview_content, title="Best Decryption Preview", border_style="green"))
    
    return Panel(layout_content, title="MCMC Substitution Cipher Cracker", border_style="bold magenta")

def handle_crack(args):
    if not os.path.exists(args.model):
        console.print(f"[red]Error: Trained model file not found at '{args.model}'. Please run 'train' first.[/red]")
        sys.exit(1)
        
    model = CharacterNGramModel()
    model.load(args.model)
    
    # Get ciphertext
    ciphertext = args.ciphertext
    if not ciphertext:
        if args.file:
            with open(args.file, 'r', encoding='utf-8') as f:
                ciphertext = f.read()
        else:
            console.print("Enter ciphertext to crack (Ctrl+D / Ctrl+Z to finish):")
            ciphertext = sys.stdin.read()
            
    ciphertext = clean_text(ciphertext, keep_spaces=model.keep_spaces)
    if not ciphertext:
        console.print("[red]Error: Ciphertext is empty after normalization.[/red]")
        sys.exit(1)
        
    pinned = parse_pin(args.pin)
    if args.preserve_spaces and model.keep_spaces:
        pinned[' '] = ' '
    
    decrypter = MCMCDecrypter(model)
    
    console.print("[bold green]Starting MCMC Solver...[/bold green]")
    
    generator = decrypter.crack_generator(
        ciphertext,
        iterations=args.iterations,
        initial_temp=args.temp,
        cooling_rate=args.cooling,
        pinned_mappings=pinned,
        yield_interval=100
    )
    
    best_key = None
    try:
        with Live(console=console, refresh_per_second=10) as live:
            for status in generator:
                dashboard = make_dashboard(
                    step=status["step"],
                    total_steps=args.iterations,
                    temp=status["temp"],
                    current_score=status["score"],
                    best_score=status["best_score"],
                    decrypted_preview=status["decrypted"],
                    key_mapping=status["best_key"],
                    pinned=pinned,
                    keep_spaces=model.keep_spaces
                )
                live.update(dashboard)
                best_key = status["best_key"]
    except KeyboardInterrupt:
        console.print("\n[yellow]Cracking interrupted by user.[/yellow]")
        
    if best_key:
        final_text = decrypt(ciphertext, best_key)
        console.print("\n[bold green]=== Cracking Finished ===[/bold green]")
        console.print("[bold yellow]Decrypted Text:[/bold yellow]")
        console.print(final_text)

def main():
    parser = argparse.ArgumentParser(description="Cryptographic Cipher Cracker via Perplexity Minimization")
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # Train parser
    train_parser = subparsers.add_parser("train", help="Train character N-gram model on normal English text")
    train_parser.add_argument("--corpus", type=str, default="arthur-conan-doyle.tok.train.txt", help="Path to text corpus")
    train_parser.add_argument("--model", type=str, default="model.json", help="Path to output model file")
    train_parser.add_argument("-n", type=int, default=3, help="N-gram size (default 3)")
    train_parser.add_argument("--keep-spaces", action="store_true", default=True, help="Include spaces in language model")
    train_parser.add_argument("--no-spaces", action="store_false", dest="keep_spaces", help="Exclude spaces from language model")
    train_parser.add_argument("--alpha", type=float, default=0.01, help="Smoothing alpha parameter (default 0.01)")
    
    # Encrypt parser
    encrypt_parser = subparsers.add_parser("encrypt", help="Encrypt text with a random substitution cipher key")
    encrypt_parser.add_argument("--text", type=str, help="Text to encrypt")
    encrypt_parser.add_argument("--file", type=str, help="File containing text to encrypt")
    encrypt_parser.add_argument("--model", type=str, default="model.json", help="Path to model file to align alphabet settings")
    encrypt_parser.add_argument("--preserve-spaces", action="store_true", help="Do not encrypt space characters")
    encrypt_parser.add_argument("--out-file", type=str, help="Save ciphertext to file")
    
    # Crack parser
    crack_parser = subparsers.add_parser("crack", help="Crack substitution cipher using MCMC / Simulated Annealing")
    crack_parser.add_argument("--ciphertext", type=str, help="Ciphertext string to crack")
    crack_parser.add_argument("--file", type=str, help="File containing ciphertext to crack")
    crack_parser.add_argument("--model", type=str, default="model.json", help="Path to trained model file")
    crack_parser.add_argument("--iterations", type=int, default=10000, help="Number of MCMC iterations (default 10000)")
    crack_parser.add_argument("--temp", type=float, default=1.0, help="Initial MCMC temperature (default 1.0)")
    crack_parser.add_argument("--cooling", type=float, default=0.9995, help="Simulated annealing cooling rate (default 0.9995)")
    crack_parser.add_argument("--preserve-spaces", action="store_true", help="Do not decrypt/permute space characters")
    crack_parser.add_argument("--pin", type=str, default="", help="Locked mappings, e.g. x:e,q:t (ciphertext:plaintext)")
    
    args = parser.parse_args()
    
    if args.command == "train":
        handle_train(args)
    elif args.command == "encrypt":
        handle_encrypt(args)
    elif args.command == "crack":
        handle_crack(args)

if __name__ == "__main__":
    main()
