# SPDX-License-Identifier: MPL-2.0
"""Make intentional changes to lift output easy to review.

Use after adding a fixture or deliberately changing how a supported
instruction lowers. The ignored Rust updater reads the same inputs as the
tests and rewrites their expected PTX or diagnostics. The generated output
comes from the implementation under test, so review the diff against the
input and the ISA before accepting it. Never use refresh as a substitute
for investigating a regression. Ordinary cargo test leaves fixtures alone.

On any Cargo host, from any directory, no GPU or CUDA required:
    python lift/tools/update_golden.py --file math.gold
    python lift/tools/update_golden.py --all

Only registered files in lift/tests/golden are eligible. The script runs
the golden suite after updating and propagates failures. A bare name refers
to that directory. CARGO selects another cargo executable.
"""
import argparse
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--all", action="store_true", help="update every registered direction")
    choice.add_argument("--file", type=Path, help="one file, e.g. math.gold")
    args = parser.parse_args()
    group = "*"
    if args.file:
        path = args.file
        if path.parent == Path("."):
            path = GOLDEN / path
        # Compare listed names: Windows and macOS would also open Math.gold.
        if (path.resolve().parent != GOLDEN.resolve() or path.suffix != ".gold"
                or path.name not in os.listdir(GOLDEN) or not path.is_file() or path.is_symlink()):
            parser.error("expected a file under lift/tests/golden (names are case sensitive)")
        group = path.stem
    cmd = [os.getenv("CARGO") or "cargo", "test", "--locked", "--manifest-path", str(ROOT / "Cargo.toml"),
           "--bin", "rcd-het"]
    try:
        subprocess.run(cmd + ["native::golden::update", "--", "--exact", "--ignored", "--nocapture"],
                       check=True, env={**os.environ, "RCD_UPDATE_GOLD": group})
        subprocess.run(cmd + ["native::golden::"], check=True)
    except FileNotFoundError:
        raise SystemExit(f"error: {cmd[0]} not found. Install Rust or set CARGO")
    except subprocess.CalledProcessError as exc:
        # Cargo has already printed the reason.
        raise SystemExit(exc.returncode)


if __name__ == "__main__":
    main()
