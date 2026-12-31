# SPDX-License-Identifier: MPL-2.0
"""Run the repository examples with the registered radeon-cuda runtime."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CUDA = 'nvidia/cuda:12.8.1-base-ubuntu24.04'
TORCH = 'pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime'


def run(*args):
    return subprocess.run(args, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('example', choices=['ptx', 'cubin', 'qwen'])
    parser.add_argument('--model', type=Path, help='Qwen directory including packages/ (default: .local/llm)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--full', action='store_true', help='force the registered runtime')
    mode.add_argument('--on-demand', action='store_true', help='use the installed component launcher for PTX or cubin')
    options = parser.parse_args()
    home = Path(os.environ.get('RCD_HOME') or Path.home()/'.local/share/radeon-cuda').resolve()
    launcher = home/'run.py'
    if options.on_demand and options.example == 'qwen':
        parser.error('Qwen requires the full runtime with the cudnn profile')
    if options.on_demand and not launcher.is_file():
        parser.error('Install with -OnDemand or --on-demand first')

    if options.model and options.example != 'qwen':
        parser.error('--model is only for qwen')
    docker = ['docker', 'run', '--rm', '--network', 'none', '--runtime=radeon-cuda',
              '-v', f'{ROOT / "examples"}:/examples:ro']
    if not options.full and options.example != 'qwen' and (options.on_demand or (launcher.is_file() and (home/'components.json').is_file())):
        docker = [sys.executable, str(launcher), '-v', f'{ROOT / "examples"}:/examples:ro']
    if options.example == 'qwen':
        model = options.model.resolve() if options.model else ROOT/'.local/llm'
        for name in ['config.json', 'tokenizer.json', 'model.safetensors', 'packages/transformers']:
            if not (model/name).exists():
                sys.exit(f'Missing {model/name}. See examples/README.md for Qwen setup.')
        run(*docker, '--shm-size=512m', '-e', 'RCD_PROFILE=cudnn',
            '-e', 'RCD_EXPERIMENTAL_SM90=1', '-e', 'PYTHONPATH=/llm/packages',
            '-e', 'HF_HUB_OFFLINE=1', '-e', 'OMP_NUM_THREADS=4',
            '-v', f'{model}:/llm:ro', '-v', 'rcd-examples-qwen:/rcdcache',
            TORCH, 'python', '/examples/qwen_generate.py')
        return

    # Keep the ELF on a drive shared by the compiler and Docker Desktop.
    out = ROOT/'build/examples'
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        compiler = ['wsl.exe', '-d', 'Ubuntu', '-e'] if os.name == 'nt' else []
        binary = Path(tmp)/'probe'
        run(*compiler, 'cc', '-std=gnu17', '-O2', 'tests/integration/cuda/probe.c', '-ldl',
            '-o', binary.relative_to(ROOT).as_posix())
        run(*docker, '-v', f'{binary}:/probe:ro', CUDA, '/probe',
            '/examples/store_tid.'+options.example)


if __name__ == '__main__':
    try:
        main()
    except FileNotFoundError as exc:
        sys.exit(f'Missing program: {exc.filename}. See examples/README.md.')
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
