# SPDX-License-Identifier: MPL-2.0
"""Docker launcher and offline PTX recovery experiments."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile


def capture(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def launch(image, env, mounts, command):
    old = next((s.partition('=')[2] for s in env if s.startswith('LD_LIBRARY_PATH=')), '')
    args = ['docker', 'run', '--rm', '--device=/dev/kfd', '--device=/dev/dri']
    for source, target in mounts:
        args += ['--mount', f'type=bind,src={source},dst={target},readonly']
    paths = ['/opt/gpu-compat', '/opt/rocm/lib', '/opt/rocm/lib64']
    if old:
        paths.append(old)
    return args + ['-e', 'LD_LIBRARY_PATH=' + ':'.join(paths), image, *command]


def recover(cubin, output, lifter, assembler, arch, kernel=None):
    if output.exists():
        raise ValueError('Output already exists')
    with tempfile.TemporaryDirectory() as tmp:
        candidate = Path(tmp) / 'candidate.ptx'
        if lifter == 'nbas':
            from nb_lift import translate
            candidate.write_text(translate(cubin, kernel))
        elif lifter == 'hetgpu':
            from het_lift import translate
            candidate.write_text(translate(cubin))
        else:
            subprocess.run([lifter, cubin, '--recover-ptx', '--ptx-output', candidate], check=True)
        text = candidate.read_text()
        if not re.search(r'\.entry\s+', text) or re.search(r'unsupported|unimplemented|TODO', text, re.I):
            raise ValueError('Missing kernel or incomplete translation')
        subprocess.run([assembler, '-arch=' + arch, candidate, '-o', Path(tmp)/'check.cubin'], check=True)
        with output.open('x') as f:
            f.write(text)
        print('Assembly passed. Verify ABI and GPU results before deployment.')


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='action', required=True)
    run = sub.add_parser('run')
    run.add_argument('--libs', required=True, type=Path)
    run.add_argument('--rocm', type=Path)
    run.add_argument('--dry-run', action='store_true')
    run.add_argument('image')
    run.add_argument('command', nargs=argparse.REMAINDER)
    lift = sub.add_parser('recover')
    lift.add_argument('cubin', type=Path)
    lift.add_argument('output', type=Path)
    lift.add_argument('--lifter', default='hetgpu')
    lift.add_argument('--assembler', default='ptxas')
    lift.add_argument('--arch', default='sm_80')
    scan = sub.add_parser('inspect')
    scan.add_argument('binary')
    a = p.parse_args()
    if a.action == 'recover':
        recover(a.cubin, a.output, a.lifter, a.assembler, a.arch)
    elif a.action == 'inspect':
        for flag in ('-lptx', '-lelf'):
            print(flag, capture('cuobjdump', flag, a.binary).strip() or '(none)')
    else:
        if not (a.libs/'libcuda.so.1').is_file():
            p.error('Expected libcuda.so.1 in --libs')
        mounts = [(a.libs.resolve(), '/opt/gpu-compat')]
        if a.rocm:
            if not (a.rocm/'lib').is_dir():
                p.error('Expected lib directory in --rocm')
            mounts.append((a.rocm.resolve(), '/opt/rocm'))
        info = json.loads(capture('docker', 'image', 'inspect', a.image))[0]
        if info['Os'] != 'linux':
            p.error('Linux image required')
        cmd = launch(info['Id'], info['Config']['Env'] or [], mounts, a.command)
        if a.dry_run:
            print(json.dumps(cmd))
        else:
            raise SystemExit(subprocess.call(cmd))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(getattr(exc, 'stderr', None) or str(exc))
