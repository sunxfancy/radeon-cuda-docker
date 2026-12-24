# SPDX-License-Identifier: MPL-2.0
"""Find numerical errors that a valid disassembly or accepted PTX can hide.

Run after changing lowering, module selection or cache behavior. Build small
SM80 kernels with known CPU results. Compare the GPU results from offline
NBAssembler PTX, cold Rust recovery and warm cache reuse. The FTZ case
uses only the CPU oracle because the NBAssembler path cannot lower it.
Compressed and plain Fatbins also exercise the actual driver hook. The
offline decoder comparison imports the fixture builders without running GPU work.

On Windows with WSL2, inside a WSL2 distribution, or on native Linux:
    python -B lift/tools/differential.py

Requires the CUDA tools, nvFatbin library, GCC, Docker runtime volume,
pinned CUDA image and staged Linux hook described in lift/README.md.
Windows runs GCC through WSL. Linux runs it directly. The container gets
/dev/dxg under WSL2 or /dev/kfd and /dev/dri on native Linux. Pass --help
for the hook, image, volume and distribution options. The harness uses a
disposable cache, prints numerical and routing results and fails on
unexpected counts.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
import matrix
import json

IMAGE = 'nvidia/cuda:12.8.1-base-ubuntu24.04'
VOLUME = 'rcd-wsl-721-zluda-ddfd719e-1223'


def extended():
    import struct
    def bits(v):
        return struct.unpack('<I',struct.pack('<f',v))[0]
    return {
        'ftz': ('cvt.rn.f32.u32 %f, %a;\nadd.ftz.f32 %g, %f, 0f3f000000;\nmov.b32 %v, %g;',lambda i:bits(i+0.5)),
        'half': ('.reg .b16 %h;\ncvt.rn.f32.u32 %f, %a;\ncvt.rn.f16.f32 %h, %f;\ncvt.f32.f16 %g, %h;\nmov.b32 %v, %g;',lambda i:bits(i)),
        'bf16': ('.reg .b16 %h;\ncvt.rn.f32.u32 %f, %a;\nneg.f32 %g, %f;\ncvt.rn.bf16.f32 %h, %g;\ncvt.u32.u16 %v, %h;',lambda i:bits(-float(i))>>16),
        'bit_not': ('not.b32 %v, %a;',lambda i:0xffffffff^i),
        'select': ('setp.ge.u32 %p, %a, 128;\nselp.u32 %v, %a, %b, %p;',lambda i:i if i>=128 else 3*i+1),
        'boolean': ('or.b32 %v, %a, %b;',lambda i:i|(3*i+1)),
        'shift': ('shl.b32 %v, %a, 3;',lambda i:i*8),
    }

def prepare_multi(cases):
    import struct
    matrix.use_tools('ptxas')
    # Share the exact source used by the Rust round-trip tests.
    fixture = ROOT / 'lift/tests/roundtrip.gold'
    blocks = fixture.read_text(encoding='utf-8').split('<<< ')
    matches = [b for b in blocks if b.startswith('multi format=ptx ')]
    if len(matches) != 1:
        raise ValueError(f'Expected one multi PTX case in {fixture}')
    _, body = matches[0].split('\n', 1)
    source, _ = body.split('\n>>>\n', 1)
    path = cases / 'multi.ptx'
    path.write_text(source + '\n', encoding='utf-8')
    subprocess.run(['ptxas', '-arch=sm_80', path, '-o', cases / 'multi.cubin'], check=True)
    (cases/'multi.bin').write_bytes(struct.pack('<256I',*(4*i+1 if i<193 else 0xDEADBEEF for i in range(256))))


def gpu_options():
    """Return the Docker options and library directories for this host's GPU."""
    if sys.platform == 'win32' or Path('/dev/dxg').exists():
        return (['--device=/dev/dxg','-v','/usr/lib/wsl/lib:/usr/lib/wsl/lib:ro',
                 '-e','HSA_ENABLE_DXG_DETECTION=1'], ['/usr/lib/wsl/lib'])
    if Path('/dev/kfd').exists():
        return ['--device=/dev/kfd','--device=/dev/dri'], []
    raise RuntimeError('No GPU device: expected /dev/dxg (WSL2) or /dev/kfd (Linux)')


def build_check(output, distro):
    # Relative POSIX paths mean the same file to Windows, WSL and Linux.
    cmd = ['gcc','-std=gnu11','tests/integration/cuda/check.c','-ldl','-o',output.relative_to(ROOT).as_posix()]
    if sys.platform == 'win32':
        cmd = ['wsl','-d',distro,'--',*cmd]
    subprocess.run(cmd,cwd=ROOT,check=True)


def check(cmd):
    r = subprocess.run(cmd, capture_output=True, cwd=ROOT, timeout=45)
    lines = (r.stdout + r.stderr).decode(errors='replace').splitlines()
    if not r.returncode and any(line.startswith('PASS 256/256') for line in lines):
        return 'PASS'
    return next((line for line in lines if 'error ' in line or 'mismatch' in line), 'FAIL')


def compare_backends(image, volume, distro, latimer):
    device, libs = gpu_options()
    matrix.prepare()
    build_check(matrix.OUT/'check', distro)
    libs = ['/rcd/zluda','/rcd/opt/rocm-7.2.1/lib','/rcd/opt/rocm/lib',*libs,'/rcd/deps']
    opts = ['docker','run','--rm','--pull=never','--network=none',*device,
            '-v',volume+':/rcd:ro','-v',str(matrix.OUT)+':/cases:ro',
            '-e','LD_LIBRARY_PATH='+':'.join(libs),image,'/cases/check']
    prefix = ['wsl','-d',distro,'--'] if sys.platform == 'win32' else []
    report = {}
    for case in matrix.CASES:
        row = report[case] = {}
        for backend in ('source','nbas','hetgpu'):
            name = case + ('' if backend == 'source' else '.'+backend) + '.ptx'
            row[backend] = (check(opts+['/cases/'+name,'/cases/'+case+'.bin'])
                            if (matrix.OUT/name).exists() else 'no PTX')
        if latimer:
            row['latimer_cpu'] = check(prefix+['env','LT_HOST=cpu',
                'LD_LIBRARY_PATH='+latimer,'timeout','15','.local/matrix/check',
                '.local/matrix/'+case+'.cubin','.local/matrix/'+case+'.bin'])
        print(case,row,flush=True)
    (matrix.OUT/'results.json').write_text(json.dumps(report,indent=2))
    return all(r['source']==r['nbas']=='PASS' for r in report.values())


def verify_hook(cmd):
    # All four paths share a fresh per-run cache. Check each mode separately.
    script = r'''
cd /cases
for mode in data ex proc v2; do
    export LOAD_MODE=$mode
    for name in "$@"; do
        timeout 45 ./check "$name.cubin" "$name.bin" > /tmp/run.out 2> /tmp/run.err ||
            { cat /tmp/run.out /tmp/run.err; exit 1; }
        cat /tmp/run.out /tmp/run.err
        grep -q '^PASS 256/256' /tmp/run.out
        if [ "$mode" = data ]; then grep -Fq '[rcd] miss' /tmp/run.err
        else grep -Fq '[rcd] hit' /tmp/run.err; fi
    done
done
'''
    isolated = cmd[:-1] + ['--read-only','--tmpfs','/tmp:rw,exec',
                          '-e','HOME=/dev/shm','-e','XDG_CACHE_HOME=/dev/shm',
                          cmd[-1],'bash','-ec']
    subprocess.run(isolated+[script, 'test', *matrix.CASES], check=True, timeout=1400)
    script = """
    /rcd/probe /rcd/store_tid.cubin & first=$!
    /rcd/probe /rcd/store_tid.cubin & second=$!
    wait $first
    wait $second
    test "$(find /rcdcache -mindepth 1 | wc -l)" -eq 1
    test -z "$(find /dev/shm -maxdepth 1 -name 'rcd-*' -print -quit)"
    set -- /rcdcache/*.entry
    test $# -eq 1
    printf broken > "$1"
    /rcd/probe /rcd/store_tid.cubin
    /rcd/probe /rcd/store_tid.ptx
    """
    result = subprocess.run(isolated+[script],capture_output=True,text=True,timeout=100)
    print(result.stdout,result.stderr)
    if (result.returncode or result.stdout.count('PASS 256/256') != 4
            or result.stderr.count('[rcd] miss') != 2
            or result.stderr.count('[rcd] hit') != 1
            or result.stderr.count('[rcd] invalid cache entry') != 1):
        raise SystemExit('Cache isolation or PTX pass-through failed')


    # Both exported functions must survive selection, including partial PTX.
    script = """
    cd /cases
    for f in multi plain mixed partial ptxonly; do
        for mode in fat data; do
            LOAD_MODE=$mode timeout 45 ./check "$f.fatbin" tid.bin
            ENTRY=vector_add LOAD_MODE=$mode timeout 45 ./check "$f.fatbin" vector.bin
        done
    done
    for mode in lib libfile wrap file ex proc v2; do
        ENTRY=vector_add LOAD_MODE=$mode timeout 45 ./check multi.fatbin vector.bin
    done
    if LOAD_MODE=fat ./check only86.fatbin tid.bin > /tmp/negative 2>&1; then exit 1; fi
    grep -q 'cuModuleLoadFatBinary error 200' /tmp/negative
    echo 'SM86-only rejected'
    """
    result=subprocess.run(isolated+[script],capture_output=True,text=True,timeout=250)
    print(result.stdout,result.stderr)
    if (result.returncode or result.stdout.count('PASS 256/256')!=27
            or result.stderr.count('[rcd] Fatbin -> SM80 CUBIN')!=3
            or result.stderr.count('[rcd] Fatbin -> PTX')!=2
            or result.stderr.count('[rcd] hit')!=22):
        raise SystemExit('Fatbin regression failed')
    print('Fatbin PASS: 27 numerical runs and SM86 negative control')


def run(hook, image, volume, distro, suite='lift'):
    if not (hook / 'bin/rcd-het').is_file():
        raise RuntimeError(f'No Linux rcd-het in {hook}/bin. Stage one with setup-hook.ps1 -RustLift')
    device, libs = gpu_options()
    libs = ['/hook','/rcd/zluda','/rcd/opt/rocm-7.2.1/lib','/rcd/opt/rocm/lib',*libs,'/rcd/deps']
    (ROOT/'.local').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/'.local') as temp:
        cases = Path(temp)
        matrix.OUT = cases
        if suite == 'hook':
            matrix.prepare(backends=())
        else:
            matrix.CASES.update(extended())
            matrix.prepare(backends=('nbas',))
            prepare_multi(cases)
            subprocess.run([sys.executable, ROOT/'lift/tools/rcd.py','recover',cases/'multi.cubin',
                            cases/'multi.nbas.ptx','--lifter','nbas'],check=True)
        import fatfixtures
        fatfixtures.OUT = cases
        fatfixtures.generate()
        build_check(cases/'check', distro)
        cmd = ['docker','run','--rm','--pull=never','--network=none',*device,
               '--tmpfs','/rcdcache',
               '-v',volume+':/rcd:ro','-v',str(cases)+':/cases:ro','-v',str(hook)+':/hook:ro',
               '-e','LD_PRELOAD=/hook/register.so',
               '-e','LD_LIBRARY_PATH='+':'.join(libs),
               image]
        if suite == 'hook':
            return verify_hook(cmd)
        cmd += ['bash','-ec',r'''
cd /cases
for mode in nbas rust warm; do
    export LOAD_MODE=data
    ext=cubin
    if [ "$mode" = nbas ]; then ext=nbas.ptx; fi
    if [ "$mode" = warm ]; then export LOAD_MODE=ex; fi
    for name in "$@"; do
        if [ "$mode" = nbas ] && [ "$name" = ftz ]; then continue; fi
        echo "RUN $mode $name"
        timeout 45 ./check "$name.$ext" "$name.bin"
    done
    RCD_TEST_MULTI=1 timeout 45 ./check multi.$ext multi.bin
done
export LOAD_MODE=fat ENTRY=vector_add
timeout 45 ./check multi.fatbin vector.bin
export LOAD_MODE=wrap ENTRY=store_tid
timeout 45 ./check plain.fatbin tid.bin''','test',*matrix.CASES]
        result = subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                encoding='utf-8',errors='replace',timeout=600)
        print(result.stdout)
        result.check_returncode()
        # FTZ immediate fails in NBAssembler. Both Fatbin layouts use Rust.
        count = len(matrix.CASES) + 1  # include multi.cubin
        expected = {
            '[rcd] lift rust': count + 2,
            '[rcd] lift nbas': 0,
            '[rcd] hit': count,
            'PASS 256/256': 3 * count + 1,
            'rust fallback': 0,
        }
        for key, wanted in expected.items():
            actual = result.stdout.count(key)
            if actual != wanted:
                raise RuntimeError(f'{key}: expected {wanted}, observed {actual}')


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--suite', choices=('lift','hook','compare'), default='lift',
                   help='lift regression, hook/cache regression, or offline backend comparison')
    p.add_argument('--latimer',help='optional Linux Latimer library directory for --suite compare')
    p.add_argument('--hook',type=Path,default=os.getenv('RCD_HOOK_DIR') or ROOT/'.local/hook',
                   help='staged Linux hook directory (default: RCD_HOOK_DIR or .local/hook)')
    p.add_argument('--image',default=IMAGE,help='local container image (default: %(default)s)')
    p.add_argument('--volume',default=VOLUME,help='runtime volume (default: %(default)s)')
    p.add_argument('--distro',default='Ubuntu',
                   help='WSL distribution with GCC, Windows only (default: %(default)s)')
    a = p.parse_args()
    # The console encoding may not cover everything the container prints.
    sys.stdout.reconfigure(errors='backslashreplace')
    if a.suite == 'compare':
        if not compare_backends(a.image, a.volume, a.distro, a.latimer):
            raise SystemExit('PTX source or NBAssembler comparison failed')
        return
    if a.latimer:
        p.error('--latimer requires --suite compare')
    run(a.hook.resolve(), a.image, a.volume, a.distro, a.suite)


if __name__=='__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f'error: {exc}')
