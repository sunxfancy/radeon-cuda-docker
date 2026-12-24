# SPDX-License-Identifier: MPL-2.0
"""Extract Linux dispatch metadata from a pinned upstream ZLUDA checkout."""
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

REV = 'ddfd719effbe3d42e1f64347856df7a89466289d'
OUT = Path(__file__).with_name('zluda_routes.json')


def parse(table):
    routes = {}
    for api, flag, body in re.findall(r'\(b"(cu\w+)", (\d+)\) => \{(.*?)\n    \}', table, re.S):
        rows = re.findall(r'if version >= (\d+) \{\s*return (cu\w+) as _;', body)
        if not rows or len(rows) != body.count('return '):
            raise ValueError(api)
        upper = 12081
        for version, name in rows:
            lower = int(version)
            if lower < upper:
                routes.setdefault((api, int(flag)), []).append((lower, upper, name))
            upper = min(upper, lower)
    return routes


def main():
    def read(path):
        return subprocess.check_output(['git', '-C', sys.argv[1], 'show', REV+':'+path], text=True)
    lib = read('zluda/src/lib.rs')
    linux = set()
    for group in ('implemented', 'implemented_in_function'):
        block = re.search(r'\b'+group+r'\s*<=\s*\[([^]]+)\]', lib).group(1)
        linux.update(re.findall(r'\bcu\w+', re.sub(r'//.*', '', block)))
    routes = parse(read('zluda_bindgen/src/process_table.rs'))
    pairs = {}
    for (api, flag), rows in routes.items():
        if flag != 2:
            continue
        for lo, hi, sym in rows:
            if not sym.endswith('_ptsz') or sym in linux or sym[:-5] not in linux:
                continue
            for low, high, native in routes.get((api, 0), []):
                start, end = max(lo, low, 7000), min(hi, high)
                if native == sym[:-5] and start < end:
                    if native in pairs:
                        raise ValueError(native)
                    pairs[native] = [api, start, end]
    if not pairs:
        raise ValueError('No matching ZLUDA routes')
    inv = Path('.local/inventory')
    with (inv/'queries.csv').open() as f, (inv/'upstream.csv').open('w', newline='') as out:
        report = csv.writer(out)
        report.writerow(['api','version','flags','symbol','linux_source','effective','paired_native'])
        for q in csv.DictReader(f):
            key = q['api'], int(q['flags'])
            sym = next((n for a,b,n in routes.get(key,[]) if a<=int(q['version'])<b), '')
            state = ('listed' if sym in linux else 'unlisted') if sym else 'unresolved'
            report.writerow([*key[:1],q['version'],key[1],sym,state,q['effective'],
                             sym[:-5] if sym.endswith('_ptsz') and sym[:-5] in pairs else ''])
    print(len(linux), 'Linux entries,', len(pairs), 'stream pairs')
    data = json.dumps(dict(revision=REV, pairs=pairs), indent=2, sort_keys=True)+'\n'
    if '--check' in sys.argv:
        if OUT.read_text() != data:
            sys.exit('Upstream route snapshot differs')
    else:
        OUT.write_text(data)


if __name__ == '__main__':
    main()
