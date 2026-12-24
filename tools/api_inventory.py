# SPDX-License-Identifier: MPL-2.0
"""List which CUDA APIs an application may need and which the driver provides.

Use this to choose the next API to implement, or to find out why a program
stops on a missing symbol. It combines three sources: API names found as
strings in libcudart, functions exported by the ZLUDA driver, and the
cuGetProcAddress lookups the hook recorded while a program ran. All inputs
are only read. Nothing is executed and no GPU is needed.

Run on Linux or in WSL with nm, readelf and strings (binutils):
    python3 tools/api_inventory.py LIBCUDART DRIVER OUTPUT_DIR LOG [LOG ...]

tests/integration/audit.ps1 prepares the inputs and runs:
    python3 tools/api_inventory.py .local/app/libcudart.so.12 \\
        .local/app/driver.elf .local/inventory .local/audit.log

To record a log yourself, set RCD_API_AUDIT=1 in a container that uses the
hook and save stderr. The log must contain RCD_LOOKUP lines.

Files written to OUTPUT_DIR:
    symbols.csv     every known name, whether libcudart mentions it and
                    whether the driver exports it (export, stub801, absent)
    queries.csv     recorded lookups with version, flags, result and count
    unresolved.csv  the lookups that failed or reached neither the hook
                    nor a real ZLUDA function

stub801 marks a function that only returns CUDA_ERROR_NOT_SUPPORTED (801).
Other exports can still be incomplete. A lookup does not prove that the
function was called. Stub detection supports x86-64 only.
"""
import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import subprocess


def output(*cmd):
    return subprocess.check_output(cmd,text=True,errors='replace')


def inspect(path):
    """Map each exported cu* function to 'export' or 'stub801'."""
    symbols={}
    for row in output('nm','-D','--defined-only',path).splitlines():
        fields=row.split()
        if len(fields)==3 and re.fullmatch(r'cu[A-Z]\w*',fields[2]):
            symbols[fields[2]]=int(fields[0],16)
    # Symbols have virtual addresses. LOAD segments map them to file offsets.
    offsets=[]
    for line in output('readelf','-lW',path).splitlines():
        parts=line.split()
        if parts and parts[0]=='LOAD':
            off,addr,_,size=map(lambda s:int(s,16),parts[1:5])
            offsets.append((addr,addr+size,off))
    results={}
    with open(path,'rb') as f:
        for name,addr in symbols.items():
            for start,end,off in offsets:
                if start<=addr and addr+6<=end:
                    f.seek(addr-start+off)
                    # mov eax, 801; ret
                    direct=f.read(6)==bytes.fromhex('b8 21 03 00 00 c3')
                    results[name]='stub801' if direct else 'export'
                    break
    return results


def report(runtime,driver,logs,dest):
    """Write the three CSV files to dest and print totals."""
    candidates={s for s in output('strings','-a',runtime).splitlines()
                if re.fullmatch(r'cu[A-Z]\w*',s)}
    exports=inspect(driver)
    stats=Counter()
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'symbols.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['symbol','runtime_string','exact_export'])
        for name in sorted(candidates|exports.keys()):
            w.writerow([name,int(name in candidates),exports.get(name,'absent')])
    queries=Counter()
    for log in logs:
        for line in log.read_text(errors='replace').splitlines():
            if not line.startswith('RCD_LOOKUP,'):continue
            # Written by lookup_result() in hook/src/driver/module.c.
            _,name,v,flags,rc,kind,changed=line.split(',')
            if name:
                queries[name,v,flags,rc,kind,changed]+=1
    if not queries:raise ValueError('No RCD_LOOKUP records')
    with (dest/'queries.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['api','version','flags','lookup_rc','provider_before_redirect','effective','lookups'])
        for row,n in sorted(queries.items()):
            # The last field is 1 if the hook replaced the returned pointer.
            kind='shim' if row[-1]=='1' else row[-2]
            stats[kind]+=1
            w.writerow([*row[:-1],kind,n])
    # Retain the version and default stream mode for every unresolved lookup.
    with (dest/'queries.csv').open(newline='') as src, (dest/'unresolved.csv').open('w',newline='') as dst:
        rows=csv.DictReader(src)
        out=csv.DictWriter(dst,fieldnames=rows.fieldnames)
        out.writeheader()
        for row in rows:
            if row['effective'] not in ('shim','zluda') or row['lookup_rc']!='0':
                out.writerow(row)
    print('Runtime candidates',len(candidates),'driver exports',len(exports),
          'direct 801',list(exports.values()).count('stub801'))
    print('Unique names',len({k[0] for k in queries}),'lookup variants',len(queries),dict(stats))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runtime',type=Path,help='libcudart.so.12 used by the application')
    parser.add_argument('driver',type=Path,help='ZLUDA libcuda.so.1 to inspect')
    parser.add_argument('dest',type=Path,help='output directory, created if needed')
    parser.add_argument('logs',type=Path,nargs='+',help='logs recorded with RCD_API_AUDIT=1')
    args=parser.parse_args()
    report(args.runtime,args.driver,args.logs,args.dest)
