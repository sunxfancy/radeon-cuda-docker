#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Run from the repository root under WSL.
set -euo pipefail
out=$PWD/lift/target/wmma
test -s "$out/libcuda.so.1"
cargo build --locked --manifest-path lift/Cargo.toml --target-dir lift/target/linux
engine=docker
src=$PWD
dest=$out
if command -v docker.exe >/dev/null && ! docker info >/dev/null 2>&1; then
    engine=docker.exe
    src=$(wslpath -m "$PWD")
    dest=$(wslpath -m "$out")
fi
for script in check_cutlass check_tutorial; do
"$engine" run --rm --network none --device /dev/dxg -e HSA_ENABLE_DXG_DETECTION=1 \
  -e RCD_TMA_ROLL=1 -e RCD_MEASURE_TMA="${RCD_MEASURE_TMA:-1}" -e RCD_GFX12_SW128=1 -e RCD_TMA_COMPARE="${RCD_TMA_COMPARE:-0}" -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -v rcd-wsl-721-zluda-caa2cea:/rcd:ro \
  -v "$src:/src:ro" -v "$dest:/out" -w /tmp --entrypoint bash \
  nvidia/cuda:12.8.1-devel-ubuntu24.04 \
  -c 'source /src/benchmarks/env.sh; export PATH=/src/lift/target/linux/debug:$PATH; bash /src/lift/tools/"$1".sh' bash "$script"
done
for k in 16 64; do
    obj="$out/cutlass$k"
    "${OBJDUMP:-llvm-objdump-21}" -d "$obj.o" >"$obj.asm"
    grep -q 'cutlass13device_kernel' "$obj.asm"
    awk -v expected="$((k/16))" '
        />:$/ {chain=/__rcd_gfx12_chain_v1>:/}
        /v_wmma_f32_16x16x16_f16/ {mma[chain]++}
        /ds_bpermute/ {swaps[chain]++}
        END {
            print "WMMA",mma[0],mma[1],"ds_bpermute",swaps[0],swaps[1]
            if(mma[0]!=expected || mma[1]!=expected || swaps[1]!=8 || swaps[0]<=swaps[1]) exit 1
        }
    ' "$obj.asm"
done
obj="$out/tutorial"
"${OBJDUMP:-llvm-objdump-21}" -d "$obj.o" >"$obj.asm"
# Each original entry has 16 HGMMA instructions with four fused N pairs each.
awk '
function verify() {
    if (!active) return
    print "tutorial WMMA",mma,"ds_store",stores,"ds_load",loads,"barriers",waits,"exchanges",swaps,"overlap",overlap
    if (mma != 64 || !stores || !loads || !waits || swaps >= 400 || overlap != 16 || vectors != 16) bad=1
    checked++
}
/>:$/{verify(); active=/<_Z11gemm_device/; mma=stores=loads=waits=swaps=overlap=pending=vectors=0}
/global_load_b128/{pending=1;vectors++;between=0}
/s_wait_loadcnt/{if(pending && between==4) overlap++; pending=0}
/ds_bpermute/{swaps++}
/v_wmma_f32_16x16x16_f16/{mma++; if(pending) between++}
/ds_store/{stores++}
/ds_load/{loads++}
/s_barrier_wait/{waits++}
END {verify(); if (bad || checked != 2) exit 1}
' "$obj.asm"

# Code object metadata, independently of the timed and counter runs.
check_registers() {
local obj=$1
"${READELF:-llvm-readelf-21}" --notes "$obj.o" >"$obj.notes"
awk '
/\.sgpr_count:/ { scalar=$2 }
/\.sgpr_spill_count:/ && scalar>0 {
    print "SGPR",scalar,"spills",$2
    m++
    if($2!=0) bad=1
}
/\.vgpr_count:/ { reg=$2 }
/.vgpr_spill_count:/ && reg>0 {
    print "VGPR",reg,"spills",$2
    n++
    if($2!=0) bad=1
}
/.private_segment_fixed_size:/ && $2!=0 {bad=1}
END {if (n!=2 || m!=2 || bad) exit 1}
' "$obj.notes"
if grep -Eq "scratch_(store|load)" "$obj.asm"; then
    echo "Unexpected scratch in $obj" >&2
    exit 1
fi
}
check_registers "$obj"

if [[ ${RCD_MEASURE_TMA:-1} == 1 ]]; then
    for mode in sync prefix bank full; do
        obj="$out/cycles-$mode"
        "${OBJDUMP:-llvm-objdump-21}" -d "$obj.o" >"$obj.asm"
        if [[ $mode == full ]]; then check_registers "$obj"; fi
        test "$(grep -c HW_REG_SHADER_CYCLES_LO "$obj.asm")" -ge 8
    done
fi
