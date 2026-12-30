# SPDX-License-Identifier: MPL-2.0
"""Rebuild the PTX helper bitcode in a disposable ZLUDA caa2cea checkout."""
from pathlib import Path
import re
import subprocess
import sys

def run(*args, data=None):
    return subprocess.run(args, input=data, stdout=subprocess.PIPE, check=True).stdout

def extend(ir, helper):
    if "@rcd_f16(" in ir:
        raise ValueError("use pristine ZLUDA bitcode")
    additions = []
    # The stock helper bitcode has no implementation for PTX %clock.
    # LLVM lowers readcyclecounter to HW_REG_SHADER_CYCLES on gfx1201.
    if "@__zluda_ptx_impl_sreg_clock(" not in ir:
        if "@llvm.readcyclecounter(" not in ir:
            additions.append("declare i64 @llvm.readcyclecounter()")
        additions.append("""define linkonce_odr i32 @__zluda_ptx_impl_sreg_clock() alwaysinline convergent {
  call void asm sideeffect "", "~{memory}"()
  %cycles = call i64 @llvm.readcyclecounter()
  %lo = trunc i64 %cycles to i32
  call void asm sideeffect "", "~{memory}"()
  ret i32 %lo
}""")
    for decl in re.findall(r"^declare .*", helper, re.M):
        symbol = decl.split("@")[1].split("(")[0]
        if not re.search(r"^declare .*@" + re.escape(symbol) + r"\(", ir, re.M):
            additions.append(decl.split(" #")[0])
    for kind, suffix in [("f16","16_row_col_f32_f16_f16_f32"),
                         ("bf16","16_row_col_f32_bf16_bf16_f32"),
                         ("s8","32_row_col_s32_s8_s8_s32")]:
        name = "__zluda_ptx_impl_mma_sync_aligned_m16n8k" + suffix
        body = re.search(r"^define hidden [^\n]+@rcd_" + kind + r"\([^\n]*\{\n([\s\S]*?)^}", helper, re.M)
        if not body:
            raise ValueError("missing native helper " + kind)
        ty = "<4 x i32>" if kind == "s8" else "<4 x float>"
        args = f"<4 x i32> %0, <2 x i32> %1, {ty} %2"
        signature = f"define linkonce_odr {ty} @{name}("
        if ir.count(signature) != 1:
            raise ValueError("unexpected ZLUDA ABI " + name)
        ir = ir.replace(signature, f"define internal {ty} @rcd_original_{kind}(")
        additions.append(f"""define internal {ty} @rcd_{kind}({args}) alwaysinline convergent {{
{body[1]}}}
{signature}{args}) alwaysinline convergent {{
  %isa = load i32, ptr addrspace(4) @__oclc_ISA_version, align 4
  %rdna4 = icmp eq i32 %isa, 12001
  br i1 %rdna4, label %native, label %other
native:
  %v = call {ty} @rcd_{kind}({args})
  ret {ty} %v
other:
  %w = call {ty} @rcd_original_{kind}({args})
  ret {ty} %w
}}""")
    for kind in ("f16", "bf16", "s8", "f16_lds", "f16_first", "f16_step", "f16_last", "bf16_step", "bf16_last"):
        elem = "i32" if kind == "s8" else "float"
        expr = r"^define hidden [^\n]+@rcd_pair_" + kind + r"\([^\n]*\{\n([\s\S]*?)^}"
        body = re.search(expr, helper, re.M)
        if not body:
            raise ValueError("missing fused " + kind)
        additions.append(f"define hidden <8 x {elem}> @rcd_pair_" + kind +
                         f"(<4 x i32> %0, <2 x i32> %1, <4 x {elem}> %2, "
                         f"<2 x i32> %3, <4 x {elem}> %4) alwaysinline convergent {{\n" +
                         body[1] + "}")
        # Keep the 128-bit next-stage read and an independent matrix
        # operation together even when register allocation spills the tile.
        if kind in ("f16_lds","f16_first","f16_step","f16_last"):
            ty = "{ <8 x float>, <4 x i32> }"
            def packet(m):
                return ("  %packet = call { <4 x i32>, <8 x float> } asm sideeffect "
                        '"global_load_b128 $0, $2, off\\0A\\09v_wmma_f32_16x16x16_f16 $1, $3, $4, $5\\0A\\09s_wait_loadcnt 0", '
                        '"=&v,=v,v,v,v,v,~{memory}"(i64 %addr, ' + m[2] + ")\n" +
                        "  %payload = extractvalue { <4 x i32>, <8 x float> } %packet, 0\n" +
                        "  " + m[1] + " = extractvalue { <4 x i32>, <8 x float> } %packet, 1")
            code, n = re.subn(r"^  (%\d+) = .*?@llvm\.amdgcn\.wmma\.[^(]+\((.+)\)$",
                              packet, body[1], flags=re.M)
            if n != 1:
                raise ValueError("unexpected WMMA helper")
            code = re.sub(r"  ret <8 x float> (%\d+)", lambda m:
                f"  %x = insertvalue {ty} poison, <8 x float> {m[1]}, 0\n"
                f"  %y = insertvalue {ty} %x, <4 x i32> %payload, 1\n  ret {ty} %y", code)
            additions.append(f"define hidden {ty} @rcd_pair_{kind}_load("
                "<4 x i32> %0, <2 x i32> %1, <4 x float> %2, <2 x i32> %3, "
                "<4 x float> %4, i64 %addr) alwaysinline convergent {\n" + code + "}")
            # Fuse the whole group of independent pairs. Preserve the
            # existing input/output layout transforms around a single wait.
            parts = re.split(r"^  (%\d+) = .*?@llvm\.amdgcn\.wmma\.[^(]+\((.+)\)$",
                             body[1], flags=re.M)
            packet_type = "{ <4 x i32>, " + ", ".join(["<8 x float>"]*4) + " }"
            for tied in ([False, True] if kind == "f16_step" else [False]):
                # Only persistent F16 loops have exact half-valued C inputs.
                # Pin the packed values at each K16 boundary so early
                # widening cannot keep multiple FP32 tiles live at once.
                args, before, after, inputs = ["i64 %addr"], [], [], ["i64 %addr"]
                ops = ["global_load_b128 $0, $5, off"]
                for k in range(4):
                    def rename(text):
                        return re.sub(r"%(\d+)", rf"%g{k}_\1", text)
                    args.extend(f"{t} %g{k}_{j}" for j,t in enumerate(
                        ("<4 x i32>", "<2 x i32>", "<4 x float>", "<2 x i32>", "<4 x float>")))
                    before.append(rename(parts[0]))
                    if tied:
                        ab, c = rename(parts[2]).rsplit(", ", 1)
                        before.extend([
                            f"  %in{k} = fptrunc {c} to <8 x half>",
                            f'  %pin{k} = call <8 x half> asm sideeffect "", "=v,0,~{{memory}}"(<8 x half> %in{k})',
                            f"  %wide{k} = fpext <8 x half> %pin{k} to <8 x float>"])
                        inputs.append(f"{ab}, <8 x float> %wide{k}")
                    else:
                        inputs.append(rename(parts[2]))
                    ops.append(f"v_wmma_f32_16x16x16_f16 ${k+1}, ${6+3*k}, ${7+3*k}, ${8+3*k}")
                    after.append(f"  {rename(parts[1])} = extractvalue {packet_type} %packet, {k+1}")
                    post, output = rename(parts[3]).split("  ret <8 x float> ")
                    after.append(post)
                    if tied:
                        after.extend([
                            f"  %out{k} = fptrunc <8 x float> {output.strip()} to <8 x half>",
                            f'  %pout{k} = call <8 x half> asm sideeffect "", "=v,0,~{{memory}}"(<8 x half> %out{k})',
                            f"  %rounded{k} = fpext <8 x half> %pout{k} to <8 x float>"])
                        output = f"%rounded{k}"
                    prev = "%packet" if not k else f"%res{k-1}"
                    after.append(f"  %res{k} = insertvalue {packet_type} {prev}, <8 x float> {output.strip()}, {k+1}")
                ops.append("s_wait_loadcnt 0")
                # WMMA may overwrite C. Tie each result to its own C tuple.
                constraints = ",".join(["=&v"]*5 + ["v"] +
                    [x for i in range(1,5) for x in ("v", "v", str(i))] + ["~{memory}"])
                if not tied:
                    constraints = ",".join(["=&v"]*5 + ["v"]*13 + ["~{memory}"])
                suffix = "_tied" if tied else "_group"
                additions.append(f"define hidden {packet_type} @rcd_pair_{kind}{suffix}(" +
                    ", ".join(args) + ") alwaysinline convergent {\n" + "\n".join(before) +
                    f'  %packet = call {packet_type} asm sideeffect "' + "\\0A\\09".join(ops) +
                    f'", "{constraints}"(' + ", ".join(inputs) + ")\n" + "\n".join(after) +
                    f"\n  ret {packet_type} %res3\n" + "}")
    return ir + "\n" + "\n".join(additions) + "\n"

if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tools", type=Path)
    parser.add_argument("--unfused", action="store_true")
    args = parser.parse_args()
    root, tools = args.root, args.tools
    compiler = root/"llvm_zluda/src/compile.rs"
    original = compiler.read_text()
    marker = "    let pb_options = PassBuilderOptions::new();"
    if original.count(marker + "\n") != 1 or "// RCD pair pass" in original:
        raise ValueError("expected clean caa2cea compilation pipeline")
    helper = run(tools/"clang++", "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx1201",
                 "-nogpulib", "-ffreestanding", "-std=c++20", "-O3", "-S", "-emit-llvm",
                 Path(__file__).with_name("gfx12.cpp"), "-o", "-").decode()
    results = {}
    for suffix in ("", "_constrained"):
        path = root/"ptx/lib"/f"zluda_ptx_impl{suffix}.bc"
        ir = run(tools/"llvm-dis", path, "-o", "-").decode()
        results[path] = run(tools/"llvm-as", "-", "-o", "-", data=extend(ir,helper).encode())
    for path, content in results.items():
        path.write_bytes(content)

    if args.unfused:
        sys.exit(0)
    hook = """    // RCD fusion
    if gcn_arch == "gfx1201" {
        unsafe {
            let err = LLVMRunPasses(linked.get(), c"function(sroa,early-cse)".as_ptr(),
                target_machine.get(), pb_options.get());
            if !err.is_null() {
                llvm_sys::error::LLVMConsumeError(err);
                return Err("WMMA preparation failed".into());
            }
            pair_mma(linked.get())?;
        }
        linked.verify()?;
    }
    // RCD end
"""
    original = original.replace("LLVMInitializeAMDGPUAsmPrinter()",
        "llvm_sys::target::LLVMInitializeAMDGPUAsmParser(); LLVMInitializeAMDGPUAsmPrinter()")
    compiler.write_text(original.replace(marker+"\n", marker+"\n"+hook) +
                        "// RCD pair pass\n" + Path(__file__).with_name("pair.rs").read_text())

    driver = root/"zluda/src/lib.rs"
    capability = """
// Allow the isolated test bridge to distinguish this ABI from earlier builds.
#[no_mangle]
pub extern "C" fn rcd_gfx12_sw128_v4() -> u32 { 1 }
#[no_mangle]
pub extern "C" fn rcd_gfx12_chain_v1() -> u32 { 1 }
"""
    if "fn rcd_gfx12_chain_v1()" not in driver.read_text():
        driver.write_text(driver.read_text() + capability)
