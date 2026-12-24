// SPDX-License-Identifier: MPL-2.0
//! Lane-local register lowering for a count, a scalar and a pointer array.
//! Keep address pairs in the same 32-bit register file as the SASS input.
use super::{
    alu::{self, Extra::*, Inst},
    Op,
};
use std::fmt::Write;

pub(super) fn lower(name: &str, ops: &[Op], widths: &[u16]) -> Result<String, String> {
    if widths != [4, 4, 24] {
        return Err(format!("unsupported vector parameters {widths:?}"));
    }
    let mut text=format!(".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry {name}(.param .u32 count, .param .f32 scalar, .param .align 8 .b8 ptrs[24])\n{{\n.reg .b32 %r<256>;\n.reg .pred %p<7>;\n.reg .b64 %addr;\n.reg .b32 %tmp;\n.reg .b32 %factor;\n.reg .b32 %size;\nld.param.u32 %size, [count];\nld.param.f32 %factor, [scalar];\n");
    let mut labels = std::collections::BTreeSet::new();
    let mut sync = None;
    let mut end = None;
    for (i, &op) in ops.iter().enumerate() {
        match op {
            Op::Extra(Inst(7, Join(k))) if sync.is_none() && k > 0 && k % 16 == 0 => {
                sync = Some(i + (k / 16) as usize)
            }
            Op::Extra(Inst(7, Sync)) if sync == Some(i) => sync = None,
            Op::Extra(Inst(_, Branch(k))) if k >= 0 && k % 16 == 0 => {
                let target = i + 1 + (k / 16) as usize;
                if target >= ops.len() || sync.is_some_and(|s| target > s) {
                    return Err("invalid forward branch".into());
                }
                labels.insert(target);
            }
            Op::Exit => end = Some(i),
            Op::Extra(Inst(_, Join(_) | Sync | Branch(_))) => {
                return Err("unsupported vector control flow".into())
            }
            _ => (),
        }
    }
    if sync.is_some() || !end.is_some_and(|e| labels.iter().all(|&t| t <= e)) {
        return Err("incomplete vector control flow".into());
    }
    let mut descriptor = false;
    for (i, &op) in ops.iter().enumerate() {
        if labels.contains(&i) {
            writeln!(text, "L{}:", i * 16).unwrap()
        }
        let unsupported = || format!("unsupported vector instruction at {:#x}: {op}", i * 16);
        match op {
            Op::Stack | Op::StackMov | Op::Nop => (),
            Op::Spin if Some(i) > end => (),
            Op::Descriptor => descriptor = true,
            Op::Special(d, n) => {
                writeln!(text, "mov.u32 %r{d}, %{};", n.to_ascii_lowercase()).unwrap()
            }
            Op::Exit => text.push_str("ret;\n"),
            Op::Store(a, b) if descriptor => writeln!(
                text,
                "mov.b64 %addr, {{%r{a}, %r{}}};\nst.global.u32 [%addr], %r{b};",
                a + 1
            )
            .unwrap(),
            Op::Extra(ins @ Inst(p, x)) => {
                let guard = match p {
                    7 => String::new(),
                    0 | 1 => format!("@%p{p} "),
                    8 | 9 => format!("@!%p{} ", p - 8),
                    _ => return Err(unsupported()),
                };
                let mut line = |s: String| writeln!(text, "{guard}{s};").unwrap();
                match x {
                    Shift(d, a, k) => line(format!("shl.b32 %r{d}, %r{a}, {k}")),
                    Remaining(d, a) => line(format!("sub.u32 %r{d}, %size, %r{a}")),
                    CmpReg(a, b) => line(format!("setp.ge.s32 %p0, %r{a}, %r{b}")),
                    ZeroPair(d) if d < 254 => line(format!("mov.b64 {{%r{d}, %r{}}}, 0", d + 1)),
                    WideParam(d, a, b, off, signed) if d < 254 && matches!(off, 0 | 8 | 16) => {
                        let ty = if signed { "s32" } else { "u32" };
                        line(format!("ld.param.u64 %addr, [ptrs+{off}]"));
                        line(format!("mad.wide.{ty} %addr, %r{a}, %r{b}, %addr"));
                        line(format!("mov.b64 {{%r{d}, %r{}}}, %addr", d + 1));
                    }
                    WideOffset(d, a, k, b, signed) if d < 254 && b < 254 => {
                        let ty = if signed { "s32" } else { "u32" };
                        line(format!("mov.b64 %addr, {{%r{b}, %r{}}}", b + 1));
                        line(format!("mad.wide.{ty} %addr, %r{a}, {k}, %addr"));
                        line(format!("mov.b64 {{%r{d}, %r{}}}, %addr", d + 1));
                    }
                    VectorMem(a, b, store) if descriptor && a < 254 && b < 252 => {
                        line(format!("mov.b64 %addr, {{%r{a}, %r{}}}", a + 1));
                        let list = format!("{{%r{b}, %r{}, %r{}, %r{}}}", b + 1, b + 2, b + 3);
                        line(if store {
                            format!("st.global.v4.u32 [%addr], {list}")
                        } else {
                            format!("ld.global.v4.u32 {list}, [%addr]")
                        });
                    }
                    Load(d, a, k) if descriptor && a < 254 => {
                        line(format!("mov.b64 %addr, {{%r{a}, %r{}}}", a + 1));
                        line(format!("ld.global.u32 %r{d}, [%addr{k:+}]"))
                    }
                    FmaParam(d, a, b) => line(format!("fma.rn.f32 %r{d}, %r{a}, %factor, %r{b}")),
                    GuardExit
                    | Branch(_)
                    | Add3(..)
                    | Literal(..)
                    | Compare(_, _, "ge.u32")
                    | Imm(_, _, _, "add.u32") => writeln!(text, "{}", alu::emit(ins, i)).unwrap(),
                    Join(_) | Sync => (), // All accepted instructions are lane-local.
                    _ => return Err(unsupported()),
                }
            }
            _ => return Err(unsupported()),
        }
    }
    text.push_str("}\n");
    Ok(text)
}
