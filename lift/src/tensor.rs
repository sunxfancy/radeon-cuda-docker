// SPDX-License-Identifier: MPL-2.0
//! SM80 integer indexing kernels using by-value tensor descriptors.
//! Decode instructions from their words, without inspecting the kernel name.
use std::fmt::Write;

pub(super) fn lower(
    name: &str,
    code: &[u8],
    widths: &[u16],
    constants: &[u8],
    assert_pc: u64,
) -> Result<String, String> {
    if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        || !matches!(
            widths,
            [216, 216, 216, 4, 4, 4, 4, 8] | [216, 216, 216, 4, 4, 4, 8]
        )
    {
        return Err("unsupported descriptor layout".into());
    }
    let mut offset = 0;
    let mut slots = Vec::new();
    let mut args = Vec::new();
    for (i, &w) in widths.iter().enumerate() {
        let align = if w == 4 { 4 } else { 8 };
        offset = (offset + align - 1) & !(align - 1);
        args.push(format!(".param .align {align} .b8 arg{i}[{w}]"));
        slots.push((offset, offset + w as usize, i));
        offset += w as usize;
    }
    let mut out=format!(".version 7.1\n.target sm_80\n.address_size 64\n.visible .entry {name}({})\n{{\n.reg .b32 %r<256>;\n.reg .b32 %u<64>;\n.reg .pred %p<8>;\n.reg .b32 %x;\n.reg .b32 %y;\n.reg .b64 %addr;\n.reg .b32 %buf;\n.local .align 16 .b8 params[{offset}];\nmov.u32 %buf, params;\n",args.join(", "));
    for &(start, end, i) in &slots {
        for j in (start..end).step_by(4) {
            writeln!(
                out,
                "ld.param.u32 %x, [arg{i}+{}];\nst.local.u32 [%buf+{j}], %x;",
                j - start
            )
            .unwrap()
        }
    }
    let r = |v: u8| {
        if v == 255 {
            "0".to_owned()
        } else {
            format!("%r{v}")
        }
    };
    let mut descriptor = None;
    let mut exited = false;
    let mut saw_assert = false;
    let mut joins = [None; 8];
    for (index, word) in code.chunks_exact(16).enumerate() {
        let pc = index * 16;
        let lo = u64::from_le_bytes(word[..8].try_into().unwrap());
        let h = u64::from_le_bytes(word[8..].try_into().unwrap()) & !(0x1fffffu64 << 41);
        let op = lo & 4095;
        let (d, a, b, c) = (
            (lo >> 16) as u8,
            (lo >> 24) as u8,
            (lo >> 32) as u8,
            h as u8,
        );
        let imm = (lo >> 32) as u32;
        let p = (lo >> 12) & 15;
        let pred = (h >> 17) & 7;
        let g = match p {
            7 => String::new(),
            0..=6 => format!("@%p{p} "),
            8..=14 => format!("@!%p{} ", p - 8),
            _ => return Err("invalid guard".into()),
        };
        let err = || format!("unsupported descriptor instruction at {pc:#x}: {lo:016x} {h:010x}");
        let param = |n: usize| -> Result<String, String> {
            if imm & 255 != 0 {
                return Err(err());
            }
            let addr = (((imm & 0x7fffffff) >> 6) as usize)
                .checked_sub(352)
                .ok_or_else(err)?;
            for &(start, end, i) in &slots {
                if addr >= start && addr + n <= end {
                    return Ok(format!("[arg{i}+{}]", addr - start));
                }
            }
            Err(err())
        };
        writeln!(out, "L{pc}:").unwrap();
        let mut emit = |s: String| writeln!(out, "{g}{s};").unwrap();
        match (op, h) {
            (0x624, 0x78e00ff) if lo == 0xa00ff017624 => (),
            (0x919, 0x2100 | 0x2500) if imm == 0 => emit(format!(
                "mov.u32 %r{d}, %{}.x",
                if h == 0x2100 { "tid" } else { "ctaid" }
            )),
            (0xa02, 0xf00) if imm == 0x300 => emit(format!("mov.u32 %r{d}, %nctaid.x")),
            (0xa24, _) if h >> 8 == 0x78e02 => {
                if imm == 0 {
                    emit("mov.u32 %x, %ntid.x".into())
                } else {
                    emit(format!("ld.param.u32 %x, {}", param(4)?))
                }
                emit(format!("mad.lo.u32 %r{d}, {}, %x, {}", r(a), r(c)))
            }
            (0x882, 0) if d < 64 => emit(format!("mov.u32 %u{d}, {imm}")),
            (0xab9, 0x800) if imm >> 22 == 2 && d < 64 => {
                let off = ((imm & 0x3fffff) >> 6) as usize;
                let v = u32::from_le_bytes(
                    constants
                        .get(off..off + 4)
                        .ok_or_else(err)?
                        .try_into()
                        .unwrap(),
                );
                emit(format!("mov.u32 %u{d}, {v}"))
            }
            (0xab9, 0xa00) if imm == 0x4600 => descriptor = Some(d),
            (0xab9, 0xa00) if imm == 0xfa00 && d < 63 => {
                emit(format!("ld.param.u32 %u{d}, [arg3]"));
                emit(format!("ld.param.u32 %u{}, [arg4]", d + 1))
            }
            (0xab9, 0xa00) if d < 63 => {
                emit(format!("ld.param.u64 %addr, {}", param(8)?));
                emit(format!("mov.b64 {{%u{d}, %u{}}}, %addr", d + 1))
            }
            (0x2a4, _) if h >> 8 == 0xf8e02 && imm < 64 && a < 64 && c < 64 && d < 64 => {
                emit(format!("mad.lo.u32 %u{d}, %u{a}, %u{b}, %u{c}"))
            }
            (0xabb, 0x8000800) if imm == 0x5800 && a < 64 && d < 64 => {
                emit(format!("add.u32 %x, %buf, %u{a}"));
                emit(format!("ld.local.u32 %u{d}, [%x]"))
            }
            (0xb06, 0x209000) => {
                emit(format!("ld.param.u32 %x, {}", param(4)?));
                emit(format!("cvt.rp.f32.u32 %r{d}, %x"))
            }
            (0x308, 0x1000) if imm < 255 => emit(format!("rcp.approx.ftz.f32 %r{d}, %r{b}")),
            (0x305, 0x21f000) if imm < 255 => emit(format!("cvt.rzi.ftz.u32.f32 %r{d}, %r{b}")),
            (0x810, 0x7ffe0ff) => emit(format!("add.u32 %r{d}, {}, {imm}", r(a))),
            (0x435, 0x1ff) if a == 255 && matches!(imm, 0 | 4 | 8) => {
                emit(format!("mov.u32 %r{d}, {imm}"))
            }
            (0x224, _) if a == 255 && imm == 255 && h >> 8 == 0x78e0a => {
                emit(format!("neg.s32 %r{d}, {}", r(c)))
            }
            (0x224, 0x78e00ff) if a == 255 && imm == 255 => emit(format!("mov.u32 %r{d}, 0")),
            (0x424, 0x78e00ff) if a == 255 => emit(format!("mov.u32 %r{d}, {imm}")),
            (0x227, _) if h >> 8 == 0x78e00 && imm <= 255 => {
                // SASS IMAD.HI consumes a 64-bit addend pair before selecting the high half.
                if c == 255 {
                    emit(format!("mul.hi.u32 %r{d}, {}, {}", r(a), r(b)))
                } else if c < 254 {
                    emit(format!("mov.b64 %addr, {{%r{c}, %r{}}}", c + 1));
                    emit(format!("mad.wide.u32 %addr, {}, {}, %addr", r(a), r(b)));
                    emit(format!("mov.b64 {{%x, %r{d}}}, %addr"))
                } else {
                    return Err(err());
                }
            }
            (0xa10, 0x7ffe0ff) if imm >> 31 == 1 => {
                emit(format!("ld.param.u32 %x, {}", param(4)?));
                emit(format!("sub.u32 %r{d}, {}, %x", r(a)))
            }
            (0xa12, 0x78e33ff) if a == 255 => {
                emit(format!("ld.param.u32 %x, {}", param(4)?));
                emit(format!("not.b32 %r{d}, %x"))
            }
            (0x625, _) if h >> 8 == 0x78e00 && d < 254 => {
                emit(format!("ld.param.u64 %addr, {}", param(8)?));
                emit(format!("mad.wide.u32 %addr, {}, {}, %addr", r(a), r(c)));
                emit(format!("mov.b64 {{%r{d}, %r{}}}, %addr", d + 1))
            }
            (0x981, 0xc1e1900) if descriptor == Some(b) && imm < 64 && a < 254 => {
                emit(format!("mov.b64 %addr, {{%r{a}, %r{}}}", a + 1));
                emit(format!("ld.global.u32 %r{d}, [%addr]"))
            }
            (0x986, _) if h >> 8 == 0xc1019 && descriptor == Some(c) && imm < 255 && a < 254 => {
                emit(format!("mov.b64 %addr, {{%r{a}, %r{}}}", a + 1));
                emit(format!("st.global.u32 [%addr], %r{b}"))
            }
            (0xa0c, _) if matches!(h & !0xe0000, 0x3f06070 | 0x3f05070 | 0x3f05270) => {
                emit(format!("ld.param.u32 %x, {}", param(4)?));
                let cmp = if h & 0xf000 == 0x6000 { "ge" } else { "ne" };
                emit(format!("setp.{cmp}.u32 %p{pred}, {}, %x", r(a)))
            }
            (0xa0c, 0x3f06300) if a == 255 => {
                emit(format!("ld.param.u32 %x, {}", param(4)?));
                emit("selp.u32 %y, 1, 0, %p0".into());
                emit("setp.eq.s32 %p0, %x, 0".into());
                emit("setp.ne.and.u32 %p0, %y, 0, %p0".into());
                emit("setp.lt.or.s32 %p0, %x, 0, %p0".into())
            }
            (0x945, 0x3800000) if d < 8 && imm % 16 == 0 => {
                joins[d as usize] = Some(pc + imm as usize)
            }
            (0x941, 0x3800000) if d < 8 && joins[d as usize].take() == Some(pc) => (),
            (0x947, _) if h == 0x3800000 + if imm >> 31 == 1 { 0x3ffff } else { 0 } => {
                let dst = pc as i64 + 16 + imm as i32 as i64;
                if dst < 0 || dst as usize >= code.len() || dst % 16 != 0 {
                    return Err(err());
                }
                if dst == pc as i64 && !exited {
                    return Err(err());
                }
                if dst != pc as i64 {
                    emit(format!("bra L{dst}"))
                }
            }
            (0x943, 0x3c00000) if pc as u64 == assert_pc => {
                saw_assert = true;
                emit("trap".into())
            }
            (0x802, 0xf00) => emit(format!("mov.u32 %r{d}, {imm}")),
            (0xc02, 0x8000f00) | (0xe24, 0xf8e00ff) if imm < 64 => {
                emit(format!("mov.u32 %r{d}, %u{b}"))
            }
            (0x210, 0x7ffe0ff) if a == 255 && imm >> 31 == 1 => {
                emit(format!("neg.s32 %r{d}, {}", r(b)))
            }
            (0x210, 0x7ffe1ff) if imm == 255 => emit(format!("neg.s32 %r{d}, {}", r(a))),
            (0x210, 0x7ffe0ff) if imm <= 255 => emit(format!("add.u32 %r{d}, {}, {}", r(a), r(b))),
            (0x824, _) if imm == 1 && h >> 8 == 0x78e02 => {
                emit(format!("add.u32 %r{d}, {}, {}", r(a), r(c)))
            }
            (0x202, 0xf00) if imm <= 255 => emit(format!("mov.u32 %r{d}, {}", r(b))),
            (0xc24, _) if h >> 8 == 0xf8e02 && imm < 64 => {
                emit(format!("mad.lo.u32 %r{d}, {}, %u{b}, {}", r(a), r(c)))
            }
            (0x207, 0x4800000 | 0x4000000) if imm <= 255 => emit(format!(
                "selp.u32 %r{d}, {}, {}, %p{}",
                r(b),
                r(a),
                (h >> 23) & 7
            )),
            (0x94d, 0x3800000) => {
                exited |= p == 7;
                emit("ret".into())
            }
            (0x918, 0) => (),
            _ => return Err(err()),
        }
    }
    if !saw_assert || !exited {
        return Err("missing assert or exit".into());
    }
    if joins.iter().any(Option::is_some) {
        return Err("unmatched join".into());
    }
    out.push_str("}\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(pc: u64) -> Result<String, String> {
        let words: [(u64, u64); 4] = [
            (0x0000000503107227, 0x078e0002),
            (0x0000001110107227, 0x078e00ff),
            (0x7943, 0x03c00000),
            (0x794d, 0x03800000),
        ];
        let mut bytes = Vec::new();
        for (lo, hi) in words {
            bytes.extend(lo.to_le_bytes());
            bytes.extend(hi.to_le_bytes())
        }
        lower("test", &bytes, &[216, 216, 216, 4, 4, 4, 8], &[], pc)
    }

    #[test]
    fn high_product_uses_both_addend_registers() {
        let ptx = sample(32).unwrap();
        assert!(ptx.contains("mov.b64 %addr, {%r2, %r3};"));
        assert!(ptx.contains("mad.wide.u32 %addr, %r3, %r5, %addr;"));
        assert!(ptx.contains("mov.b64 {%x, %r16}, %addr;"));
        assert!(ptx.contains("mul.hi.u32 %r16, %r16, %r17;"));
    }

    #[test]
    fn do_not_treat_unknown_calls_as_assertions() {
        assert!(sample(0).is_err());
    }
}
