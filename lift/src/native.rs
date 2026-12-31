// SPDX-License-Identifier: MPL-2.0
//! Strict SM80 decoder. Match all operand/modifier bits except explicitly
//! extracted fields. Bits 105..125 encode scheduling and operand reuse.
#[path = "alu.rs"]
mod alu;
#[path = "tensor.rs"]
mod tensor;
#[path = "vector.rs"]
mod vector;
use object::{Object, ObjectSection, ObjectSymbol};
use std::fmt::{self, Write};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    Stack,
    StackMov,
    ParamWord(u8, u16),
    Descriptor,
    Special(u8, &'static str),
    Lea(u8, u8, bool, u8, u8),
    Extra(alu::Inst),
    Store(u8, u8),
    Exit,
    Spin,
    Nop,
}

fn decode(word: &[u8]) -> Option<Op> {
    let lo = u64::from_le_bytes(word.get(..8)?.try_into().ok()?);
    let hi = u64::from_le_bytes(word.get(8..)?.try_into().ok()?) & !(0x1fffff_u64 << 41);
    let dst = (lo >> 16) as u8;
    let src = (lo >> 24) as u8;
    let data = (lo >> 32) as u8;
    match (lo, hi) {
        (0xa0000017a02, 0xf00) => Some(Op::StackMov),
        (0xa00ff017624, 0x078e00ff) => Some(Op::Stack),
        // IMAD.MOV.U32 with RZ multiplicands and an aligned bank-0 argument.
        (_, 0x078e00ff) if lo & !0x003fff00_00ff0000 == 0xff007624 && dst != 255 => {
            let offset = ((lo >> 38) as u16).checked_sub(0x160)?;
            Some(Op::ParamWord(dst, offset))
        }
        (0x460000047ab9, 0xa00) => Some(Op::Descriptor),
        (0x794d, 0x3800000) => Some(Op::Exit),
        (0xfffffff000007947, 0x383ffff) => Some(Op::Spin),
        (0x7918, 0) => Some(Op::Nop),
        _ if lo & !0xff0000 == 0x7919 && dst != 255 => {
            let name = match hi {
                0x2100 => "TID.X",
                0x2200 => "TID.Y",
                0x2300 => "TID.Z",
                0x2500 => "CTAID.X",
                0x2600 => "CTAID.Y",
                0x2700 => "CTAID.Z",
                _ => return None,
            };
            Some(Op::Special(dst, name))
        }
        _ if lo & !0xffff0000 == 0x580000007a11
            && hi & !0x6f800 == 0x78000ff
            && dst != 255
            && src != 255 =>
        {
            Some(Op::Lea(
                dst,
                src,
                false,
                ((hi >> 11) & 31) as u8,
                ((hi >> 17) & 3) as u8,
            ))
        }
        _ if lo & !0xffff0000 == 0x590000007a11
            && hi & !0x180f800 == 0xf04ff
            && dst != 255
            && src != 255 =>
        {
            Some(Op::Lea(
                dst,
                src,
                true,
                ((hi >> 11) & 31) as u8,
                ((hi >> 23) & 3) as u8,
            ))
        }
        _ if lo & !0xffff000000 == 0x7986 && hi == 0xc101904 && src < 254 && data != 255 => {
            Some(Op::Store(src, data))
        }
        _ => alu::parse(lo, hi),
    }
}

impl fmt::Display for Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Op::Extra(inst) => write!(f, "{inst:?}"),
            Op::StackMov => write!(f, "MOV R1, c[0x0][0x28]"),
            Op::Stack => write!(f, "IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28]"),
            Op::ParamWord(d, off) => write!(
                f,
                "IMAD.MOV.U32 R{d}, RZ, RZ, c[0x0][{:#x}]",
                u32::from(off) + 0x160
            ),
            Op::Descriptor => write!(f, "ULDC.64 UR4, c[0x0][0x118]"),
            Op::Special(d, n) => write!(f, "S2R R{d}, SR_{n}"),
            Op::Lea(d, s, false, k, p) => write!(f, "LEA R{d}, P{p}, R{s}, c[0x0][0x160], {k:#x}"),
            Op::Lea(d, s, true, k, p) => {
                write!(f, "LEA.HI.X R{d}, R{s}, c[0x0][0x164], RZ, {k:#x}, P{p}")
            }
            Op::Store(a, v) => write!(f, "STG.E [R{a}.64], R{v}"),
            Op::Exit => write!(f, "EXIT"),
            Op::Spin => write!(f, "BRA -0x10"),
            Op::Nop => write!(f, "NOP"),
        }
    }
}

// CUDA EIATTR_PARAM_CBANK, CBANK_PARAM_SIZE and KPARAM_INFO.
fn check_params(mut info: &[u8]) -> Result<Vec<u16>, String> {
    let mut bank = None;
    let mut size = None;
    let mut args = Vec::new();
    while !info.is_empty() {
        let h = info.get(..4).ok_or("short .nv.info record")?;
        let n = match h[0] {
            1..=3 => 0,
            4 => u16::from_le_bytes([h[2], h[3]]) as usize,
            _ => return Err("unknown metadata format".into()),
        };
        let body = info.get(4..4 + n).ok_or("short .nv.info payload")?;
        let u16at = |s: &[u8], i| u16::from_le_bytes([s[i], s[i + 1]]);
        match h[1] {
            0x0a if n == 8 && bank.is_none() && u16at(body, 4) == 0x160 => {
                bank = Some(u16at(body, 6))
            }
            0x19 if h[0] == 3 && size.is_none() => size = Some(u16at(h, 2)),
            0x17 if n == 12 => args.push((u16at(body, 4), u16at(body, 6), u16at(body, 10) >> 2)),
            0x0a | 0x19 | 0x17 => return Err("malformed parameter records".into()),
            _ => (),
        }
        info = &info[4 + n..]
    }
    args.sort_unstable();
    let mut end = 0u16;
    let mut widths = Vec::new();
    for (index, (ordinal, off, width)) in args.into_iter().enumerate() {
        if ordinal as usize != index
            || !matches!(width, 4 | 8 | 24 | 216)
            || off
                != (end.checked_add(width.min(8) - 1).ok_or("offset overflow")?
                    & !(width.min(8) - 1))
            || off % width.min(8) != 0
        {
            return Err("unsupported parameter layout".into());
        }
        end = off.checked_add(width).ok_or("parameter overflow")?;
        widths.push(width)
    }
    if bank != Some(end) || size != bank || widths.is_empty() {
        return Err("missing or inconsistent parameter metadata".into());
    }
    Ok(widths)
}

fn lower(name: &str, ops: &[Op], shared: u64) -> Result<String, String> {
    lower_args(name, ops, shared, &[8])
}

fn lower_args(name: &str, ops: &[Op], shared: u64, widths: &[u16]) -> Result<String, String> {
    use alu::{Extra::*, Inst};
    if !name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
    {
        return Err("unsupported kernel name".into());
    }
    if widths.first() != Some(&8) && shared == 0 {
        return vector::lower(name, ops, widths);
    }
    if widths.first() != Some(&8) || widths.contains(&24) {
        return Err("unsupported parameter layout".into());
    }
    let mut offset = 0;
    let mut offsets = std::collections::BTreeMap::new();
    let args = widths
        .iter()
        .map(|w| {
            let at = offset;
            offset += *w;
            offsets.insert(at, *w);
            format!(".param .u{} arg{at}", w * 8)
        })
        .collect::<Vec<_>>()
        .join(", ");
    let mut out=format!(".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry {name}({args})\n{{\n.reg .b32 %r<256>;\n.reg .b32 %tmp;\n.reg .b32 %sa;\n.reg .b32 %sb;\n.reg .pred %p<7>;\n.reg .b64 %a<256>;\n.reg .b64 %base;\n");
    if shared > 0 {
        if shared > 163840 {
            return Err("invalid shared allocation".into());
        }
        writeln!(
            out,
            ".shared .align 4 .b8 scratch[{shared}];\nmov.u32 %sb, scratch;"
        )
        .unwrap();
    }
    out.push_str("ld.param.u64 %base, [arg0];\n");
    let mut values = [false; 256];
    values[255] = true;
    let mut addresses = [false; 256];
    let mut halves = [None; 7];
    let mut pending = [None; 7];
    let mut predicates = [false; 7];
    let mut guarded = [None; 256];
    let mut descriptor = false;
    let mut labels = std::collections::BTreeSet::new();
    let mut join = None;
    for (i, &op) in ops.iter().enumerate() {
        match op {
            Op::Extra(Inst(7, Join(k))) if join.is_none() && k > 0 && k % 16 == 0 => {
                let end = i + 1 + (k / 16) as usize;
                if ops.get(end - 1) != Some(&Op::Extra(Inst(7, Sync))) {
                    return Err("missing BSYNC".into());
                }
                join = Some((i, end))
            }
            Op::Extra(Inst(7, Sync)) if join.is_some_and(|(_, end)| end == i + 1) => join = None,
            Op::Extra(Inst(p, Branch(k))) if p != 7 && k % 16 == 0 => {
                let dest = (i as i64 + 1 + i64::from(k) / 16) as usize;
                if !join.is_some_and(|(start, end)| dest > start && dest < end) {
                    return Err("branch outside join".into());
                }
                labels.insert(dest);
            }
            Op::Extra(Inst(_, Join(_) | Sync | Branch(_))) => {
                return Err("unsupported control flow".into())
            }
            Op::Extra(Inst(_, Barrier | SharedStore(..) | SharedLoad(..)))
                if join.is_some() || shared == 0 =>
            {
                return Err("unsupported shared access".into())
            }
            _ => (),
        }
    }
    let mut scaled = [None; 256];
    for (i, &op) in ops.iter().enumerate() {
        if labels.contains(&i) {
            writeln!(out, "L{}:", i * 16).unwrap()
        }
        let mut written = None;
        let mut guard = 7;
        let mut scale = None;
        let mut read_pred = None;
        let err = || {
            format!(
                "unsupported flow or undefined operand at {:#x}: {op}",
                i * 16
            )
        };
        let op = match op {
            Op::Extra(Inst(7, AddrLow(d, a, 0, 0))) if matches!(ops.get(i+1),Some(Op::Lea(hi,_,true,_,0)) if d.checked_add(1)==Some(*hi)) => {
                Op::Extra(Inst(7, Base(d, a)))
            }
            _ => op,
        };
        match op {
            Op::Stack | Op::StackMov => written = Some((1, 1, false)),
            Op::ParamWord(d, off) if offsets.get(&off) == Some(&4) => {
                writeln!(out, "ld.param.u32 %r{d}, [arg{off}];").unwrap();
                written = Some((d, 1, true));
            }
            Op::Descriptor => descriptor = true,
            Op::Special(d, n) => {
                writeln!(out, "mov.u32 %r{d}, %{};", n.to_ascii_lowercase()).unwrap();
                written = Some((d, 1, true));
            }
            Op::Lea(d, s, false, k, p)
                if d < 254
                    && d != s
                    && values[s as usize]
                    && pending[p as usize].is_none()
                    && halves[p as usize].is_none() =>
            {
                pending[p as usize] = Some((d, s, k));
                predicates[p as usize] = false;
                written = Some((d, 1, false));
            }
            Op::Lea(d, s, true, k, p)
                if d > 0 && pending[p as usize].take() == Some((d - 1, s, k)) =>
            {
                let lo = d - 1;
                writeln!(out, "mad.wide.u32 %a{lo}, %r{s}, {}, %base;", 1u32 << k).unwrap();
                written = Some((lo, 2, false));
            }
            Op::Store(a, v) if descriptor && addresses[a as usize] && values[v as usize] => {
                writeln!(out, "st.global.u32 [%a{a}], %r{v};").unwrap();
            }
            Op::Extra(inst @ Inst(p, x)) => {
                guard = p;
                if p != 7 && !predicates[(p & 7) as usize] {
                    return Err(err());
                }
                let ok = |a: u8| values[a as usize];
                let dst = match x {
                    Load(d, a, _) if descriptor && addresses[a as usize] => Some(d),
                    ParamCmp(a, off) if p == 7 && ok(a) && offsets.get(&off) == Some(&4) => {
                        read_pred = Some(0);
                        None
                    }
                    GuardExit if p != 7 && shared == 0 => None,
                    MulHi(d, a, _) if ok(a) => Some(d),
                    AddrLow(d, a, k, off)
                        if p == 7
                            && ok(a)
                            && d < 254
                            && pending[k as usize].is_none()
                            && halves[k as usize].is_none()
                            && offsets.get(&off) == Some(&8) =>
                    {
                        halves[k as usize] = Some((d, off));
                        predicates[k as usize] = false;
                        written = Some((d, 1, false));
                        None
                    }
                    AddrHigh(d, a, k, off)
                        if d > 0
                            && p == 7
                            && ok(a)
                            && halves[k as usize].take() == Some((d - 1, off)) =>
                    {
                        written = Some((d - 1, 2, false));
                        None
                    }
                    Wide(d, a, b) if d < 254 && p == 7 && ok(a) && ok(b) => {
                        written = Some((d, 2, false));
                        None
                    }
                    Iadd(d, a, b) if ok(a) && ok(b) => Some(d),
                    Mad(d, a, b, c) | Add3(d, a, b, c) if ok(a) && ok(b) && ok(c) => Some(d),
                    Imm(d, a, b, "sub.u32") if ok(a) && ok(b as u8) => Some(d),
                    Imm(_, _, _, "sub.u32") => return Err(err()),
                    Imm(d, a, b, kind) if ok(a) => {
                        if kind == "mul.lo.u32" && b.is_power_of_two() && p == 7 {
                            scale = Some((a, b.trailing_zeros() as u8))
                        }
                        Some(d)
                    }
                    Literal(d, _) => Some(d),
                    Pack(d, a, b) if ok(a) && ok(b) && p == 7 => Some(d),
                    Half(d, a, _) | Bfloat(d, a, _) if ok(a) && p == 7 => Some(d),
                    Or(d, a, b) if ok(a) && ok(b) => Some(d),
                    Convert(d, a) if ok(a) => Some(d),
                    Fma(d, a, b, _) if ok(a) && ok(b) => Some(d),
                    NotEqual(dst, a, _) if ok(a) && p == 7 => {
                        read_pred = Some(dst as usize);
                        None
                    }
                    Compare(a, _, kind)
                        if ok(a) && p == 7 && (kind != "ge.or.s32" || predicates[0]) =>
                    {
                        read_pred = Some(usize::from(kind == "gt.s32"));
                        None
                    }
                    Pred(_) if p == 7 || predicates[0] => {
                        read_pred = Some(0);
                        None
                    }
                    Branch(_) | Join(_) | Sync
                        if halves.iter().all(Option::is_none)
                            && pending.iter().all(Option::is_none) =>
                    {
                        None
                    }
                    Barrier if p == 7 => None,
                    SharedStore(a, b) if p == 7 && ok(a) && ok(b) => None,
                    SharedLoad(d, a) if p == 7 && ok(a) => Some(d),
                    Base(d, a)
                        if p == 7 && halves[0].is_none() && pending[0].is_none() && d < 254 =>
                    {
                        let (s, k) = scaled[a as usize].ok_or_else(err)?;
                        if s == d {
                            return Err(err());
                        }
                        pending[0] = Some((d, s, k));
                        predicates[0] = false;
                        written = Some((d, 1, false));
                        None
                    }
                    _ => return Err(err()),
                };
                if let Some(d) = dst {
                    if d == 255 {
                        return Err(err());
                    }
                    written = Some((d, 1, true))
                }
                writeln!(out, "{}", alu::emit(inst, i)).unwrap();
            }
            Op::Nop => (),
            Op::Exit
                if halves.iter().all(Option::is_none)
                    && pending.iter().all(Option::is_none)
                    && ops[i + 1..].iter().all(|o| matches!(o, Op::Spin | Op::Nop)) =>
            {
                out.push_str("ret;\n}\n");
                return Ok(out);
            }
            _ => return Err(err()),
        }
        if let Some(p) = read_pred {
            if pending[p].is_some() || halves[p].is_some() {
                return Err(err());
            }
            predicates[p] = true;
            for g in &mut guarded {
                if g.is_some_and(|v: u8| v & 7 == p as u8) {
                    *g = None
                }
            }
        }
        if let Some((d, width, value)) = written {
            let d = d as usize;
            for &(lo, _) in halves.iter().flatten() {
                if (d..d + width).contains(&(lo as usize)) && value {
                    return Err(err());
                }
            }
            for &(lo, s, _) in pending.iter().flatten() {
                if (d..d + width).contains(&(s as usize))
                    || ((d..d + width).contains(&(lo as usize)) && value)
                {
                    return Err(err());
                }
            }
            for item in &mut scaled {
                if item.is_some_and(|(s, _)| (d..d + width).contains(&(s as usize))) {
                    *item = None
                }
            }
            scaled[d..d + width].fill(None);
            if scale.is_some_and(|(s, _)| s as usize != d) {
                scaled[d] = scale
            }
            if guard == 7 {
                values[d..d + width].fill(value);
                guarded[d..d + width].fill(None)
            } else if !values[d] {
                values[d] = guarded[d] == Some(guard ^ 8);
                guarded[d] = Some(guard)
            }
            addresses[d.saturating_sub(1)..d + width].fill(false);
            if width == 2 {
                addresses[d] = true
            }
        }
    }
    Err("missing EXIT".into())
}

fn translate(bytes: &[u8], ptx: bool) -> Result<String, String> {
    selected(bytes, ptx, None)
}
fn selected(bytes: &[u8], ptx: bool, kernel: Option<&str>) -> Result<String, String> {
    if bytes.get(..6) != Some(b"\x7fELF\x02\x01")
        || bytes.get(16..20) != Some(&[2, 0, 190, 0])
        || !is_sm80(bytes)
    {
        return Err("expected little-endian SM80 CUDA ELF64 executable".into());
    }
    let elf = object::File::parse(bytes).map_err(|e| e.to_string())?;
    let mut out = String::new();
    for section in elf.sections() {
        let full = section.name().map_err(|e| e.to_string())?;
        let Some(name) = full.strip_prefix(".text.") else {
            continue;
        };

        if kernel.is_some_and(|k| k != name) {
            continue;
        }
        let code = section.data().map_err(|e| e.to_string())?;
        if code.is_empty() || code.len() % 16 != 0 {
            return Err("invalid SM80 code size".into());
        }
        if ptx && kernel.is_some() {
            use object::ObjectSymbol;
            let info = elf
                .section_by_name(&format!(".nv.info.{name}"))
                .ok_or("missing kernel info")?;
            let widths = check_params(info.data().map_err(|e| e.to_string())?)?;
            if widths.starts_with(&[216, 216, 216]) {
                let constants = elf
                    .section_by_name(&format!(".nv.constant2.{name}"))
                    .ok_or("missing constant bank")?
                    .data()
                    .map_err(|e| e.to_string())?;
                let rel = elf
                    .section_by_name(&format!(".rel.text.{name}"))
                    .ok_or("missing relocations")?
                    .data()
                    .map_err(|e| e.to_string())?;
                let mut assertion = None;
                for record in rel.chunks_exact(16) {
                    let kind = u32::from_le_bytes(record[8..12].try_into().unwrap());
                    if kind == 58 {
                        let index = u32::from_le_bytes(record[12..].try_into().unwrap());
                        let symbol = elf
                            .symbol_by_index(object::SymbolIndex(index as usize))
                            .map_err(|e| e.to_string())?;
                        let dest = symbol.name().map_err(|e| e.to_string())?;
                        if dest != "__assertfail" {
                            return Err(format!("unknown call {dest}"));
                        }
                        assertion = Some(u64::from_le_bytes(record[..8].try_into().unwrap()));
                    }
                }
                return tensor::lower(
                    name,
                    code,
                    &widths,
                    constants,
                    assertion.ok_or("missing assertion relocation")?,
                );
            }
        }
        let mut ops = Vec::new();
        if !ptx {
            writeln!(out, "Function : {name}").unwrap()
        }
        for (i, word) in code.chunks_exact(16).enumerate() {
            let pc = i * 16;
            let op = decode(word)
                .ok_or_else(|| format!("{name}+{pc:#x}: unsupported encoding {word:02x?}"))?;
            if ptx {
                ops.push(op)
            } else {
                write!(out, "/*{pc:04x}*/ ").unwrap();
                if let Op::Extra(inst) = op {
                    writeln!(out, "{};", alu::sass(inst, pc)).unwrap()
                } else if op == Op::Spin {
                    writeln!(out, "BRA {pc:#x};").unwrap()
                } else {
                    writeln!(out, "{op};").unwrap()
                }
            }
        }
        if ptx {
            let meta = elf
                .section_by_name(&format!(".nv.info.{name}"))
                .ok_or("missing .nv.info")?;
            let widths = check_params(meta.data().map_err(|e| e.to_string())?)?;
            let entry = lower_args(
                name,
                &ops,
                elf.section_by_name(&format!(".nv.shared.{name}"))
                    .map_or(0, |s| s.size()),
                &widths,
            )?;
            if out.is_empty() {
                out = entry
            } else {
                let start = entry.find(".visible .entry").ok_or("missing PTX entry")?;
                out.push_str(&entry[start..]);
            }
        }
    }
    if out.is_empty() {
        return Err("missing kernel".into());
    }
    Ok(out)
}

#[path = "banks.rs"]
mod banks;
#[path = "listing.rs"]
mod listing;
fn extended(bytes: &[u8], path: &std::ffi::OsStr, name: &str) -> Result<String, String> {
    let dump = disassemble(path, Some(name))?;
    lower_listing(bytes, name, &dump)
}

fn lower_listing(bytes: &[u8], name: &str, text: &str) -> Result<String, String> {
    let elf = object::File::parse(bytes).map_err(|e| e.to_string())?;
    // Only the disassembler-backed path can interpret SM86 instructions.
    if !matches!(sm_version(bytes), Some(80 | 86 | 90)) || bytes.get(16..20) != Some(&[2, 0, 190, 0]) {
        return Err("expected SM80, SM86 or SM90 cubin".into());
    }
    let section = |prefix: &str| elf.section_by_name(&format!("{prefix}.{name}"));
    let data = |prefix: &str| {
        section(prefix)
            .ok_or_else(|| format!("missing {prefix}"))?
            .data()
            .map_err(|e| e.to_string())
    };
    let code = data(".text")?;
    let smem = section(".nv.shared").map(|s| s.size());
    let banks = if text.contains("c[0x3]")
        || text.contains("c[0x4]")
        || text.contains(".SCR.")
        || text.contains("SULD.")
        || text.contains("SUST.")
    {
        Some(banks::read(&elf, name)?)
    } else {
        None
    };
    let text_section = section(".text").ok_or("missing .text")?;
    let mut callees = Vec::new();
    if text.contains("CALL.REL.NOINC R") {
        for symbol in elf.symbols() {
            if symbol.kind() != object::SymbolKind::Text
                || symbol.section_index() != Some(text_section.index())
                || symbol.name().ok() == Some(name)
            {
                continue;
            }
            if let Some(pc) = symbol.address().checked_sub(text_section.address()) {
                if pc < code.len() as u64 && pc % 16 == 0 {
                    callees.push(pc as i64);
                }
            }
        }
    }
    callees.sort_unstable();
    callees.dedup();
    let mut assertions = Vec::new();
    if text.contains("CALL.ABS.NOINC 0x0") && section(".rel.text").is_some() {
        let rel = data(".rel.text")?;
        if rel.len() % 16 != 0 {
            return Err("malformed CUDA relocations".into());
        }
        for record in rel.chunks_exact(16) {
            if u32::from_le_bytes(record[8..12].try_into().unwrap()) != 58 {
                continue;
            }
            let index = u32::from_le_bytes(record[12..].try_into().unwrap());
            let symbol = elf
                .symbol_by_index(object::SymbolIndex(index as usize))
                .map_err(|e| e.to_string())?;
            if symbol.name().ok() == Some("__assertfail") {
                assertions.push(u64::from_le_bytes(record[..8].try_into().unwrap()));
            }
        }
    }
    listing::lower_with_callees(
        name,
        text,
        data(".nv.info")?,
        data(".nv.constant2").unwrap_or_default(),
        Some(code),
        smem,
        banks.as_ref(),
        &callees,
        &assertions,
        sm_version(bytes) == Some(90),
    )
}

pub(super) fn recover(
    bytes: &[u8],
    path: &std::ffi::OsStr,
    key: Option<&str>,
) -> Result<String, String> {
    if sm_version(bytes) == Some(90) && key.is_none() {
        let elf = object::File::parse(bytes).map_err(|e| e.to_string())?;
        let mut module = String::new();
        let mut header = String::new();
        for section in elf.sections() {
            let Some(name) = section.name().ok().and_then(|s| s.strip_prefix(".text.")) else {
                continue;
            };
            let ptx = extended(bytes, path, name)?;
            let (directives, body) = ptx.split_once(".address_size 64\n")
                .ok_or("missing PTX header")?;
            if module.is_empty() {
                header.push_str(directives);
                module.push_str(&ptx);
            } else if directives == header && body.starts_with(".visible .entry ") {
                module.push_str(body);
            } else {
                return Err("select one SM90 kernel for differing module declarations".into());
            }
        }
        if module.is_empty() {
            return Err("missing SM90 kernel".into());
        }
        return Ok(module);
    }
    match (selected(bytes, true, key), key) {
        (Err(_), Some(name)) => extended(bytes, path, name),
        (result, _) => result,
    }
}

fn disassemble(path: &std::ffi::OsStr, name: Option<&str>) -> Result<String, String> {
    let mut cmd = std::process::Command::new("cuobjdump");
    cmd.arg("-sass");
    if let Some(name) = name {
        cmd.args(["-fun", name]);
    }
    let dump = super::worker::output(cmd.arg(path)).map_err(|e| e.to_string())?;
    if !dump.status.success() {
        return Err(format!("cuobjdump {}: {}", dump.status,
            String::from_utf8_lossy(&dump.stderr).chars().take(320).collect::<String>()));
    }
    String::from_utf8(dump.stdout).map_err(|e| e.to_string())
}

// Keep module-level declarations unique when recovering multiple entry
// points. ptxas validates conflicting declarations before the worker loads it.
pub(super) fn recover_set<'a>(
    bytes: &[u8], path: &std::ffi::OsStr, names: impl IntoIterator<Item=&'a str>,
) -> Result<String, String> {
    let mut declarations = std::collections::BTreeSet::new();
    let mut body = String::new();
    const HEADER: &str = ".version 7.1\n.target sm_80\n.address_size 64\n";
    let names: Vec<_> = names.into_iter().collect();
    let mut functions = std::collections::BTreeMap::new();
    let dump;
    if names.len() > 16 {
        dump = disassemble(path, None)?;
        for part in dump.split("Function : ").skip(1) {
            let (name, listing) = part.split_once('\n').ok_or("missing function body")?;
            if functions.insert(name.trim(), listing).is_some() {
                return Err("duplicate function listing".into());
            }
        }
    }
    for name in names {
        let text = if functions.is_empty() {
            extended(bytes, path, name)?
        } else {
            lower_listing(bytes, name, functions.get(name).ok_or("missing function listing")?)?
        };
        let (decl, entry) = text.strip_prefix(HEADER).ok_or("entry header")?
            .split_once(".visible .entry ").ok_or("entry missing")?;
        if !entry.starts_with(&format!("{name}(")) || entry.contains(".visible .entry ") {
            return Err("entry mismatch".into());
        }
        for line in decl.lines().filter(|l| !l.trim().is_empty()) {
            if !line.ends_with(';') { return Err("multiline module declaration".into()); }
            declarations.insert(line.to_owned());
        }
        body.push_str(".visible .entry ");
        body.push_str(entry);
        body.push('\n');
        if body.len() > 128 << 20 { return Err("module too large".into()); }
    }
    if body.is_empty() { return Err("empty module".into()); }
    let mut module = HEADER.to_owned();
    for decl in declarations { writeln!(module, "{decl}").unwrap(); }
    module.push_str(&body);
    Ok(module)
}

pub fn cli() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() < 2 || !(args[0] == "--ptx" || (args[0] == "--sass" && args.len() <= 3)) {
        return Err("usage: rcd-het --sass FILE.cubin [KERNEL] | --ptx FILE.cubin [KERNEL ...]".into());
    }
    let bytes = std::fs::read(&args[1]).map_err(|e| e.to_string())?;
    let key = args
        .get(2)
        .map(|s| s.to_str().ok_or("non-UTF8 kernel name"))
        .transpose()?;
    let ptx = args[0] == "--ptx";
    let result = if args.len() > 3 {
        let names = args[2..].iter().map(|v| v.to_str().ok_or("non-UTF8 kernel name"))
            .collect::<Result<Vec<_>, _>>()?;
        recover_set(&bytes, &args[1], names)?
    } else if ptx {
        recover(&bytes, &args[1], key)?
    } else {
        selected(&bytes, false, key)?
    };
    print!("{result}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const ELF: &[u8] = include_bytes!("../../examples/store_tid.cubin");
    #[test]
    fn golden_sass() {
        let text = translate(ELF, false).unwrap();
        let expected: Vec<_> = include_str!("../../examples/store_tid.sass")
            .lines()
            .filter_map(|line| {
                line.split_once("*/")?
                    .1
                    .split_once(';')
                    .map(|(op, _)| op.trim())
            })
            .collect();
        let actual: Vec<_> = text
            .lines()
            .skip(1)
            .map(|line| {
                line.split_once("*/")
                    .unwrap()
                    .1
                    .trim()
                    .trim_end_matches(';')
            })
            .collect();
        assert_eq!(actual, expected);
    }
    #[test]
    fn golden_ptx() {
        let text = translate(ELF, true).unwrap();
        assert!(text.contains(".entry store_tid(.param .u64 arg0)"));
        assert!(text.ends_with("mov.u32 %r5, %tid.x;\nmad.wide.u32 %a2, %r5, 4, %base;\nst.global.u32 [%a2], %r5;\nret;\n}\n"));
    }
    #[test]
    fn malformed() {
        for n in [0, 5, 49, 64, ELF.len() / 2] {
            assert!(translate(&ELF[..n], true).is_err())
        }
        let mut bad = ELF.to_vec();
        bad[48] = 90;
        assert!(translate(&bad, true).is_err());
        assert!(decode(&[0; 16]).is_none());
        assert!(check_params(&[4, 10, 8, 0]).is_err());
    }
    #[test]
    fn dataflow() {
        use Op::*;
        let mut ops = [
            Descriptor,
            Special(9, "CTAID.Y"),
            Lea(6, 9, false, 3, 0),
            Lea(7, 9, true, 3, 0),
            Nop,
            Store(6, 9),
            Exit,
        ];
        assert!(lower("alternate", &ops, 0)
            .unwrap()
            .contains("mad.wide.u32 %a6, %r9, 8, %base;"));
        ops[4] = Special(7, "TID.X");
        assert!(lower("alias", &ops, 0).is_err());
        ops[4] = Nop;
        ops[3] = Lea(7, 9, true, 2, 0);
        assert!(lower("mismatch", &ops, 0).is_err());
    }
    #[test]
    fn kernel_selection() {
        assert_eq!(selected(ELF, true, Some("store_tid")), translate(ELF, true));
        assert!(selected(ELF, true, Some("missing")).is_err());
    }

    #[test]
    fn rejects_unmatched_carry_and_branch() {
        use alu::{Extra::*, Inst};
        use Op::*;
        let mut ops = [
            Special(9, "TID.X"),
            Lea(6, 9, false, 2, 1),
            Lea(7, 9, true, 2, 0),
            Exit,
        ];
        assert!(lower("carry", &ops, 0).is_err());
        ops[2] = Extra(Inst(1, Branch(-16)));
        assert!(lower("branch", &ops, 0).is_err());
    }

    #[test]
    fn wide_address_survives_interleaving() {
        use Op::*;
        let ops = [
            Descriptor,
            Special(9, "TID.X"),
            Lea(6, 9, false, 2, 1),
            Lea(4, 9, false, 2, 0),
            Lea(7, 9, true, 2, 1),
            Lea(5, 9, true, 2, 0),
            Store(6, 9),
            Store(4, 9),
            Exit,
        ];
        assert_eq!(
            lower("wide", &ops, 0).unwrap().matches("mad.wide").count(),
            2
        );
    }

    #[test]
    fn isetp_ne_destination() {
        let mut word = [0x0c, 0x78, 0, 0, 1, 0, 0, 0, 0x70, 0x52, 0xf0, 3, 0, 0xe2, 15, 0];
        for dst in 0..7 {
            word[10] = 0xf0 | dst << 1;
            assert_eq!(decode(&word), Some(Op::Extra(alu::Inst(7, alu::Extra::NotEqual(dst, 0, 1)))));
        }
        word[10] = 0xfe;
        assert_eq!(decode(&word), None);
    }

    #[test]
    fn imad_argument_word() {
        let mut word = [
            0x24, 0x76, 0, 0xff, 0, 0x85, 3, 0, 0xff, 0, 0x8e, 7, 0, 0xe2, 0xf, 0,
        ];
        assert_eq!(decode(&word), Some(Op::ParamWord(0, 0xcb4)));
        word[4] = 1;
        assert_eq!(decode(&word), None);
        let ops = [Op::ParamWord(3, 8), Op::Exit];
        assert!(lower_args("arg", &ops, 0, &[8, 4])
            .unwrap()
            .contains("ld.param.u32 %r3, [arg8]"));
        assert!(lower_args("arg", &ops, 0, &[8]).is_err());
    }

    #[test]
    fn reject_conditional_use_before_definition() {
        use alu::{Extra::*, Inst};
        use Op::*;
        let ops = [Special(9, "TID.X"), Extra(Inst(1, Literal(0, 0))), Exit];
        assert!(lower("guard", &ops, 0).is_err());
    }
}

#[cfg(test)]
#[path = "golden.rs"]
mod golden;

// CUDA 13 ELF ABI 8 moves the SM field up one byte.
pub(super) fn is_sm80(bytes: &[u8]) -> bool {
    sm_version(bytes) == Some(80)
}

pub(super) fn sm_version(bytes: &[u8]) -> Option<u8> {
    if bytes.get(..6) != Some(b"\x7fELF\x02\x01") { return None; }
    let idx = if bytes.get(8) == Some(&8) { 49 } else { 48 };
    bytes.get(idx).copied()
}
