// SPDX-License-Identifier: MPL-2.0
//! SM80 and SM90 text frontend for the extended operand forms emitted by ptxas.
//! cuobjdump only disassembles. Verify the entire listing against the ELF section.
use std::fmt::Write;
type Res<T> = Result<T, String>;
fn num(s: &str) -> Res<i64> {
    let s = s.trim();
    if let Some(x) = s.strip_prefix('-') {
        return Ok(-num(x)?);
    }
    if let Some(x) = s.strip_prefix("0x") {
        i64::from_str_radix(x, 16)
    } else {
        s.parse()
    }
    .map_err(|_| format!("bad integer {s}"))
}
fn pass(v: bool, msg: &str) -> Res<()> {
    if v {
        Ok(())
    } else {
        Err(msg.to_owned())
    }
}
pub(super) fn reg(s: &str) -> Res<String> {
    if matches!(s, "RZ" | "URZ") {
        return Ok("0".into());
    }
    for (prefix, stem, n) in [
        ("UR", "u", 64),
        ("R", "r", 255),
        ("UP", "q", 7),
        ("P", "p", 7),
    ] {
        if let Some(x) = s.strip_prefix(prefix) {
            if x == "T" && n == 7 {
                return Ok("%yes".into());
            }
            let k = num(x)?;
            pass((0..n).contains(&k), "register range")?;
            return Ok(format!("%{stem}{k}"));
        }
    }
    Err(format!("not a register {s}"))
}
fn next(s: &str, delta: i64) -> Res<String> {
    if s.ends_with('Z') {
        return Ok("0".into());
    }
    let n = s
        .find(|c: char| c.is_ascii_digit())
        .ok_or("expected register")?;
    reg(&format!("{}{}", &s[..n], num(&s[n..])? + delta))
}
fn pred(s: &str) -> Res<String> {
    let v = reg(s.trim_start_matches('!'))?;
    Ok(if s.starts_with('!') {
        format!("!{v}")
    } else {
        v
    })
}
fn fragment(base: &str, count: i64) -> Res<String> {
    let regs = (0..count).map(|i| next(base, i)).collect::<Res<Vec<_>>>()?;
    Ok(format!("{{{}}}", regs.join(", ")))
}
fn pair(s: &str) -> Res<String> {
    Ok(format!("{{{}, {}}}", reg(s)?, next(s, 1)?))
}
#[derive(Debug)]
struct Arg {
    start: i64,
    size: i64,
    align: i64,
    shared_pointer: bool,
}
fn params(mut data: &[u8]) -> Res<Vec<Arg>> {
    let mut args = Vec::new();
    while !data.is_empty() {
        let h = data.get(..4).ok_or("metadata")?;
        let n = match h[0] {
            1..=3 => 0,
            4 => u16::from_le_bytes([h[2], h[3]]) as usize,
            _ => return Err("metadata type".into()),
        };
        let body = data.get(4..4 + n).ok_or("metadata bounds")?;
        if h[1] == 23 {
            pass(n == 12, "kparam length")?;
            let offset = u16::from_le_bytes([body[6], body[7]]) as i64;
            let flags = u32::from_le_bytes(body[8..].try_into().unwrap());
            let size = (flags >> 18) as i64;
            let shared_pointer = size == 8 && (flags >> 8) & 15 == 2;
            args.push((
                u16::from_le_bytes([body[4], body[5]]),
                offset,
                size,
                shared_pointer,
            ))
        }
        data = &data[4 + n..];
    }
    args.sort_unstable();
    let mut pos = 0;
    let mut result = Vec::new();
    for (i, (ord, start, size, shared_pointer)) in args.into_iter().enumerate() {
        pass(
            ord as usize == i && size > 0 && start + size <= 4096,
            "unsupported argument",
        )?;
        let align = [8, 4, 2, 1]
            .into_iter()
            .find(|a| size % a == 0 && (pos + a - 1) & !(a - 1) == start)
            .or_else(|| {
                [16, 8, 4, 2, 1]
                    .into_iter()
                    .find(|a| (pos + a - 1) & !(a - 1) == start)
            })
            // Grid constant alignment is relative to the SM90 bank base.
            .or_else(|| {
                (size >= 128 && size % 64 == 0 && ((pos + 0x210 + 63) & !63) == start + 0x210)
                    .then_some(64)
            })
            .ok_or("argument gap")?;
        result.push(Arg {
            start,
            size,
            align,
            shared_pointer,
        });
        pos = start + size;
    }
    Ok(result)
}
struct Emitter<'a> {
    banks: Option<&'a super::banks::Banks>,
    textures: std::collections::BTreeSet<String>,
    surfaces: std::collections::BTreeSet<String>,
    used_symbols: std::collections::BTreeSet<usize>,
    args: Vec<Arg>,
    bank: &'a [u8],
    table: Option<(usize, usize)>,
    body: String,
    tmp: usize,
    raw: u32,
    callees: &'a [i64],
    returns: Vec<i64>,
    frame: i64,
    local: bool,
    shared: bool,
    producer_offsets: Vec<i64>,
    pipeline: bool,
    prefetch_pages: usize,
    rolling: Option<bool>,
    product: usize,
    native_chain: bool,
    compact_kv: bool,
    cluster_stride: u64,
}
impl Emitter<'_> {
    fn line(&mut self, s: String) {
        writeln!(self.body, "{s};").unwrap()
    }
    fn temp(&mut self) -> String {
        self.tmp += 1;
        format!("%t{}", self.tmp)
    }
    fn constant(&mut self, s: &str, kind: &str) -> Res<String> {
        let (bank, v) = s
            .strip_prefix("c[")
            .and_then(|x| x.strip_suffix(']'))
            .and_then(|x| x.split_once("]["))
            .ok_or("constant operand")?;
        let bank = num(bank)?;
        let (base, off) = address(v)?;
        let bytes = match kind {
            "u8" | "s8" => 1,
            "u16" | "s16" => 2,
            "u64" => 8,
            _ => 4,
        };
        let dest = if bytes == 8 {
            "%wide".into()
        } else {
            self.temp()
        };
        if bank == 0 && base.is_empty() && off < 352 {
            if matches!(off, 24 | 28 | 32 | 36 | 80 | 84) {
                pass(
                    bytes == 4 || (bytes == 8 && off % 8 == 0),
                    "address window width",
                )?;
                let space = match off {
                    24 | 28 => "shared",
                    32 | 36 => "local",
                    _ => "const",
                };
                self.line("mov.u64 %wide, 0".into());
                self.line(format!("cvta.{space}.u64 %wide, %wide"));
                if bytes == 4 {
                    self.line(if off % 8 == 0 {
                        format!("mov.b64 {{{dest}, %nt}}, %wide")
                    } else {
                        format!("mov.b64 {{%nt, {dest}}}, %wide")
                    });
                }
                return Ok(dest);
            }
            if off == 48 {
                pass(bytes == 4, "gridid width")?;
                self.line("mov.u64 %wide, %gridid".into());
                self.line(format!("mov.b64 {{{dest}, %nt}}, %wide"));
                return Ok(dest);
            }
            if (136..264).contains(&off) && off % 4 == 0 {
                pass(bytes == 4, "envreg width")?;
                self.line(format!("mov.u32 {dest}, %envreg{}", (off - 136) / 4));
                return Ok(dest);
            }
            if bytes == 8 {
                // A wide load spans two adjacent 32-bit launch dimensions.
                pass(matches!(off, 0 | 8 | 16), "system constant pair")?;
                let lo = self.constant(&format!("c[0x0][{off:#x}]"), "u32")?;
                let hi = self.constant(&format!("c[0x0][{:#x}]", off + 4), "u32")?;
                self.line(format!("mov.b64 %wide, {{{lo}, {hi}}}"));
                return Ok(dest);
            }
            let sys = match off {
                0 => "%ntid.x",
                4 => "%ntid.y",
                8 => "%ntid.z",
                12 => "%nctaid.x",
                16 => "%nctaid.y",
                20 => "%nctaid.z",
                40 if self.frame > 0 => "%stacktop",
                40 | 280 => "0",
                44 => "%dynamic_smem_size",
                268 => "%nsmid",
                _ => return Err(format!("system constant {off}")),
            };
            self.line(format!("mov.u32 {dest}, {sys}"));
            return Ok(dest);
        }
        if matches!(bank, 3 | 4) {
            let banks = self.banks.ok_or("missing module constant banks")?;
            // cuobjdump prints absolute constant-bank offsets above 0x7fff
            // as signed 16-bit displacements. Indexed displacements stay signed.
            let off = if base.is_empty() && (-32768..0).contains(&off) {
                off + 65536
            } else {
                off
            };
            let instructions =
                banks.load(bank, base, off, bytes, kind, &dest, &mut self.used_symbols)?;
            self.body.push_str(&instructions);
            return Ok(dest);
        }
        if bank == 2 {
            if bytes == 8 && base.is_empty() {
                let start = usize::try_from(off).map_err(|_| "offset")?;
                let raw = self
                    .bank
                    .get(start..)
                    .and_then(|v| v.get(..8))
                    .ok_or("constant bounds")?;
                let bits = u64::from_le_bytes(raw.try_into().unwrap());
                self.line(format!("mov.b64 {dest}, {bits}"));
                return Ok(dest);
            }
            pass(bytes == 4 && self.bank.len() <= 4096, "bank2 type")?;
            if base.is_empty() {
                let start = usize::try_from(off).map_err(|_| "offset")?;
                let raw = self.bank.get(start..start + 4).ok_or("constant bounds")?;
                return Ok(u32::from_le_bytes(raw.try_into().unwrap()).to_string());
            }
            let key = reg(base)?;
            self.line(format!("mov.b32 {dest}, 0"));
            let (start, end) = self.table.unwrap_or((0, self.bank.len()));
            for (j, v) in self.bank[start..end].chunks_exact(4).enumerate() {
                let i = start / 4 + j;
                self.line(format!("setp.eq.u32 %cond, {key}, {}", 4 * i as i64 - off));
                self.line(format!(
                    "@%cond mov.b32 {dest}, {}",
                    u32::from_le_bytes(v.try_into().unwrap())
                ));
            }
            return Ok(dest);
        }
        pass(bank == 0, "unsupported constant bank")?;
        let offset = off - 352;
        if !base.is_empty() {
            self.local = true;
            self.line(format!("add.u32 %ptr, %localbase, {}", reg(base)?));
            self.line(format!("add.u32 %ptr, %ptr, {}", offset as u32));
            self.line(format!("ld.local.{kind} {dest}, [%ptr]"));
        } else {
            // A word load may cover two consecutive halfword parameters.
            if bytes == 4 {
                if let Some(low) = self.args.windows(2).position(|pair| {
                    pair[0].start == offset
                        && pair[0].size == 2
                        && pair[1].start == offset + 2
                        && pair[1].size == 2
                }) {
                    let high = self.temp();
                    self.line(format!("ld.param.u16 {dest}, [arg{low}]"));
                    self.line(format!("ld.param.u16 {high}, [arg{}]", low + 1));
                    self.line(format!("shl.b32 {high}, {high}, 16"));
                    self.line(format!("or.b32 {dest}, {dest}, {high}"));
                    return Ok(dest);
                }
            }
            // ptxas combines adjacent 32-bit parameters into one load.
            if bytes == 8 && self.args.iter().any(|a| a.start + a.size == offset + 4) {
                let mut halves = Vec::new();
                for pos in [offset, offset + 4] {
                    let (i, arg) = self
                        .args
                        .iter()
                        .enumerate()
                        .find(|(_, a)| pos >= a.start && pos + 4 <= a.start + a.size)
                        .ok_or("split parameter")?;
                    let delta = pos - arg.start;
                    let t = self.temp();
                    self.line(format!("ld.param.u32 {t}, [arg{i}+{delta}]"));
                    halves.push(t);
                }
                self.line(format!("mov.b64 {dest}, {{{}, {}}}", halves[0], halves[1]));
                return Ok(dest);
            }
            let (i, arg) = self
                .args
                .iter()
                .enumerate()
                .find(|(_, a)| offset >= a.start && offset + bytes <= a.start + a.size)
                .ok_or_else(|| {
                    format!(
                        "argument {offset} width {bytes} {:?}",
                        self.args
                            .iter()
                            .map(|a| (a.start, a.size))
                            .collect::<Vec<_>>()
                    )
                })?;
            self.line(format!(
                "ld.param.{kind} {dest}, [arg{i}+{}]",
                offset - arg.start
            ))
        }
        Ok(dest)
    }
    fn val(&mut self, s: &str, float: bool) -> Res<String> {
        let neg = s.starts_with('-');
        let abs = s.contains('|');
        let src = s.trim_start_matches(['-', '+', '~']).trim_matches('|');
        let ty = if float { "f32" } else { "s32" };
        let mut v = if src.starts_with("c[") {
            self.constant(src, "u32")?
        } else if src.starts_with('R') || src.starts_with("UR") {
            reg(src)?
        } else if float {
            return Ok(format!("0f{:08x}", self.raw));
        } else {
            return Ok((num(s)? as u32).to_string());
        };
        if v == "0" && float {
            v = "0f00000000".into()
        }
        for op in [
            if abs { Some("abs") } else { None },
            if neg { Some("neg") } else { None },
        ]
        .into_iter()
        .flatten()
        {
            let t = self.temp();
            self.line(format!("{op}.{ty} {t}, {v}"));
            v = t
        }
        if s.starts_with('~') {
            let t = self.temp();
            self.line(format!("not.b32 {t}, {v}"));
            v = t
        }
        Ok(v)
    }
    fn double_operand(&mut self, operand: &str) -> Res<String> {
        let src = operand.trim_start_matches(['+', '-']).trim_matches('|');
        if !(src.starts_with('R') || src.starts_with("UR") || src.starts_with("c[")) {
            return Ok(format!("0d{:08x}00000000", self.raw));
        }
        if src.starts_with("c[0x2][") {
            let offset = num(src.trim_start_matches("c[0x2][").trim_end_matches(']'))?;
            let start = usize::try_from(offset).map_err(|_| "constant2 double offset")?;
            let data = self
                .bank
                .get(start..)
                .and_then(|b| b.get(..8))
                .ok_or("constant2 double bounds")?;
            self.line(format!(
                "mov.b64 %wide, 0d{:016x}",
                u64::from_le_bytes(data.try_into().unwrap())
            ));
        } else {
            self.addr64(src)?;
        }
        if operand.contains('|') {
            self.line("abs.f64 %wide, %wide".into());
        }
        if operand.starts_with('-') {
            self.line("neg.f64 %wide, %wide".into());
        }
        Ok("%wide".into())
    }
    fn addr64(&mut self, s: &str) -> Res<()> {
        if s.starts_with("c[") {
            self.constant(s, "u64")?;
        } else if matches!(s, "RZ" | "URZ") {
            self.line("mov.u64 %wide, 0".into())
        } else {
            self.line(format!("mov.b64 %wide, {}", pair(s)?))
        }
        Ok(())
    }
    fn packed_halves(&mut self, a: &str, b: &str) -> Res<()> {
        self.pack_half(a, "%tmp")?;
        self.pack_half(b, "%nt")
    }
    fn pack_half(&mut self, src: &str, tmp: &str) -> Res<()> {
        let mut rest = src;
        let neg = rest.starts_with('-');
        if neg {
            rest = &rest[1..];
        }
        if let Some(inner) = rest.strip_prefix('|') {
            let (reg, tail) = inner.split_once('|').ok_or("half absolute")?;
            let owned = format!("{reg}{tail}");
            return self.pack_half_value(&owned, tmp, true, neg);
        }
        self.pack_half_value(rest, tmp, false, neg)
    }
    fn pack_half_value(&mut self, src: &str, tmp: &str, abs: bool, neg: bool) -> Res<()> {
        let (base, swizzle) = src.split_once('.').unwrap_or((src, ""));
        if base.starts_with('R') || base.starts_with("UR") || matches!(base, "RZ" | "URZ") {
            self.line(format!("mov.b32 {tmp}, {}", reg(base)?));
        } else if matches!(base, "1" | "0") || base.parse::<i64>().is_ok() {
            // cuobjdump prints packed half immediates as decimal lane values.
            // The instruction word stores the two f16/bf16 halves together.
            self.line(format!("mov.b32 {tmp}, {}", self.raw));
            // The printed sign belongs to the literal. Both lane signs are
            // already encoded in raw (e.g. BF16 -136 is 0xc308).
            if !abs && swizzle.is_empty() {
                return Ok(());
            }
        } else {
            return Err(format!("half operand {src}"));
        }
        if matches!(swizzle, "H0_H0" | "H1_H1") {
            self.line(format!("mov.b32 {{%ha, %hb}}, {tmp}"));
            let half = if swizzle == "H0_H0" { "%ha" } else { "%hb" };
            self.line(format!("mov.b32 {tmp}, {{{half}, {half}}}"));
        } else if !swizzle.is_empty() {
            return Err("half swizzle".into());
        }
        if abs {
            self.line(format!("abs.f16x2 {tmp}, {tmp}"));
        }
        if neg {
            self.line(format!("neg.f16x2 {tmp}, {tmp}"));
        }
        Ok(())
    }
    fn emit_lut(&mut self, lut: u8, data: &[String]) {
        macro_rules! emit { ($($arg:tt)*) => { self.line(format!($($arg)*)) } }
        let (a, b) = (&data[0], &data[1]);
        match lut {
            0x33 => emit!("not.b32 %tmp, {b}"),
            0xc0 => emit!("and.b32 %tmp, {a}, {b}"),
            0xfc => emit!("or.b32 %tmp, {a}, {b}"),
            0x3c => emit!("xor.b32 %tmp, {a}, {b}"),
            _ => {
                emit!("mov.b32 %tmp, 0");
                for bit in 0..8 {
                    if lut & (1 << bit) == 0 {
                        continue;
                    }
                    emit!("mov.b32 %carry, 0xffffffff");
                    for (i, val) in data.iter().enumerate() {
                        if bit & (4 >> i) == 0 {
                            emit!("not.b32 %nt, {val}");
                            emit!("and.b32 %carry, %carry, %nt")
                        } else {
                            emit!("and.b32 %carry, %carry, {val}")
                        }
                    }
                    emit!("or.b32 %tmp, %tmp, %carry")
                }
            }
        }
    }
    fn texture(&mut self, op: &str, x: &[&str]) -> Res<()> {
        let gather = op.starts_with("TLD4");
        let bindless = op == "TEX.SCR.B.LL";
        let sample = bindless || op == "TEX.SCR.LL";
        let dim_pos = x
            .iter()
            .position(|s| matches!(*s, "1D" | "2D" | "3D"))
            .ok_or("texture dimension")?;
        let dim = x[dim_pos];
        let second = sample || dim != "1D";
        let offset = if bindless {
            pass(dim_pos == 4 && dim == "2D", "bindless texture operands")?;
            0
        } else {
            pass(dim_pos == if second { 6 } else { 5 }, "texture operands")?;
            pass(num(x[dim_pos - 2])? == 0, "texture header bank")?;
            let header = num(x[dim_pos - 1])?;
            pass((0..=0xffff).contains(&header), "texture header index")?;
            header * 4
        };
        let mask = match &x[dim_pos + 1..] {
            [] => 15,
            [m] => num(m)?,
            _ => return Err("texture suffix".into()),
        };
        pass((1..=15).contains(&mask), "texture mask")?;
        let binding = if bindless {
            self.line(format!("cvt.u64.u32 %wide, {}", reg(x[3])?));
            "%wide".to_owned()
        } else if let Some(sym) = self.banks.and_then(|b| b.textures.get(&offset)) {
            self.textures.insert(sym.clone());
            sym.clone()
        } else {
            pass(
                self.args
                    .iter()
                    .any(|a| a.start == offset - 352 && a.size == 8),
                "unresolved texture binding",
            )?;
            self.constant(&format!("c[0][{offset:#x}]"), "u64")?
        };
        let mut coords = vec![reg(x[2])?];
        if dim != "1D" {
            coords.push(if sample || dim == "3D" {
                next(x[2], 1)?
            } else {
                reg(x[3])?
            });
        }
        if dim == "3D" {
            // PTX uses a four-register tuple for three coordinates.
            coords.extend([reg(x[3])?, reg(x[3])?]);
        }
        let (modifier, ty, lod) = if gather {
            ("", "f32", String::new())
        } else if sample {
            (
                ".level",
                "f32",
                format!(", {}", next(x[3], if bindless || dim == "3D" { 1 } else { 0 })?),
            )
        } else {
            ("", "s32", String::new())
        };
        let vals = [self.temp(), self.temp(), self.temp(), self.temp()];
        let opcode = if gather {
            let comp = op.rsplit('.').next().unwrap_or("R").to_ascii_lowercase();
            format!("tld4.{comp}.{}.v4.f32.f32", dim.to_ascii_lowercase())
        } else {
            format!("tex{modifier}.{}.v4.f32.{ty}", dim.to_ascii_lowercase())
        };
        self.line(format!(
            "{opcode} {{{}}}, [{binding}, {{{}}}]{lod}",
            vals.join(", "),
            coords.join(", ")
        ));
        // SASS packs enabled channels into the second destination pair first.
        for (index, value) in vals
            .iter()
            .enumerate()
            .filter(|(i, _)| mask & (1 << i) != 0)
            .map(|(_, v)| v)
            .enumerate()
        {
            let dst = next(x[if index < 2 { 1 } else { 0 }], (index % 2) as i64)?;
            if dst != "0" {
                self.line(format!("mov.b32 {dst}, {value}"));
            }
        }
        Ok(())
    }

    fn surface(&mut self, op: &str, x: &[&str]) -> Res<()> {
        pass(
            op.contains(".2D") || op.contains(".1D"),
            "surface dimension",
        )?;
        let dim = if op.contains(".2D") { "2d" } else { "1d" };
        let dst = x.first().copied().ok_or("surface destination")?;
        let addr = x
            .get(1)
            .and_then(|v| v.strip_prefix('[').and_then(|v| v.strip_suffix(']')))
            .ok_or("surface address")?;
        pass(
            num(x.get(2).copied().ok_or("surface header bank")?)? == 0,
            "surface header bank",
        )?;
        let header = num(x.get(3).copied().ok_or("surface header")?)?;
        let offset = header * 4;
        let binding = self
            .banks
            .and_then(|b| b.textures.get(&offset))
            .cloned()
            .ok_or("unresolved surface binding")?;
        self.surfaces.insert(binding.clone());
        let mut coords = vec![reg(addr)?];
        if dim == "2d" {
            coords.push(next(addr, 1)?);
        }
        let mode = if op.contains(".CLAMP") {
            "clamp"
        } else if op.contains(".ZERO") {
            "zero"
        } else {
            "trap"
        };
        self.line(format!(
            "suld.b.{dim}.b32.{mode} {{{}}}, [{binding}, {{{}}}]",
            reg(dst)?,
            coords.join(", ")
        ));
        Ok(())
    }

    fn op(&mut self, pc: i64, op: &str, x: &[&str]) -> Res<()> {
        let get = |i: usize| x.get(i).copied().ok_or_else(|| format!("operand {i}"));
        macro_rules! r {
            ($i:expr) => {
                reg(get($i)?)?
            };
        }
        macro_rules! v {
            ($i:expr) => {
                self.val(get($i)?, false)?
            };
        }
        macro_rules! f {
            ($i:expr) => {
                self.val(get($i)?, true)?
            };
        }
        macro_rules! line{($($z:tt)*)=>{{let text=format!($($z)*);self.line(text)}}}
        if self.pipeline && self.pipeline_op(pc, op, x)? {
            return Ok(());
        }
        if self.collective(pc, op, x)? {
            return Ok(());
        }
        let s = if op.starts_with('U') { &op[1..] } else { op };
        let root = s.split('.').next().unwrap();
        let sign = if s.contains(".U32") { "u32" } else { "s32" };
        match root {
            "VIADD" | "VIMNMX" | "VIMNMX3" | "VIADDMNMX" => self.integer_simd(s, x)?,
            "ELECT" if op == "ELECT" && x.len() == 3 && get(2)? == "PT" => {
                pass(
                    get(0)?.starts_with('P') && get(1)?.starts_with("UR"),
                    "ELECT outputs",
                )?;
                line!("activemask.b32 %tmp");
                line!("brev.b32 %tmp, %tmp");
                line!("clz.b32 %tmp, %tmp");
                if get(1)? != "URZ" {
                    line!("mov.u32 {}, %tmp", r!(1));
                }
                if get(0)? != "PT" {
                    line!("mov.u32 %nt, %laneid");
                    line!("setp.eq.u32 {}, %nt, %tmp", r!(0));
                }
            }
            "STSM" => self.store_matrix(s, x)?,
            "NOP" | "BSSY" | "BSYNC" | "YIELD" => (),
            // SM80 ptxas uses SB5 to schedule ordinary register results.
            // PTX consumers already depend on those results. Keep the async
            // copy scoreboard and any extra wait-mask operands unsupported.
            "DEPBAR" if op == "DEPBAR.LE" && matches!(x, ["SB5", _]) => {
                pass((0..64).contains(&num(x[1])?), "DEPBAR threshold")?;
            }
            // BREAK removes lanes from a BSSY reconvergence set. Control
            // transfers are explicit BRA/EXIT instructions in this listing.
            "BREAK"
                if op == "BREAK"
                    && matches!(x, ["B0" | "B1" | "B2" | "B3" | "B4" | "B5" | "B6" | "B7"]) =>
            {
                ()
            }
            "EXIT" => {
                if get(0)?.is_empty() {
                    line!("ret")
                } else {
                    line!("@{} ret", pred(get(0)?)?)
                }
            }
            "BRA" => {
                let dst = num(get(x.len() - 1)?)?;
                if dst != pc {
                    if matches!(s, "BRA.DIV" | "BRA.CONV") {
                        let mask = v!(0);
                        let cmp = if s == "BRA.CONV" { "eq" } else { "ne" };
                        line!("activemask.b32 %tmp");
                        line!("and.b32 %tmp, %tmp, {mask}");
                        line!("setp.{cmp}.u32 %cond, %tmp, {mask}");
                        line!("@%cond bra L{dst}")
                    } else if x.len() == 2 && x[0] != "~URZ" {
                        line!("@{} bra L{dst}", pred(x[0])?)
                    } else {
                        line!("bra L{dst}")
                    }
                }
            }
            "BRX" => {
                let (a, k) = get(0)?.split_once(' ').ok_or("brx")?;
                pass(
                    !self.bank.is_empty() && (self.table.is_some() || self.bank.len() <= 512),
                    "branch table",
                )?;
                let (start, end) = self.table.unwrap_or((0, self.bank.len()));
                for raw in self.bank[start..end].chunks_exact(4) {
                    let val = i32::from_le_bytes(raw.try_into().unwrap());
                    let target = pc + 16 + num(k)? + val as i64;
                    line!("setp.eq.s32 %cond, {}, {val}", reg(a)?);
                    line!("@%cond bra L{target}");
                }
                line!("trap");
            }
            "CALL" if s == "CALL.REL.NOINC" && get(0)?.starts_with('R') => {
                let (base, displacement) =
                    get(0)?.split_once(' ').ok_or("indirect call operand")?;
                pass(
                    num(displacement)? == 0 && !self.callees.is_empty(),
                    "indirect call targets",
                )?;
                self.addr64(base)?;
                for target in self.callees {
                    line!("setp.eq.u64 %cond, %wide, {target}");
                    line!("@%cond bra L{target}");
                }
                line!("trap");
            }
            "CALL" if s.contains(".REL") => line!("bra L{}", num(get(0)?)?),
            "RET" => {
                let addr = reg(get(0)?.split_whitespace().next().unwrap())?;
                for j in 0..self.returns.len() {
                    let dest = self.returns[j];
                    line!("setp.eq.u32 %cond, {addr}, {dest}");
                    line!("@%cond bra L{dest}");
                }
                line!("trap")
            }
            // The lifted launch has a single CTA per cluster. Distributed
            // shared memory and cluster barriers remain unsupported.
            "S2R" | "S2UR" if get(1)? == "SR_CgaCtaId" => line!("mov.u32 {}, 0", r!(0)),
            "S2UR" if op == "S2UR" && get(1)? == "SR_CLOCKLO" => {
                line!("activemask.b32 %carry");
                line!("brev.b32 %tmp, %carry");
                line!("clz.b32 %tmp, %tmp");
                line!("mov.u32 %nt, %clock");
                line!("shfl.sync.idx.b32 {}, %nt, %tmp, 31, %carry", r!(0));
            }
            "S2R" | "S2UR" if get(1)? == "SR_VIRTID" => {
                // Bits 8..13 hold the warp identifier and bits 20..28 the SM id.
                line!("mov.u32 %tmp, %warpid");
                line!("shl.b32 %tmp, %tmp, 8");
                line!("mov.u32 %nt, %smid");
                line!("shl.b32 %nt, %nt, 20");
                line!("or.b32 {}, %tmp, %nt", r!(0))
            }
            "S2R" | "S2UR" => {
                let src = match get(1)? {
                    "SR_TID.X" => "%tid.x",
                    "SR_TID.Y" => "%tid.y",
                    "SR_TID.Z" => "%tid.z",
                    "SR_CTAID.X" => "%ctaid.x",
                    "SR_CTAID.Y" => "%ctaid.y",
                    "SR_CTAID.Z" => "%ctaid.z",
                    "SR_EQMASK" => "%lanemask_eq",
                    "SR_LEMASK" => "%lanemask_le",
                    "SR_LTMASK" => "%lanemask_lt",
                    "SR_GEMASK" => "%lanemask_ge",
                    "SR_GTMASK" => "%lanemask_gt",
                    "SR_LANEID" => "%laneid",
                    "SR_VIRTUALSMID" => "%smid",
                    "SR_SMID" => "%smid",
                    "SR_SMEMSZ" => "%total_smem_size",
                    "SR_CLOCKLO" => "%clock",
                    _ => return Err("special register".into()),
                };
                line!("mov.u32 {}, {src}", r!(0))
            }
            "CS2R" if op == "CS2R.32" && get(1)? == "SR_CLOCKLO" => {
                line!("mov.u32 {}, %clock", r!(0))
            }
            "CS2R" if matches!(get(1)?, "SR_CLOCKLO" | "SR_GLOBALTIMERLO") => {
                let src = if get(1)? == "SR_CLOCKLO" {
                    "%clock64"
                } else {
                    "%globaltimer"
                };
                line!("mov.u64 %wide, {src}");
                line!("mov.b64 {}, %wide", pair(get(0)?)?)
            }
            "CS2R" if get(1)? == "SRZ" => line!("mov.b64 {}, 0", pair(get(0)?)?),
            "MOV" => line!("mov.b32 {}, {}", r!(0), v!(1)),
            "LDC" => {
                let src = get(1)?;
                if src != "c[0x0][0x118]" {
                    let kind = match s {
                        "LDC.64" => "u64",
                        "LDC.U16" => "u16",
                        "LDC.S16" => "s16",
                        "LDC.U8" => "u8",
                        "LDC.S8" => "s8",
                        "LDC" => "u32",
                        _ => return Err("LDC type".into()),
                    };
                    let v = self.constant(src, kind)?;
                    if kind == "u64" {
                        line!("mov.b64 {}, {v}", pair(get(0)?)?)
                    } else {
                        line!("mov.b32 {}, {v}", r!(0))
                    }
                }
            }
            "IMAD" if get(1)?.starts_with("P") && (s.contains(".HI") || s.contains(".WIDE")) => {
                let (a, b) = (v!(2), v!(3));
                self.addr64(get(4)?)?;
                line!("mul.wide.{sign} %prod, {a}, {b}");
                line!("add.u64 %wide, %prod, %wide");
                line!("setp.lt.u64 {}, %wide, %prod", r!(1));
                if s.contains(".HI") {
                    line!("mov.b64 {{%tmp, {}}}, %wide", r!(0))
                } else {
                    line!("mov.b64 {}, %wide", pair(get(0)?)?)
                }
            }
            "IMAD" => {
                let (a, b) = (v!(1), v!(2));
                if s.contains("WIDE") || s.contains(".HI") {
                    self.addr64(get(3)?)?;
                    line!("mad.wide.{sign} %wide, {a}, {b}, %wide");
                    if s.contains(".HI") {
                        line!("mov.b64 {{%tmp, {}}}, %wide", r!(0))
                    } else {
                        line!("mov.b64 {}, %wide", pair(get(0)?)?)
                    }
                } else {
                    let c = v!(3);
                    if s.ends_with(".X") {
                        line!("selp.u32 %tmp, 1, 0, {}", pred(get(4)?)?);
                        line!("add.u32 %tmp, %tmp, {c}");
                        line!("mad.lo.u32 {}, {a}, {b}, %tmp", r!(0))
                    } else {
                        line!("mad.lo.u32 {}, {a}, {b}, {c}", r!(0))
                    }
                }
            }
            "IADD3" => {
                let ext = s.ends_with(".X");
                let j = if get(2)?.starts_with('P') || get(2)?.starts_with("UP") {
                    3
                } else if get(1)?.starts_with('P') || get(1)?.starts_with("UP") {
                    2
                } else {
                    1
                };
                let (a, b, c) = (v!(j), v!(j + 1), v!(j + 2));
                line!("add.u32 %tmp, {a}, {b}");
                if j >= 2 {
                    // Subtraction carries on no borrow, including x - 0.
                    // For x - y the wrapped result is <= x exactly when x >= y.
                    let neg_reg = |v: &str| v.starts_with("-R") || v.starts_with("-UR");
                    if !ext && get(j + 1)?.starts_with("-c[") && !neg_reg(get(j)?) {
                        line!("setp.le.u32 {}, %tmp, {a}", r!(1))
                    } else if !ext && neg_reg(get(j)?) && !neg_reg(get(j + 1)?) {
                        line!("setp.ge.u32 {}, {b}, {}", r!(1), reg(&get(j)?[1..])?)
                    } else if !ext && neg_reg(get(j + 1)?) && !neg_reg(get(j)?) {
                        line!("setp.ge.u32 {}, {a}, {}", r!(1), reg(&get(j + 1)?[1..])?)
                    } else {
                        line!("setp.lt.u32 {}, %tmp, {a}", r!(1))
                    }
                }
                if j == 3 {
                    line!("add.u32 %carry, %tmp, {c}");
                    line!("setp.lt.u32 {}, %carry, %tmp", r!(2))
                }
                if ext {
                    for &flag in &x[j + 3..] {
                        if flag != "!PT" && flag != "!UPT" {
                            line!("selp.u32 %carry, 1, 0, {}", pred(flag)?);
                            line!("add.u32 %tmp, %tmp, %carry")
                        }
                    }
                }
                if !matches!(get(0)?, "RZ" | "URZ") {
                    line!("add.u32 {}, %tmp, {c}", r!(0));
                }
            }
            "DSETP" if x.len() == 5 => {
                let mut fields = s.split('.').skip(1);
                let cmp = fields
                    .next()
                    .ok_or("double comparison")?
                    .to_ascii_lowercase();
                let combine = fields
                    .next()
                    .ok_or("predicate combination")?
                    .to_ascii_lowercase();
                pass(
                    fields.next().is_none() && matches!(combine.as_str(), "and" | "or" | "xor"),
                    "double comparison modifier",
                )?;
                let a = self.double_operand(x[2])?;
                line!("mov.b64 %prod, {a}");
                let b = self.double_operand(x[3])?;
                let q = pred(x[4])?;
                // Snapshot the gate because either destination may alias it.
                if let Some(q) = q.strip_prefix('!') {
                    line!("not.pred %negp, {q}");
                } else {
                    line!("mov.pred %negp, {q}");
                }
                if matches!(cmp.as_str(), "min" | "max") {
                    line!("mov.b64 %double_b, {b}");
                    line!("{cmp}.f64 %wide, %prod, %double_b");
                    line!("setp.eq.u64 %cond, %wide, %prod");
                    line!("setp.nan.f64 %tmp_p, %prod, %prod");
                    line!("setp.nan.and.f64 %tmp_p, %double_b, %double_b, %tmp_p");
                    line!("@%tmp_p setp.ne.u32 %cond, 0, 0");
                } else {
                    pass(
                        matches!(
                            cmp.as_str(),
                            "eq" | "ne"
                                | "lt"
                                | "le"
                                | "gt"
                                | "ge"
                                | "equ"
                                | "neu"
                                | "ltu"
                                | "leu"
                                | "gtu"
                                | "geu"
                                | "nan"
                                | "num"
                        ),
                        "double comparison",
                    )?;
                    line!("setp.{cmp}.f64 %cond, %prod, {b}");
                    if x[1] != "PT" {
                        line!("not.pred %tmp_p, %cond");
                    }
                }
                if x[0] != "PT" {
                    line!("{combine}.pred {}, %cond, %negp", r!(0));
                }
                if x[1] != "PT" {
                    line!("{combine}.pred {}, %tmp_p, %negp", r!(1));
                }
            }
            "FSET" if matches!(s, "FSET.BF.GE.FTZ.AND" | "FSET.BF.GT.FTZ.AND"
                | "FSET.BF.LE.FTZ.AND" | "FSET.BF.LT.FTZ.AND") && x.len()==4 && x[3]=="PT" => {
                let cmp = s[8..10].to_ascii_lowercase();
                let (a,b) = (self.val(get(1)?,true)?, self.val(get(2)?,true)?);
                line!("setp.{cmp}.ftz.f32 %cond, {a}, {b}");
                line!("selp.b32 {}, 0x3f800000, 0, %cond", r!(0))
            }
            "ISETP" | "FSETP" => {
                let float = root == "FSETP";
                let cmp = s
                    .split('.')
                    .nth(1)
                    .ok_or("comparison")?
                    .to_ascii_lowercase();
                let (a, b) = (self.val(get(2)?, float)?, self.val(get(3)?, float)?);
                let ty = if float { "f32" } else { sign };
                let dst = r!(0);
                if s.ends_with(".EX") {
                    let low = pred(get(5)?)?;
                    let strict = match cmp.as_str() {
                        "ge" | "gt" => "gt",
                        "le" | "lt" => "lt",
                        "eq" | "ne" => &cmp,
                        _ => return Err("extended comparison".into()),
                    };
                    if strict == "eq" || strict == "ne" {
                        let op = if strict == "eq" { "and" } else { "or" };
                        line!("setp.{strict}.{op}.{ty} %cond, {a}, {b}, {low}");
                    } else {
                        line!("setp.eq.and.{ty} %cond, {a}, {b}, {low}");
                        line!("setp.{strict}.or.{ty} %cond, {a}, {b}, %cond")
                    }
                } else {
                    let ftz = if s.contains(".FTZ") { ".ftz" } else { "" };
                    line!("setp.{cmp}{ftz}.{ty} %cond, {a}, {b}")
                }
                let comb = if s.contains(".OR") { "or" } else { "and" };
                let q = pred(get(4)?)?;
                if q.starts_with('!') {
                    line!("not.pred %negp, {}", &q[1..])
                }
                line!(
                    "{comb}.pred {dst}, %cond, {}",
                    if q.starts_with('!') { "%negp" } else { &q }
                )
            }
            "SEL" | "FSEL" => {
                let (a, b) = (
                    self.val(get(1)?, root == "FSEL")?,
                    self.val(get(2)?, root == "FSEL")?,
                );
                let q = pred(get(3)?)?;
                if let Some(p) = q.strip_prefix('!') {
                    line!("selp.b32 {}, {b}, {a}, {p}", r!(0))
                } else {
                    line!("selp.b32 {}, {a}, {b}, {q}", r!(0))
                }
            }
            "QSPC"
                if matches!(s, "QSPC.E.S" | "QSPC.E.G" | "QSPC.E.L")
                    && matches!(x, [_, "RZ", _]) =>
            {
                let base = get(2)?
                    .strip_prefix('[')
                    .and_then(|v| v.strip_suffix(']'))
                    .ok_or("query address")?;
                pass(
                    base.starts_with('R') || base.starts_with("UR"),
                    "query register pair",
                )?;
                self.addr64(base)?;
                let space = match s {
                    "QSPC.E.S" => "shared",
                    "QSPC.E.L" => "local",
                    _ => "global",
                };
                line!("isspacep.{space} {}, %wide", r!(0));
                // SM80 ptxas separately excludes the constant window after
                // QSPC.E.G when implementing PTX isspacep.global.
                if space == "global" {
                    line!("isspacep.const %cond, %wide");
                    line!("or.pred {}, {}, %cond", r!(0), r!(0));
                }
            }
            "BPT" if s == "BPT.TRAP" && matches!(x, ["0x1"]) => line!("trap"),
            "MATCH" if s == "MATCH.ANY" && x.len() == 2 => {
                let mask = self.temp();
                line!("activemask.b32 {mask}");
                line!("match.any.sync.b32 {}, {}, {mask}", r!(0), r!(1))
            }
            "MATCH" if s == "MATCH.ALL" && x.len() == 3 => {
                let mask = self.temp();
                line!("activemask.b32 {mask}");
                let dst = if get(1)? == "RZ" { self.temp() } else { r!(1) };
                if get(0)? == "PT" {
                    line!("match.all.sync.b32 {dst}|%cond, {}, {mask}", r!(2));
                } else {
                    line!(
                        "match.all.sync.b32 {dst}|{}, {}, {mask}",
                        pred(get(0)?)?,
                        r!(2)
                    );
                }
            }
            "I2IP" if matches!(s, "I2IP.U8.S32.SAT" | "I2IP.S8.S32.SAT") && x.len() == 4 => {
                let ty = if s == "I2IP.U8.S32.SAT" { "u8" } else { "s8" };
                line!(
                    "cvt.pack.sat.{ty}.s32.b32 {}, {}, {}, {}",
                    r!(0),
                    r!(1),
                    r!(2),
                    r!(3)
                )
            }
            "SGXT" if s == "SGXT.U32" && get(2)?.starts_with('R') => {
                line!("bfe.u32 {}, {}, 0, {}", r!(0), r!(1), r!(2))
            }
            "SGXT" if matches!(s, "SGXT" | "SGXT.U32") => {
                let n = num(get(2)?)?;
                pass((0..32).contains(&n), "SGXT immediate")?;
                let a = v!(1);
                if s == "SGXT" {
                    line!("bfe.s32 {}, {a}, 0, {n}", r!(0))
                } else {
                    line!("and.b32 {}, {a}, {}", r!(0), (1u32 << n) - 1)
                }
            }
            "LDL" | "STL" => {
                pass(self.frame > 0, "unrecognized local stack frame")?;
                let load = root == "LDL";
                let mem = get(usize::from(load))?;
                let (base, uniform, offset) = indexed_address(
                    mem.strip_prefix('[')
                        .and_then(|v| v.strip_suffix(']'))
                        .ok_or("local address")?,
                )?;
                line!("add.u32 %ptr, {}, {}", reg(base)?, offset as u32);
                if let Some(ur) = uniform {
                    line!("add.u32 %ptr, %ptr, {}", reg(ur)?);
                }
                let register = get(usize::from(!load))?;
                let (words, ty) = match s {
                    "LDL" | "LDL.LU" | "STL" => (1, "u32"),
                    "LDL.U8" | "STL.U8" => (1, "u8"),
                    "LDL.U16" | "STL.U16" => (1, "u16"),
                    "LDL.64" | "LDL.LU.64" | "STL.64" => (2, "u32"),
                    "LDL.128" | "STL.128" => (4, "u32"),
                    _ => return Err(format!("unsupported {s}")),
                };
                for i in 0..words {
                    let r = next(register, i)?;
                    if load {
                        line!("ld.local.{ty} {r}, [%ptr+{}]", i * 4)
                    } else {
                        line!("st.local.{ty} [%ptr+{}], {r}", i * 4)
                    }
                }
            }
            "IABS" if s == "IABS" => {
                let a = v!(1);
                line!("abs.s32 {}, {a}", r!(0))
            }
            "FMNMX" if matches!(s, "FMNMX" | "FMNMX.NAN" | "FMNMX.FTZ" | "FMNMX.FTZ.NAN") => {
                let (a, b) = (f!(1), f!(2));
                let ftz = if s.contains(".FTZ") { ".ftz" } else { "" };
                let nan = if s.contains(".NAN") { ".NaN" } else { "" };
                let p = get(3)?;
                let (first, second) = if p.starts_with('!') {
                    ("max", "min")
                } else {
                    ("min", "max")
                };
                if p.trim_start_matches('!') == "PT" {
                    line!("{first}{ftz}{nan}.f32 {}, {a}, {b}", r!(0))
                } else {
                    line!("{first}{ftz}{nan}.f32 %tmp, {a}, {b}");
                    line!("{second}{ftz}{nan}.f32 %carry, {a}, {b}");
                    line!(
                        "selp.b32 {}, %tmp, %carry, {}",
                        r!(0),
                        reg(p.trim_start_matches('!'))?
                    )
                }
            }
            "IMNMX" => {
                let (a, b) = (v!(1), v!(2));
                line!("min.{sign} %tmp, {a}, {b}");
                line!("max.{sign} %carry, {a}, {b}");
                let q = pred(get(3)?)?;
                if let Some(q) = q.strip_prefix('!') {
                    line!("selp.b32 {}, %carry, %tmp, {q}", r!(0))
                } else {
                    line!("selp.b32 {}, %tmp, %carry, {q}", r!(0))
                }
            }

            "LEA" => {
                let j = if get(1)?.trim_start_matches('U').starts_with('P') {
                    2
                } else {
                    1
                };
                let (a, b) = (v!(j), v!(j + 1));
                let hi = s.contains(".HI");
                let ext = s.contains(".X");
                let k = num(get(x.len() - 1 - usize::from(ext))?)?;
                if hi {
                    let high = if s.contains(".SX32") {
                        line!("shr.s32 %carry, {a}, 31");
                        "%carry".to_owned()
                    } else {
                        v!(j + 2)
                    };
                    line!("mov.b64 %wide, {{{a}, {high}}}");
                    line!("shr.u64 %wide, %wide, {}", 32 - k);
                    line!("cvt.u32.u64 %tmp, %wide")
                } else {
                    line!("shl.b32 %tmp, {a}, {k}")
                }
                if ext {
                    line!("selp.u32 %carry, 1, 0, {}", pred(get(x.len() - 1)?)?);
                    line!("add.u32 %tmp, %tmp, %carry")
                }
                line!("add.u32 %carry, %tmp, {b}");
                if j == 2 {
                    line!("setp.lt.u32 {}, %carry, %tmp", r!(1))
                }
                if !matches!(get(0)?, "RZ" | "URZ") {
                    line!("mov.b32 {}, %carry", r!(0))
                }
            }
            "SHF" => {
                let (a, b, c) = (v!(1), v!(2), v!(3));
                if matches!(s, "SHF.L.W.U32.HI" | "SHF.R.W.U32") {
                    let dir = if s.contains(".L.") { "l" } else { "r" };
                    line!("shf.{dir}.wrap.b32 {}, {a}, {c}, {b}", r!(0))
                } else if s.ends_with("64.HI") || s.ends_with("64") || s == "SHF.L.U32.HI" {
                    line!("mov.b64 %wide, {{{a}, {c}}}");
                    if s.contains(".L.") {
                        line!("shl.b64 %wide, %wide, {b}");
                        line!("mov.b64 {{%tmp, {}}}, %wide", r!(0))
                    } else {
                        line!("shr.u64 %wide, %wide, {b}");
                        line!("cvt.u32.u64 {}, %wide", r!(0))
                    }
                } else if s.contains(".L.") {
                    line!("shl.b32 {}, {a}, {b}", r!(0))
                } else {
                    line!("shr.{sign} {}, {c}, {b}", r!(0))
                }
            }
            "LOP3" | "PLOP3" => {
                let isp = root == "PLOP3";
                let j = if isp || x.len() == 7 { 2 } else { 1 };
                pass(
                    matches!(s, "PLOP3.LUT" | "LOP3.LUT" | "LOP3.LUT.PAND"),
                    "unsupported LUT modifier",
                )?;
                pass(x.len() == j + 5, "LUT operand count")?;
                let lut = u8::try_from(num(get(j + 3)?)?).map_err(|_| "invalid LUT")?;
                let mut data = Vec::new();
                for idx in j..j + 3 {
                    if isp {
                        let t = self.temp();
                        let source = get(idx)?;
                        if let Some(base) = source.trim_start_matches('!').strip_suffix(".SIGN") {
                            pass(base.starts_with('R'), "sign source register")?;
                            line!("shr.s32 {t}, {}, 31", reg(base)?);
                            if source.starts_with('!') {
                                line!("not.b32 {t}, {t}");
                            }
                            data.push(t);
                            continue;
                        }
                        let (yes, no) = if source.starts_with('!') {
                            ("0", "0xffffffff")
                        } else {
                            ("0xffffffff", "0")
                        };
                        line!(
                            "selp.u32 {t}, {yes}, {no}, {}",
                            reg(source.trim_start_matches('!'))?
                        );
                        data.push(t)
                    } else {
                        data.push(v!(idx))
                    }
                }
                self.emit_lut(lut, &data);
                if j == 2 && !matches!(get(0)?, "PT" | "UPT") {
                    if isp || (s == "LOP3.LUT" && matches!(get(6)?, "!PT" | "!UPT")) {
                        line!("setp.ne.u32 {}, %tmp, 0", r!(0))
                    } else {
                        let comb = if s.ends_with(".PAND") { "and" } else { "or" };
                        let q = pred(get(6)?)?;
                        line!("setp.ne.{comb}.u32 {}, %tmp, 0, {q}", r!(0))
                    }
                }
                if isp {
                    let second =
                        u8::try_from(num(get(6)?)?).map_err(|_| "invalid secondary LUT")?;
                    if !matches!(get(1)?, "PT" | "UPT") {
                        // Both tables read the saved inputs, even if a destination aliases a source.
                        self.emit_lut(second, &data);
                        line!("setp.ne.u32 {}, %tmp, 0", r!(1))
                    }
                }
                if !isp && !matches!(get(j - 1)?, "RZ" | "URZ") {
                    line!("mov.b32 {}, %tmp", r!(j - 1))
                }
            }
            "R2P" if matches!(x, ["PR", _, _]) && op == "R2P" => {
                let (src, shift) = match get(1)?.split_once(".B") {
                    Some((r, b)) if matches!(b, "0" | "1" | "2" | "3") => (reg(r)?, 8*num(b)?),
                    None => (r!(1), 0),
                    _ => return Err("predicate source byte".into()),
                };
                let mask = num(get(2)?)?;
                pass((0..128).contains(&mask), "predicate mask")?;
                for bit in 0..7 {
                    if mask & (1 << bit) != 0 {
                        line!("and.b32 %tmp, {src}, {}", 1u32 << (bit + shift));
                        line!("setp.ne.u32 %p{bit}, %tmp, 0");
                    }
                }
            }
            "P2R" | "P2UR"
                if matches!(
                    (op, x),
                    ("P2R", [_, "PR", "RZ", _]) | ("UP2UR", [_, "UPR", "URZ", _])
                ) =>
            {
                let bank = if op == "UP2UR" { "q" } else { "p" };
                let mask = num(get(3)?)?;
                line!("mov.u32 {}, 0", r!(0));
                for bit in 0..7 {
                    if mask & (1 << bit) != 0 {
                        line!("@%{bank}{bit} or.b32 {}, {}, {}", r!(0), r!(0), 1 << bit)
                    }
                }
            }
            "F2F" if s == "F2F.F32.F64" => {
                let src = self.double_operand(get(1)?)?;
                line!("cvt.rn.f32.f64 {}, {src}", r!(0))
            }
            "F2F" if s == "F2F.F64.F32" => {
                line!("cvt.f64.f32 %wide, {}", f!(1));
                line!("mov.b64 {}, %wide", pair(get(0)?)?)
            }
            "F2F" if matches!(s, "F2F.F16.F32" | "F2F.BF16.F32") => {
                let ty = if s.contains("BF16") { "bf16" } else { "f16" };
                line!("cvt.rn.{ty}.f32 %ha, {}", f!(1));
                line!("mov.b32 {}, {{%ha, 0}}", r!(0))
            }
            "F2FP" if s.ends_with(".PACK_AB") => {
                let ty = if s.contains("BF16") { "bf16" } else { "f16" };
                line!("cvt.rn.{ty}.f32 %ha, {}", f!(1));
                line!("cvt.rn.{ty}.f32 %hb, {}", f!(2));
                line!("mov.b32 {}, {{%hb, %ha}}", r!(0))
            }
            "VHMNMX" if matches!(s, "VHMNMX" | "VHMNMX.NAN") && x.len() == 5 => {
                let op = match get(4)? {
                    "PT" => "min",
                    "!PT" => "max",
                    _ => return Err("half min/max selector".into()),
                };
                let nan = if s.ends_with(".NAN") { ".NaN" } else { "" };
                line!("{op}{nan}.f16x2 %tmp, {}, {}", r!(1), r!(2));
                line!("{op}{nan}.f16x2 {}, %tmp, {}", r!(0), r!(3));
            }
            "HMNMX2" if matches!(s, "HMNMX2" | "HMNMX2.NAN") => {
                let op = match get(3)? {
                    "PT" => "min",
                    "!PT" => "max",
                    _ => return Err("half min/max selector".into()),
                };
                self.packed_halves(get(1)?, get(2)?)?;
                let nan = if s.ends_with(".NAN") { ".NaN" } else { "" };
                line!("{op}{nan}.f16x2 {}, %tmp, %nt", r!(0));
            }
            "HADD2"
                if matches!(s, "HADD2" | "HADD2.BF16")
                    && matches!(get(2)?, "-RZ.H0_H0" | "-RZ")
                    && get(1)?.starts_with('-')
                    && !get(1)?.contains('|') =>
            {
                let src = get(1)?.strip_prefix('-').ok_or("negative half")?;
                if let Some((base, lane)) = src.split_once('.') {
                    pass(matches!(lane, "H0_H0" | "H1_H1"), "half swizzle")?;
                    line!("mov.b32 {{%ha, %hb}}, {}", reg(base)?);
                    let h = if lane == "H0_H0" { "%ha" } else { "%hb" };
                    line!("mov.b32 %tmp, {{{h}, {h}}}");
                    line!("xor.b32 {}, %tmp, 0x80008000", r!(0))
                } else {
                    line!("xor.b32 {}, {}, 0x80008000", r!(0), reg(src)?)
                }
            }
            "HADD2" if s == "HADD2.F32" && get(1)? == "-RZ" => {
                let (a, h) = get(2)?.split_once('.').ok_or("half")?;
                pass(matches!(h, "H0_H0" | "H1_H1"), "half swizzle")?;
                let src = a.strip_prefix('-').unwrap_or(a);
                line!("mov.b32 {{%ha, %hb}}, {}", reg(src)?);
                line!(
                    "cvt.f32.f16 {}, {}",
                    r!(0),
                    if h == "H0_H0" { "%ha" } else { "%hb" }
                );
                if src != a {
                    // Flip the sign after widening, including for signed zero.
                    line!("xor.b32 {}, {}, 0x80000000", r!(0), r!(0));
                }
            }
            "HADD2" | "HMUL2" => {
                self.packed_halves(get(1)?, get(2)?)?;
                let op = if root == "HMUL2" { "mul" } else { "add" };
                let ty = if s.contains("BF16") {
                    "bf16x2"
                } else {
                    "f16x2"
                };
                line!("{op}.{ty} {}, %tmp, %nt", r!(0))
            }
            "PRMT" if matches!(s, "PRMT.F4E" | "PRMT.B4E") => {
                let (a, selector, b) = (v!(1), v!(2), v!(3));
                // Convert the two-bit mode selector to four generic byte indices.
                line!("and.b32 %tmp, {selector}, 3");
                line!("mul.lo.u32 %tmp, %tmp, 0x1111");
                let base = if s == "PRMT.F4E" { "0x3210" } else { "0x5670" };
                line!("add.u32 %tmp, %tmp, {base}");
                line!("and.b32 %tmp, %tmp, 0x7777");
                line!("prmt.b32 {}, {a}, {b}, %tmp", r!(0))
            }
            "PRMT" if s == "PRMT" => line!("prmt.b32 {}, {}, {}, {}", r!(0), v!(1), v!(3), v!(2)),
            "FLO" if matches!(s, "FLO" | "FLO.SH" | "FLO.U32" | "FLO.U32.SH") => {
                let mut a = v!(1);
                if !s.contains(".U32") {
                    line!("shr.s32 %carry, {a}, 31");
                    line!("xor.b32 %carry, %carry, {a}");
                    a = "%carry".into();
                }
                line!("clz.b32 %tmp, {a}");
                if s.ends_with(".SH") {
                    line!("setp.eq.u32 %cond, %tmp, 32");
                    line!("selp.b32 {}, 0xffffffff, %tmp, %cond", r!(0))
                } else {
                    line!("sub.u32 {}, 31, %tmp", r!(0))
                }
            }
            "POPC" => line!("popc.b32 {}, {}", r!(0), v!(1)),
            "BREV" => line!("brev.b32 {}, {}", r!(0), v!(1)),
            "DADD" | "DMUL" | "DFMA" => {
                let round = match s.split_once('.').map(|(_, m)| m) {
                    None | Some("RN") => "rn",
                    Some("RM") => "rm",
                    Some("RP") => "rp",
                    Some("RZ") => "rz",
                    _ => return Err(format!("unsupported {s}")),
                };
                let a = self.double_operand(get(1)?)?;
                line!("mov.b64 %prod, {a}");
                let b = self.double_operand(get(2)?)?;
                if root == "DFMA" {
                    line!("mov.b64 %double_b, {b}");
                    let c = self.double_operand(get(3)?)?;
                    line!("fma.{round}.f64 %wide, %prod, %double_b, {c}")
                } else {
                    let op = if root == "DADD" { "add" } else { "mul" };
                    line!("{op}.{round}.f64 %wide, %prod, {b}")
                }
                line!("mov.b64 {}, %wide", pair(get(0)?)?)
            }
            "LD" | "ST" | "LDG" | "STG" | "LDS" | "STS" => {
                let load = root.starts_with("LD");
                let shared = root.ends_with('S');
                let t = get(usize::from(!load))?;
                let mem = get(usize::from(load))?.trim_matches(['[', ']']);
                let (base, uniform, off) = indexed_address(mem)?;
                // Onesweep polls and publishes inter-block progress through
                // STRONG.SYS words. Keep each access observable across retries.
                let space = if shared {
                    "shared"
                } else if matches!(s, "LDG.E.STRONG.SYS" | "STG.E.STRONG.SYS") {
                    "volatile.global"
                } else {
                    "global"
                };
                let adr = if shared {
                    self.shared = true;
                    let (r, m) = base.split_once(".X").unwrap_or((base, "1"));
                    if r.is_empty() {
                        line!("mov.u32 %ptr, %smem")
                    } else {
                        line!("mad.lo.u32 %ptr, {}, {}, %smem", reg(r)?, num(m)?)
                    }
                    if let Some(ur) = uniform {
                        line!("add.u32 %ptr, %ptr, {}", reg(ur)?);
                    }
                    "%ptr"
                } else {
                    self.addr64(base.trim_end_matches(".64"))?;
                    if let Some(ur) = uniform {
                        pass(base.ends_with(".64"), "global index width")?;
                        line!("mov.b64 %prod, {}", pair(ur)?);
                        line!("add.u64 %wide, %wide, %prod");
                    }
                    "%wide"
                };
                let ty = if s.contains(".U8") {
                    "u8"
                } else if s.contains(".U16") {
                    "u16"
                } else if s.contains(".S16") {
                    "s16"
                } else if s.contains(".S8") {
                    "s8"
                } else {
                    "u32"
                };
                let (width, values) = if s.contains(".128") {
                    (
                        "v4.",
                        format!(
                            "{{{}, {}, {}, {}}}",
                            reg(t)?,
                            next(t, 1)?,
                            next(t, 2)?,
                            next(t, 3)?
                        ),
                    )
                } else if s.contains(".64") {
                    ("v2.", pair(t)?)
                } else {
                    ("", reg(t)?)
                };
                if s.contains(".STRONG") {
                    line!("membar.gl")
                }
                // Fold the displacement in 32 bits before converting the
                // rebased shared address to a backend pointer.
                let off = if self.compact_kv && shared && off > 0 && !load {
                    line!("add.u32 %ptr, %ptr, {off}");
                    0
                } else {
                    off
                };
                if root == "ST" {
                    line!("st.{width}{ty} [{adr}+{off}], {values}")
                } else if s == "LDG.E.CONSTANT" || root == "LD" {
                    line!("ld.{width}{ty} {values}, [{adr}+{off}]")
                } else if load {
                    line!("ld.{space}.{width}{ty} {values}, [{adr}+{off}]")
                } else {
                    line!("st.{space}.{width}{ty} [{adr}+{off}], {values}")
                }
                if s.contains(".STRONG") {
                    line!("membar.gl")
                }
            }
            "HFMA2" if s.ends_with(".MMA") && get(1)? == "-RZ" && get(2)? == "RZ" => {
                line!("mov.b32 {}, {}", r!(0), self.raw)
            }
            "HFMA2" if matches!(s, "HFMA2" | "HFMA2.BF16_V2") => {
                self.pack_half(get(1)?, "%tmp")?;
                self.pack_half(get(2)?, "%nt")?;
                self.pack_half(get(3)?, "%carry")?;
                let ty = if s.contains("BF16") {
                    "bf16x2"
                } else {
                    "f16x2"
                };
                line!("fma.rn.{ty} {}, %tmp, %nt, %carry", r!(0));
            }
            "HFMA2" if s == "HFMA2.MMA" => {
                // cuobjdump splits the packed multiplier into two decimal lanes.
                let addend = match x {
                    [_, _, hi, lo, c] if hi.parse::<f32>().is_ok() && lo.parse::<f32>().is_ok() => {
                        line!("mov.b32 %nt, {}", self.raw);
                        *c
                    }
                    [_, _, b, c] => {
                        self.pack_half(b, "%nt")?;
                        *c
                    }
                    _ => return Err("HFMA2.MMA operands".into()),
                };
                // ZLUDA's packed FP16 FMA can lose a subnormal after cancellation.
                // FP64 retains the half product and the addend through cancellation
                // and resolves halfway cases before rounding each result to FP16.
                self.pack_half(get(1)?, "%tmp")?;
                if matches!(addend, "-RZ" | "RZ" | "-URZ" | "URZ") {
                    line!("mov.b32 %carry, 0");
                } else {
                    self.pack_half(addend, "%carry")?;
                }
                line!("mov.b32 %ptr, %tmp");
                line!("mov.b32 %half_mul, %nt");
                for lane in ["%ha", "%hb"] {
                    for (src, wide) in [
                        ("%ptr", "%wide"),
                        ("%half_mul", "%prod"),
                        ("%carry", "%double_b"),
                    ] {
                        line!("mov.b32 {{%ha, %hb}}, {src}");
                        line!("cvt.f64.f16 {wide}, {lane}");
                    }
                    line!("fma.rn.f64 %wide, %wide, %prod, %double_b");
                    line!("cvt.rn.f16.f64 %ha, %wide");
                    if lane == "%ha" {
                        line!("mov.b32 %tmp, {{%ha, 0}}");
                    } else {
                        line!("mov.b32 %nt, {{0, %ha}}");
                    }
                }
                line!("or.b32 {}, %tmp, %nt", r!(0));
            }
            "IDP"
                if matches!(
                    s,
                    "IDP.2A.HI.S16.S8"
                        | "IDP.2A.LO.S16.S8"
                        | "IDP.2A.HI.U16.U8"
                        | "IDP.2A.LO.U16.U8"
                        | "IDP.4A.S8.S8"
                        | "IDP.4A.U8.U8"
                ) =>
            {
                let op = if s.contains(".2A.HI.") {
                    "dp2a.hi"
                } else if s.contains(".2A.LO.") {
                    "dp2a.lo"
                } else {
                    "dp4a"
                };
                let ty = if s.contains(".U8") {
                    "u32.u32"
                } else {
                    "s32.s32"
                };
                line!("{op}.{ty} {}, {}, {}, {}", r!(0), r!(1), r!(2), r!(3));
            }
            "VABSDIFF" | "VABSDIFF4" => {
                let ty = if s.contains(".S32") { "s32" } else { "u32" };
                line!("sad.{ty} {}, {}, {}, {}", r!(0), v!(1), v!(2), v!(3));
            }
            "BMSK" if s == "BMSK" => {
                line!("shl.b32 %tmp, 0xffffffff, {}", r!(2));
                line!("not.b32 %tmp, %tmp");
                line!("shl.b32 {}, %tmp, {}", r!(0), r!(1));
            }
            "HSET2" if matches!(s, "HSET2.GTU.AND" | "HSET2.BF.GT.AND") && get(3)? == "PT" => {
                self.packed_halves(get(1)?, get(2)?)?;
                let cmp = if s.contains(".BF.") {
                    "gt.f16x2"
                } else {
                    "gtu.u32"
                };
                line!("set.{cmp}.f16x2 {}, %tmp, %nt", r!(0));
            }
            "HSETP2" if x.len() == 5 && get(4)? == "PT" => {
                self.packed_halves(get(2)?, get(3)?)?;
                let mut parts = s.split('.');
                let _ = parts.next();
                let cmp = parts.next().ok_or("half comparison")?.to_ascii_lowercase();
                let comb = parts.next().unwrap_or("and").to_ascii_lowercase();
                line!("setp.{cmp}.f16x2 %cond, %tmp, %nt");
                line!("{comb}.pred {}, %cond, %yes", pred(get(0)?)?);
                if get(1)? != "PT" {
                    return Err("half comparison predicate".into());
                }
            }
            "FRND" => {
                let mut rnd = "rni";
                let mut ty = "f32";
                let mut ftz = "";
                for modifier in s.split('.').skip(1) {
                    match modifier {
                        "F64" => ty = "f64",
                        "FTZ" => ftz = ".ftz",
                        "TRUNC" => rnd = "rzi",
                        "FLOOR" => rnd = "rmi",
                        "CEIL" => rnd = "rpi",
                        _ => return Err("FRND modifier".into()),
                    }
                }
                if ty == "f64" {
                    pass(ftz.is_empty(), "double FTZ")?;
                    let src = self.double_operand(get(1)?)?;
                    line!("cvt.{rnd}.f64.f64 %wide, {src}");
                    line!("mov.b64 {}, %wide", pair(get(0)?)?);
                } else {
                    line!("cvt.{rnd}{ftz}.f32.f32 {}, {}", r!(0), f!(1));
                }
            }
            "I2F" if matches!(s, "I2F.U8" | "I2F.U16") && get(1)?.contains('.') => {
                let (src, selector) = get(1)?.split_once('.').ok_or("I2F selector")?;
                let (width, lane) = match (s, selector.as_bytes()) {
                    ("I2F.U8", [b'B', n @ b'0'..=b'3']) => (8, n - b'0'),
                    ("I2F.U16", [b'H', n @ b'0'..=b'1']) => (16, n - b'0'),
                    _ => return Err("I2F selector".into()),
                };
                line!("bfe.u32 %tmp, {}, {}, {width}", reg(src)?, width * lane);
                line!("cvt.rn.f32.u32 {}, %tmp", r!(0));
            }
            "I2F" if s == "I2F.U8" => {
                line!("and.b32 %tmp, {}, 255", v!(1));
                line!("cvt.rn.f32.u32 {}, %tmp", r!(0));
            }
            "I2FP" if matches!(s, "I2FP.F32.U32" | "I2FP.F32.S32") => {
                let ty = if s.ends_with(".U32") { "u32" } else { "s32" };
                line!("cvt.rn.f32.{ty} {}, {}", r!(0), v!(1))
            }
            "I2F" => {
                let ty = if s.contains(".U32") {
                    "u32"
                } else if s.contains(".S16") {
                    "s16"
                } else if s.contains(".U16") {
                    "u16"
                } else {
                    "s32"
                };
                if matches!(s, "I2F.F64" | "I2F.F64.U32") {
                    line!("cvt.rn.f64.{ty} %wide, {}", v!(1));
                    line!("mov.b64 {}, %wide", pair(get(0)?)?);
                    return Ok(());
                }
                if s.contains("64") {
                    self.addr64(get(1)?)?;
                    let ty = if s.contains("U64") { "u64" } else { "s64" };
                    let rnd = if s.ends_with(".RP") { "rp" } else { "rn" };
                    if s.contains("F64") {
                        line!("cvt.{rnd}.f64.{ty} %wide, %wide");
                        line!("mov.b64 {}, %wide", pair(get(0)?)?)
                    } else {
                        line!("cvt.{rnd}.f32.{ty} {}, %wide", r!(0))
                    }
                    return Ok(());
                }
                let rnd = if s.ends_with(".RP") { "rp" } else { "rn" };
                line!("cvt.{rnd}.f32.{ty} {}, {}", r!(0), v!(1))
            }
            "F2I" if s == "F2I.U64.F16.TRUNC" => {
                let src = v!(1);
                line!("mov.b32 {{%ha, %hb}}, {src}");
                line!("cvt.f32.f16 %tmp, %ha");
                line!("cvt.rzi.u64.f32 %wide, %tmp");
                line!("mov.b64 {}, %wide", pair(get(0)?)?)
            }
            "F2I" => {
                let rnd = if s.contains(".FLOOR") {
                    "rmi"
                } else if s.contains(".CEIL") {
                    "rpi"
                } else if s.contains(".TRUNC") {
                    "rzi"
                } else {
                    "rni"
                };
                if s.contains("64") {
                    let ty = if s.contains("U64") { "u64" } else { "s64" };
                    if s.contains("F64") {
                        self.addr64(get(1)?)?;
                        line!("cvt.{rnd}.{ty}.f64 %wide, %wide")
                    } else {
                        line!("cvt.{rnd}.{ty}.f32 %wide, {}", f!(1))
                    }
                    line!("mov.b64 {}, %wide", pair(get(0)?)?);
                    return Ok(());
                }
                let ftz = if s.contains(".FTZ") { ".ftz" } else { "" };
                line!("cvt.{rnd}{ftz}.{sign}.f32 {}, {}", r!(0), f!(1))
            }
            "TEX" | "TLD" | "TLD4"
                if matches!(
                    s,
                    "TEX.SCR.LL"
                        | "TEX.SCR.B.LL"
                        | "TLD.SCR.LZ"
                        | "TLD4.SCR.R"
                        | "TLD4.SCR.G"
                        | "TLD4.SCR.B"
                        | "TLD4.SCR.A"
                ) =>
            {
                self.texture(s, x)?
            }
            "SULD" if s.starts_with("SULD.") => self.surface(s, x)?,
            "PMTRIG" => line!("pmevent {}", v!(0)),
            "MUFU" if matches!(s, "MUFU.EX2.F16" | "MUFU.TANH.F16") => {
                self.pack_half(get(1)?, "%tmp")?;
                line!("mov.b32 {{%ha, %hb}}, %tmp");
                line!("cvt.f32.f16 %tmp, %ha");
                let op = if s.contains("TANH") { "tanh" } else { "ex2" };
                line!("{op}.approx.f32 %tmp, %tmp");
                line!("cvt.rn.f16.f32 %ha, %tmp");
                line!("mov.b32 {}, {{%ha, 0}}", r!(0))
            }
            "MUFU" if matches!(s, "MUFU.SIN" | "MUFU.COS") => {
                // SM80 takes turns. Reduce before multiplying by 2*pi so whole
                // turns remain exact even when the input has a large exponent.
                let src = f!(1);
                line!("cvt.rni.ftz.f32.f32 %tmp, {src}");
                line!("sub.rn.ftz.f32 %tmp, {src}, %tmp");
                if s == "MUFU.SIN" {
                    line!("setp.eq.f32 %cond, %tmp, 0f00000000");
                    line!("@%cond and.b32 %tmp, {src}, 0x80000000");
                }
                line!("mul.rn.ftz.f32 %tmp, %tmp, 0f40c90fdb");
                let op = if s == "MUFU.SIN" { "sin" } else { "cos" };
                line!("{op}.approx.ftz.f32 {}, %tmp", r!(0));
            }
            "MUFU" if matches!(s, "MUFU.RCP64H" | "MUFU.RSQ64H") => {
                let op = if s == "MUFU.RCP64H" { "rcp" } else { "rsqrt" };
                line!("mov.b64 %wide, {{0, {}}}", v!(1));
                line!("{op}.approx.ftz.f64 %wide, %wide");
                line!("mov.b64 {{%tmp, {}}}, %wide", r!(0));
            }
            "REDUX" if matches!(s, "REDUX" | "REDUX.OR" | "REDUX.XOR") => {
                // Broadcast each active lane once, including noncontiguous masks.
                let (op, identity) = match s {
                    "REDUX" => ("and", "0xffffffff"),
                    "REDUX.OR" => ("or", "0"),
                    _ => ("xor", "0"),
                };
                let src = r!(1);
                line!("activemask.b32 %tmp");
                line!("mov.b32 %nt, %tmp");
                line!("mov.b32 %carry, {identity}");
                writeln!(self.body, "redux{pc}:").unwrap();
                line!("brev.b32 %ptr, %nt");
                line!("clz.b32 %ptr, %ptr");
                line!("shfl.sync.idx.b32 %ptr, {src}, %ptr, 31, %tmp");
                line!("{op}.b32 %carry, %carry, %ptr");
                line!("sub.u32 %ptr, %nt, 1");
                line!("and.b32 %nt, %nt, %ptr");
                line!("setp.ne.u32 %cond, %nt, 0");
                line!("@%cond bra redux{pc}");
                line!("mov.b32 {}, %carry", r!(0));
            }
            "REDUX" => {
                let op = match s {
                    "REDUX.SUM" | "REDUX.SUM.S32" => "add.u32",
                    "REDUX.MIN" => "min.u32",
                    "REDUX.MAX" => "max.u32",
                    "REDUX.MIN.S32" => "min.s32",
                    "REDUX.MAX.S32" => "max.s32",
                    _ => return Err(format!("unsupported {s}")),
                };
                line!("activemask.b32 %tmp");
                line!("redux.sync.{op} {}, {}, %tmp", r!(0), v!(1));
            }
            "MUFU" => {
                let op = match s {
                    "MUFU.SQRT" => "sqrt.approx.ftz",
                    "MUFU.LG2" => "lg2.approx.ftz",
                    "MUFU.TANH" => "tanh.approx",
                    "MUFU.EX2" => "ex2.approx.ftz",
                    "MUFU.RCP" => "rcp.approx.ftz",
                    "MUFU.RSQ" => "rsqrt.approx.ftz",
                    _ => return Err("MUFU".into()),
                };
                line!("{op}.f32 {}, {}", r!(0), f!(1))
            }
            "FMUL" if s == "FMUL.D2" => {
                // A binary32 product fits exactly in binary64. Apply the scale
                // before the single rounding back to binary32, including at overflow.
                line!("cvt.f64.f32 %wide, {}", f!(1));
                line!("cvt.f64.f32 %prod, {}", f!(2));
                line!("mul.rn.f64 %wide, %wide, %prod");
                line!("mul.rn.f64 %wide, %wide, 0d3fe0000000000000");
                line!("cvt.rn.f32.f64 {}, %wide", r!(0));
            }
            "FADD" | "FMUL" | "FFMA" => {
                let rnd = match s.split('.').nth(1) {
                    Some("RM") => "rm",
                    Some("RP") => "rp",
                    Some("RZ") => "rz",
                    _ => "rn",
                };
                let extra = match (s.contains(".FTZ"), s.contains(".SAT")) {
                    (true, true) => ".ftz.sat",
                    (true, false) => ".ftz",
                    (false, true) => ".sat",
                    (false, false) => "",
                };
                let op = match root {
                    "FADD" => "add",
                    "FMUL" => "mul",
                    _ => "fma",
                };
                let args = (1..x.len())
                    .map(|idx| self.val(x[idx], true))
                    .collect::<Res<Vec<_>>>()?;
                line!("{op}.{rnd}{extra}.f32 {}, {}", r!(0), args.join(", "))
            }
            "FCHK" => {
                let a = f!(1);
                let b = f!(2);
                for (src, p) in [(a, "%cond"), (b, "%negp")] {
                    line!("and.b32 %tmp, {src}, 0x7f800000");
                    line!("sub.u32 %tmp, %tmp, 0x800000");
                    line!("setp.ge.u32 {p}, %tmp, 0x7e800000");
                }
                line!("or.pred {}, %cond, %negp", r!(0));
            }
            "SHFL" => {
                let op = s.split('.').nth(1).ok_or("shuffle")?.to_ascii_lowercase();
                let dst = if get(0)? == "PT" {
                    r!(1)
                } else {
                    format!("{}|{}", r!(1), r!(0))
                };
                line!(
                    "shfl.sync.{op}.b32 {dst}, {}, {}, {}, 0xffffffff",
                    v!(2),
                    v!(3),
                    v!(4)
                )
            }
            "NANOSLEEP" => line!("nanosleep.u32 {}", v!(0)),
            "ERRBAR" | "CCTL" => line!("membar.gl"),
            "HMMA" if s == "HMMA.1688.F32.TF32" && x.len() == 4 => {
                // TF32 operands already carry the rounded bit pattern. Lane
                // 4*r+t contributes A[r+8*i,t+4*j] and B[t+4*j,r].
                let a = x[1].strip_prefix('-').unwrap_or(x[1]);
                let b = x[2].strip_prefix('-').unwrap_or(x[2]);
                pass(register_pair_base(x[0]) && register_pair_base(a)
                    && register_pair_base(b), "TF32 fragments")?;
                line!("mov.u32 %t0, %laneid");
                line!("and.b32 %t1, %t0, 28");
                line!("and.b32 %t2, %t0, 3");
                line!("shl.b32 %t2, %t2, 3");
                for n in 0..4 {
                    line!("mov.b32 %t{}, {}", 8+n, next(x[3],n)?);
                }
                for k in 0..8 {
                    line!("add.u32 %t3, %t1, {}", k%4);
                    for i in 0..2 {
                        line!("shfl.sync.idx.b32 %t{}, {}, %t3, 31, 0xffffffff",
                            4+i, next(a, 2*(k/4)+i)?);
                    }
                    for j in 0..2 {
                        line!("add.u32 %t3, %t2, {}", 4*j+k%4);
                        line!("shfl.sync.idx.b32 %t6, {}, %t3, 31, 0xffffffff", next(b,k/4)?);
                        if x[1].starts_with('-') != x[2].starts_with('-') {
                            line!("neg.f32 %t6, %t6");
                        }
                        for i in 0..2 {
                            let dst = 8 + i*2 + j;
                            line!("fma.rn.f32 %t{dst}, %t{}, %t6, %t{dst}", 4+i);
                        }
                    }
                }
                for n in 0..4 {
                    line!("mov.b32 {}, %t{}", next(x[0],n)?, 8+n);
                }
            }
            "DMMA" if s == "DMMA.884" && x.len() == 4 => {
                // m8n8k4 row.col: lane 4*r+t owns A[r,t], B[t,r] and
                // D[r,2*t:2*t+2]. Delay both writes in case D aliases A/B.
                pass(register_pair_base(x[0]), "DMMA destination")?;
                let a = x[1].strip_prefix('-').unwrap_or(x[1]);
                let b = x[2].strip_prefix('-').unwrap_or(x[2]);
                pass(register_pair_base(a) && register_pair_base(b), "DMMA operands")?;
                line!("mov.u32 %t0, %laneid");
                line!("and.b32 %t1, %t0, 28");
                line!("and.b32 %t2, %t0, 3");
                line!("shl.b32 %t2, %t2, 3");
                for j in 0..2 {
                    if x[3] == "RZ" {
                        line!("mov.b64 %dm{j}, 0");
                    } else {
                        line!("mov.b64 %dm{j}, {{{}, {}}}", next(x[3], 2*j)?, next(x[3], 2*j+1)?);
                    }
                }
                for k in 0..4 {
                    line!("add.u32 %t3, %t1, {k}");
                    for half in 0..2 {
                        line!("shfl.sync.idx.b32 %t{}, {}, %t3, 31, 0xffffffff", 4+half, next(a, half)?);
                    }
                    line!("mov.b64 %wide, {{%t4, %t5}}");
                    if x[1].starts_with('-') != x[2].starts_with('-') {
                        line!("neg.f64 %wide, %wide");
                    }
                    for j in 0..2 {
                        line!("add.u32 %t3, %t2, {}", j*4+k);
                        for half in 0..2 {
                            line!("shfl.sync.idx.b32 %t{}, {}, %t3, 31, 0xffffffff", 6+half, next(b, half)?);
                        }
                        line!("mov.b64 %prod, {{%t6, %t7}}");
                        line!("fma.rn.f64 %dm{j}, %wide, %prod, %dm{j}");
                    }
                }
                for j in 0..2 {
                    line!("mov.b64 {{{}, {}}}, %dm{j}", next(x[0], 2*j)?, next(x[0], 2*j+1)?);
                }
            }
            "HMMA" | "IMMA"
                if matches!(
                    s,
                    "HMMA.16816.F32" | "HMMA.1688.F32" | "HMMA.16816.F32.BF16"
                    | "HMMA.1688.F32.BF16" | "IMMA.16832.S8.S8"
                ) =>
            {
                let (kind, a, b) = match s {
                    "IMMA.16832.S8.S8" => (
                        "m16n8k32.row.col.s32.s8.s8.s32",
                        get(1)?.strip_suffix(".ROW").ok_or("A layout")?,
                        get(2)?.strip_suffix(".COL").ok_or("B layout")?,
                    ),
                    "HMMA.16816.F32" | "HMMA.1688.F32" =>
                        ("m16n8k16.row.col.f32.f16.f16.f32", get(1)?, get(2)?),
                    _ => ("m16n8k16.row.col.f32.bf16.bf16.f32", get(1)?, get(2)?),
                };
                let acc = if matches!(get(3)?, "RZ" | "URZ") {
                    for i in 0..4 {
                        line!("mov.b32 %t{i}, 0");
                    }
                    "{%t0, %t1, %t2, %t3}".into()
                } else {
                    fragment(get(3)?, 4)?
                };
                let k8 = s.starts_with("HMMA.1688.");
                if k8 {
                    // FP32 accumulators occupy an aligned group of four.
                    let aligned = |r: &str| r.strip_prefix('R')
                        .and_then(|v| v.parse::<u8>().ok())
                        .is_some_and(|n| n % 4 == 0 && n <= 248);
                    pass(aligned(get(0)?) && (get(3)? == "RZ" || aligned(get(3)?)),
                         &format!("unsupported {s}"))?;
                }
                // ZLUDA accepts the K16 form. Its first two A registers
                // and first B register cover K=0..7. Zero the unused half.
                let (a, b) = if k8 {
                    line!("mov.b32 %t4, 0");
                    (format!("{{{}, {}, %t4, %t4}}", reg(a)?, next(a,1)?),
                     format!("{{{}, %t4}}", reg(b)?))
                } else {
                    (fragment(a, 4)?, fragment(b, 2)?)
                };
                line!(
                    "mma.sync.aligned.{kind} {}, {a}, {b}, {acc}",
                    fragment(get(0)?, 4)?
                );
            }
            "MOVM" if s == "MOVM.16.MT88" => {
                line!("movmatrix.sync.aligned.m8n8.trans.b16 {}, {}", r!(0), r!(1))
            }
            "LDGSTS" if copy_width(s).is_some() && matches!(x.len(), 2 | 3) => {
                let words = copy_width(s).unwrap();
                let mem = |i| -> Res<_> {
                    get(i)?
                        .strip_prefix('[')
                        .and_then(|v| v.strip_suffix(']'))
                        .ok_or_else(|| "copy address".into())
                };
                let (dst, shared_index, disp) = indexed_address(mem(0)?)?;
                let (src, uniform, off) = indexed_address(mem(1)?)?;
                self.shared = true;
                self.addr64(src.strip_suffix(".64").ok_or("copy source width")?)?;
                if let Some(ur) = uniform {
                    line!("mov.b64 %prod, {}", pair(ur)?);
                    line!("add.u64 %wide, %wide, %prod");
                }
                line!("add.u32 %ptr, %smem, {}", reg(dst)?);
                if let Some(ur) = shared_index {
                    line!("add.u32 %ptr, %ptr, {}", reg(ur)?);
                }
                let disp = if disp < 0 {
                    line!("sub.u32 %ptr, %ptr, {}", disp.unsigned_abs());
                    0
                } else if self.compact_kv && disp >= 8192 {
                    line!("add.u32 %ptr, %ptr, {disp}");
                    0
                } else {
                    disp
                };
                let guard = if let Some(p) = x.get(2) {
                    pass(matches!(p.as_bytes(), [b'P', b'0'..=b'6']), "copy predicate")?;
                    for i in 1..=words {
                        line!("mov.u32 %t{i}, 0");
                    }
                    format!("@{} ", pred(p)?)
                } else {
                    String::new()
                };
                let (ty, data) = match words {
                    1 => ("u32", "%t1"),
                    2 => ("v2.u32", "{%t1,%t2}"),
                    _ => ("v4.u32", "{%t1,%t2,%t3,%t4}"),
                };
                line!("{guard}ld.global.{ty} {data}, [%wide{off:+}]");
                line!("st.shared.{ty} [%ptr{disp:+}], {data}");
            }
            "LDSM" if matches!(s, "LDSM.16.M88.2" | "LDSM.16.M88.4" | "LDSM.16.MT88.4") => {
                let count = if s.ends_with(".2") { 2 } else { 4 };
                let transpose = if s.contains("MT88") { ".trans" } else { "" };
                let base = get(1)?
                    .strip_prefix('[')
                    .and_then(|v| v.strip_suffix(']'))
                    .ok_or("LDSM address")?;
                self.shared = true;
                let (base, uniform, disp) = indexed_address(base)?;
                line!("add.u32 %ptr, %smem, {}", reg(base)?);
                if let Some(ur) = uniform {
                    line!("add.u32 %ptr, %ptr, {}", reg(ur)?);
                }
                if disp != 0 {
                    line!("add.u32 %ptr, %ptr, {disp}");
                }
                line!(
                    "ldmatrix.sync.aligned.m8n8.x{count}{transpose}.shared.b16 {}, [%ptr]",
                    fragment(get(0)?, count)?
                );
            }
            "RED"
                if matches!(
                    s,
                    "RED.E.ADD.S32.STRONG.GPU"
                        | "RED.E.MAX.S32.STRONG.GPU"
                        | "RED.E.MIN.S32.STRONG.GPU"
                        | "RED.E.INC.STRONG.GPU"
                        | "RED.E.DEC.STRONG.GPU"
                        | "RED.E.AND.STRONG.GPU"
                        | "RED.E.OR.STRONG.GPU"
                        | "RED.E.XOR.STRONG.GPU"
                ) =>
            {
                let kind = match s.split('.').nth(2) {
                    Some("ADD") => "add.s32",
                    Some("MIN") => "min.s32",
                    Some("MAX") => "max.s32",
                    Some("INC") => "inc.u32",
                    Some("DEC") => "dec.u32",
                    Some("AND") => "and.b32",
                    Some("OR") => "or.b32",
                    _ => "xor.b32",
                };
                let (base, offset) = address(get(0)?.trim_matches(['[', ']']))?;
                let base = match base.strip_suffix(".64") {
                    Some(r) => r,
                    None if s == "RED.E.ADD.S32.STRONG.GPU" && register_pair_base(base) => base,
                    _ => return Err("reduction address width".into()),
                };
                self.addr64(base)?;
                line!("red.global.{kind} [%wide{offset:+}], {}", v!(1));
            }
            "ATOMG" if s == "ATOMG.E.EXCH.STRONG.GPU" && get(0)? == "PT" => {
                let (base, offset) = address(get(2)?.trim_matches(['[', ']']))?;
                self.addr64(base.strip_suffix(".64").ok_or("atomic address width")?)?;
                let dst = if get(1)? == "RZ" { self.temp() } else { r!(1) };
                line!("atom.global.exch.b32 {dst}, [%wide{offset:+}], {}", v!(3));
            }
            "RED"
                if matches!(
                    s,
                    "RED.E.ADD.STRONG.GPU"
                        | "RED.E.ADD.64.STRONG.GPU"
                        | "RED.E.ADD.F32.FTZ.RN.STRONG.GPU"
                        | "RED.E.ADD.F64.RN.STRONG.GPU"
                ) =>
            {
                let (base, offset) = address(get(0)?.trim_matches(['[', ']']))?;
                // Older cuobjdump renders RED.E FP32 register pairs as [Rn].
                let base = match base.strip_suffix(".64") {
                    Some(r) => r,
                    None if (s.contains(".F32.") || s.contains(".F64.")) && register_pair_base(base) => base,
                    _ => return Err("reduction address width".into()),
                };
                self.addr64(base)?;
                if s == "RED.E.ADD.F64.RN.STRONG.GPU" {
                    line!("mov.b64 %prod, {}", pair(get(1)?)?);
                    line!("red.global.add.f64 [%wide{offset:+}], %prod");
                } else if s == "RED.E.ADD.64.STRONG.GPU" {
                    line!("mov.b64 %prod, {}", pair(get(1)?)?);
                    line!("red.global.add.u64 [%wide{offset:+}], %prod");
                } else {
                    let ty = if s.contains(".F32.") { "f32" } else { "u32" };
                    line!("red.global.add.{ty} [%wide{offset:+}], {}", v!(1));
                }
            }
            "ATOM" | "ATOMG"
                if matches!(
                    s,
                    "ATOM.E.CAS.STRONG.GPU" | "ATOMG.E.CAS.STRONG.GPU" | "ATOM.E.INC.STRONG.GPU"
                ) && get(0)? == "PT" =>
            {
                let (base, offset) = address(get(2)?.trim_matches(['[', ']']))?;
                self.addr64(base.trim_end_matches(".64"))?;
                let dst = if get(1)? == "RZ" { self.temp() } else { r!(1) };
                let space = if root == "ATOM" { "" } else { ".global" };
                if s.contains(".CAS.") {
                    line!(
                        "atom{space}.cas.b32 {dst}, [%wide{offset:+}], {}, {}",
                        v!(3),
                        v!(4)
                    );
                } else {
                    line!("atom{space}.inc.u32 {dst}, [%wide{offset:+}], {}", v!(3));
                }
            }
            "ATOMS" if s == "ATOMS.POPC.INC.32" && get(0)? == "RZ" => {
                let mem = get(1)?
                    .strip_prefix('[')
                    .and_then(|v| v.strip_suffix(']'))
                    .ok_or("shared increment address")?;
                self.shared = true;
                let (base, uniform) = mem.split_once('+').ok_or("shared increment address")?;
                let (uniform, offset) = address(uniform)?;
                if let Some(index) = base.strip_suffix(".X4") {
                    line!("mad.lo.u32 %ptr, {}, 4, %smem", reg(index)?);
                } else {
                    line!("add.u32 %ptr, %smem, {}", reg(base)?);
                }
                if uniform != "URZ" {
                    pass(uniform.starts_with("UR"), "shared uniform address")?;
                    line!("add.u32 %ptr, %ptr, {}", reg(uniform)?);
                }
                line!("atom.shared.add.u32 %tmp, [%ptr{offset:+}], 1");
            }
            "ATOMS" if s == "ATOMS.CAST.SPIN.64" => {
                let mem = get(1)?
                    .strip_prefix('[')
                    .and_then(|v| v.strip_suffix(']'))
                    .ok_or("shared CAS address")?;
                let (base, off) = address(mem)?;
                self.shared = true;
                line!("add.u32 %ptr, %smem, {}", reg(base)?);
                // Snapshot both pairs before returning a 64-bit success flag.
                line!("mov.b64 %wide, {}", pair(get(2)?)?);
                line!("mov.b64 %prod, {}", pair(get(3)?)?);
                line!("atom.shared.cas.b64 %prod, [%ptr{off:+}], %wide, %prod");
                line!("setp.eq.u64 %cond, %prod, %wide");
                line!("selp.u32 {}, 1, 0, %cond", r!(0));
                line!("mov.b32 {}, 0", next(get(0)?, 1)?);
            }
            "ATOMS" if s == "ATOMS.CAST.SPIN" => {
                let mem = get(1)?
                    .strip_prefix('[')
                    .and_then(|v| v.strip_suffix(']'))
                    .ok_or("shared CAS address")?;
                let (base, off) = address(mem)?;
                self.shared = true;
                line!("add.u32 %ptr, %smem, {}", reg(base)?);
                line!(
                    "atom.shared.cas.b32 %tmp, [%ptr{off:+}], {}, {}",
                    r!(2),
                    r!(3)
                );
                line!("setp.eq.u32 %cond, %tmp, {}", r!(2));
                line!("selp.u32 {}, 1, 0, %cond", r!(0));
            }
            "ATOMS" if matches!(s, "ATOMS.ADD" | "ATOMS.ADD.S32") => {
                let (base, offset) = address(get(1)?.trim_matches(['[', ']']))?;
                self.shared = true;
                if let Some(index) = base.strip_suffix(".X4") {
                    line!("mad.lo.u32 %ptr, {}, 4, %smem", reg(index)?);
                } else {
                    let base = if base.is_empty() {
                        "0".into()
                    } else {
                        reg(base)?
                    };
                    line!("add.u32 %ptr, %smem, {base}");
                }
                let dst = if get(0)? == "RZ" { self.temp() } else { r!(0) };
                line!("atom.shared.add.u32 {dst}, [%ptr{offset:+}], {}", v!(2));
            }
            "ATOMS" if s == "ATOMS.ARRIVE.64" => {
                let (base, offset) = address(get(1)?.trim_matches(['[', ']']))?;
                self.shared = true;
                let base = if base.is_empty() {
                    "0".into()
                } else {
                    reg(base)?
                };
                line!("add.u32 %ptr, %smem, {base}");
                line!("mbarrier.arrive.shared.b64 %prod, [%ptr{offset:+}]");
                if get(0)? != "RZ" {
                    line!("mov.b64 {}, %prod", pair(get(0)?)?);
                }
            }
            "ATOMS" if s == "ATOMS.CAS" => {
                let (base, offset) = address(get(1)?.trim_matches(['[', ']']))?;
                self.shared = true;
                let base = if base.is_empty() {
                    "0".into()
                } else {
                    reg(base)?
                };
                line!("add.u32 %ptr, %smem, {base}");
                let dst = if get(0)? == "RZ" { self.temp() } else { r!(0) };
                line!(
                    "atom.shared.cas.b32 {dst}, [%ptr{offset:+}], {}, {}",
                    r!(2),
                    r!(3)
                );
            }
            "ATOMG" if s == "ATOMG.E.ADD.64.STRONG.GPU" && get(0)? == "PT" => {
                let (base, off) = address(get(2)?.trim_matches(['[', ']']))?;
                self.addr64(base.strip_suffix(".64").ok_or("atomic address width")?)?;
                line!("mov.b64 %prod, {}", pair(get(3)?)?);
                line!("atom.global.add.u64 %prod, [%wide+{off}], %prod");
                if get(1)? != "RZ" {
                    line!("mov.b64 {}, %prod", pair(get(1)?)?)
                }
            }
            "ATOMG" if s == "ATOMG.E.INC.STRONG.GPU" && get(0)? == "PT" => {
                let mem = get(2)?
                    .strip_prefix('[')
                    .and_then(|v| v.strip_suffix(']'))
                    .ok_or("atomic address")?;
                let (base, offset) = address(mem)?;
                self.addr64(base.strip_suffix(".64").ok_or("atomic address width")?)?;
                let dst = if get(1)? == "RZ" { self.temp() } else { r!(1) };
                line!("atom.global.inc.u32 {dst}, [%wide{offset:+}], {}", v!(3))
            }
            "ATOMG"
                if matches!(
                    s,
                    "ATOMG.E.ADD.STRONG.GPU"
                        | "ATOMG.E.ADD.S32.STRONG.GPU"
                        | "ATOMG.E.ADD.F32.FTZ.RN.STRONG.GPU"
                        | "ATOMG.E.MIN.STRONG.GPU"
                        | "ATOMG.E.MIN.S32.STRONG.GPU"
                        | "ATOMG.E.MAX.STRONG.GPU"
                        | "ATOMG.E.MAX.S32.STRONG.GPU"
                        | "ATOMG.E.AND.STRONG.GPU"
                        | "ATOMG.E.OR.STRONG.GPU"
                        | "ATOMG.E.XOR.STRONG.GPU"
                        | "ATOMG.E.DEC.STRONG.GPU"
                ) && get(0)? == "PT" =>
            {
                let (base, offset) = address(get(2)?.trim_matches(['[', ']']))?;
                self.addr64(base.strip_suffix(".64").ok_or("atomic address width")?)?;
                let addr = if offset == 0 {
                    "%wide".into()
                } else {
                    format!("%wide+{offset}")
                };
                let op = match s {
                    "ATOMG.E.MIN.S32.STRONG.GPU" => "min.s32",
                    "ATOMG.E.MIN.STRONG.GPU" => "min.u32",
                    "ATOMG.E.MAX.S32.STRONG.GPU" => "max.s32",
                    "ATOMG.E.MAX.STRONG.GPU" => "max.u32",
                    "ATOMG.E.AND.STRONG.GPU" => "and.b32",
                    "ATOMG.E.OR.STRONG.GPU" => "or.b32",
                    "ATOMG.E.XOR.STRONG.GPU" => "xor.b32",
                    "ATOMG.E.DEC.STRONG.GPU" => "dec.u32",
                    "ATOMG.E.ADD.F32.FTZ.RN.STRONG.GPU" => "add.f32",
                    _ => "add.u32",
                };
                let dst = if get(1)? == "RZ" { self.temp() } else { r!(1) };
                line!("atom.global.{op} {dst}, [{addr}], {}", v!(3))
            }
            "BAR"
                if matches!(
                    s,
                    "BAR.RED.AND.DEFER_BLOCKING"
                        | "BAR.RED.OR.DEFER_BLOCKING"
                        | "BAR.RED.POPC.DEFER_BLOCKING"
                ) && x.len() == 2 =>
            {
                let src = get(1)?;
                let q = reg(src.trim_start_matches('!'))?;
                let input = if src.starts_with('!') {
                    line!("not.pred %negp, {q}");
                    "%negp"
                } else {
                    &q
                };
                if s.starts_with("BAR.RED.POPC.") {
                    line!("bar.red.popc.u32 %bar_count, {}, {input}", v!(0))
                } else {
                    let kind = if s.starts_with("BAR.RED.AND.") {
                        "and"
                    } else {
                        "or"
                    };
                    line!("bar.red.{kind}.pred %bar_result, {}, {input}", v!(0))
                }
            }
            "B2R" if s == "B2R.RESULT" && x.len() == 1 => {
                line!("mov.b32 {}, %bar_count", r!(0))
            }
            "B2R" if s == "B2R.RESULT" && matches!(x, ["RZ", _]) => {
                line!("mov.pred {}, %bar_result", r!(1))
            }
            "BAR" if !s.starts_with("BAR.RED") => line!("bar.sync {}", v!(0)),
            "WARPSYNC" => line!("bar.warp.sync {}", v!(0)),
            "MEMBAR" => line!("membar.{}", if s.ends_with("CTA") { "cta" } else { "gl" }),
            "VOTE" | "VOTEU" => {
                let q = pred(get(x.len() - 1)?)?;
                line!("activemask.b32 %tmp");
                if x.len() == 3 {
                    line!("vote.sync.ballot.b32 {}, {q}, %tmp", r!(0))
                }
                let dst = get(x.len() - 2)?;
                if !dst.ends_with('T') {
                    line!(
                        "vote.sync.{}.pred {}, {q}, %tmp",
                        if s.ends_with("ALL") { "all" } else { "any" },
                        reg(dst)?
                    )
                }
            }
            _ => return Err(format!("unsupported {s}")),
        }
        Ok(())
    }
}
fn register_pair_base(base: &str) -> bool {
    base.strip_prefix("UR").or_else(|| base.strip_prefix('R'))
        .and_then(|v| v.parse::<u8>().ok()).is_some_and(|n| n % 2 == 0)
}
fn copy_width(op: &str) -> Option<usize> {
    match op {
        "LDGSTS.E.LTC128B" => Some(1),
        "LDGSTS.E.LTC128B.64" => Some(2),
        "LDGSTS.E.BYPASS.LTC128B.128" | "LDGSTS.E.LTC128B.128" => Some(4),
        _ => None,
    }
}

fn indexed_address(s: &str) -> Res<(&str, Option<&str>, i64)> {
    if let Some((base, _)) = s.split_once("+UR") {
        let (ur, offset) = address(&s[base.len() + 1..])?;
        reg(ur)?;
        Ok((base, Some(ur), offset))
    } else {
        let (base, offset) = address(s)?;
        Ok((base, None, offset))
    }
}
fn address(s: &str) -> Res<(&str, i64)> {
    if s.starts_with('0') {
        return Ok(("", num(s)?));
    }
    if let Some((r, k)) = s.split_once('+') {
        return Ok((r, num(k)?));
    }
    if let Some((r, k)) = s.split_once('-') {
        return Ok((r, -num(k)?));
    }
    Ok((s, 0))
}

// A direct call resumes at the next instruction. Follow each callee's
// branches separately, treating nested calls as returning to their own
// continuation. Shared tails accumulate callers. Unknown control flow
// keeps the original full dispatch instead of dropping possible edges.
fn return_sites(
    ins: &[(i64, String, u32)],
    jumps: &std::collections::BTreeMap<i64, Vec<i64>>,
) -> Option<std::collections::BTreeMap<i64, Vec<i64>>> {
    use std::collections::BTreeMap;
    let mut calls = BTreeMap::<i64, Vec<i64>>::new();
    let mut sites = BTreeMap::<i64, Vec<i64>>::new();
    for (pc, text, _) in ins {
        let op = if text.starts_with('@') { text.split_once(' ')?.1 } else { text };
        if op.starts_with("CALL") {
            let target = num(op.strip_prefix("CALL.REL.NOINC ")?).ok()?;
            calls.entry(target).or_default().push(pc + 16);
        }
    }
    let mut visited = vec![None; ins.len()];
    let mut budget = ins.len().saturating_mul(32);
    for (target, callers) in calls {
        let mut stack = vec![target];
        while let Some(pc) = stack.pop() {
            let idx = usize::try_from(pc).ok()? / 16;
            let (actual, text, _) = ins.get(idx)?;
            if *actual != pc { return None; }
            if visited[idx] == Some(target) { continue; }
            visited[idx] = Some(target);
            budget = budget.checked_sub(1)?;
            let guarded = text.starts_with('@');
            let op = if guarded { text.split_once(' ')?.1 } else { text };
            let mut fallthrough = true;
            if op.starts_with("RET") {
                budget = budget.checked_sub(callers.len())?;
                sites.entry(pc).or_default().extend_from_slice(&callers);
                fallthrough = guarded;
            } else if op == "EXIT" {
                fallthrough = guarded;
            } else if op.starts_with("BRX ") {
                stack.extend_from_slice(jumps.get(&pc)?);
                fallthrough = guarded;
            } else if op.starts_with("BRA") {
                let dest = num(op.split_whitespace().last()?).ok()?;
                stack.push(dest);
                fallthrough = guarded || !op.starts_with("BRA ") || op.contains(',') || dest == pc;
            }
            if fallthrough { stack.push(pc + 16); }
        }
    }
    Some(sites)
}

// Specialize direct calls whose immediately preceding MOV proves the return PC.
// Check the emitted operands too: a vector or register pair may implicitly write
// the link register even when it is absent from the printed SASS operands.
fn inline_leaf_calls(
    body: &str,
    ins: &[(i64, String, u32)],
    offsets: &[usize],
    labels: &std::collections::BTreeSet<i64>,
) -> String {
    let local_label = regex::Regex::new(r"\b(?:L|skip|redux)[0-9]+\b").unwrap();
    let mut result = String::new();
    let mut cursor = 0;
    let mut budget = 1024 * 1024;
    for (i, (pc, op, _)) in ins.iter().enumerate().skip(1) {
        let Some(target) = op.strip_prefix("CALL.REL.NOINC ").and_then(|v| num(v).ok()) else {
            continue;
        };
        if labels.contains(pc) || target < 0 || target % 16 != 0 {
            continue;
        }
        let start = (target / 16) as usize;
        let Some(region) = ins.get(start..) else {
            continue;
        };
        // A scheduled register copy can separate the link setup from CALL.
        // Only cross a straight-line copy that cannot change the link.
        let setup = if i >= 2
            && !labels.contains(&ins[i - 1].0)
            && ins[i - 1].1.starts_with("IMAD.MOV.U32 ")
        {
            i - 2
        } else {
            i - 1
        };
        let Some((link, value)) = ins[setup]
            .1
            .strip_prefix("MOV ")
            .and_then(|s| s.split_once(", "))
        else {
            continue;
        };
        if num(value).ok() != Some(pc + 16) || !link.starts_with('R') || link == "RZ" {
            continue;
        }
        let link_reg = format!("r{}", &link[1..]);
        let uses_link = |text: &str| {
            text.split(|c: char| !c.is_ascii_alphanumeric())
                .any(|v| v == link_reg)
        };
        if uses_link(&body[offsets[setup + 1]..offsets[i]]) {
            continue;
        }
        let Some(n) = region.iter().take(512).position(|(_, op, _)| {
            op.contains("RET") || op.contains("CALL") || op.contains("EXIT")
        }) else {
            continue;
        };
        let end = start + n;
        let mut fragment = &body[offsets[start]..offsets[end]];
        let return_label = format!("L{}:\n", ins[end].0);
        if body[offsets[end]..].starts_with(&return_label) {
            fragment = &body[offsets[start]..offsets[end] + return_label.len()];
        }
        // Some leaf routines copy the saved link into a return pair at the
        // common epilogue. Keep those writes in the cloned code.
        let Some(ret) = region[n]
            .1
            .strip_prefix("RET.REL.NODEC ")
            .and_then(|s| s.strip_suffix(" 0x0"))
        else {
            continue;
        };
        let checked = if ret == link {
            fragment
        } else {
            let Ok(high) = next(ret, 1) else { continue };
            let Ok(low) = reg(ret) else { continue };
            let suffix =
                format!("mad.lo.u32 {low}, 0, 0, %{link_reg};\nmad.lo.u32 {high}, 0, 0, 0;\n");
            let Some(prefix) = fragment.strip_suffix(&suffix) else {
                continue;
            };
            prefix
        };
        if fragment.len() > budget || uses_link(checked) {
            continue;
        }
        let defined: std::collections::HashSet<_> = fragment
            .lines()
            .filter_map(|s| s.strip_suffix(':'))
            .collect();
        if !local_label
            .find_iter(fragment)
            .all(|m| defined.contains(m.as_str()))
        {
            continue;
        }
        result.push_str(&body[cursor..offsets[i]]);
        result.push_str(
            &local_label.replace_all(fragment, |caps: &regex::Captures| {
                format!("call{pc}_{}", &caps[0])
            }),
        );
        cursor = offsets[i + 1];
        budget -= fragment.len();
    }
    result.push_str(&body[cursor..]);
    result
}

#[cfg(test)]
pub fn lower(
    name: &str,
    listing: &str,
    info: &[u8],
    bank: &[u8],
    code: Option<&[u8]>,
    smem: Option<u64>,
    banks: Option<&super::banks::Banks>,
) -> Res<String> {
    lower_with_callees(
        name,
        listing,
        info,
        bank,
        code,
        smem,
        banks,
        &[],
        &[],
        false,
    )
}
#[path = "collective.rs"]
mod collective;
#[path = "hopper.rs"]
mod hopper;
#[path = "pipeline.rs"]
mod pipeline;

pub fn lower_with_callees(
    name: &str,
    listing: &str,
    info: &[u8],
    bank: &[u8],
    code: Option<&[u8]>,
    smem: Option<u64>,
    banks: Option<&super::banks::Banks>,
    callees: &[i64],
    assertions: &[u64],
    hopper: bool,
) -> Res<String> {
    lower_entry(
        name, listing, info, bank, code, smem, banks, callees, assertions, hopper, false,
    )
}

fn lower_entry(
    name: &str,
    listing: &str,
    info: &[u8],
    bank: &[u8],
    code: Option<&[u8]>,
    smem: Option<u64>,
    banks: Option<&super::banks::Banks>,
    callees: &[i64],
    assertions: &[u64],
    hopper: bool,
    native_chain: bool,
) -> Res<String> {
    pass(
        name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'),
        "entry name",
    )?;
    let mut e = Emitter {
        banks,
        textures: Default::default(),
        surfaces: Default::default(),
        used_symbols: Default::default(),
        args: params(info)?,
        bank,
        table: None,
        body: String::new(),
        tmp: 0,
        raw: 0,
        callees,
        returns: vec![],
        frame: 0,
        local: false,
        shared: false,
        native_chain,
        producer_offsets: Vec::new(),
        pipeline: false,
        prefetch_pages: 0,
        rolling: None,
        product: 0,
        compact_kv: false,
        cluster_stride: 0,
    };
    let mut ins = vec![];
    let mut labels = std::collections::BTreeSet::new();
    let mut lines = listing.lines();
    while let Some(l) = lines.next() {
        let Some((pc, rest)) = l.trim().strip_prefix("/*").and_then(|l| l.split_once("*/")) else {
            continue;
        };
        let Some((text, raw)) = rest.split_once(';') else {
            continue;
        };
        let pc = i64::from_str_radix(pc, 16).map_err(|_| "pc")?;
        pass(pc == ins.len() as i64 * 16, "noncontiguous SASS")?;
        let parse = |s: &str| {
            u64::from_str_radix(
                s.split_once("0x")
                    .ok_or("missing hex")?
                    .1
                    .split_whitespace()
                    .next()
                    .ok_or("missing bits")?,
                16,
            )
            .map_err(|_| "word")
        };
        let lo = parse(raw)?;
        let hi = parse(lines.next().ok_or("missing high word")?)?;
        if let Some(code) = code {
            let i = pc as usize;
            pass(
                code.get(i..i + 8) == Some(&lo.to_le_bytes())
                    && code.get(i + 8..i + 16) == Some(&hi.to_le_bytes()),
                "disassembly mismatch",
            )?
        }
        let text = text
            .replace(".reuse", "")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        // Only a relocation at this exact instruction identifies the assertion.
        let text = if text == "CALL.ABS.NOINC 0x0" && assertions.contains(&(pc as u64)) {
            "BPT.TRAP 0x1".to_owned()
        } else {
            text
        };
        if text.contains("CALL.REL.NOINC R") {
            labels.extend(callees.iter().copied());
        }
        if text.contains("CALL.REL") {
            e.returns.push(pc + 16);
            labels.insert(pc + 16);
        }
        if text.contains("BRA.U.ANY ")
            || text.contains("BRA ")
            || text.contains("BRA.CONV ")
            || text.contains("BRA.DIV ")
            || (text.contains("CALL.REL") && !text.contains("CALL.REL.NOINC R"))
        {
            labels.insert(num(text.split_whitespace().last().ok_or("target")?)?);
        }
        ins.push((pc, text, (lo >> 32) as u32))
    }
    pass(
        !ins.is_empty() && code.map_or(true, |c| c.len() == ins.len() * 16),
        "incomplete SASS",
    )?;
    let mut accum_loop=None;
    if hopper {
        e.pipeline = pipeline::prepare(&mut ins)?;
        if e.pipeline {
            for (_, s, _) in &ins {
                if let Some(args) = s.strip_prefix("SYNCS.ARRIVE.TRANS64 RZ, ") {
                    let addr = args.split_once(',').ok_or("barrier")?.0;
                    e.producer_offsets.push(pipeline::barrier_offset(addr)?);
                }
            }
        }
        if e.pipeline {
            e.prefetch_pages = pipeline::prefetch_depth(&ins, &e.producer_offsets);
            if e.prefetch_pages == 32
                && std::env::var("RCD_TMA_ROLL").as_deref() == Ok("1")
                && std::env::var_os("RCD_TMA_BANK").is_none()
            {
                e.rolling = pipeline::roll_layout(&ins);
                if e.rolling.is_some() {
                    accum_loop = pipeline::accumulator_loop(&ins);
                }
            }
        }
        hopper::normalize(&mut ins)?;
        e.cluster_stride = collective::cluster_stride(info, smem)?;
        if !e.pipeline {
            collective::validate(&mut ins, e.cluster_stride)?;
        }
    }
    let extra = if hopper
        && !native_chain
        && e.cluster_stride == 0
        && std::env::var_os("RCD_GMMA_SCALAR").is_none()
        && collective::chain_eligible(&ins)
    {
        Some(lower_entry(
            &format!("{name}__rcd_gfx12_chain_v1"),
            listing,
            info,
            bank,
            code,
            smem,
            banks,
            callees,
            assertions,
            hopper,
            true,
        )?)
    } else {
        None
    };
    let mut tables = std::collections::BTreeMap::new();
    let mut protected_ranges = Vec::new();
    let mut indirect_targets = std::collections::BTreeSet::new();
    let mut jumps = std::collections::BTreeMap::<i64, Vec<i64>>::new();
    for (i, (pc, text, _)) in ins.iter().enumerate() {
        let Some((_, tail)) = text.split_once("BRX ") else {
            continue;
        };
        let (jump, displacement) = tail.split_once(' ').ok_or("BRX operands")?;
        let bias = pc + 16 + num(displacement)?;
        let (start, end) = if bank.len() <= 512 {
            (0, bank.len())
        } else {
            let operands = |idx: usize, op: &str| -> Res<Vec<&str>> {
                Ok(ins[idx]
                    .1
                    .strip_prefix(op)
                    .ok_or("branch table producer")?
                    .split(", ")
                    .collect())
            };
            pass(i >= 4, "missing branch table producer")?;
            // SM86 scheduling can interleave independent work with the
            // clamp, byte scaling, table load and sign extension.
            let mut cursor = i;
            let mut previous = |prefix: &[&str], live: &str| -> Res<usize> {
                while cursor > i.saturating_sub(20) {
                    cursor -= 1;
                    let t = ins[cursor].1.as_str();
                    if prefix.iter().any(|p| t.starts_with(p)) {
                        return Ok(cursor);
                    }
                    let t = if t.starts_with('@') {
                        t.split_once(' ').ok_or("table guard")?.1
                    } else { t };
                    let (op, args) = t.split_once(' ').ok_or("table instruction")?;
                    match op {
                        "BSSY" | "BSYNC" => (),
                        "BRA" if live == jump && num(args)? == *pc - 16 &&
                            ins[i - 1].1.starts_with("BSYNC ") => (),
                        _ if op.starts_with("ISETP.") => (),
                        "LDL" | "LDL.64" | "IMAD.U32" | "MOV" | "LOP3.LUT" |
                        "SHF.R.U32.HI" | "SHF.R.S32.HI" => {
                            let dst = args.split_once(',').ok_or("table destination")?.0;
                            pass(dst != live && (op != "LDL.64" || next(dst,1)? != reg(live)?),
                                 "table register overwritten")?;
                        }
                        _ => return Err(format!("branch table producer: {t}")),
                    }
                }
                Err("missing table producer".into())
            };
            let ext = previous(&["SHF.R.S32.HI "], jump)?;
            let ld = previous(&["LDC "], jump)?;
            let load = operands(ld, "LDC ")?;
            let (index, off) = address(
                load.get(1).ok_or("branch table address")?
                    .strip_prefix("c[0x2][")
                    .and_then(|v| v.strip_suffix(']'))
                    .ok_or("branch table bank")?,
            )?;
            let sh = previous(&["SHF.L.U32 ", "IMAD.SHL.U32 "], index)?;
            let (scale, factor) = if ins[sh].1.starts_with("SHF.L.U32 ") {
                (operands(sh, "SHF.L.U32 ")?, "0x2")
            } else {
                (operands(sh, "IMAD.SHL.U32 ")?, "0x4")
            };
            let clamp = previous(&["IMNMX.U32 "], scale.get(1).ok_or("scale input")?)?;
            let limit = operands(clamp, "IMNMX.U32 ")?;
            let extend = operands(ext, "SHF.R.S32.HI ")?;
            pass(
                matches!(&limit[..], [_, _, _, "PT"])
                    && matches!(&scale[..], [_, _, k, "RZ"] if *k == factor)
                    && matches!(&load[..], [_, _])
                    && matches!(&extend[..], [_, "RZ", "0x1f", _]),
                "branch table shape",
            )?;
            pass(
                limit[0] == scale[1]
                    && scale[0] == index
                    && load[0] == jump
                    && extend[3] == jump
                    && extend[0] != jump,
                "branch table registers",
            )?;
            let max = num(limit[2])?;
            pass(
                off >= 0 && off % 4 == 0 && (0..1024).contains(&max) && bank.len() <= 4096,
                "branch table bounds",
            )?;
            let range = (off as usize, off as usize + 4 * (max as usize + 1));
            pass(range.1 <= bank.len(), "branch table exceeds bank")?;
            tables.insert(ins[ld].0, range);
            tables.insert(*pc, range);
            protected_ranges.push((ins[clamp].0 + 16, *pc, ins[ext].0));
            range
        };
        for v in bank[start..end].chunks_exact(4) {
            let dest = bias + i32::from_le_bytes(v.try_into().unwrap()) as i64;
            pass(
                dest >= 0 && dest % 16 == 0 && dest / 16 < (ins.len() as i64),
                "invalid branch table destination",
            )?;
            labels.insert(dest);
            indirect_targets.insert(dest);
            jumps.entry(*pc).or_default().push(dest);
        }
    }
    for (first, last, extend) in protected_ranges {
        for &dest in labels.range(first..=last) {
            // A local branch may skip independent loads after the complete
            // index calculation. Reject all external and indirect entries.
            pass(dest == last - 16 && ins[(dest / 16) as usize].1.starts_with("BSYNC ")
                && !indirect_targets.contains(&dest) && !callees.contains(&dest)
                && !e.returns.contains(&dest)
                && ins.iter().all(|(at, op, _)| {
                    !(op.contains("BRA") || op.contains("CALL.REL"))
                        || op.split_whitespace().last().and_then(|s| num(s).ok()) != Some(dest)
                        || (*at > extend && *at < dest)
                }), "branch bypasses table clamp")?;
        }
    }
    // The scheduler may put independent instructions between loading R1 and
    // subtracting the frame size. Only inspect the entry's straight-line prefix.
    if matches!(
        ins[0].1.as_str(),
        "MOV R1, c[0x0][0x28]" | "IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28]"
    ) {
        for (pc, instruction, _) in &ins[1..] {
            if labels.contains(pc) {
                break;
            }
            if let Some(size) = instruction
                .strip_prefix("IADD3 R1, R1, -")
                .and_then(|v| v.strip_suffix(", RZ"))
            {
                e.frame = num(size)?;
                pass((1..=524288).contains(&e.frame), "unsupported stack frame")?;
                break;
            }
            let unguarded = if instruction.starts_with('@') {
                instruction.split_once(' ').map_or("", |(_, tail)| tail)
            } else {
                instruction
            };
            let op = unguarded.split_whitespace().next().unwrap_or("");
            if matches!(
                op.split('.').next(),
                Some("BRA" | "BRX" | "CALL" | "RET" | "EXIT")
            ) || instruction
                .split(|c: char| !c.is_ascii_alphanumeric())
                .any(|word| word == "R1")
            {
                break;
            }
        }
    }
    let has_async_copy = ins
        .iter()
        .any(|(_, op, _)| op.contains("LDGSTS") || op.contains("LDGDEPBAR"));
    let mut sites = if e.returns.len() > 1 {
        return_sites(&ins, &jumps).unwrap_or_default()
    } else {
        Default::default()
    };
    let synchronous_pipeline = ins.iter().any(|(_, op, _)| op.contains("LDGSTS."))
        && ins.iter().all(|(_, op, _)| !op.contains("LDGSTS") ||
            op.split_whitespace().any(|word| copy_width(word).is_some()));
    let mut offsets = Vec::with_capacity(ins.len() + 1);
    let mut skip_to = 0;
    // vLLM 0.6.6 SM80 single and multi-split schedules. Match the full
    // instruction stream before changing the lifetime of shared tiles.
    let schedule = code
        .filter(|_| name.starts_with("_Z24flash_fwd_splitkv_kernel") && smem == Some(0))
        .and_then(|bytes| {
            use sha2::{Digest, Sha256};
            match format!("{:x}", Sha256::digest(bytes)).as_str() {
                "a44a10f5d321cf2f7bcaf7109d3d29ecf26660027aa30e3dfe08164fedd47a4c" => Some((
                    0x3020,
                    [
                        0x3cc0, 0x3e10, 0x4260, 0x44d0, 0x9e50, 0x9e90, 0xa0d0, 0xa760,
                    ],
                )),
                "7811a960abf7ebfbdc26e9a5eda6f0224a7ced2f4ae82118968d4020d4cd23ab" => Some((
                    0x3080,
                    [
                        0x3e60, 0x3fd0, 0x44c0, 0x44f0, 0xa120, 0xa340, 0xa3c0, 0xa950,
                    ],
                )),
                _ => None,
            }
        });
    let compact_kv = schedule.is_some();
    e.compact_kv = compact_kv;
    for (idx, (pc, text, raw)) in ins.iter().cloned().enumerate() {
        offsets.push(e.body.len());
        if idx < skip_to {
            continue;
        }
        if text.contains("c[0x4]") {
            let block: Vec<_> = ins[idx..]
                .iter()
                .take(32)
                .take_while(|(_, op, _)| !op.contains("CALL.ABS"))
                .collect();
            if block.iter().any(|(_, op, _)| op.starts_with("LEPC "))
                && block.iter().all(|(p, s, _)| {
                    (*p == pc || !labels.contains(p))
                        && [
                            "IMAD", "MOV", "LDC", "LEPC", "IADD3", "HFMA2", "UMOV", "ULDC",
                        ]
                        .iter()
                        .any(|op| s.starts_with(op))
                })
                && ins
                    .get(idx + block.len())
                    .is_some_and(|(_, op, _)| op.starts_with("CALL.ABS.NOINC R"))
            {
                if labels.contains(&pc) {
                    writeln!(e.body, "L{pc}:").unwrap()
                }
                e.line("trap".into());
                skip_to = idx + block.len() + 1;
                continue;
            }
        }

        e.table = tables.get(&pc).copied();
        e.tmp = 0;
        e.raw = raw;
        if labels.contains(&pc) {
            writeln!(e.body, "L{pc}:").unwrap()
        }
        if let Some((barrier, loads)) = schedule {
            // Move K and V down 8 KiB. Stage Q at the end of V's space,
            // then retain its four warp fragments across the KV loop.
            if pc == barrier {
                pass(text == "BAR.SYNC 0x0", "split KV barrier")?;
                e.body.push_str(include_str!("splitkv_q.ptx"));
                e.body.push('\n');
                continue;
            }
            if let Some(index) = loads.iter().position(|&load| pc == load) {
                let i = (index % 4) as i64;
                let dst = text
                    .strip_prefix("LDSM.16.M88.4 ")
                    .and_then(|s| s.split_once(','))
                    .ok_or("split KV query load")?
                    .0;
                for j in 0..4 {
                    e.line(format!("mov.b32 {}, %query{}", next(dst, j)?, 4 * i + j));
                }
                continue;
            }
            if text.contains("LDGSTS.") || text.contains("STS.") || text.contains("LDSM.") {
                e.line("mov.u32 %smem, dynamic_shared".into());
                if pc >= 0xe740 {
                    // The output epilogue owns the entire allocation.
                } else if pc < 0x2590 {
                    e.line("add.u32 %smem, %smem, 57344".into());
                } else {
                    e.line("sub.u32 %smem, %smem, 8192".into());
                }
            } else if text.starts_with("STS ") || text.starts_with("LDS.") {
                e.line("mov.u32 %smem, dynamic_shared".into());
            }
        }
        let (guard, op) = if text.starts_with('@') {
            text.split_once(' ').ok_or("guard")?
        } else {
            ("", &text[..])
        };
        if guard == "@!PT" {
            continue;
        }
        let (op, operands) = op.split_once(' ').unwrap_or((op, ""));
        let x: Vec<_> = operands.split(',').map(str::trim).collect();
        if op == "B2R.RESULT" {
            let producer = ins[..idx]
                .iter()
                .rev()
                .take_while(|(p, _, _)| !labels.contains(&(p + 16)))
                .find(|(_, text, _)| {
                    let mut words = text.split_whitespace();
                    let first = words.next().unwrap_or("");
                    let op = if first.starts_with('@') {
                        words.next().unwrap_or("")
                    } else {
                        first
                    };
                    !matches!(op, "SEL" | "IADD3" | "NOP")
                });
            pass(
                guard.is_empty()
                    && producer.is_some_and(|(_, t, _)| {
                        t.starts_with("BAR.RED.AND.DEFER_BLOCKING ")
                            || t.starts_with("BAR.RED.OR.DEFER_BLOCKING ")
                            || t.starts_with("BAR.RED.POPC.DEFER_BLOCKING ")
                    }),
                "unpaired barrier reduction result",
            )?;
        }
        // With an immediate commit and wait-all, no code can observe the
        // outstanding copy. Read only the valid prefix, then store the zero tail.
        let copy_wait = {
            let mut n = 1;
            while ins
                .get(idx + n)
                .is_some_and(|(p, t, _)| !labels.contains(p) && t == "LDGDEPBAR")
            {
                n += 1;
            }
            n > 1
                && ins
                    .get(idx + n)
                    .is_some_and(|(p, t, _)| !labels.contains(p) && t == "DEPBAR.LE SB0, 0x0")
        };
        // Synchronous copies complete before the next instruction. Retain
        // CTA barriers. A wait for <=1 outstanding group is also satisfied
        // after two or more synchronous groups have been committed.
        if synchronous_pipeline && guard.is_empty()
            && (op == "LDGDEPBAR" || (op == "DEPBAR.LE" && (x == ["SB0", "0x0"]
                || (x == ["SB0", "0x1"] && ins[..idx].iter().filter(|(_, t, _)| t=="LDGDEPBAR").take(2).count()==2)))) {
            continue;
        }
        if matches!(op, "LDGSTS.E.128.ZFILL" | "LDGSTS.E.128") && guard.is_empty() && copy_wait {
            let wait = {
                let mut n = 1;
                while ins
                    .get(idx + n)
                    .is_some_and(|(p, t, _)| !labels.contains(p) && t == "LDGDEPBAR")
                {
                    n += 1;
                }
                n + 1
            };
            let (dst, src, disabled) = match x.as_slice() {
                [dst, src] => (*dst, *src, false),
                [dst, src, "!PT"] if op == "LDGSTS.E.128" => (*dst, *src, true),
                _ => return Err("unsupported copy predicate".into()),
            };
            let inside = |v: &str| {
                v.strip_prefix('[')
                    .and_then(|v| v.strip_suffix(']'))
                    .map(str::to_owned)
                    .ok_or("copy address")
            };
            let dst = inside(dst)?;
            let src = inside(src)?;
            let (base, imm) = address(&src)?;
            let (offset, valid) = if op.ends_with(".ZFILL") {
                pass(
                    (1..16).contains(&imm),
                    "copy zero-fill count or address displacement",
                )?;
                (0, 16 - imm)
            } else {
                (imm, if disabled { 0 } else { 16 })
            };
            let (shared, disp) = address(&dst)?;
            e.shared = true;
            e.line(format!("add.u32 %ptr, %smem, {}", reg(shared)?));
            e.addr64(base.strip_suffix(".64").ok_or("copy source width")?)?;
            for byte in 0..16 {
                if byte < valid {
                    e.line(format!("ld.global.u8 %tmp, [%wide+{}]", offset + byte));
                }
                let value = if byte < valid { "%tmp" } else { "0" };
                e.line(format!("st.shared.u8 [%ptr+{}], {value}", disp + byte));
            }
            skip_to = idx + wait;
            continue;
        }
        // These ptxas waits immediately follow a synchronous uniform-register
        // transfer. Never drop a wait entered via another edge or in a copy pipeline.
        if op == "DEPBAR.LE" && !has_async_copy && !labels.contains(&pc) && idx > 0 {
            let prior = &ins[idx - 1].1;
            let prior = if prior.starts_with('@') {
                prior.split_once(' ').map_or("", |(_, op)| op)
            } else {
                prior
            };
            if (x == ["SB0", "0x0"]
                && prior.starts_with("S2UR ")
                && prior.ends_with(", SR_CLOCKLO"))
                || (x == ["SB0", "0x0", "{1}"] && prior.starts_with("R2UR "))
            {
                continue;
            }
        }
        if op == "MOV" && guard.is_empty() && matches!(x.as_slice(), [_, "c[0x0][0x11c]"]) {
            let transfer = format!("R2UR UR5, {}", x[0]);
            let uses_only_descriptor = ins.iter().all(|(_, other, _)| {
                let mentions = |r: &str| {
                    other
                        .split(|c: char| !c.is_ascii_alphanumeric())
                        .any(|token| token == r)
                };
                other == &text || other == &transfer || (!mentions(x[0]) && !mentions("UR5"))
            });
            if uses_only_descriptor {
                e.line(format!("mov.b32 {}, 0", reg(x[0])?));
                continue;
            }
        }
        // CUB Onesweep tests whether all active lanes have the same mask.
        // URZ discards the broadcast value, leaving only the predicate.
        if op == "R2UR" && x.len() == 3 && x[1] == "URZ" && guard.is_empty() {
            pass(
                x[0].starts_with('P') && x[0] != "PT" && x[2].starts_with('R'),
                "R2UR predicate",
            )?;
            let dst = reg(x[0])?;
            let src = reg(x[2])?;
            e.line("activemask.b32 %carry".into());
            e.line("brev.b32 %tmp, %carry".into());
            e.line("clz.b32 %tmp, %tmp".into());
            e.line(format!("shfl.sync.idx.b32 %ptr, {src}, %tmp, 31, %carry"));
            e.line(format!("setp.eq.u32 %cond, {src}, %ptr"));
            e.line(format!("vote.sync.all.pred {dst}, %cond, %carry"));
            continue;
        }
        // A predicated vector-to-uniform transfer selects one participating
        // lane and broadcasts its value even to lanes whose guard was false.
        if op == "R2UR" && x.len() == 2 {
            pass(
                x[0].starts_with("UR") && x[1].starts_with('R'),
                "R2UR registers",
            )?;
            let src = reg(x[1])?;
            let dst = reg(x[0])?;
            if dst == "0" {
                continue;
            }
            e.line("activemask.b32 %carry".into());
            let mask = if guard.is_empty() {
                "%carry"
            } else {
                let q = pred(&guard[1..])?;
                e.line(format!("vote.sync.ballot.b32 %nt, {q}, %carry"));
                "%nt"
            };
            e.line(format!("brev.b32 %tmp, {mask}"));
            e.line("clz.b32 %tmp, %tmp".into());
            e.line(format!("shfl.sync.idx.b32 %ptr, {src}, %tmp, 31, %carry"));
            if e.rolling.is_some() && guard.is_empty() {
                // An executing lane belongs to its own active mask. Avoid
                // a false loop-carried dependency on the preceding UR value.
                e.line(format!("mov.b32 {dst}, %ptr"));
            } else {
                e.line(format!("setp.ne.u32 %cond, {mask}, 0"));
                e.line(format!("@%cond mov.b32 {dst}, %ptr"));
            }
            continue;
        }
        if !guard.is_empty() {
            let p = pred(&guard[1..])?;
            let neg = if let Some(s) = p.strip_prefix('!') {
                s.to_string()
            } else {
                format!("!{p}")
            };
            writeln!(e.body, "@{neg} bra skip{pc};").unwrap();
        }
        let all_sites = sites.remove(&pc).map(|targets| std::mem::replace(&mut e.returns, targets));
        e.op(pc, op, &x)
            .map_err(|err| format!("{pc:#x}: {text} ({err})"))?;
        if let Some(all) = all_sites { e.returns = all; }
        pass(e.tmp < 32, "temporary overflow")?;
        if !guard.is_empty() {
            writeln!(e.body, "skip{pc}:").unwrap()
        }
        if let Some((end,tiles))=&accum_loop {
            if pc==*end { e.restore_accumulators(tiles); }
        }
    }
    if !e.returns.is_empty() {
        offsets.push(e.body.len());
        e.body = inline_leaf_calls(&e.body, &ins, &offsets, &labels);
    }
    let args = e
        .args
        .iter()
        .enumerate()
        .map(|(i, a)| format!(".param .align {} .b8 arg{i}[{}]", a.align, a.size))
        .collect::<Vec<_>>()
        .join(", ");
    let smem = if e.cluster_stride != 0 {
        Some(e.cluster_stride * 2)
    } else {
        smem
    };
    let smem = smem.or_else(|| e.args.iter().any(|arg| arg.shared_pointer).then_some(0));
    let dynamic = if e.shared && smem == Some(0) {
        ".extern .shared .align 16 .b8 dynamic_shared[];\n"
    } else {
        ""
    };
    let mut globals = banks
        .map(|b| b.declarations(&e.used_symbols))
        .unwrap_or_default();
    for tex in &e.textures {
        writeln!(globals, ".global .texref {tex};").unwrap();
    }
    for surf in &e.surfaces {
        writeln!(globals, ".global .surfref {surf};").unwrap();
    }
    let version = if e.body.contains("movmatrix.") {
        "7.8"
    } else {
        "7.1"
    };
    let geometry = if e.cluster_stride != 0 {
        ".reqntid 32, 1, 1\n"
    } else if ins.iter().any(|(_, s, _)| s == "WARPGROUP.ARRIVE") {
        ".reqntid 128, 1, 1\n"
    } else {
        ""
    };
    let mut out = format!(
        ".version {version}\n.target sm_80\n.address_size 64\n{globals}{dynamic}.visible .entry {name}({args})\n{geometry}{{\n"
    );
    for (ty, names) in [
        (
            "b32",
            "r<256> u<64> t<32> tmp nt ptr carry smem localbase half_mul",
        ),
        ("b64", "wide prod"),
        ("b16", "ha hb"),
        ("pred", "p<8> q<8> yes cond negp"),
    ] {
        for reg in names.split_whitespace() {
            writeln!(out, ".reg .{ty} %{reg};").unwrap()
        }
    }
    if e.body.contains("%dm0") {
        out.push_str(".reg .b64 %dm0, %dm1;\n");
    }
    if !e.used_symbols.is_empty() {
        out.push_str(".reg .pred %sym_pred;\n.reg .b64 %symbol_addr, %sym_offset;\n.reg .b32 %sym_index, %sym_part, %sym_other;\n");
    }
    if e.cluster_stride != 0 {
        out.push_str(".reg .b32 %rank;\n.reg .b32 %vr<256>;\n.reg .b32 %vu<64>;\n.reg .pred %vp<8>;\n.reg .pred %vq<8>;\n");
        e.body = collective::schedule_cluster(&e.body)?;
    }
    if e.body.contains("%cx") {
        out.push_str(".reg .b32 %cx<32>;\n.reg .b64 %ca<4>;\n.reg .f32 %cf<4>;\n");
    }
    if e.body.contains("%bar_result") {
        out.push_str(".reg .pred %bar_result;\n");
    }
    if e.body.contains("%bar_count") {
        out.push_str(".reg .b32 %bar_count;\n");
    }
    if e.body.contains("%tmp_p") {
        out.push_str(".reg .pred %tmp_p;\n");
    }
    if e.body.contains("%double_b") {
        out.push_str(".reg .b64 %double_b;\n");
    }
    if e.frame > 0 {
        writeln!(out, ".local .align 16 .b8 frame[{}];\n.reg .b32 %stacktop;\nmov.u32 %stacktop, frame;\nadd.u32 %stacktop, %stacktop, {};", e.frame, e.frame).unwrap();
    }
    if compact_kv {
        out.push_str("// RCD_SPLITKV_64K\n.reg .b32 %query<16>;\n.reg .b32 %qaddr;\n");
    }
    if e.shared {
        let size = smem.ok_or("missing shared storage")?;
        if size == 0 {
            out.push_str("mov.u32 %smem, dynamic_shared;\n");
        } else {
            writeln!(
                out,
                ".shared .align 16 .b8 scratch[{size}];\nmov.u32 %smem, scratch;"
            )
            .unwrap()
        }
    }
    if e.local {
        out.push_str(".local .align 16 .b8 params[4096];\nmov.u32 %localbase, params;\n");
        for (i, a) in e.args.iter().enumerate() {
            let step = if a.size % 4 == 0 { 4 } else { 1 };
            for j in (0..a.size).step_by(step) {
                writeln!(
                    out,
                    "ld.param.u{} %tmp, [arg{i}+{j}];\nst.local.u{} [%localbase+{}], %tmp;",
                    step * 8,
                    step * 8,
                    a.start + j
                )
                .unwrap()
            }
        }
    }
    out.push_str("setp.eq.u32 %yes, 0, 0;\n");
    if compact_kv {
        // Predicated loads can leave inactive inputs to R2UR undefined.
        // Give these lanes deterministic values before warp shuffles.
        for (bank, count) in [("r", 255), ("u", 64)] {
            for i in 0..count {
                writeln!(out, "mov.u32 %{bank}{i}, 0;").unwrap();
            }
        }
    }
    if e.pipeline {
        out.push_str(&e.pipeline_init()?);
    }
    out.push_str(&e.body);
    out.push_str("}\n");
    if e.pipeline && std::env::var_os("RCD_GFX12_SW128").is_some() {
        writeln!(out, ".visible .global .align 4 .u32 __rcd_sw128_v1_{name};").unwrap();
        if accum_loop.is_some() {
            writeln!(out, ".visible .global .align 4 .u32 __rcd_swloop_v1_{name};").unwrap();
        }
        if e.prefetch_pages == 32 {
            writeln!(out, ".visible .global .align 4 .u32 __rcd_swfull_v1_{name};").unwrap();
        }
        if let Some(width) = pipeline::cycle(&ins) {
            writeln!(out, ".visible .global .align 4 .u32 __rcd_swcycle_{width}_{name};").unwrap();
        }
    }
    if let Some(alt) = extra {
        if let Some((_, body)) = alt.split_once(".visible .entry ") {
            out.push_str(".visible .entry ");
            out.push_str(body);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use object::{Object, ObjectSection};

    #[test]
    fn cross_check_listing_with_elf() {
        let image =
            object::File::parse(&include_bytes!("../../examples/store_tid.cubin")[..]).unwrap();
        let section = |s: &str| image.section_by_name(s).unwrap().data().unwrap();
        let code = section(".text.store_tid");
        let meta = section(".nv.info.store_tid");
        let listing = include_str!("../../examples/store_tid.sass");
        let compile =
            |words: &[u8]| lower("store_tid", listing, meta, &[], Some(words), None, None);
        let ptx = compile(code).unwrap();
        assert!(ptx.contains("st.global.u32"));
        assert!(ptx.contains("%tid.x"));
        let mut bad = code.to_vec();
        bad[9] ^= 1;
        assert!(compile(&bad).unwrap_err().contains("mismatch"));
        assert!(compile(&code[..code.len() - 16]).is_err());
    }

    fn single(text: &str) -> Res<String> {
        let listing =
            format!("/*0000*/ {text} ; /* 0x0000000000000000 */\n/* 0x0000000000000000 */\n");
        lower("probe", &listing, &[], &[], Some(&[0; 16]), None, None)
    }

    #[test]
    fn nested_returns_and_shared_tail() {
        let mut ins: Vec<_> = [
            "CALL.REL.NOINC 0x30", "CALL.REL.NOINC 0x60", "EXIT",
            "CALL.REL.NOINC 0x80", "@P0 RET.REL.NODEC R2 0x0", "BRA 0x70",
            "BRX R6 0x0", "RET.REL.NODEC R2 0x0", "RET.REL.NODEC R4 0x0",
        ].iter().enumerate().map(|(i, s)| (16 * i as i64, s.to_string(), 0)).collect();
        let jumps = std::collections::BTreeMap::from([(0x60, vec![0x70])]);
        let sites = return_sites(&ins, &jumps).unwrap();
        assert_eq!(sites[&0x40], [16]);
        assert_eq!(sites[&0x70], [16, 32]);
        assert_eq!(sites[&0x80], [64]);
        assert!(return_sites(&ins, &Default::default()).is_none());
        ins[0].1 = "CALL.REL.NOINC R8 0x0".into();
        assert!(return_sites(&ins, &jumps).is_none());
    }

    #[test]
    fn cycles_ampere_forms() {
        assert!(single("I2FP.F32.U32 R0, R6").unwrap().contains("cvt.rn.f32.u32 %r0, %r6"));
        assert!(single("I2FP.F32.F16 R0, R6").is_err());
        assert!(single("R2P PR, R49.B1, 0xf").unwrap().contains("and.b32 %tmp, %r49, 2048"));
        assert!(single("R2P PR, R49.B4, 1").is_err());
        assert!(single("FSET.BF.GT.FTZ.AND R9, R16, R21, PT").unwrap().contains("setp.gt.ftz.f32"));
        assert!(single("TEX.SCR.B.LL RZ, R18, R18, R16, 2D, 0x1")
            .unwrap().contains("[%wide, {%r18, %r19}], %r17"));
    }

    #[test]
    fn dmma_signed_fragments() {
        let out = single("DMMA.884 R4, -R38, R42, R4").unwrap();
        assert_eq!(out.matches("fma.rn.f64").count(), 8);
        assert_eq!(out.matches("neg.f64").count(), 4);
        assert!(out.contains("mov.b64 {%r6, %r7}, %dm1"));
        assert!(single("DMMA.884 R4, R39, R42, R4").is_err());
        assert!(single("RED.E.ADD.F64.RN.STRONG.GPU [R36], R4").unwrap()
            .contains("red.global.add.f64 [%wide+0], %prod"));
    }

    #[test]
    fn gett_predicated_copy_and_bf16() {
        let copy = sequence(&["LDGSTS.E.BYPASS.LTC128B.128 [R240+UR31+0x6000], [R2.64+UR26], P5"], &[]).unwrap();
        let (_, after_zero) = copy.split_once("mov.u32 %t4, 0;").unwrap();
        let (_, after_read) = after_zero.split_once("@%p5 ld.global.v4.u32").unwrap();
        assert!(after_read.contains("st.shared.v4.u32 [%ptr+24576]"));
        assert!(sequence(&["LDGSTS.E.BYPASS.LTC128B.128 [R2], [R4.64], P9"], &[]).is_err());
        let mma = single("HMMA.1688.F32.BF16 R4, R132, R136, R4").unwrap();
        assert!(mma.contains("m16n8k16.row.col.f32.bf16.bf16.f32"));
        assert!(mma.contains("{%r132, %r133, %t4, %t4}, {%r136, %t4}"));
        assert!(single("HMMA.1688.F32 R4, R132, R136, R4").unwrap()
            .contains("m16n8k16.row.col.f32.f16.f16.f32"));
    }

    #[test]
    fn hadd2_f32_signed_half_source() {
        for (lane, half) in [("H0_H0", "%ha"), ("H1_H1", "%hb")] {
            for sign in ["", "-"] {
                let ptx = single(&format!("HADD2.F32 R14, -RZ, {sign}R8.{lane}")).unwrap();
                assert!(ptx.contains("mov.b32 {%ha, %hb}, %r8"));
                assert!(ptx.contains(&format!("cvt.f32.f16 %r14, {half}")));
                assert_eq!(ptx.contains("xor.b32 %r14, %r14, 0x80000000"), sign == "-");
            }
        }
        assert!(single("HADD2.F32 R14, -RZ, --R8.H0_H0").is_err());
    }

    #[test]
    fn shared_pointer_metadata_distinguishes_global_pointers() {
        for (space, shared) in [(2, true), (4, false)] {
            let info = [
                4,
                23,
                12,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                2,
                0xf0 | space,
                0x21,
                0,
            ];
            assert_eq!(params(&info).unwrap()[0].shared_pointer, shared);
        }
        assert!(single("B2R.RESULT RZ, P0").is_err());
    }

    fn sequence(ops: &[&str], bank: &[u8]) -> Res<String> {
        let listing: String = ops
            .iter()
            .enumerate()
            .map(|(i, op)| format!("/*{:04x}*/ {op} ; /* 0x0 */\n/* 0x0 */\n", i * 16))
            .collect();
        lower("probe", &listing, &[], bank, None, Some(32), None)
    }

    #[test]
    fn hopper_warp_mma_tiles() {
        for (op, kind) in [
            ("HGMMA.64x16x16.F32", "m16n8k16.row.col.f32.f16.f16.f32"),
            (
                "HGMMA.64x16x16.F32.BF16",
                "m16n8k16.row.col.f32.bf16.bf16.f32",
            ),
            ("IGMMA.64x16x32.S8.S8", "m16n8k32.row.col.s32.s8.s8.s32"),
        ] {
            let line = format!("{op} R24, gdesc[UR4], RZ, !UPT, gsb0");
            let ptx = sequence(&[&line], &[]).unwrap();
            let count = if std::env::var_os("RCD_GMMA_SCALAR").is_some() {
                0
            } else {
                2
            };
            assert_eq!(
                ptx.matches(&format!("mma.sync.aligned.{kind}")).count(),
                count
            );
        }
    }

    #[test]
    fn hopper_simd_selectors_and_election() {
        let ptx = single("VIMNMX.S16x2 R7, P1, P2, R0, R5, PT").unwrap();
        assert_eq!(ptx.matches("min.s32").count(), 2);
        assert!(ptx.contains("setp.eq.b32 %p1"));
        assert!(ptx.contains("setp.eq.b32 %p2"));
        assert!(single("VIADDMNMX.U32.RELU R1, R2, R3, R4, PT").is_err());
        assert!(single("VIMNMX3 R1, R2, R3, R4, P0").is_err());
        let ptx = single("ELECT P0, UR4, PT").unwrap();
        assert!(ptx.contains("activemask.b32"));
        assert!(ptx.contains("mov.u32 %u4, %tmp"));
        assert!(single("ELECT P0, UR4, P1").is_err());
    }

    #[test]
    fn hopper_matrix_row_addresses() {
        for (form, n) in [("", 1), (".2", 2), (".4", 4)] {
            for (layout, halves) in [("M88", 1), ("MT88", 2)] {
                let op = format!("STSM.16.{layout}{form} [R4+0x10], R8");
                let ptx = sequence(&[&op], &[]).unwrap();
                assert_eq!(ptx.matches("shfl.sync.idx").count(), n * halves);
                assert_eq!(ptx.matches("st.shared.").count(), n * halves);
                assert!(ptx.contains("add.u32 %ptr, %ptr, 16"));
            }
        }
        assert!(sequence(&["STSM.16.M88.8 [R4], R8"], &[]).is_err());
    }

    #[test]
    fn flash_copy_preserves_predicate_barrier_and_matrix_offset() {
        let ops = [
            "@!P1 LDGSTS.E.BYPASS.LTC128B.128 [R2+0x10], [R10.64]",
            "LDGDEPBAR",
            "DEPBAR.LE SB0, 0x0",
            "BAR.SYNC.DEFER_BLOCKING 0x0",
            "LDSM.16.M88.4 R28, [R2+0x10]",
        ];
        let ptx = sequence(&ops, &[]).unwrap();
        let mut tail = ptx.as_str();
        for token in [
            "@%p1 bra skip0;",
            "ld.global.v4.u32",
            "st.shared.v4.u32 [%ptr+16]",
            "skip0:",
            "bar.sync 0;",
            "add.u32 %ptr, %ptr, 16;",
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
        ] {
            tail = tail
                .split_once(token)
                .unwrap_or_else(|| panic!("missing {token}"))
                .1;
        }
        assert!(sequence(&[ops[0], ops[1], "DEPBAR.LE SB0, 0x1"], &[]).is_err());
        let split = sequence(
            &[
                "LDGSTS.E.BYPASS.LTC128B.128 [R252+-0x7c00], [R186.64]",
                ops[1],
                ops[2],
            ],
            &[],
        )
        .unwrap();
        assert!(split.contains("sub.u32 %ptr, %ptr, 31744;"));
        assert!(split.contains("st.shared.v4.u32 [%ptr+0]"));
        assert!(single("F2F.F32.F64 R16, R4").is_ok());
    }

    #[test]
    fn async_copy_observes_prefix_and_wait_before_shared_load() {
        for (op, n) in [
            ("LDGSTS.E.128.ZFILL [RZ], [R4.64+0x4]", 12),
            ("LDGSTS.E.128.ZFILL [RZ], [R4.64+0xc]", 4),
            ("LDGSTS.E.128 [RZ], [R4.64], !PT", 0),
            ("LDGSTS.E.128 [RZ], [R4.64]", 16),
        ] {
            let ops = [op, "LDGDEPBAR", "DEPBAR.LE SB0, 0x0", "LDS R3, [RZ]"];
            let ptx = sequence(&ops, &[]).unwrap();
            assert_eq!(ptx.matches("ld.global.u8").count(), n);
            assert_eq!(ptx.matches("st.shared.u8").count(), 16);
            assert_eq!(ptx.matches("], 0;").count(), 16 - n);
            assert!(ptx.rfind("st.shared.u8").unwrap() < ptx.find("ld.shared.u32").unwrap());
            assert!(sequence(&[op, "LDGDEPBAR", "DEPBAR.LE SB0, 0x1"], &[]).is_err());
            assert!(sequence(&["BRA 0x20", op, "LDGDEPBAR", "DEPBAR.LE SB0, 0x0"], &[]).is_err());
            let twice = sequence(
                &[
                    op,
                    "LDGDEPBAR",
                    "LDGDEPBAR",
                    "DEPBAR.LE SB0, 0x0",
                    "LDS R3, [RZ]",
                ],
                &[],
            )
            .unwrap();
            assert_eq!(twice.matches("ld.global.u8").count(), n);
        }
    }

    #[test]
    fn bounded_brx_skips_adjacent_non_code_and_checks_all_targets() {
        let mut bank = vec![255u8; 600];
        bank[520..528].copy_from_slice(&[80, 0, 0, 0, 96, 0, 0, 0]);
        let ops = [
            "IMNMX.U32 R3, R2, 0x1, PT",
            "IMAD.SHL.U32 R5, R3, 0x4, RZ",
            "LDC R4, c[0x2][R5+0x208]",
            "SHF.R.S32.HI R5, RZ, 0x1f, R4",
            "BRX R4 -0x50",
            "EXIT",
            "EXIT",
        ];
        let ptx = sequence(&ops, &bank).unwrap();
        for dest in [80, 96] {
            assert!(ptx.contains(&format!("@%cond bra L{dest};")));
        }
        bank[520] = 16;
        assert!(sequence(&ops, &bank).unwrap_err().contains("bypasses"));
        bank[520] = 31;
        assert!(sequence(&ops, &bank).unwrap_err().contains("destination"));
    }

    #[test]
    fn word_load_cannot_extend_last_byte_parameter() {
        let info = [4, 23, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0];
        let listing = "/*0000*/ MOV R2, c[0x0][0x160] ; /* 0x0 */\n/* 0x0 */\n";
        let error = lower("probe", listing, &info, &[], None, None, None).unwrap_err();
        assert!(error.contains("argument 0 width 4"), "{error}");
    }

    #[test]
    fn query_spaces_and_constant_window_halves() {
        for (suffix, space) in [("S", "shared"), ("L", "local"), ("G", "global")] {
            let ptx = single(&format!("QSPC.E.{suffix} P2, RZ, [UR4]")).unwrap();
            assert!(ptx.contains("mov.b64 %wide, {%u4, %u5}"));
            assert!(ptx.contains(&format!("isspacep.{space} %p2, %wide")));
        }
        for off in ["0x50", "0x54"] {
            assert!(single(&format!("MOV R2, c[0x0][{off}]"))
                .unwrap()
                .contains("cvta.const.u64"));
        }
        assert!(single("ATOMG.E.ADD.64.STRONG.GPU PT, R10, [R10.64], R8")
            .unwrap()
            .contains("atom.global.add.u64"));
    }

    #[test]
    fn scalar_and_warp_instruction_variants() {
        for (op, expected) in [
            ("BAR.RED.AND.DEFER_BLOCKING 0x1, !P1", "bar.red.and.pred"),
            ("QSPC.E.L P4, RZ, [R2]", "isspacep.local"),
            ("BPT.TRAP 0x1", "trap;"),
            ("MATCH.ANY R5, R0", "match.any.sync.b32"),
            ("I2IP.S8.S32.SAT R7, R0, R7, R6", "cvt.pack.sat.s8.s32.b32"),
            ("I2IP.U8.S32.SAT R9, R0, R7, R6", "cvt.pack.sat.u8.s32.b32"),
            ("SGXT.U32 R7, R0, R7", "bfe.u32"),
            (
                "PLOP3.LUT P0, PT, R0.SIGN, !R5.SIGN, R9.SIGN, 0x96, 0x0",
                "not.b32",
            ),
        ] {
            assert!(single(op).unwrap().contains(expected), "{op}");
        }
    }

    #[test]
    fn indirect_call_uses_full_pointer_and_section_targets() {
        let ops = [
            "CALL.REL.NOINC R6 0x0",
            "CALL.REL.NOINC R8 0x0",
            "EXIT",
            "RET.REL.NODEC R20 0x0",
            "RET.REL.NODEC R20 0x0",
        ];
        let listing: String = ops
            .iter()
            .enumerate()
            .map(|(i, op)| format!("/*{:04x}*/ {op} ; /* 0x0 */\n/* 0x0 */\n", i * 16))
            .collect();
        let ptx = lower_with_callees(
            "probe",
            &listing,
            &[],
            &[],
            None,
            None,
            None,
            &[48, 64],
            &[],
            false,
        )
        .unwrap();
        for pair in ["{%r6, %r7}", "{%r8, %r9}"] {
            assert!(ptx.contains(&format!("mov.b64 %wide, {pair};")));
        }
        for target in [48, 64] {
            let branch = format!("setp.eq.u64 %cond, %wide, {target};\n@%cond bra L{target};");
            assert_eq!(ptx.matches(&branch).count(), 2);
        }
        assert_eq!(ptx.matches("@%cond bra L64;\ntrap;").count(), 2);
        for continuation in [16, 32] {
            assert_eq!(
                ptx.matches(&format!("setp.eq.u32 %cond, %r20, {continuation};"))
                    .count(),
                2
            );
        }
        assert!(lower("probe", &listing, &[], &[], None, None, None).is_err());
    }

    #[test]
    fn shared_atomic_spin_returns_success_and_increment_is_per_lane() {
        for (op,ptx) in [
            ("ATOMS.POPC.INC.32 RZ, [R9+URZ+0x8]","atom.shared.add.u32 %tmp, [%ptr+8], 1;"),
            ("ATOMS.CAST.SPIN.64 R6, [R3], R4, R6","mov.b64 %wide, {%r4, %r5};\nmov.b64 %prod, {%r6, %r7};\natom.shared.cas.b64 %prod, [%ptr+0], %wide, %prod;\nsetp.eq.u64 %cond, %prod, %wide;\nselp.u32 %r6, 1, 0, %cond;"),
            ("ATOMS.POPC.INC.32 RZ, [R8.X4+UR15]","mad.lo.u32 %ptr, %r8, 4, %smem;"),
            ("ATOMS.CAST.SPIN R5, [RZ], R4, R5","atom.shared.cas.b32 %tmp, [%ptr+0], %r4, %r5;\nsetp.eq.u32 %cond, %tmp, %r4;\nselp.u32 %r5, 1, 0, %cond;"),
        ] {
            let listing=format!("/*0000*/ {op} ; /* 0x0 */\n/* 0x0 */\n");
            assert!(lower("probe",&listing,&[],&[],None,Some(64),None).unwrap().contains(ptx));
        }
    }

    #[test]
    fn wide_bank2_literal_preserves_both_words_and_checks_bounds() {
        let listing = "/*0000*/ ULDC.64 UR4, c[0x2][0x8] ; /* 0x0 */\n/* 0x0 */\n";
        let mut bank = vec![0; 8];
        let value = 0xfedcba9876543210u64;
        bank.extend(value.to_le_bytes());
        let ptx = lower("probe", listing, &[], &bank, None, None, None).unwrap();
        assert!(ptx.contains(&format!("mov.b64 %wide, {value};")));
        assert!(lower("probe", listing, &[], &bank[..15], None, None, None).is_err());
        assert!(single("IMNMX R3, R1, R2, !P0")
            .unwrap()
            .contains("selp.b32 %r3, %carry, %tmp, %p0;"));
    }
    #[test]
    fn packed_multiplier_preserves_addend_and_shared_base() {
        let ptx = single("HFMA2.MMA R5, R5, 1, 1, R15").unwrap();
        assert!(ptx.contains("mov.b32 %carry, %r15;"));
        assert!(!ptx.contains("mov.b32 %smem,"));
        assert!(single("HFMA2.MMA R5, R5, R6, R7, R8").is_err());
    }

    #[test]
    fn wide_launch_dimensions_preserve_low_and_high_words() {
        for (off, lo, hi) in [(0, "%ntid.x", "%ntid.y"), (8, "%ntid.z", "%nctaid.x"),
                              (16, "%nctaid.y", "%nctaid.z")] {
            let ptx = single(&format!("ULDC.64 UR4, c[0x0][{off:#x}]")).unwrap();
            assert!(ptx.find(lo).unwrap() < ptx.find(hi).unwrap());
            assert!(ptx.contains("mov.b64 {%u4, %u5}, %wide;"));
            assert!(!ptx.contains("mov.u32 %wide,"));
        }
    }

    #[test]
    fn signed_packed_literal_keeps_its_encoded_sign() {
        let ptx = single("HFMA2.BF16_V2 R6, R4, R5.H0_H0, -136, -136").unwrap();
        assert!(!ptx.contains("neg.f16x2 %carry"));
        let reg = single("HFMA2.BF16_V2 R6, R4, R5.H0_H0, -R7").unwrap();
        assert!(reg.contains("neg.f16x2 %carry"));
    }

    #[test]
    fn f2i_preserves_directional_rounding() {
        for (suffix, mode) in [(".FLOOR", "rmi"), (".CEIL", "rpi"), (".TRUNC", "rzi"), ("", "rni")] {
            let ptx = single(&format!("F2I.S32.F32{suffix} R3, R2")).unwrap();
            assert!(ptx.contains(&format!("cvt.{mode}.s32.f32 %r3, %r2")));
        }
    }

    #[test]
    fn subtraction_carries_when_subtrahend_is_zero() {
        let uniform = single("UIADD3 UR4, UP0, -UR24, UR4, URZ").unwrap();
        assert!(uniform.contains("setp.ge.u32 %q0, %u4, %u24;"));
        let vector = single("IADD3 R22, P0, R20, -R25, RZ").unwrap();
        assert!(vector.contains("setp.ge.u32 %p0, %r20, %r25;"));
        let param = single("IADD3 R2, P1, R4, -c[0x0][0x50], RZ").unwrap();
        assert!(param.contains("setp.le.u32 %p1, %tmp, %r4;"));
        let add = single("IADD3 R22, P0, R20, R25, RZ").unwrap();
        assert!(add.contains("setp.lt.u32 %p0, %tmp, %r20;"));
    }

    #[test]
    fn onesweep_uniform_mask_and_scaled_atomic() {
        assert!(single("LDG.E.STRONG.SYS R23, [R20.64]")
            .unwrap()
            .contains("ld.volatile.global.u32"));
        assert!(single("STG.E.STRONG.SYS [R18.64], R17")
            .unwrap()
            .contains("st.volatile.global.u32"));
        let ptx = single("R2UR P2, URZ, R17").unwrap();
        assert!(ptx.contains("shfl.sync.idx.b32 %ptr, %r17, %tmp, 31, %carry"));
        assert!(ptx.contains("vote.sync.all.pred %p2, %cond, %carry"));
        assert!(single("R2UR P2, UR4, R17").is_err());
        let listing = "/*0000*/ ATOMS.ADD R17, [R17.X4], R16 ; /* 0x0 */\n/* 0x0 */\n";
        let ptx = lower("probe", listing, &[], &[], None, Some(64), None).unwrap();
        assert!(ptx.contains("mad.lo.u32 %ptr, %r17, 4, %smem;"));
        assert!(ptx.contains("atom.shared.add.u32 %r17, [%ptr+0], %r16;"));
    }

    #[test]
    fn packed_math_and_warp_bitwise_ops() {
        let half = single("HFMA2.MMA R7, R0, R7, R6").unwrap();
        assert_eq!(half.matches("cvt.rn.f16.f64 %ha, %wide").count(), 2);
        assert!(half.contains("or.b32 %r7, %tmp, %nt"));
        for (sass, ptx) in [
            (
                "IDP.2A.HI.S16.S8 R7, R0, R7, R6",
                "dp2a.hi.s32.s32 %r7, %r0, %r7, %r6",
            ),
            (
                "HFMA2.BF16_V2 R7, R0, R7, R6",
                "fma.rn.bf16x2 %r7, %tmp, %nt, %carry",
            ),
            ("HSET2.BF.GT.AND R7, R0, R7, PT", "set.gt.f16x2.f16x2"),
            ("HADD2 R7, R0, R5", "add.f16x2 %r7, %tmp, %nt"),
            ("HMUL2 R7, R0, R5", "mul.f16x2 %r7, %tmp, %nt"),
            ("F2F.F16.F32 R7, R2", "cvt.rn.f16.f32 %ha, %r2"),
            (
                "IDP.4A.U8.U8 R9, R0, R9, R4",
                "dp4a.u32.u32 %r9, %r0, %r9, %r4",
            ),
            ("VABSDIFF.U32 R9, R0, R9, R4", "sad.u32 %r9, %r0, %r9, %r4"),
            ("S2R R5, SR_EQMASK", "mov.u32 %r5, %lanemask_eq"),
            ("CS2R R4, SR_CLOCKLO", "mov.u64 %wide, %clock64"),
            (
                "ATOMG.E.MAX.STRONG.GPU PT, R7, [R2.64], R5",
                "atom.global.max.u32",
            ),
            ("BAR.RED.POPC.DEFER_BLOCKING 0x0, P0", "bar.red.popc.u32"),
            ("MATCH.ALL PT, R7, R2", "match.all.sync.b32"),
            (
                "MOVM.16.MT88 R7, R4",
                "movmatrix.sync.aligned.m8n8.trans.b16",
            ),
            ("REDUX UR8, R0", "and.b32 %carry, %carry, %ptr"),
            ("BMSK R7, R0, R7", "shl.b32 %tmp, 0xffffffff, %r7"),
        ] {
            assert!(single(sass).unwrap().contains(ptx));
        }
    }
    #[test]
    fn uniform_scoreboard_waits_require_their_producer() {
        for (producer, wait) in [
            ("R2UR UR4, R3", "DEPBAR.LE SB0, 0x0, {1}"),
            ("S2UR UR4, SR_CLOCKLO", "DEPBAR.LE SB0, 0x0"),
        ] {
            let listing=format!("/*0000*/ {producer} ; /* 0x0 */\n/* 0x0 */\n/*0010*/ {wait} ; /* 0x0 */\n/* 0x0 */\n");
            assert!(lower("probe", &listing, &[], &[], None, None, None).is_ok());
            assert!(single(wait).is_err());
            assert!(lower(
                "probe",
                &(listing + "/*0020*/ BRA 0x10 ; /* 0x0 */\n/* 0x0 */\n"),
                &[],
                &[],
                None,
                None,
                None
            )
            .is_err());
        }
        assert!(single("HMNMX2.NAN R0, R5.H1_H1, R0.H0_H0, PT")
            .unwrap()
            .contains("min.NaN.f16x2"));
        assert!(single("MUFU.SIN R3, R3").unwrap().contains("0f40c90fdb"));
    }

    #[test]
    fn matrix_fragments_offsets_and_atomic_aliases() {
        assert!(!single("IADD3 RZ, P0, R29, R18, RZ")
            .unwrap()
            .contains("add.u32 0,"));
        let ptx = single("HMMA.16816.F32.BF16 R8, R8, R2, R4").unwrap();
        assert!(ptx.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%r8, %r9, %r10, %r11}, {%r8, %r9, %r10, %r11}, {%r2, %r3}, {%r4, %r5, %r6, %r7}"));
        let ptx = single("ATOM.E.CAS.STRONG.GPU PT, R7, [R2+0x4], R6, R7").unwrap();
        assert!(ptx.contains("atom.cas.b32 %r7, [%wide+4], %r6, %r7"));
        assert!(single("RED.E.ADD.64.STRONG.GPU [R16.64], R14")
            .unwrap()
            .contains("mov.b64 %prod, {%r14, %r15}"));
    }

    #[test]
    fn high_word_math_and_active_lane_reductions() {
        for (sass, ptx) in [("MUFU.RCP64H", "rcp"), ("MUFU.RSQ64H", "rsqrt")] {
            let output = single(&format!("{sass} R3, R3")).unwrap();
            assert!(output.contains(&format!("mov.b64 %wide, {{0, %r3}};\n{ptx}.approx.ftz.f64 %wide, %wide;\nmov.b64 {{%tmp, %r3}}, %wide;")));
        }
        for (sass, ptx) in [
            ("SUM", "add.u32"),
            ("MIN", "min.u32"),
            ("MAX.S32", "max.s32"),
        ] {
            let output = single(&format!("@P0 REDUX.{sass} UR4, R3")).unwrap();
            assert!(output.contains(&format!(
                "activemask.b32 %tmp;\nredux.sync.{ptx} %u4, %r3, %tmp;"
            )));
        }
    }

    #[test]
    fn repeated_direct_calls_clone_closed_leaf_and_preserve_dynamic_returns() {
        let ops = [
            "MOV R2, 0x20",
            "CALL.REL.NOINC 0x70",
            "MOV R2, 0x40",
            "CALL.REL.NOINC 0x70",
            "EXIT",
            "NOP",
            "NOP",
            "MOV R4, R5",
            "@P0 BRA 0x90",
            "RET.REL.NODEC R2 0x0",
        ];
        let emit = |ops: &[&str]| {
            let listing: String = ops
                .iter()
                .enumerate()
                .map(|(i, op)| format!("/*{:04x}*/ {op} ; /* 0x0 */\n/* 0x0 */\n", i * 16))
                .collect();
            lower("probe", &listing, &[], &[], None, None, None).unwrap()
        };
        let ptx = emit(&ops);
        assert!(ptx.contains("call16_L144:") && ptx.contains("call48_L144:"));
        assert!(!ptx.contains("bra L112;"));
        let mut clobbered = ops;
        clobbered[7] = "MOV R2, R5";
        assert_eq!(emit(&clobbered).matches("bra L112;").count(), 2);
        let mut scheduled = [
            "MOV R15, 0x30",
            "IMAD.MOV.U32 R19, RZ, RZ, R12",
            "CALL.REL.NOINC 0x40",
            "EXIT",
            "IMAD.MOV.U32 R16, RZ, RZ, R15",
            "IMAD.MOV.U32 R17, RZ, RZ, RZ",
            "RET.REL.NODEC R16 0x0",
        ];
        assert!(!emit(&scheduled).contains("bra L64;"));
        scheduled[1] = "IMAD.MOV.U32 R15, RZ, RZ, R12";
        assert!(emit(&scheduled).contains("bra L64;"));
    }

    #[test]
    fn dynamic_shared_uses_launch_allocation() {
        let listing = "/*0000*/ LDS R2, [R3] ; /* 0x0 */\n/* 0x0 */\n";
        let ptx = lower("probe", listing, &[], &[], Some(&[0; 16]), Some(0), None).unwrap();
        assert!(ptx.contains(".extern .shared .align 16 .b8 dynamic_shared[];"));
        assert!(ptx.contains("mov.u32 %smem, dynamic_shared;"));
        assert!(lower("probe", listing, &[], &[], Some(&[0; 16]), None, None).is_err());
    }

    #[test]
    fn scoreboard_wait_checks_operands() {
        for count in ["0x0", "0x1", "0x3f"] {
            assert_eq!(
                single(&format!("DEPBAR.LE SB5, {count}")).unwrap(),
                single("NOP").unwrap()
            );
        }
        for op in [
            "DEPBAR.LE SB0, 0x1",
            "DEPBAR.LE SB5, 0x40",
            "DEPBAR.LE SB5, -1",
            "DEPBAR.LE SB5, 0x1, {4}",
            "DEPBAR SB5, 0x1",
            "LDGDEPBAR",
        ] {
            assert!(single(op).is_err(), "{op}");
        }
    }

    #[test]
    fn break_requires_barrier_register() {
        assert!(single("@P0 BREAK B1").is_ok());
        assert!(single("@!P0 BREAK B6").is_ok());
        assert!(single("BREAK R1").is_err());
    }

    #[test]
    fn reduction_exit_requires_both_predicates() {
        let ptx = single("@P0 EXIT P1").unwrap();
        assert!(ptx.contains("@!%p0 bra skip0;\n@%p1 ret;\nskip0:"));
        assert!(single("@!P0 EXIT")
            .unwrap()
            .contains("@%p0 bra skip0;\nret;"));
    }

    #[test]
    fn assertion_requires_matching_relocation() {
        let listing = "/*0000*/ CALL.ABS.NOINC 0x0 ; /* 0x0 */\n/* 0x0 */\n";
        let lower = |pcs: &[u64]| {
            lower_with_callees(
                "probe",
                listing,
                &[],
                &[],
                None,
                None,
                None,
                &[],
                pcs,
                false,
            )
        };
        assert!(lower(&[0]).unwrap().contains("trap;"));
        assert!(lower(&[]).is_err());
        assert!(lower(&[16]).is_err());
    }

    #[test]
    fn indirect_call_cannot_disappear() {
        assert!(single("CALL.ABS.NOINC R2").is_err());
        assert!(single("ULDC.64 UR8, c[0x4][0x70]").is_err());
        assert!(single("UNSUPPORTED R0").is_err());
    }

    #[test]
    fn mixed_width_layout() {
        let mut metadata = Vec::new();
        for (i, (off, width)) in [
            (0u16, 4u32),
            (4, 1),
            (8, 24),
            (32, 1),
            (33, 1),
            (36, 12),
            (48, 8),
        ]
        .into_iter()
        .enumerate()
        .rev()
        {
            metadata.extend([4, 23, 12, 0, 0, 0, 0, 0]);
            metadata.extend((i as u16).to_le_bytes());
            metadata.extend(off.to_le_bytes());
            metadata.extend((width << 18).to_le_bytes());
        }
        let result = params(&metadata).unwrap();
        assert_eq!(result[2].start, 8);
        assert_eq!(result[5].align, 4);
        assert_eq!(result[6].align, 8);
        metadata[10] = 35;
        assert!(params(&metadata).is_err());
    }
}
