// SPDX-License-Identifier: MPL-2.0
//! Synchronous lowering for Hopper collectives. The supported cluster maps
//! two 32-thread CTAs to alternating phases of the even physical block.
use super::{fragment, next, num, pair, pass, reg, Emitter, Res};

pub(super) fn cluster_stride(mut info: &[u8], smem: Option<u64>) -> Res<u64> {
    // params() already validated the metadata framing.
    while !info.is_empty() {
        let n = if info[0] == 4 {
            u16::from_le_bytes([info[2], info[3]]) as usize
        } else {
            0
        };
        if info[1] == 0x3d {
            pass(
                info[4..4 + n] == [2, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
                "unsupported cluster dimensions",
            )?;
            let size = smem
                .unwrap_or_default()
                .checked_next_multiple_of(128)
                .ok_or("cluster storage overflow")?;
            pass((128..=32768).contains(&size), "cluster shared storage")?;
            return Ok(size);
        }
        info = &info[4 + n..];
    }
    Ok(0)
}

pub(super) fn validate(ins: &mut [(i64, String, u32)], stride: u64) -> Res<()> {
    let mut init = false;
    let mut waited = false;
    let mut flushed = false;
    let mut completed = false;
    let mut warpgroup = false;
    let mut issued = false;
    let mut bulk = false;
    let mut arrived = false;
    let mut inbound = false;
    let mut window = None;
    for (_, s, _) in ins {
        if s.starts_with('@') {
            let op = s.split_whitespace().nth(1).unwrap_or("");
            pass(
                !["UBLK", "UTMA", "SYNCS", "UCGABAR", "WARPGROUP"]
                    .iter()
                    .any(|prefix| op.starts_with(prefix))
                    && !op.contains("GMMA."),
                "predicated collective",
            )?;
        }
        match s.as_str() {
            "WARPGROUP.ARRIVE" => {
                pass(!warpgroup, "nested warpgroup")?;
                warpgroup = true;
            }
            "WARPGROUP.DEPBAR.LE gsb0, 0x0" => {
                pass(warpgroup && issued, "unpaired warpgroup wait")?;
                warpgroup = false;
                issued = false;
            }
            _ if s
                .split_whitespace()
                .next()
                .is_some_and(|op| op.contains("GMMA.")) =>
            {
                pass(warpgroup, "missing warpgroup fence")?;
                issued = true;
            }
            _ if s.starts_with("SYNCS.EXCH.64 ") => {
                pass(!init, "multiple transaction barriers")?;
                init = true;
            }
            _ if s.starts_with("SYNCS.PHASECHK.") => {
                pass(completed, "unpaired transaction wait")?;
                waited = true;
            }
            "UTMACMDFLUSH" => {
                pass(bulk, "unpaired bulk commit")?;
                flushed = true;
            }
            "DEPBAR.LE SB0, 0x0" if bulk => {
                pass(flushed, "missing bulk commit")?;
                flushed = false;
                *s = "MEMBAR.ALL.GPU".into();
                bulk = false;
            }
            "UCGABAR_ARV" => {
                pass(stride != 0 && !arrived, "cluster arrive")?;
                arrived = true;
            }
            "UCGABAR_WAIT" => {
                pass(arrived, "cluster wait")?;
                arrived = false;
            }
            _ if s.starts_with("UBLKCP.G.S ")
                || s.starts_with("UBLKRED.G.S.ADD ")
                || s.starts_with("UTMASTG.2D ") =>
            {
                pass(!bulk, "multiple outstanding bulk operations")?;
                bulk = true
            }
            _ if s.starts_with("SYNCS.ARRIVE.TRANS64 ") => {
                pass(
                    init && !completed && !inbound,
                    "unsupported transaction phase",
                )?;
                inbound = true;
            }
            _ if s.starts_with("UBLKCP.S.G ") || s.starts_with("UTMALDG.2D ") => {
                pass(inbound, "missing transaction arrival")?;
                inbound = false;
                completed = true;
            }
            _ if stride != 0 && s.ends_with(", SR_SWINHI") => {
                window = Some(
                    s.split_whitespace()
                        .nth(1)
                        .ok_or("window")?
                        .trim_end_matches(',')
                        .to_owned(),
                );
                *s = "NOP".into();
            }
            _ if stride != 0
                && s.starts_with("MOV ")
                && window
                    .as_ref()
                    .is_some_and(|w| s.ends_with(&format!(", {w}"))) =>
            {
                window = Some(s[4..].split(',').next().unwrap().to_owned());
                *s = "NOP".into();
            }
            _ if stride != 0 && s.starts_with("LD.E ") => {
                let base = s
                    .split_once("[R")
                    .and_then(|(_, t)| t.strip_suffix(']'))
                    .ok_or("cluster address")?;
                pass(
                    window == Some(format!("R{}", num(base)? + 1)),
                    "cluster window",
                )?;
                *s = s.replacen("LD.E", "CLD", 1);
            }
            _ => (),
        }
    }
    pass(
        !arrived && !inbound && !bulk && !warpgroup && init == completed && completed == waited,
        "incomplete collective",
    )
}

// Execute both logical blocks up to each cluster barrier, keeping distinct
// architectural registers. Only the even block in each pair does work.
// Restrict this to straight-line code so every thread encounters every phase.
pub(super) fn schedule_cluster(body: &str) -> Res<String> {
    let body = body.split_once("ret;").ok_or("cluster exit")?;
    pass(
        body.1.lines().all(|l| l.is_empty() || l.ends_with(':'))
            && !body.0.contains("bra ")
            && !body.0.contains('@'),
        "divergent cluster",
    )?;
    let regs = regex::Regex::new(r"%([rupq][0-9]+)\b").unwrap();
    let mut out=String::from("mov.u32 %tmp, %ctaid.x;\nand.b32 %tmp, %tmp, 1;\nsetp.ne.u32 %cond, %tmp, 0;\n@%cond ret;\n");
    for phase in body.0.split("bar.sync 0;") {
        out.push_str("mov.u32 %rank, 0;\n");
        out.push_str(phase);
        out.push_str("mov.u32 %rank, 1;\n");
        out.push_str(&regs.replace_all(phase, "%v$1"));
        out.push_str("bar.sync 0;\n");
    }
    out.push_str("ret;\n");
    Ok(out)
}

fn indirect(s: &str) -> Res<&str> {
    s.strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .ok_or_else(|| "indirect operand".into())
}

// Only a single straight-line group may keep the intermediate values in
// hardware order. No SASS instruction can observe them before the last MMA.
pub(super) fn chain_eligible(ins: &[(i64, String, u32)]) -> bool {
    let products: Vec<_> = ins
        .iter()
        .enumerate()
        .filter(|(_, (_, s, _))| s.contains("GMMA."))
        .collect();
    let Some(&(first, (_, op, _))) = products.first() else {
        return false;
    };
    let Some((kind, args)) = op.split_once(' ') else {
        return false;
    };
    if !matches!(kind, "HGMMA.64x16x16.F32" | "HGMMA.64x16x16.F32.BF16") {
        return false;
    }
    let Some((dst, _)) = args.split_once(',') else {
        return false;
    };
    let Ok(start) = num(dst.trim_start_matches('R')) else {
        return false;
    };
    if !(0..=247).contains(&start)
        || ins
            .iter()
            .any(|(_, s, _)| s.contains("MMA.") && !s.starts_with(kind))
    {
        return false;
    }
    let last = products.last().unwrap().0;
    let regs = regex::Regex::new(r"\bR([0-9]+)\b").unwrap();
    for (idx, (pc, s, _)) in ins.iter().enumerate() {
        if idx < first || idx > last {
            if idx > last
                && s.strip_prefix("BRA ")
                    .is_some_and(|target| num(target).ok() == Some(*pc))
            {
                continue;
            }
            // A branch from elsewhere could enter at a later product.
            if s.contains("BRA") || s.contains("BRX") || s.contains("CALL") {
                return false;
            }
            continue;
        }
        if s.contains("GMMA.") {
            let line = s.strip_suffix(", gsb0").unwrap_or(s);
            if !line.starts_with(&format!("{kind} {dst}, gdesc["))
                || !line.ends_with(&format!(
                    "], {}",
                    if idx == first { "RZ, !UPT" } else { dst }
                ))
            {
                return false;
            }
        } else if !(s.starts_with("UIADD3.64 ")
            || s.starts_with("LOP3.LUT ")
            || s.starts_with("SHF.L.U32 ")
            || s == "NOP")
            || regs
                .captures_iter(s)
                .any(|c| num(&c[1]).is_ok_and(|v| (start..start + 8).contains(&v)))
        {
            return false;
        }
    }
    true
}

impl Emitter<'_> {
    pub(super) fn collective(&mut self, pc: i64, op: &str, x: &[&str]) -> Res<bool> {
        macro_rules! emit {($($arg:tt)*)=>{self.line(format!($($arg)*))}}
        let stride = self.cluster_stride;
        if stride != 0 {
            if matches!(op, "S2R" | "S2UR") {
                emit!("mov.u32 %cx0, %tid.x");
                emit!("mov.u32 %cx1, %ctaid.x");
            }
            match (op, x) {
                ("S2R" | "S2UR", [d, "SR_TID.X"]) => emit!("and.b32 {}, %cx0, 31", reg(d)?),
                ("S2R" | "S2UR", [d, "SR_CgaCtaId"]) => emit!("mov.u32 {}, %rank", reg(d)?),
                ("S2R" | "S2UR", [d, "SR_CTAID.X"]) => {
                    emit!("add.u32 {}, %cx1, %rank", reg(d)?);
                }
                ("CLD", [d, a]) | ("LDS", [d, a]) | ("STS", [a, d]) => {
                    self.shared = true;
                    let r = reg(indirect(a)?)?;
                    emit!("shr.u32 %tmp, {r}, 24");
                    emit!("and.b32 %ptr, {r}, 0xffffff");
                    emit!("mad.lo.u32 %ptr, %tmp, {stride}, %ptr");
                    emit!("add.u32 %ptr, %ptr, %smem");
                    if op == "STS" {
                        emit!("st.shared.u32 [%ptr], {}", reg(d)?);
                    } else {
                        emit!("ld.shared.u32 {}, [%ptr]", reg(d)?);
                    }
                }
                ("UCGABAR_ARV", _) => emit!("membar.cta"),
                ("UCGABAR_WAIT", _) => emit!("bar.sync 0"),
                ("CGAERRBAR", _) => emit!("membar.gl"),
                _ if op.starts_with("LDS") || op.starts_with("STS") || op.starts_with("BAR.") => {
                    return Err("unsupported clustered memory operation".into())
                }
                _ => return Ok(false),
            }
            return Ok(true);
        }
        match (op, x) {
            ("UIADD3.64", [dst, a, k, "URZ"]) => {
                emit!("mov.b64 %wide, {}", pair(a)?);
                emit!("add.u64 %wide, %wide, {}", num(k)?);
                emit!("mov.b64 {}, %wide", pair(dst)?);
            }
            ("FENCE.VIEW.ASYNC.S", _) => emit!("membar.cta"),
            ("UTMACMDFLUSH", _) => emit!("membar.gl"),
            ("SYNCS.EXCH.64", ["URZ", a, v]) => {
                self.shared = true;
                emit!("add.u32 %ptr, %smem, {}", reg(indirect(a)?)?);
                // Single producer, one phase. Keep the expected byte count
                // in the second word until the synchronous copy retires.
                emit!("setp.ne.u32 %cond, {}, 0x1ffffe", reg(v)?);
                emit!("@%cond trap");
                emit!("st.shared.u32 [%ptr], 0");
                emit!("st.shared.u32 [%ptr+4], 0");
            }
            ("SYNCS.ARRIVE.TRANS64", ["RZ", a, v]) => {
                // A warp with several producers needs a real asynchronous
                // transaction counter, not the single-issuer protocol below.
                emit!("activemask.b32 %tmp");
                emit!("popc.b32 %tmp, %tmp");
                emit!("setp.ne.u32 %cond, %tmp, 1");
                emit!("@%cond trap");
                emit!("add.u32 %cx20, %smem, {}", reg(indirect(a)?)?);
                emit!("st.shared.u32 [%cx20+4], {}", reg(v)?);
            }
            ("SYNCS.PHASECHK.TRANS64.TRYWAIT", [p, a, "RZ"]) => {
                emit!("add.u32 %ptr, %smem, {}", reg(indirect(a)?)?);
                emit!("ld.volatile.shared.u32 %tmp, [%ptr]");
                emit!("setp.eq.u32 {}, %tmp, 1", reg(p)?);
                emit!("membar.cta");
            }
            ("UBLKCP.S.G" | "UBLKCP.G.S" | "UBLKRED.G.S.ADD", [dst, src, n]) => {
                let load = op == "UBLKCP.S.G";
                let (shared, global) = if load { (dst, src) } else { (src, dst) };
                self.shared = true;
                emit!("add.u32 %ptr, %smem, {}", reg(indirect(shared)?)?);
                emit!("mov.b64 %wide, {}", pair(indirect(global)?)?);
                emit!("shl.b32 %cx0, {}, 4", reg(n)?);
                emit!("mov.u32 %cx1, %cx0");
                self.body.push_str(&format!("copy{pc}:\n"));
                emit!("setp.eq.u32 %cond, %cx1, 0");
                emit!("@%cond bra done{pc}");
                if op == "UBLKRED.G.S.ADD" {
                    emit!("ld.shared.u32 %tmp, [%ptr]");
                    emit!("atom.global.add.u32 %nt, [%wide], %tmp");
                } else {
                    self.transfer_word(load);
                }
                emit!("add.u32 %ptr, %ptr, 4");
                emit!("add.u64 %wide, %wide, 4");
                emit!("sub.u32 %cx1, %cx1, 4");
                emit!("bra copy{pc}");
                self.body.push_str(&format!("done{pc}:\n"));
                if load {
                    self.complete_copy();
                }
            }
            ("UTMALDG.2D" | "UTMASTG.2D", [s, g]) => {
                self.tensor_copy(pc, op == "UTMALDG.2D", indirect(s)?, indirect(g)?)?
            }
            ("WARPGROUP.ARRIVE", _) => emit!("membar.cta"),
            ("WARPGROUP.DEPBAR.LE", ["gsb0", "0x0"]) => emit!("bar.sync 0"),
            (_, [dst, desc, tail @ ..]) if op.contains("GMMA.") => {
                let tail = tail.strip_suffix(&["gsb0"]).unwrap_or(tail);
                let accumulate = match tail {
                    ["RZ", "!UPT"] => false,
                    [src] if src == dst => true,
                    _ => return Err("GMMA accumulation or group".into()),
                };
                self.gemm(pc, op, dst, desc, accumulate)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn transfer_word(&mut self, load: bool) {
        if load {
            self.line("ld.global.u32 %tmp, [%wide]".into());
            self.line("st.shared.u32 [%ptr], %tmp".into());
        } else {
            self.line("ld.shared.u32 %tmp, [%ptr]".into());
            self.line("st.global.u32 [%wide], %tmp".into());
        }
    }
    fn complete_copy(&mut self) {
        self.line("ld.shared.u32 %tmp, [%cx20+4]".into());
        self.line("setp.ne.u32 %cond, %tmp, %cx0".into());
        self.line("@%cond trap".into());
        self.line("membar.cta".into());
        self.line("st.volatile.shared.u32 [%cx20], 1".into());
    }
    // Portable 2-D tensor map, see hook/include/rcd_tensor_map.h.
    fn tensor_copy(&mut self, pc: i64, load: bool, s: &str, g: &str) -> Res<()> {
        self.shared = true;
        macro_rules! emit {($($arg:tt)*)=>{self.line(format!($($arg)*))}}
        emit!("mov.b64 %ca0, {}", pair(g)?);
        emit!("ld.global.u32 %tmp, [%ca0]");
        emit!("setp.ne.u32 %cond, %tmp, 0x32444352");
        emit!("@%cond trap");
        emit!("ld.global.u32 %cx2, [%ca0+4]");
        emit!("ld.global.u64 %ca1, [%ca0+8]");
        for i in 0..4 {
            emit!("ld.global.u32 %cx{}, [%ca0+{}]", i + 3, 16 + 4 * i);
        }
        emit!("mul.lo.u32 %cx0, %cx5, %cx6");
        emit!("shl.b32 %cx0, %cx0, 2");
        emit!("add.u32 %ptr, %smem, {}", reg(s)?);
        emit!("mov.u32 %cx7, 0");
        emit!("mov.u32 %cx8, 0");
        let bias = if load { 2 } else { 1 };
        self.body.push_str(&format!("tensor{pc}:\n"));
        emit!("add.u32 %cx9, %cx7, {}", next(s, bias)?);
        emit!("add.u32 %cx10, %cx8, {}", next(s, bias + 1)?);
        emit!("setp.ge.u32 %cond, %cx9, %cx3");
        emit!("setp.ge.or.u32 %cond, %cx10, %cx4, %cond");
        if load {
            emit!("@%cond st.shared.u32 [%ptr], 0");
        }
        emit!("@%cond bra advance{pc}");
        emit!("mad.lo.u32 %tmp, %cx10, %cx2, %cx9");
        emit!("mad.wide.u32 %wide, %tmp, 4, %ca1");
        self.transfer_word(load);
        self.body.push_str(&format!("advance{pc}:\n"));
        emit!("add.u32 %ptr, %ptr, 4");
        emit!("add.u32 %cx7, %cx7, 1");
        emit!("setp.lt.u32 %cond, %cx7, %cx5");
        emit!("@%cond bra tensor{pc}");
        emit!("mov.u32 %cx7, 0");
        emit!("add.u32 %cx8, %cx8, 1");
        emit!("setp.lt.u32 %cond, %cx8, %cx6");
        emit!("@%cond bra tensor{pc}");
        if load {
            self.complete_copy();
        }
        Ok(())
    }
    // A Hopper warpgroup consists of four warps, each owning 16 rows.
    // In each warp, lane 4*g+t holds the t-th word from row g and g+8
    // of A, and the t-th word from column g of B, in both K halves.
    fn warp_mma(&mut self, format: &str, columns: i64, dst: &str, accumulate: bool) -> Res<()> {
        let kind = match format {
            "16.F32" => "m16n8k16.row.col.f32.f16.f16.f32",
            "16.F32.BF16" => "m16n8k16.row.col.f32.bf16.bf16.f32",
            "32.S8.S8" => "m16n8k32.row.col.s32.s8.s8.s32",
            _ => return Err("unsupported warp MMA".into()),
        };
        macro_rules! emit {($($arg:tt)*)=>{self.line(format!($($arg)*))}}
        emit!("mad.lo.u32 %cx9, %cx7, 4, %cx0");
        emit!("add.u32 %cx10, %cx9, %cx8");
        emit!("ld.shared.b32 %cx16, [%cx9]");
        emit!("ld.shared.b32 %cx17, [%cx10]");
        emit!("add.u32 %cx9, %cx9, %cx2");
        emit!("add.u32 %cx10, %cx10, %cx2");
        emit!("ld.shared.b32 %cx18, [%cx9]");
        emit!("ld.shared.b32 %cx19, [%cx10]");
        emit!("mad.lo.u32 %cx1, %cx7, 4, %cx1");
        emit!("mad.lo.u32 %cx1, %cx6, 16, %cx1");
        for n in 0..columns / 8 {
            let out = fragment(
                &format!(
                    "R{}",
                    num(dst.strip_prefix('R').ok_or("GMMA destination")?)? + 4 * n
                ),
                4,
            )?;
            emit!("mad.lo.u32 %cx9, %cx15, {n}, %cx1");
            emit!("ld.shared.b32 %cx21, [%cx9]");
            emit!("add.u32 %cx9, %cx9, %cx3");
            emit!("ld.shared.b32 %cx22, [%cx9]");
            if !accumulate {
                for i in 0..4 {
                    emit!("mov.b32 {}, 0", next(dst, 4 * n + i)?);
                }
            }
            emit!("mma.sync.aligned.{kind} {out}, {{%cx16,%cx17,%cx18,%cx19}}, {{%cx21,%cx22}}, {out}");
        }
        Ok(())
    }

    // Unswizzled K-major tiles. Four 32-bit results per lane:
    // two adjacent columns, rows separated by eight.
    fn gemm(&mut self, pc: i64, op: &str, dst: &str, desc: &str, accumulate: bool) -> Res<()> {
        let (family, shape) = op.split_once(".64x").ok_or("GMMA shape")?;
        let (n, format) = shape.split_once('x').ok_or("GMMA width")?;
        let columns = num(n)?;
        pass(
            (8..=256).contains(&columns) && columns % 8 == 0,
            "GMMA columns",
        )?;
        pass(
            matches!(
                (family, format),
                ("HGMMA", "16.F32" | "16.F32.BF16")
                    | ("IGMMA", "32.S8.S8")
                    | ("BGMMA", "256.AND.POPC")
                    | ("QGMMA", "32.F32.E4M3.E4M3")
            ),
            "GMMA format",
        )?;
        self.shared = true;
        let base = indirect(desc.strip_prefix("gdesc").ok_or("matrix descriptor")?)?;
        macro_rules! emit {($($arg:tt)*)=>{self.line(format!($($arg)*))}}
        for j in 0..2 {
            let low = next(base, 2 * j)?;
            let high = next(base, 2 * j + 1)?;
            emit!("and.b32 %tmp, {high}, 0xffffc000");
            emit!("setp.ne.u32 %cond, %tmp, 0");
            emit!("@%cond trap");
            emit!("and.b32 %tmp, {low}, 0x3fff");
            emit!("mad.lo.u32 %cx{j}, %tmp, 16, %smem");
            emit!("bfe.u32 %cx{}, {low}, 16, 14", 2 + j);
            emit!("shl.b32 %cx{}, %cx{}, 4", 2 + j, 2 + j);
        }
        emit!("mov.u32 %cx4, %tid.x");
        emit!("bfe.u32 %cx5, %cx4, 5, 2");
        if self.native_chain {
            // Lane 0..15 selects a row/column. Bit 4 selects eight
            // contiguous halves in the K dimension.
            emit!("and.b32 %cx6, %cx4, 7");
            emit!("bfe.u32 %cx7, %cx4, 3, 1");
            emit!("bfe.u32 %cx9, %cx4, 4, 1");
            emit!("mad.lo.u32 %cx5, %cx5, 2, %cx7");
            for side in 0..2 {
                emit!("shl.b32 %cx8, {}, 4", next(base, 2 * side + 1)?);
                let row = if side == 0 { 5 } else { 7 };
                let stride = side + 2;
                emit!("mad.lo.u32 %cx10, %cx{row}, %cx8, %cx{side}");
                emit!("mad.lo.u32 %cx10, %cx6, 16, %cx10");
                emit!("mad.lo.u32 %cx10, %cx9, %cx{stride}, %cx10");
                for word in 0..4 {
                    emit!(
                        "ld.shared.b32 %cx{}, [%cx10+{}]",
                        16 + 4 * side + word,
                        4 * word
                    );
                }
            }
            let ty = if format == "16.F32" { "f16" } else { "bf16" };
            for n in 0..2 {
                let out = fragment(
                    &format!(
                        "R{}",
                        num(dst.strip_prefix('R').ok_or("GMMA destination")?)? + 4 * n
                    ),
                    4,
                )?;
                if !accumulate {
                    for i in 0..4 {
                        emit!("mov.b32 {}, 0", next(dst, 4 * n + i)?);
                    }
                }
                emit!("mma.sync.aligned.m16n8k16.row.col.f32.{ty}.{ty}.f32 {out}, {{%cx16,%cx17,%cx18,%cx19}}, {{%cx{},%cx{}}}, {out}",20+2*n,21+2*n);
            }
            return Ok(());
        }
        emit!("bfe.u32 %cx6, %cx4, 2, 3");
        emit!("and.b32 %cx7, %cx4, 3");
        emit!("mad.lo.u32 %cx0, %cx6, 16, %cx0");

        emit!("shl.b32 %cx8, {}, 4", next(base, 1)?);
        emit!("shl.b32 %cx5, %cx5, 1");
        emit!("mad.lo.u32 %cx0, %cx5, %cx8, %cx0");
        emit!("shl.b32 %cx15, {}, 4", next(base, 3)?);
        if matches!(family, "HGMMA" | "IGMMA") && std::env::var_os("RCD_GMMA_SCALAR").is_none() {
            return self.warp_mma(format, columns, dst, accumulate);
        }
        emit!("mad.lo.u32 %cx1, %cx7, 32, %cx1");
        for j in 0..columns / 2 {
            let seed = if accumulate {
                next(dst, j)?
            } else {
                "0".into()
            };
            emit!("mov.b32 %cf0, {seed}");
            emit!("mov.b32 %cx14, {seed}");
            emit!(
                "add.u32 %cx9, %cx0, {}",
                if j % 4 >= 2 { "%cx8" } else { "0" }
            );
            emit!("add.u32 %cx10, %cx1, {}", 16 * (j % 2));
            emit!("mad.lo.u32 %cx10, %cx15, {}, %cx10", j / 4);
            emit!("mov.u32 %cx11, 0");
            self.body.push_str(&format!("dot{pc}_{j}:\n"));
            let step = match op.as_bytes()[0] {
                b'B' => {
                    emit!("ld.shared.u32 %cx12, [%cx9]");
                    emit!("ld.shared.u32 %cx13, [%cx10]");
                    emit!("and.b32 %cx12, %cx12, %cx13");
                    emit!("popc.b32 %cx12, %cx12");
                    emit!("add.u32 %cx14, %cx14, %cx12");
                    4
                }
                b'I' => {
                    emit!("ld.shared.s8 %cx12, [%cx9]");
                    emit!("ld.shared.s8 %cx13, [%cx10]");
                    emit!("mad.lo.s32 %cx14, %cx12, %cx13, %cx14");
                    1
                }
                b'Q' => {
                    for i in 1..=2 {
                        // Decode E4M3 by rebiasing an exact half representation.
                        emit!("ld.shared.u8 %cx12, [%cx{}]", 8 + i);
                        emit!("and.b32 %cx13, %cx12, 127");
                        emit!("setp.eq.u32 %cond, %cx13, 127");
                        emit!("shl.b32 %cx13, %cx13, 7");
                        emit!("and.b32 %cx12, %cx12, 128");
                        emit!("mad.lo.u32 %cx13, %cx12, 256, %cx13");
                        emit!("cvt.u16.u32 %ha, %cx13");
                        emit!("cvt.f32.f16 %cf{i}, %ha");
                        emit!("mul.f32 %cf{i}, %cf{i}, 0f43800000");
                        emit!("@%cond mov.b32 %cf{i}, 0x7fc00000");
                    }
                    emit!("fma.rn.f32 %cf0, %cf1, %cf2, %cf0");
                    1
                }
                _ => {
                    for i in 1..=2 {
                        if op.ends_with("BF16") {
                            emit!("ld.shared.u16 %cx12, [%cx{}]", 8 + i);
                            emit!("shl.b32 %cx12, %cx12, 16");
                            emit!("mov.b32 %cf{i}, %cx12");
                        } else {
                            emit!("ld.shared.b16 %ha, [%cx{}]", 8 + i);
                            emit!("cvt.f32.f16 %cf{i}, %ha");
                        }
                    }
                    emit!("fma.rn.f32 %cf0, %cf1, %cf2, %cf0");
                    2
                }
            };
            emit!("add.u32 %cx9, %cx9, {step}");
            emit!("add.u32 %cx10, %cx10, {step}");
            emit!("add.u32 %cx11, %cx11, 1");
            emit!("setp.eq.u32 %cond, %cx11, {}", 16 / step);
            emit!("@%cond add.u32 %cx9, %cx9, %cx2");
            emit!("@%cond add.u32 %cx10, %cx10, %cx3");
            emit!("@%cond sub.u32 %cx9, %cx9, 16");
            emit!("@%cond sub.u32 %cx10, %cx10, 16");
            emit!("setp.lt.u32 %cond, %cx11, {}", 32 / step);
            emit!("@%cond bra dot{pc}_{j}");
            emit!(
                "mov.b32 {}, {}",
                next(dst, j)?,
                if matches!(op.as_bytes()[0], b'I' | b'B') {
                    "%cx14"
                } else {
                    "%cf0"
                }
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(ops: &[&str], stride: u64) -> Res<()> {
        let mut ins: Vec<_> = ops
            .iter()
            .enumerate()
            .map(|(i, s)| (i as i64 * 16, s.to_string(), 0))
            .collect();
        validate(&mut ins, stride)
    }

    #[test]
    fn transaction_order() {
        let load = [
            "SYNCS.EXCH.64 URZ, [UR7], UR4",
            "SYNCS.ARRIVE.TRANS64 RZ, [UR7], R0",
            "UBLKCP.S.G [UR6], [UR4], UR8",
            "SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR5], RZ",
        ];
        assert!(check(&load, 0).is_ok());
        for i in 0..load.len() {
            let mut bad = load.to_vec();
            bad.remove(i);
            assert!(check(&bad, 0).is_err(), "omitted {}", load[i]);
        }
        let store = [
            "UTMASTG.2D [UR4], [UR8]",
            "UTMACMDFLUSH",
            "DEPBAR.LE SB0, 0x0",
        ];
        assert!(check(&store, 0).is_ok());
        assert!(check(&store[..2], 0).is_err());
        assert!(check(&[store[0], store[2]], 0).is_err());
        assert!(check(&["@P0 UBLKCP.S.G [UR6], [UR4], UR8"], 0).is_err());
    }

    #[test]
    fn straight_chain_requires_dead_intermediates() {
        let begin = "HGMMA.64x16x16.F32 R24, gdesc[UR4], RZ, !UPT";
        let next = "HGMMA.64x16x16.F32 R24, gdesc[UR8], R24, gsb0";
        let eligible = |ops: &[&str]| {
            chain_eligible(
                &ops.iter()
                    .enumerate()
                    .map(|(i, s)| (16 * i as i64, s.to_string(), 0))
                    .collect::<Vec<_>>(),
            )
        };
        assert!(eligible(&[begin, "UIADD3.64 UR8, UR4, 0x80, URZ", next]));
        assert!(eligible(&[begin, "SHF.L.U32 R4, R0.reuse, 0x3, RZ", next]));
        assert!(!eligible(&[
            begin,
            "SHF.L.U32 R4, R31.reuse, 0x3, RZ",
            next
        ]));
        assert!(!eligible(&[next]));
        assert!(!eligible(&[begin, begin]));
        assert!(!eligible(&[begin, "BRA 0x20", next]));
        assert!(!eligible(&[begin, "WARPGROUP.DEPBAR.LE gsb0, 0x0", next]));
    }

    #[test]
    fn warpgroup_order() {
        let ops = [
            "WARPGROUP.ARRIVE",
            "HGMMA.64x8x16.F32 R24, gdesc[UR4], RZ, !UPT, gsb0",
            "WARPGROUP.DEPBAR.LE gsb0, 0x0",
        ];
        assert!(check(&ops, 0).is_ok());
        assert!(check(&ops[1..], 0).is_err());
        assert!(check(&ops[..2], 0).is_err());
    }

    #[test]
    fn cluster_pair() {
        let mut info = [4, 0x3d, 12, 0, 2, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
        assert_eq!(cluster_stride(&info, Some(1152)).unwrap(), 1152);
        assert!(cluster_stride(&info, Some(u64::MAX)).is_err());
        info[4] = 4;
        assert!(cluster_stride(&info, Some(1152)).is_err());
        assert!(check(&["UCGABAR_ARV", "UCGABAR_WAIT"], 1152).is_ok());
        assert!(check(&["UCGABAR_WAIT"], 1152).is_err());
        assert!(schedule_cluster("@%p0 bra L48;\nret;").is_err());
        let ptx =
            schedule_cluster("mov.u32 %r1, %rank;\nbar.sync 0;\nmov.u32 %r2, %r1;\nret;").unwrap();
        assert!(ptx.contains("mov.u32 %vr2, %vr1;"));
    }
}
