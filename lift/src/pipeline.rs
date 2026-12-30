// SPDX-License-Identifier: MPL-2.0
//! CTA-local TMA pipeline. Queue immutable tile coordinates at issue.
//! Materialize the ready transaction cooperatively on the consuming wait.
//! Only one transaction is resident. The virtual addresses of other stages
//! remain valid even when the whole software pipeline exceeds hardware LDS.
use super::{next, num, pass, pred, reg, Emitter, Res};
use std::fmt::Write;

pub(super) fn prepare(ins: &mut [(i64, String, u32)]) -> Res<bool> {
    if !ins
        .iter()
        .any(|(_, s, _)| s.starts_with("UTMALDG.2D ") && s.contains(", desc["))
    {
        return Ok(false);
    }
    let mut offsets = Vec::new();
    let mut group = false;
    let mut products = 0;
    let mut arrivals = Vec::new();
    let mut releases = Vec::new();
    let mut waits = Vec::new();
    let mut issuing = false;
    let mut transfers = 0;
    for (_, s, _) in ins {
        if s.starts_with("UTMALDG.2D ") {
            pass(
                issuing && s.contains(", desc[UR"),
                "TMA without transaction",
            )?;
            transfers += 1;
            pass(transfers <= 32, "TMA queue overflow")?;
            *s = s.replace("UTMALDG.2D ", "TMA2 ").replace("desc[", "[");
        } else if let Some(r) = s
            .strip_prefix("ULDC.64 ")
            .and_then(|x| x.strip_suffix(", c[0x0][0x198]"))
        {
            *s = format!("PARAMBASE {r}");
        } else if let Some(r) = s
            .strip_prefix("LDC ")
            .and_then(|x| x.strip_suffix(", c[0x0][0x140]"))
        {
            // No remote cluster operands: choose the CTA barrier fallback.
            *s = format!("MOV {r}, RZ");
        } else if s.starts_with("SYNCS.EXCH.64 ") {
            let slot = num(s
                .split_once('+')
                .and_then(|(_, s)| s.split_once(']'))
                .ok_or("pipeline barrier offset")?
                .0)?;
            pass(
                slot % 8 == 0 && !offsets.contains(&(slot % 128)),
                "aliased pipeline barriers",
            )?;
            offsets.push(slot % 128);
        } else if s.starts_with("SYNCS.ARRIVE.") || s.starts_with("SYNCS.PHASECHK.") {
            let addr = s.split(", ").nth(1).ok_or("pipeline address")?;
            let offset = barrier_offset(addr)?;
            pass(offsets.contains(&(offset % 128)), "uninitialized barrier")?;
            if s.starts_with("SYNCS.ARRIVE.TRANS64 RZ, ") {
                pass(!issuing || transfers > 0, "empty transaction")?;
                issuing = true;
                transfers = 0;
                arrivals.push(offset);
            } else if s.starts_with("SYNCS.ARRIVE.TRANS64.A1T0 ") {
                releases.push(offset);
            } else if s.starts_with("SYNCS.PHASECHK.TRANS64.TRYWAIT ") {
                waits.push(offset);
            } else {
                return Err("unsupported pipeline sync".into());
            }
        } else if s == "WARPGROUP.ARRIVE" {
            pass(!group, "nested group")?;
            group = true
        } else if s == "WARPGROUP.DEPBAR.LE gsb0, 0x0" {
            pass(group, "group wait")?;
            group = false
        } else if s.contains("GMMA.") {
            pass(
                group && s.starts_with("HGMMA.64x64x16.F16 "),
                "pipeline MMA",
            )?;
            products += 1;
        } else if s.contains("CLUSTER")
            || s.contains(" LDS")
            || s.contains(" STS")
            || s.contains("UTMA")
            || s.starts_with("SYNCS.")
            || s.contains(" SYNCS.ARRIVE")
            || s.starts_with("LDS")
            || s.starts_with("STS")
        {
            return Err("mixed DSM or untracked shared accesses".into());
        }
    }
    pass(
        !group && products > 0 && transfers > 0 && offsets.len() >= 2,
        "pipeline barriers",
    )?;
    pass(
        !arrivals.is_empty()
            && !releases.is_empty()
            && releases
                .iter()
                .all(|r| !arrivals.contains(r) && waits.contains(r))
            && arrivals.iter().any(|a| waits.contains(a))
            && waits
                .iter()
                .all(|w| arrivals.contains(w) || releases.contains(w)),
        "unmatched pipeline wait",
    )?;
    Ok(true)
}

// Disjoint accumulators repeated in the same order. Only move the
// lane transpose outside a group if no instruction observes a partial sum.
pub(super) fn cycle(ins: &[(i64, String, u32)]) -> Option<usize> {
    let begin = ins.iter().position(|(_, s, _)| s == "WARPGROUP.ARRIVE")?;
    let end = ins
        .iter()
        .position(|(_, s, _)| s.starts_with("WARPGROUP.DEPBAR"))?;
    if begin >= end
        || ins
            .iter()
            .filter(|(_, s, _)| s == "WARPGROUP.ARRIVE")
            .count()
            != 1
    {
        return None;
    }
    let mut dst = Vec::new();
    let mut other = Vec::new();
    for (_, s, _) in &ins[begin + 1..end] {
        let (op, args) = s.split_once(' ')?;
        match op {
            "HGMMA.64x64x16.F16" => dst.push(num(args.split_once(',')?.0.strip_prefix('R')?).ok()?),
            "BSSY" | "IADD3" | "IADD3.X" | "IMAD.X" | "IMAD.MOV.U32" | "MOV" | "R2UR"
            | "SHF.R.S32.HI" | "SHF.L.U32" | "LOP3.LUT" => {
                for token in args.split(", ") {
                    if let Some(r) = token.trim_end_matches(".reuse").strip_prefix('R') {
                        if r != "Z" {
                            other.push(num(r).ok()?);
                        }
                    }
                }
            }
            _ => return None,
        }
    }
    let width = dst.iter().skip(1).position(|d| d == &dst[0])? + 1;
    if width > 16 || dst.len() % width != 0 || !dst.chunks(width).all(|c| c == &dst[..width]) {
        return None;
    }
    for (i, &r) in dst[..width].iter().enumerate() {
        if dst[..i].iter().any(|q| (q - r).abs() < 16)
            || other.iter().any(|q| *q >= r && *q < r + 16)
        {
            return None;
        }
    }
    Some(width)
}

// A contiguous prefilled ring with a single refill site. Restrict lookahead
// to one straight-line group. Other schedules retain synchronous materialization.
pub(super) fn prefetch_depth(ins: &[(i64, String, u32)], slots: &[i64]) -> usize {
    if std::env::var_os("RCD_TMA_SYNC").is_some()
        || slots.len() < 3
        || slots.first() != slots.last()
        || !slots[..slots.len() - 1]
            .windows(2)
            .all(|w| w[1] == w[0] + 8)
        || slots[0] % 128 + 8 * (slots.len() as i64 - 2) >= 128
    {
        return 0;
    }
    let mut group = false;
    let mut n = 0;
    for (_, s, _) in ins {
        if s == "WARPGROUP.ARRIVE" {
            if n != 0 {
                return 0;
            }
            group = true;
        } else if s.starts_with("WARPGROUP.DEPBAR") {
            group = false
        } else if group && s.starts_with("HGMMA.") {
            n += 1
        } else if group && (s.contains("BRA ") || s.contains("SYNCS.")) {
            return 0;
        }
    }
    if n >= 16
        && std::env::var_os("RCD_TMA_PREFIX").is_none()
        && std::env::var_os("RCD_GFX12_SW128").is_some()
        && full_schedule(ins, slots.len() - 1)
    {
        32
    } else {
        n.min(3)
    }
}

// The register bank may be published only after a complete group,
// before refill. Reject ambiguous ownership or multiple release sites.
fn full_schedule(ins: &[(i64, String, u32)], depth: usize) -> bool {
    let mut filled = 0;
    let mut ended = false;
    let mut released = false;
    for (_, s, _) in ins {
        if s.starts_with("SYNCS.ARRIVE.TRANS64 RZ,") {
            if !released {
                filled += 1;
            }
        } else if s == "WARPGROUP.ARRIVE" {
            if filled != depth || ended {
                return false;
            }
        } else if s.starts_with("WARPGROUP.DEPBAR") {
            ended = true;
        } else if s.starts_with("SYNCS.ARRIVE.TRANS64.A1T0") {
            if !ended || released {
                return false;
            }
            released = true;
        }
    }
    released
}

// Four disjoint accumulator tiles repeated for four K slices.
// true = K in rows, false = K in columns. Check actual page ownership
// at each use too: the instruction shape alone cannot guarantee it.
pub(super) fn roll_layout(ins: &[(i64, String, u32)]) -> Option<bool> {
    if cycle(ins) != Some(4) {
        return None;
    }
    let mut layout = None;
    let mut count = 0;
    for (_, s, _) in ins.iter().filter(|(_, s, _)| s.starts_with("HGMMA.")) {
        let trans = match s.split_once(']')?.1.split_once(',')?.0 {
            ".tnspA.tnspB" => true,
            "" => false,
            _ => return None,
        };
        if layout.is_some() && layout != Some(trans) {
            return None;
        }
        layout = Some(trans);
        count += 1;
    }
    if count == 16 {
        layout
    } else {
        None
    }
}

// Tag register pair and whether to compare instead of recording a tag.
fn tn_fragment_tag(side: i64, slot: usize) -> (usize, bool) {
    match (side, slot) {
        (0, _) => (0, slot % 2 == 1),
        (1, 0 | 3) => (22, slot == 3),
        (1, _) => (20, slot == 2),
        _ => unreachable!(),
    }
}

// Index the two 16-page operands in K-slice order.
fn stripe(chunk: usize) -> usize {
    (chunk / 4) * 2 + (chunk % 2) + (chunk % 4 / 2) * 8
}

// A zero-initialized accumulator with no other uses on a single-backedge
// loop may stay in native lane order until the loop falls through.
pub(super) fn accumulator_loop(ins: &[(i64, String, u32)]) -> Option<(i64, Vec<i64>)> {
    let tiles: Vec<_> = ins
        .iter()
        .filter_map(|(_, s, _)| {
            s.strip_prefix("HGMMA.64x64x16.F16 R")?
                .split_once(',')?
                .0
                .parse::<i64>()
                .ok()
        })
        .take(4)
        .collect();
    if tiles.len() != 4 {
        return None;
    }
    let wait = ins
        .iter()
        .position(|(_, s, _)| s.starts_with("SYNCS.PHASECHK.TRANS64.TRYWAIT"))?;
    let release = ins
        .iter()
        .position(|(_, s, _)| s.starts_with("SYNCS.ARRIVE.TRANS64.A1T0"))?;
    let (end, (pc, _, _), start) = ins.iter().enumerate().skip(release).find_map(|(i, x)| {
        let dest = num(x.1.split_once(" BRA ")?.1).ok()?;
        if dest > ins[wait].0 {
            return None;
        }
        Some((i, x, ins.iter().position(|t| t.0 == dest)?))
    })?;
    let prologue = &ins[..start];
    let mut zero = [false; 256];
    let mentions = |s: &str| {
        s.split(|c: char| !c.is_ascii_alphanumeric())
            .filter_map(|t| t.strip_prefix('R')?.parse::<i64>().ok())
            .collect::<Vec<_>>()
    };
    for (_, s, _) in prologue {
        if s.contains("BRA ") {
            zero.fill(false);
        }
        for r in mentions(s) {
            *zero.get_mut(r as usize)? = false;
        }
        if let Some(r) = s
            .strip_prefix("CS2R R")
            .and_then(|s| s.strip_suffix(", SRZ"))
        {
            let r = r.parse::<usize>().ok()?;
            zero.get_mut(r..r + 2)?.fill(true);
        }
    }
    for &r in &tiles {
        if !zero.get(r as usize..r as usize + 16)?.iter().all(|x| *x) {
            return None;
        }
    }
    for (_, s, _) in &ins[start..end] {
        if s.starts_with("HGMMA.") {
            continue;
        }
        if mentions(s)
            .iter()
            .any(|r| tiles.iter().any(|t| *r >= *t && *r < *t + 16))
        {
            return None;
        }
        if let Some((_, target)) = s.split_once("BRA ") {
            let target = num(target).ok()?;
            if target < ins[start].0 || target > *pc {
                return None;
            }
        }
    }
    Some((*pc, tiles))
}

fn cycles() -> bool {
    std::env::var_os("RCD_TMA_CYCLES").is_some()
}
fn indirect(s: &str) -> Res<&str> {
    s.strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| "pipeline address".into())
}
impl Emitter<'_> {
    pub(super) fn restore_accumulators(&mut self, tiles: &[i64]) {
        macro_rules! e { ($($v:tt)*)=>{self.line(format!($($v)*))} }
        // The last release made all 32 KiB available. Transpose the four
        // native wave tiles per accumulator into the SASS epilogue order.
        e!("and.b32 %z2, %z1, 15");
        e!("bfe.u32 %z3, %z1, 4, 1");
        e!("shr.u32 %z4, %z1, 5");
        e!("mad.lo.u32 %z4, %z4, 8192, %z0");
        // Column-major scratch keeps each two-row register packed until
        // its LDS store. Splitting the high halves before the loop exit
        // would give the allocator 64 extra live values per thread.
        e!("mad.lo.u32 %z2, %z2, 32, %z4");
        e!("mad.lo.u32 %z2, %z3, 16, %z2");
        for (tile, &base) in tiles.iter().enumerate() {
            for j in 0..16 {
                let off = tile * 2048 + (j as usize / 4) * 512 + (j as usize % 4) * 4;
                e!("st.shared.b32 [%z2+{off}], %r{}", base + j);
            }
        }
        e!("bar.sync 0");
        e!("and.b32 %z2, %z1, 3");
        e!("bfe.u32 %z3, %z1, 2, 3");
        e!("mad.lo.u32 %z2, %z2, 64, %z4");
        e!("mad.lo.u32 %z2, %z3, 2, %z2");
        for (tile, &base) in tiles.iter().enumerate() {
            for j in 0..16 {
                let off = tile * 2048
                    + (j as usize / 4) * 512
                    + (j as usize % 2) * 16
                    + (j as usize / 2 % 2) * 256;
                e!("ld.shared.b16 %zh0, [%z2+{off}]");
                e!("ld.shared.b16 %zh1, [%z2+{}]", off + 32);
                e!("mov.b32 %r{}, {{%zh0,%zh1}}", base + j);
            }
        }
    }
    pub(super) fn pipeline_init(&self) -> Res<String> {
        // [0,32768) staged data, [32768,33792) virtual->physical pages,
        // [33792,34048) phase, issued records, byte budget and barrier identity,
        // [34048,42240) queues. Each of 16 barriers holds up to 32 transfers.
        let mut s=String::from(".shared .align 16 .b8 pipeline[42240];\n.reg .b32 %z<48>;\n.reg .b32 %frag<20>;\n.reg .b64 %zd<4>;\n.reg .b16 %zh<4>;\n.reg .f32 %zf<8>;\n.reg .pred %zp<6>;\nmov.u32 %z0, pipeline;\nmov.u32 %z1, %tid.x;\nsetp.eq.u32 %zp0, %z1, 0;\n");
        if self.rolling == Some(true) {
            // Physical pages start on 1 KiB boundaries. SW128 row deltas
            // can then be XORed directly into the final LDS address.
            s = s.replace(".align 16 .b8 pipeline", ".align 1024 .b8 pipeline");
        }
        if self.rolling == Some(false) {
            // The second 1 KiB page table follows the queue area.
            s = s.replace("[42240]", "[43264]");
            s.push_str(".reg .b32 %table, %spare;\nmov.u32 %table, %z0;\n");
        }
        if self.prefetch_pages > 0 {
            // Two alternating banks, each at most 3 KiB. The current bank remains live
            // until every wave has finished reading this group.
            if self.prefetch_pages != 32 {
                s = s.replace(
                    "[42240]",
                    &format!("[{}]", 42240 + 2048 * self.prefetch_pages),
                );
            } else {
                writeln!(
                    s,
                    ".reg .b32 %stage<{}>;\n.reg .b32 %vec<6>;",
                    if self.rolling.is_some() { 16 } else { 64 }
                )
                .unwrap();
            }
            s.push_str(".reg .b32 %pf<24>;\n.reg .b64 %pd<4>;\n.reg .pred %pp<4>;\nmov.u32 %pf0, 0xffffffff;\nadd.u32 %pf1, %z0, 42240;\nmov.u32 %pf2, 0;\n");
        }
        if self.rolling == Some(false) {
            // The first wait has no speculative descriptor yet.
            s.push_str(".reg .b32 %reuse<24>;\nmov.u32 %pf23, 0;\n");
        }
        for (axis, size) in [("x", 128), ("y", 1), ("z", 1)] {
            writeln!(
                s,
                "mov.u32 %z6, %ntid.{axis};\nsetp.ne.u32 %zp1, %z6, {size};\n@%zp1 trap;"
            )
            .unwrap();
        }
        // Cache the by-value map fields in registers. TMA uses parameter-bank
        // offsets, not host or device pointers to the argument buffer.
        let maps = self.maps();
        pass(
            !maps.is_empty() && maps.len() <= 4,
            "expected 1..4 aligned by-value maps",
        )?;
        for (i, (arg, _)) in maps.iter().enumerate() {
            for (j, off) in [0, 4, 8, 12, 16, 20, 24, 28].iter().enumerate() {
                writeln!(
                    s,
                    ".reg .b32 %map{i}_{j};\nld.param.u32 %map{i}_{j}, [arg{arg}+{off}];"
                )
                .unwrap();
            }
        }
        if cycles() {
            // Test-only extension to the private by-value tensor map. Lane
            // zero of each wave logs four timestamps for up to 16 stages.
            let arg = maps[0].0;
            writeln!(s, ".reg .b32 %ts<10>;\n.reg .b64 %trace, %ptroff;\n.reg .pred %log;\nld.param.u64 %trace, [arg{arg}+32];\nld.param.u32 %ts9, [arg{arg}+40];").unwrap();
            s.push_str("mov.u32 %ts4, 0;\nmov.u32 %ts5, %ctaid.y;\nmov.u32 %ts6, %nctaid.x;\nmov.u32 %ts7, %ctaid.x;\nmad.lo.u32 %ts5, %ts5, %ts6, %ts7;\nshr.u32 %ts6, %z1, 5;\nmad.lo.u32 %ts5, %ts5, 4, %ts6;\nshl.b32 %ts5, %ts5, 8;\ncvt.u64.u32 %ptroff, %ts5;\nadd.u64 %trace, %trace, %ptroff;\n");
        }
        Ok(s)
    }
    fn maps(&self) -> Vec<(usize, i64)> {
        self.args
            .iter()
            .enumerate()
            .filter(|(_, a)| a.size >= 128 && (a.start + 0x210) % 64 == 0)
            .map(|(i, a)| (i, a.start))
            .collect()
    }
    fn barrier_ptr(&mut self, addr: &str) -> Res<()> {
        let mut v = indirect(addr)?.split('+');
        self.line(format!("mov.u32 %z2, {}", reg(v.next().unwrap())?));
        for item in v {
            let r = if item.starts_with("UR") {
                reg(item)?
            } else {
                num(item)?.to_string()
            };
            self.line(format!("add.u32 %z2, %z2, {r}"));
        }
        self.line("and.b32 %z3, %z2, 120".into());
        self.line("mad.lo.u32 %z4, %z3, 2, %z0".into());
        self.line("add.u32 %z4, %z4, 33792".into());
        self.line("mad.lo.u32 %z5, %z3, 64, %z0".into());
        self.line("add.u32 %z5, %z5, 34048".into());
        Ok(())
    }
    pub(super) fn pipeline_op(&mut self, pc: i64, op: &str, x: &[&str]) -> Res<bool> {
        macro_rules! e { ($($v:tt)*)=>{self.line(format!($($v)*))} }
        match (op, x) {
            ("PARAMBASE", [r]) => {
                e!("mov.u32 {}, 0", reg(r)?);
                e!("mov.u32 {}, 0", next(r, 1)?);
            }
            ("SYNCS.EXCH.64", ["URZ", addr, _]) => {
                self.barrier_ptr(addr)?;
                for d in [0, 4, 8] {
                    e!("st.shared.u32 [%z4+{d}], 0");
                }
                e!("st.shared.u32 [%z4+12], %z2");
            }
            ("SYNCS.ARRIVE.TRANS64", ["RZ", addr, bytes]) => {
                self.barrier_ptr(addr)?;
                e!("st.shared.u32 [%z4+4], 0");
                e!("st.shared.u32 [%z4+8], {}", reg(bytes)?);
            }
            ("TMA2", [coord, map, _]) => {
                let base = indirect(coord)?;
                let map = reg(indirect(map)?)?;
                // UR quadruple = shared destination, barrier, coordinate x,y.
                self.barrier_ptr(&format!(
                    "[UR{}]",
                    num(base.strip_prefix("UR").ok_or("TMA register")?)? + 1
                ))?;
                e!("ld.shared.u32 %z6, [%z4+4]");
                // Bound every store. Retain an overflow count so the
                // consuming warp can reject the transaction once.
                e!("min.u32 %z7, %z6, 31");
                e!("mad.lo.u32 %z7, %z7, 16, %z5");
                e!(
                    "st.shared.v4.b32 [%z7], {{{},{},{},{map}}}",
                    reg(base)?,
                    next(base, 2)?,
                    next(base, 3)?
                );
                e!("add.u32 %z6, %z6, 1");
                e!("min.u32 %z6, %z6, 33");
                e!("st.shared.u32 [%z4+4], %z6");
            }
            ("SYNCS.ARRIVE.TRANS64.A1T0", ["RZ", addr, "RZ"]) => {
                self.barrier_ptr(addr)?;
                if self.rolling == Some(false) {
                    e!("@%zp0 ld.shared.u32 %z6, [%z4]");
                }
                e!("bar.sync 0");
                if cycles() {
                    e!("mov.u32 %ts2, %clock");
                }
                if self.prefetch_pages == 32 && self.rolling.is_none() {
                    // All consumers have retired. Publish the register bank
                    // into the old LDS allocation before releasing the slot.
                    for i in 0..16 {
                        let r = i * 4;
                        e!(
                            "st.shared.v4.b32 [%vec2+{}], {{%stage{r},%stage{},%stage{},%stage{}}}",
                            2048 * i,
                            r + 1,
                            r + 2,
                            r + 3
                        );
                    }
                }
                if self.rolling == Some(false) {
                    e!("mov.u32 %table, %spare");
                } else if self.rolling == Some(true) {
                    // Publish the table between the existing release barriers.
                    e!("mov.u32 %pf10, %pf23");
                    e!("and.b32 %pf7, %z1, 31");
                    e!("bfe.u32 %pf10, %pf10, 10, 8");
                    e!("mad.lo.u32 %pf10, %pf10, 4, %z0");
                    e!("mad.lo.u32 %pf7, %pf7, 1024, %z0");
                    e!("setp.lt.u32 %pp1, %z1, 32");
                    e!("and.pred %pp1, %pp1, %pp2");
                    e!("@%pp1 st.shared.u32 [%pf10+32768], %pf7");
                }
                if self.rolling != Some(false) {
                    e!("@%zp0 ld.shared.u32 %z6, [%z4]");
                }
                e!("@%zp0 xor.b32 %z6, %z6, 0x80000000");
                e!("@%zp0 st.shared.u32 [%z4], %z6");
                e!("bar.sync 0");
                if cycles() {
                    e!("mov.u32 %ts3, %clock");
                    e!("and.b32 %ts8, %z1, 31");
                    e!("setp.eq.u32 %log, %ts8, 0");
                    e!("setp.eq.and.u32 %log, %ts9, 0x52434443, %log");
                    e!("setp.lt.and.u32 %log, %ts4, 16, %log");
                    e!("setp.lt.and.u32 %log, %ts5, 8192, %log");
                    e!("@%log st.global.v4.b32 [%trace], {{%ts0,%ts1,%ts2,%ts3}}");
                    e!("add.u64 %trace, %trace, 16");
                    e!("add.u32 %ts4, %ts4, 1");
                }
            }
            ("SYNCS.PHASECHK.TRANS64.TRYWAIT", [p, addr, phase]) => {
                self.barrier_ptr(addr)?;
                // Producer's empty-barrier wait is inside the elected region.
                // Consumer's transaction wait is reached by the full CTA.
                let consumer = self.producer_offsets.contains(&barrier_offset(addr)?);
                if consumer {
                    if cycles() {
                        e!("mov.u32 %ts0, %clock");
                    }
                    if self.rolling.is_none() {
                        self.invalidate_pages();
                    }
                    e!("bar.sync 0");
                    self.materialize(pc)?;
                    if cycles() {
                        e!("mov.u32 %ts1, %clock");
                    }
                    if self.prefetch_pages > 0 {
                        self.lookahead();
                    }
                }
                e!("ld.shared.u32 %z6, [%z4]");
                e!("setp.ne.u32 {}, %z6, {}", reg(p)?, reg(phase)?);
                e!("@!{} trap", reg(p)?);
            }
            ("SYNCS.PHASECHK.TRANS64", [p, addr, phase]) => {
                self.barrier_ptr(addr)?;
                e!("ld.shared.u32 %z6, [%z4]");
                e!("setp.ne.u32 {}, %z6, {}", reg(p)?, reg(phase)?);
            }
            ("HGMMA.64x64x16.F16", [dst, desc, src, scale] | [dst, desc, src, scale, "gsb0"]) => {
                pass(dst == src, "pipeline accumulator")?;
                self.sw_mma(dst, desc, scale)?;
            }
            (
                "FENCE.VIEW.ASYNC.S" | "CGAERRBAR" | "UCGABAR_ARV" | "UCGABAR_WAIT"
                | "WARPSYNC.ALL" | "NANOSLEEP.SYNCS",
                _,
            ) => e!("membar.cta"),
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn invalidate_pages(&mut self) {
        let base = if self.rolling == Some(false) {
            "%table"
        } else {
            "%z0"
        };
        self.line(format!("mad.lo.u32 %z47, %z1, 4, {base}"));
        self.line("st.shared.u32 [%z47+32768], 0xffffffff".into());
        self.line("st.shared.u32 [%z47+33280], 0xffffffff".into());
    }

    fn materialize(&mut self, pc: i64) -> Res<()> {
        macro_rules! e { ($($v:tt)*)=>{self.line(format!($($v)*))} }
        if self.rolling == Some(false) {
            // Only lane zero may read the word it toggles before ready.
            e!("@%zp0 ld.shared.u32 %z34, [%z4]");
        }
        e!("ld.shared.u32 %z6, [%z4+4]");
        e!("ld.shared.u32 %z7, [%z4+8]");
        e!("ld.shared.u32 %z8, [%z4+12]");
        e!("setp.ne.u32 %zp1, %z8, %z2");
        e!("setp.gt.or.u32 %zp1, %z7, 32768, %zp1");
        e!("sub.u32 %z8, %z6, 1");
        e!("setp.ge.or.u32 %zp1, %z8, 32, %zp1");
        if self.rolling != Some(false) {
            self.operand_check("%zp1");
        }
        if self.prefetch_pages == 32 {
            // Rolling hits already have a page table from release. The
            // register-bank path still rebuilds it here with one wave.
            e!("setp.eq.u32 %pp0, %pf0, %z4");
            e!("setp.eq.and.u32 %pp0, %pf2, %z7, %pp0");
            e!("setp.ne.and.u32 %pp0, %pf2, 0, %pp0");
            if self.rolling == Some(false) {
                e!("and.b32 %pf8, %pf23, 1023");
                e!("setp.ne.and.u32 %pp1, %pf8, 0, %pp0");
                e!("or.pred %zp1, %zp1, %pp1");
                self.operand_check("%zp1");
            }
            e!("@!%pp0 bra cold{pc}");
            if self.rolling.is_some() {
                e!("mov.u32 %pf10, %pf23");
            } else {
                e!("and.b32 %pf7, %z1, 31");
                e!("shl.b32 %pf8, %pf7, 3");
                e!("shr.u32 %pf9, %pf8, %vec3");
                e!("mad.lo.u32 %pf9, %pf9, 16, %z5");
                e!("ld.shared.u32 %pf10, [%pf9]");
                e!("and.b32 %pf8, %pf8, %vec4");
                e!("mad.lo.u32 %pf10, %pf8, 128, %pf10");
            }
            if self.rolling != Some(false) {
                e!("and.b32 %pf8, %pf10, 1023");
                e!("setp.ne.u32 %pp1, %pf8, 0");
                self.operand_check("%pp1");
            }
            if self.rolling.is_none() {
                e!("bfe.u32 %pf10, %pf10, 10, 8");
                e!("mad.lo.u32 %pf10, %pf10, 4, %z0");
                e!("mad.lo.u32 %pf7, %pf7, 1024, %z0");
                e!("setp.lt.u32 %pp1, %z1, 32");
                e!("@%pp1 st.shared.u32 [%pf10+32768], %pf7");
            }
            e!("bra ready{pc}");
            writeln!(self.body, "cold{pc}:").unwrap();
        }
        if self.rolling.is_some() {
            // A miss cannot use speculative mappings.
            self.invalidate_pages();
            e!("bar.sync 0");
        }
        e!("mov.u32 %z9, 0");
        e!("mov.u32 %z10, 0");
        e!("and.b32 %z11, %z1, 15");
        e!("shl.b32 %z11, %z11, 2");
        e!("shr.u32 %z12, %z1, 4");
        e!("shl.b32 %z13, %z1, 3");
        // SW128 maps byte bits 9:7 to XOR bits 6:4, within 1 KiB.
        e!("shr.u32 %z14, %z13, 3");
        e!("and.b32 %z14, %z14, 112");
        e!("xor.b32 %z13, %z13, %z14");
        writeln!(self.body, "record{pc}:").unwrap();
        e!("mad.lo.u32 %z15, %z9, 16, %z5");
        e!("ld.shared.v4.b32 {{%z16,%z17,%z18,%z19}}, [%z15]");
        e!("mov.u32 %z20, 0");
        for (i, (_, start)) in self.maps().iter().enumerate() {
            e!("setp.eq.u32 %zp1, %z19, {start}");
            for j in 0..8 {
                e!("@%zp1 mov.u32 %z{}, %map{i}_{j}", 20 + j);
            }
        }
        for (r, v) in [(20, 0x36444352), (26, 64)] {
            e!("setp.ne.u32 %zp1, %z{r}, {v}");
            self.operand_check("%zp1");
        }
        e!("and.b32 %z14, %z16, 1023");
        e!("setp.ne.u32 %zp1, %z14, 0");
        self.operand_check("%zp1");
        e!("and.b32 %z14, %z17, 3");
        e!("setp.ne.u32 %zp1, %z14, 0");
        self.operand_check("%zp1");
        e!("mov.b64 %zd0, {{%z22,%z23}}");
        e!("add.u32 %z17, %z17, %z11");
        e!("mov.u32 %z28, 0");
        writeln!(self.body, "page{pc}:").unwrap();
        e!("add.u32 %z29, %z28, %z12");
        e!("add.u32 %z29, %z29, %z18");
        e!("mad.lo.u32 %z30, %z29, %z21, %z17");
        e!("mul.wide.u32 %zd1, %z30, 2");
        e!("add.u64 %zd1, %zd0, %zd1");
        e!("setp.lt.u32 %zp1, %z29, %z25");
        e!("setp.lt.and.u32 %zp1, %z17, %z24, %zp1");
        e!("mov.u64 %zd2, 0");
        if (1..32).contains(&self.prefetch_pages) {
            e!("setp.eq.u32 %pp0, %pf0, %z4");
            e!("setp.lt.and.u32 %pp0, %z10, %pf2, %pp0");
            e!("not.pred %pp1, %pp0");
            e!("and.pred %zp1, %zp1, %pp1");
        }
        e!("@%zp1 ld.global.b64 %zd2, [%zd1]");
        e!("setp.ge.u32 %zp2, %z10, %z7");
        self.operand_check("%zp2");
        e!("add.u32 %z31, %z0, %z10");
        e!("add.u32 %z32, %z31, %z13");
        if (1..32).contains(&self.prefetch_pages) {
            e!("@!%pp0 st.shared.b64 [%z32], %zd2");
            e!("@%pp0 add.u32 %z31, %pf1, %z10");
        } else {
            e!("st.shared.b64 [%z32], %zd2");
        }
        e!("shr.u32 %z33, %z16, 10");
        e!("and.b32 %z33, %z33, 255");
        let base = if self.rolling == Some(false) {
            "%table"
        } else {
            "%z0"
        };
        e!("mad.lo.u32 %z33, %z33, 4, {base}");
        e!("@%zp0 st.shared.u32 [%z33+32768], %z31");
        e!("add.u32 %z16, %z16, 1024");
        e!("add.u32 %z10, %z10, 1024");
        e!("add.u32 %z28, %z28, 8");
        e!("setp.lt.u32 %zp2, %z28, %z27");
        e!("@%zp2 bra page{pc}");
        e!("add.u32 %z9, %z9, 1");
        e!("setp.lt.u32 %zp2, %z9, %z6");
        e!("@%zp2 bra record{pc}");
        e!("setp.ne.u32 %zp2, %z10, %z7");
        self.operand_check("%zp2");
        if self.prefetch_pages == 32 {
            writeln!(self.body, "ready{pc}:").unwrap();
        }
        if self.rolling != Some(false) {
            e!("@%zp0 ld.shared.u32 %z34, [%z4]");
        }
        e!("@%zp0 xor.b32 %z34, %z34, 0x80000000");
        e!("@%zp0 st.shared.u32 [%z4], %z34");
        e!("bar.sync 0");
        Ok(())
    }
    fn lookahead(&mut self) {
        macro_rules! e { ($($v:tt)*)=>{self.line(format!($($v)*))} }
        let base = (self.producer_offsets[0] % 128) * 2 + 33792;
        let last = base + 16 * (self.producer_offsets.len() as i64 - 2);
        if self.prefetch_pages == 32 {
            e!("setp.ne.u32 %pp0, %map0_0, 0x36444352");
            self.operand_check("%pp0");
            // Eight FP16 per lane. Lane bit six selects the second page.
            e!("mov.u32 %pf1, %z0");
            if self.rolling == Some(false) {
                // K-major: two 16-byte vectors per row per K16 slice.
                e!("and.b32 %vec0, %z1, 1");
                e!("shl.b32 %vec0, %vec0, 3");
                e!("shr.u32 %vec1, %z1, 1");
                e!("shl.b32 %vec2, %vec1, 7");
                e!("mad.lo.u32 %vec2, %vec0, 2, %vec2");
            } else {
                e!("and.b32 %vec0, %z1, 7");
                e!("shl.b32 %vec0, %vec0, 3");
                e!("shr.u32 %vec1, %z1, 3");
                e!("shl.b32 %vec2, %z1, 4");
            }
            e!("shr.u32 %vec3, %vec2, 3");
            e!("and.b32 %vec3, %vec3, 112");
            e!("xor.b32 %vec2, %vec2, %vec3");
            e!("add.u32 %vec2, %vec2, %z0");
            e!("clz.b32 %vec3, %map0_7");
            e!("sub.u32 %vec3, 31, %vec3");
            e!("sub.u32 %vec4, %map0_7, 1");
        } else {
            e!("add.u32 %pf5, %z0, 42240");
            e!("setp.eq.u32 %pp0, %pf1, %pf5");
            e!("add.u32 %pf1, %pf5, {}", 1024 * self.prefetch_pages);
            e!("@!%pp0 mov.u32 %pf1, %pf5");
        }
        e!("sub.u32 %pf3, %z4, %z0");
        e!("setp.eq.u32 %pp0, %pf3, {last}");
        e!("add.u32 %pf3, %pf3, 16");
        e!("selp.u32 %pf3, {base}, %pf3, %pp0");
        e!("add.u32 %pf0, %z0, %pf3");
        e!("sub.u32 %pf3, %pf3, 33792");
        e!("mad.lo.u32 %pf3, %pf3, 32, %z0");
        e!("add.u32 %pf3, %pf3, 34048");
        e!("ld.shared.u32 %pf4, [%pf0+4]");
        e!("mov.u32 %pf2, 0");
        // Fast path requires equal-height maps. Each record is a whole
        // number of 1 KiB pages. Tails and mixed heights use the slow path.
        e!("setp.ge.u32 %pp2, %map0_7, 8");
        for i in 1..self.maps().len() {
            e!("setp.eq.and.u32 %pp2, %map{i}_7, %map0_7, %pp2");
        }
        e!("mul.lo.u32 %pf6, %pf4, %map0_7");
        e!(
            "setp.ge.and.u32 %pp2, %pf6, {}, %pp2",
            8 * self.prefetch_pages
        );
        if self.prefetch_pages == 32 {
            e!("setp.eq.and.u32 %pp2, %pf6, 256, %pp2");
            e!("ld.shared.u32 %pf6, [%pf0+8]");
            e!("setp.eq.and.u32 %pp2, %pf6, 32768, %pp2");
        }
        e!("@%pp2 mov.u32 %pf2, {}", 1024 * self.prefetch_pages);
    }

    // Within a converged warp group report any bad descriptor with a
    // uniform branch. A per-lane trap creates divergent exit edges at
    // every load, extending accumulator liveness into the error path.
    fn operand_check(&mut self, predicate: &str) {
        if self.rolling.is_some() {
            self.line(format!(
                "vote.sync.ballot.b32 %z47, {predicate}, 0xffffffff"
            ));
            self.line("setp.ne.u32 %zp4, %z47, 0".into());
            self.line("@%zp4 trap".into());
        } else {
            self.line(format!("@{predicate} trap"));
        }
    }
    fn issue_page(&mut self, page: usize) {
        macro_rules! e { ($($v:tt)*)=>{self.line(format!($($v)*))} }
        if self.prefetch_pages == 32 {
            // Equal-height records covering 256 rows divide it exactly.
            let row = match self.rolling {
                Some(true) => stripe(page) * 16,
                Some(false) => (page % 4) * 64,
                None => page * 16,
            };
            e!("add.u32 %pf7, %vec1, {row}");
            e!("shr.u32 %pf9, %pf7, %vec3");
            e!("and.b32 %pf7, %pf7, %vec4");
        } else {
            // Locate the record covering this page. For a multi-page record
            // advance its Y coordinate by the intra-record row offset.
            // Resolve the quotient at lift time for all possible record
            // heights smaller than this prefix. No per-lane integer division.
            e!("mov.u32 %pf7, {}", page * 8);
            e!("mov.u32 %pf9, 0");
            for pages in 1..=page {
                e!("setp.eq.u32 %pp0, %map0_7, {}", pages * 8);
                e!("@%pp0 mov.u32 %pf7, {}", (page % pages) * 8);
                e!("@%pp0 mov.u32 %pf9, {}", page / pages);
            }
        }
        e!("@!%pp2 mov.u32 %pf9, 0");
        e!("mad.lo.u32 %pf9, %pf9, 16, %pf3");
        e!("ld.shared.v4.b32 {{%pf10,%pf11,%pf12,%pf13}}, [%pf9]");
        e!("mov.u32 %pf14, 0");
        for (i, (_, start)) in self.maps().iter().enumerate() {
            e!("setp.eq.u32 %pp0, %pf13, {start}");
            for j in 0..6 {
                e!("@%pp0 mov.u32 %pf{}, %map{i}_{j}", 14 + j);
            }
        }
        if self.prefetch_pages == 32 {
            e!("add.u32 %pf11, %pf11, %vec0");
            if self.rolling == Some(false) {
                e!("add.u32 %pf11, %pf11, {}", page / 4 * 16);
            }
        } else {
            e!("add.u32 %pf11, %pf11, %z11");
            e!("add.u32 %pf12, %pf12, %z12");
        }
        e!("add.u32 %pf12, %pf12, %pf7");
        e!(
            "and.b32 %pf22, %pf11, {}",
            if self.prefetch_pages == 32 { 7 } else { 3 }
        );
        e!("setp.ne.and.u32 %pp0, %pf22, 0, %pp2");
        if self.rolling.is_some() {
            e!("or.pred %zp5, %zp5, %pp0");
        } else {
            self.operand_check("%pp0");
        }
        e!("setp.eq.and.u32 %pp1, %pf14, 0x36444352, %pp2");
        e!("setp.eq.and.u32 %pp1, %pf22, 0, %pp1");
        e!("setp.lt.and.u32 %pp1, %pf11, %pf18, %pp1");
        e!("setp.lt.and.u32 %pp1, %pf12, %pf19, %pp1");
        e!("mad.lo.u32 %pf20, %pf12, %pf15, %pf11");
        e!("mov.b64 %pd0, {{%pf16,%pf17}}");
        e!("mul.wide.u32 %pd1, %pf20, 2");
        e!("add.u64 %pd1, %pd0, %pd1");
        if self.prefetch_pages == 32 {
            let r = if self.rolling.is_some() {
                page % 4
            } else {
                page
            } * 4;
            // Select an in-range address before the vector load, then
            // zero the result on masked rows without a divergent load.
            e!("setp.ne.and.u32 %pp0, %pf14, 0x36444352, %pp2");
            if self.rolling.is_some() {
                e!("or.pred %zp5, %zp5, %pp0");
                if page % 4 == 3 {
                    self.operand_check("%zp5");
                }
            } else {
                self.operand_check("%pp0");
            }
            e!("mov.b64 %pd3, {{%map0_2,%map0_3}}");
            e!("selp.b64 %pd1, %pd1, %pd3, %pp1");
            e!(
                "ld.global.v4.b32 {{%stage{r},%stage{},%stage{},%stage{}}}, [%pd1]",
                r + 1,
                r + 2,
                r + 3
            );
            e!("selp.b32 %vec5, 0xffffffff, 0, %pp1");
            return;
        }
        e!("mov.u64 %pd2, 0");
        e!("@%pp1 ld.global.b64 %pd2, [%pd1]");
    }

    // Map an unswizzled virtual byte address to the physical LDS page
    // assigned by this phase, then apply the descriptor's SW128 transform.
    fn page_ptr(&mut self) {
        if self.rolling == Some(false) {
            self.line("and.b32 %z46, %z40, 96".into());
            self.line(format!("setp.ne.u32 %zp1, %z46, {}", self.product / 4 * 32));
            self.line("or.pred %zp5, %zp5, %zp1".into());
        }
        for op in [
            "bfe.u32 %z41, %z40, 10, 8",
            if self.rolling == Some(false) {
                "mad.lo.u32 %z41, %z41, 4, %table"
            } else {
                "mad.lo.u32 %z41, %z41, 4, %z0"
            },
            "ld.shared.u32 %z41, [%z41+32768]",
            "setp.eq.u32 %zp1, %z41, 0xffffffff",
            "or.pred %zp5, %zp5, %zp1",
            "selp.u32 %z41, %z0, %z41, %zp1",
            "and.b32 %z40, %z40, 1023",
            "shr.u32 %z42, %z40, 3",
            "and.b32 %z42, %z42, 112",
            "xor.b32 %z40, %z40, %z42",
            "add.u32 %z40, %z40, %z41",
        ] {
            self.line(op.into());
        }
        if self.rolling == Some(true) {
            self.line("sub.u32 %z46, %z41, %z0".into());
            self.line("and.b32 %z46, %z46, 12288".into());
            self.line(format!(
                "setp.ne.u32 %zp1, %z46, {}",
                self.product / 4 * 4096
            ));
            self.line("or.pred %zp5, %zp5, %zp1".into());
        }
    }
    // RDNA4 wave32: lanes 0..15 index rows/columns, bit 4 selects K/8.
    // A 16-byte K fragment or its eight transposed rows share one page.
    fn native_sw_operand(&mut self, side: i64, trans: bool) {
        macro_rules! e { ($($v:tt)*)=>{self.line(format!($($v)*))} }
        e!("bfe.u32 %z44, %z1, 4, 1");
        if trans {
            e!("and.b32 %z45, %z1, 15");
            e!("mad.lo.u32 %z39, %z45, 2, %z39");
            e!("mad.lo.u32 %z39, %z44, %z38, %z39");
        } else {
            e!("and.b32 %z45, %z1, 7");
            e!("mad.lo.u32 %z39, %z45, 128, %z39");
            e!("bfe.u32 %z45, %z1, 3, 1");
            e!("mad.lo.u32 %z39, %z45, %z38, %z39");
            e!("mad.lo.u32 %z39, %z44, 16, %z39");
        }
        for tile in 0..if side == 0 { 1 } else { 4 } {
            let f = if side == 0 { 0 } else { 4 + 4 * tile };
            if trans {
                e!("add.u32 %z40, %z39, {}", 32 * tile);
                self.page_ptr();
                if self.rolling != Some(true) {
                    e!("sub.u32 %z40, %z40, %z41");
                }
                for j in 0..8 {
                    e!("xor.b32 %z46, %z40, {}", 144 * j);
                    if self.rolling != Some(true) {
                        e!("add.u32 %z46, %z46, %z41");
                    }
                    e!("ld.shared.b16 %zh{}, [%z46]", j % 2);
                    if j % 2 == 1 {
                        e!("mov.b32 %frag{}, {{%zh0,%zh1}}", f + j / 2);
                    }
                }
            } else {
                e!("mad.lo.u32 %z40, %z38, {}, %z39", 2 * tile);
                self.page_ptr();
                e!(
                    "ld.shared.v4.b32 {{%frag{f},%frag{},%frag{},%frag{}}}, [%z40]",
                    f + 1,
                    f + 2,
                    f + 3
                );
            }
        }
    }
    fn sw_mma(&mut self, dst: &str, desc: &str, scale: &str) -> Res<()> {
        macro_rules! e { ($($v:tt)*)=>{self.line(format!($($v)*))} }
        let (operand, flags) = desc.split_once(']').ok_or("gdesc end")?;
        let base = operand.strip_prefix("gdesc[").ok_or("gdesc")?;
        pass(
            matches!(flags, "" | ".tnspA" | ".tnspB" | ".tnspA.tnspB"),
            "transpose flags",
        )?;
        // Invalid pages and masked vectors use safe addresses. Check the
        // accumulated faults before the CTA reuses any of these four pages.
        if self.rolling.is_none() || self.product % 4 == 0 {
            e!("setp.ne.u32 %zp5, 0, 0");
        }
        e!("bfe.u32 %z35, %z1, 2, 3");
        e!("and.b32 %z36, %z1, 3");
        e!("shl.b32 %z36, %z36, 1");
        e!("bfe.u32 %z37, %z1, 5, 2");
        for side in 0..2 {
            let trans = flags.contains(if side == 0 { ".tnspA" } else { ".tnspB" });
            let lo = next(base, 2 * side)?;
            let hi = next(base, 2 * side + 1)?;
            e!("shr.u32 %z38, {hi}, 30");
            e!("setp.ne.u32 %zp1, %z38, 1");
            if self.rolling.is_some() {
                e!("or.pred %zp5, %zp5, %zp1");
            } else {
                self.operand_check("%zp1");
            }
            // Within one K16 slice the four products often visit
            // A0B0, A0B1, A1B1, A1B0. The descriptor comparison is
            // mandatory: different traversal orders fall through to LDS.
            // A stays in frag[0..4], B1 in frag[4..20]. Save B0 separately
            // until the last product. No fragment crosses a refill barrier.
            let slot = self.product % 4;
            let tn = self.rolling == Some(false);
            let (tag, candidate) = tn_fragment_tag(side, slot);
            let reuse = tn && candidate;
            let label = format!("operand{}_{}", self.product, side);
            if reuse {
                e!("setp.eq.u32 %zp1, {lo}, %reuse{tag}");
                e!("setp.eq.and.u32 %zp1, {hi}, %reuse{}, %zp1", tag + 1);
                if slot == 3 && side == 1 {
                    for j in 4..20 {
                        e!("mov.u32 %frag{j}, %reuse{j}");
                    }
                }
                e!("@%zp1 bra {label}");
            } else if tn {
                e!("mov.u32 %reuse{tag}, {lo}");
                e!("mov.u32 %reuse{}, {hi}", tag + 1);
            }
            e!("and.b32 %z38, {hi}, 16383");
            e!("shl.b32 %z38, %z38, 4");
            e!("and.b32 %z39, {lo}, 16383");
            e!("shl.b32 %z39, %z39, 4");
            if side == 0 {
                if trans {
                    e!("mad.lo.u32 %z39, %z37, 32, %z39");
                } else {
                    e!("shl.b32 %z43, %z37, 1");
                    e!("mad.lo.u32 %z39, %z43, %z38, %z39");
                }
            }
            if std::env::var_os("RCD_GFX12_SW128").is_some() {
                self.native_sw_operand(side, trans);
                if tn && side == 1 && slot == 0 {
                    for j in 4..20 {
                        e!("mov.u32 %reuse{j}, %frag{j}");
                    }
                }
                if reuse {
                    writeln!(self.body, "{label}:").unwrap();
                }
                continue;
            }
            if trans {
                e!("mad.lo.u32 %z39, %z35, 2, %z39");
                e!("mad.lo.u32 %z39, %z36, 128, %z39");
            } else {
                e!("mad.lo.u32 %z39, %z35, 128, %z39");
                e!("mad.lo.u32 %z39, %z36, 2, %z39");
            }
            for j in 0..if side == 0 { 4 } else { 16 } {
                let (m, k) = if side == 0 {
                    (j % 2, j / 2)
                } else {
                    (j / 2, j % 2)
                };
                let target = if side == 0 { j } else { 4 + j };
                if trans {
                    e!("mad.lo.u32 %z40, %z38, {k}, %z39");
                    e!("add.u32 %z40, %z40, {}", 16 * m);
                    self.page_ptr();
                    e!("ld.shared.b16 %zh0, [%z40]");
                    // Adjacent K elements select consecutive SW128 rows.
                    e!("sub.u32 %z40, %z40, %z41");
                    e!("xor.b32 %z40, %z40, 144");
                    e!("add.u32 %z40, %z40, %z41");
                    e!("ld.shared.b16 %zh1, [%z40]");
                    e!("mov.b32 %frag{target}, {{%zh0,%zh1}}");
                } else {
                    e!("mad.lo.u32 %z40, %z38, {m}, %z39");
                    e!("add.u32 %z40, %z40, {}", 16 * k);
                    self.page_ptr();
                    e!("ld.shared.b32 %frag{target}, [%z40]");
                }
            }
        }
        if self.rolling.is_none() {
            self.operand_check("%zp5");
        }
        let page = self.product;
        self.product += 1;
        if self.rolling == Some(false) && page == 0 {
            e!("sub.u32 %spare, %table, %z0");
            // Alternate table offsets 32768 and 42240, relative to LDS.
            e!("sub.u32 %spare, {}, %spare", 42240 - 32768);
            e!("add.u32 %spare, %spare, %z0");
            e!("mad.lo.u32 %z47, %z1, 4, %spare");
            e!("st.shared.u32 [%z47+32768], 0xffffffff");
            e!("st.shared.u32 [%z47+33280], 0xffffffff");
        }
        if self.rolling.is_some() && page == 12 {
            // Fetch next-stage virtual addresses before the last four
            // WMMA groups. Consume them only after a validated ring hit.
            e!("and.b32 %pf7, %z1, 31");
            e!("shl.b32 %pf8, %pf7, 3");
            e!("shr.u32 %pf9, %pf8, %vec3");
            e!("@!%pp2 mov.u32 %pf9, 0");
            e!("mad.lo.u32 %pf9, %pf9, 16, %pf3");
            e!("ld.shared.u32 %pf23, [%pf9]");
            e!("and.b32 %pf8, %pf8, %vec4");
            e!("mad.lo.u32 %pf23, %pf8, 128, %pf23");
        }
        if self.rolling == Some(false) && page == 13 {
            // The first K16 barrier has already retired the spare clear.
            e!("mov.u32 %pf10, %pf23");
            e!("and.b32 %pf7, %z1, 31");
            e!("bfe.u32 %pf10, %pf10, 10, 8");
            e!("mad.lo.u32 %pf10, %pf10, 4, %spare");
            e!("mad.lo.u32 %pf7, %pf7, 1024, %z0");
            e!("setp.lt.u32 %pp1, %z1, 32");
            e!("and.pred %pp1, %pp1, %pp2");
            e!("@%pp1 st.shared.u32 [%pf10+32768], %pf7");
        }
        if page < self.prefetch_pages.min(16) {
            self.issue_page(page);
        }
        for j in (0..8).step_by(2) {
            for i in 0..4 {
                let r = next(dst, 2 * j + i)?;
                e!("selp.b32 %z40, {r}, 0, {}", pred(scale)?);
                e!("mov.b32 {{%zh0,%zh1}}, %z40");
                for h in 0..2 {
                    e!("cvt.f32.f16 %zf{}, %zh{h}", 2 * i + h);
                }
            }
            e!("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%zf0,%zf1,%zf2,%zf3}}, {{%frag0,%frag1,%frag2,%frag3}}, {{%frag{},%frag{}}}, {{%zf0,%zf1,%zf2,%zf3}}",4+2*j,5+2*j);
            e!("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%zf4,%zf5,%zf6,%zf7}}, {{%frag0,%frag1,%frag2,%frag3}}, {{%frag{},%frag{}}}, {{%zf4,%zf5,%zf6,%zf7}}",6+2*j,7+2*j);
            for i in 0..4 {
                for h in 0..2 {
                    e!("cvt.rn.f16.f32 %zh{h}, %zf{}", 2 * i + h);
                }
                e!("mov.b32 {}, {{%zh0,%zh1}}", next(dst, 2 * j + i)?);
            }
        }
        if self.prefetch_pages == 32 && page < 16 {
            let first = if self.rolling.is_some() {
                page % 4
            } else {
                page
            } * 4;
            for i in first..first + 4 {
                e!("and.b32 %stage{i}, %stage{i}, %vec5");
            }
        }
        if let Some(trans) = self.rolling {
            if page % 4 == 3 {
                // No wave may recycle a byte before the last reader retires.
                e!("bar.sync 0");
                if trans && page == 15 {
                    self.invalidate_pages();
                }
                e!("sub.u32 %pf21, %vec2, %z0");
                if !trans {
                    e!("xor.b32 %pf21, %pf21, {}", page / 4 * 32);
                }
                e!("add.u32 %pf21, %pf21, %z0");
                for j in 0..4 {
                    let r = j * 4;
                    let offset = if trans {
                        stripe(page - 3 + j) * 2048
                    } else {
                        j * 8192
                    };
                    e!("st.shared.v4.b32 [%pf21+{offset}], {{%stage{r},%stage{},%stage{},%stage{}}}",r+1,r+2,r+3);
                }
            }
        }
        if self.prefetch_pages != 32 && page < self.prefetch_pages {
            e!("add.u32 %pf21, %pf1, %z13");
            e!("st.shared.b64 [%pf21+{}], %pd2", 1024 * page);
        }
        Ok(())
    }
}
pub(super) fn barrier_offset(s: &str) -> Res<i64> {
    num(indirect(s)?.rsplit('+').next().ok_or("barrier offset")?)
}

#[cfg(test)]
mod tests {
    use super::*;
    const OPS: &[&str] = &[
        "SYNCS.EXCH.64 URZ, [UR6+0x800], UR4",
        "SYNCS.EXCH.64 URZ, [UR6+0x808], UR8",
        "SYNCS.ARRIVE.TRANS64 RZ, [UR28+0x800], R46",
        "UTMALDG.2D [UR12], [UR8], desc[UR10]",
        "SYNCS.PHASECHK.TRANS64.TRYWAIT P1, [R6+URZ+0x800], R9",
        "WARPGROUP.ARRIVE",
        "HGMMA.64x64x16.F16 R24, gdesc[UR8], R24, UP0",
        "WARPGROUP.DEPBAR.LE gsb0, 0x0",
        "SYNCS.ARRIVE.TRANS64.A1T0 RZ, [R6+URZ+0x808], RZ",
        "SYNCS.PHASECHK.TRANS64.TRYWAIT P1, [R6+URZ+0x808], R9",
    ];
    #[test]
    fn tn_fragment_hits_require_matching_descriptors_in_this_slice() {
        // Exhaust all two-descriptor traversals for A and B. The high
        // word differs so comparing only the base would be insufficient.
        for order in 0..256 {
            let mut tags = [None; 24];
            let mut current = [None; 2];
            let mut saved_b = None;
            let mut loads = 0;
            for slot in 0..4 {
                for side in 0..2 {
                    let descriptor = (16, (order >> (slot * 2 + side)) & 1);
                    let (tag, compare) = tn_fragment_tag(side as i64, slot);
                    if compare && side == 1 && slot == 3 {
                        current[side] = saved_b;
                    }
                    if !compare || tags[tag] != Some(descriptor) {
                        current[side] = Some(descriptor);
                        loads += if side == 0 { 1 } else { 4 };
                    }
                    if !compare {
                        tags[tag] = Some(descriptor);
                    }
                    if side == 1 && slot == 0 {
                        saved_b = current[side];
                    }
                    assert_eq!(current[side], Some(descriptor));
                }
            }
            if order == 0b01_11_10_00 {
                assert_eq!(loads, 10);
            }
        }
    }

    #[test]
    fn aligned_sw128_row_delta_matches_page_relative_address() {
        for page in 0..32 {
            let base = (page + 1) * 1024;
            for offset in (0..1024).step_by(2) {
                let sw = offset ^ ((offset >> 3) & 112);
                for row in 0..8 {
                    let other = offset ^ (128 * row);
                    let expected = base + (other ^ ((other >> 3) & 112));
                    assert_eq!((base + sw) ^ (144 * row), expected);
                }
            }
        }
    }

    #[test]
    fn rolling_refill_never_touches_a_future_slice() {
        for trans in [true, false] {
            let mut touched = [false; 32768];
            for chunk in 0..16 {
                let slice = chunk / 4;
                for lane in 0..128 {
                    let raw = if trans {
                        stripe(chunk) * 2048 + lane * 16
                    } else {
                        (chunk % 4) * 8192 + (lane / 2) * 128 + slice * 32 + (lane % 2) * 16
                    };
                    let sw = raw ^ ((raw >> 3) & 112);
                    let phase = if trans { raw / 4096 % 4 } else { raw / 32 % 4 };
                    assert_eq!(phase, slice);
                    for b in &mut touched[sw..sw + 16] {
                        assert!(!*b);
                        *b = true;
                    }
                }
                if chunk % 4 == 3 {
                    assert_eq!(touched.iter().filter(|v| **v).count(), (slice + 1) * 8192);
                }
            }
        }
    }

    #[test]
    fn packed_accumulator_exit_layout() {
        let mut scratch = [0; 256];
        for lane in 0..32 {
            for i in 0..8 {
                let row = (lane / 16) * 8 + i;
                let col = lane % 16;
                scratch[col * 16 + row] = row * 16 + col;
            }
        }
        for lane in 0..32 {
            for word in 0..4 {
                let offset = (lane % 4) * 64 + (lane / 4) * 2 + word % 2 * 16 + word / 2 * 256;
                for half in 0..2 {
                    let row = lane / 4 + word % 2 * 8;
                    let col = lane % 4 * 2 + word / 2 * 8 + half;
                    assert_eq!(scratch[offset / 2 + half * 16], row * 16 + col);
                }
            }
        }
    }

    #[test]
    fn full_stage_coverage() {
        let mut touched = [false; 32768];
        for product in 0..16 {
            for lane in 0..128 {
                let x = lane * 16;
                let sw = x ^ ((x >> 3) & 112);
                for byte in &mut touched[product * 2048 + sw..product * 2048 + sw + 16] {
                    assert!(!*byte);
                    *byte = true;
                }
            }
        }
        assert!(touched.into_iter().all(|v| v));
        let mut ops = [2, 2, 5, 6, 7, 8, 2].map(|i| (0, OPS[i].to_string(), 0));
        assert!(full_schedule(&ops, 2));
        assert!(!full_schedule(&ops, 3));
        ops.swap(4, 5);
        assert!(!full_schedule(&ops, 2));
    }
    #[test]
    fn pipeline_validation() {
        let input = || {
            OPS.iter()
                .map(|s| (0, s.to_string(), 0))
                .collect::<Vec<_>>()
        };
        let mut valid = input();
        assert!(prepare(&mut valid).unwrap());
        assert_eq!(valid[3].1, "TMA2 [UR12], [UR8], [UR10]");
        for i in [0, 1, 2, 4, 5, 6, 7, 8, 9] {
            let mut ops = input();
            ops.remove(i);
            assert!(prepare(&mut ops).is_err(), "missing {i}");
        }
        for bad in [
            "SYNCS.EXCH.64 URZ, [UR6+0x880], UR4",
            "STS [R2], R4",
            "UTMASTG.2D [UR4]",
        ] {
            let mut ops = input();
            ops.push((0, bad.to_owned(), 0));
            assert!(prepare(&mut ops).is_err());
        }
    }

    #[test]
    fn native_cycle_requires_disjoint_private_fragments() {
        let a = OPS[6];
        let b = "HGMMA.64x64x16.F16 R40, gdesc[UR12], R40, UP0";
        let group = |body: &[&str]| {
            let ops = std::iter::once(OPS[5])
                .chain(body.iter().copied())
                .chain(std::iter::once(OPS[7]))
                .map(|s| (0, s.to_string(), 0))
                .collect::<Vec<_>>();
            cycle(&ops)
        };
        assert_eq!(group(&[a, b, "R2UR UR8, R5", a, b]), Some(2));
        assert_eq!(group(&[a, b, "MOV R3, R39", a, b]), None);
        assert_eq!(group(&[a, b, a]), None);
        assert_eq!(group(&[a, b, "BRA 0x20", a, b]), None);
        let overlap = b.replace("R40", "R32");
        assert_eq!(group(&[a, &overlap, a, &overlap]), None);
    }
}
