// SPDX-License-Identifier: MPL-2.0
//! Adapt verified Hopper instructions to the shared listing emitter.
use super::{num, pass, Res};

pub(super) fn normalize(ins: &mut [(i64, String, u32)]) -> Res<()> {
    // Require a descriptor load that no forward branch can skip.
    // Descriptor registers may be recycled after the final use in an
    // acyclic suffix. A back edge can make that final use live again.
    let last = ins
        .iter()
        .rposition(|(_, s, _)| s.contains(" desc[") || s.contains(", desc["));
    let mut crossings = Vec::new();
    for (pc, line, _) in ins.iter() {
        let op = line
            .split_whitespace()
            .find(|s| !s.starts_with('@'))
            .unwrap_or("");
        if op.starts_with("BRA") {
            crossings.push((*pc, num(line.split_whitespace().last().ok_or("branch")?)?));
        } else if op.starts_with("BRX") || op.starts_with("CALL") {
            crossings.push((-1, i64::MAX));
        }
    }
    let mut descriptor = None;
    let final_pc = last.map(|i| ins[i].0).unwrap_or(i64::MAX);
    let recycle = !crossings
        .iter()
        .any(|&(a, b)| a > final_pc && b <= final_pc);
    for (pc, text, _) in ins.iter_mut() {
        let op = text
            .split_whitespace()
            .find(|s| !s.starts_with('@'))
            .unwrap_or("");

        if let Some(ur) = text
            .strip_prefix("ULDC.64 UR")
            .and_then(|s| s.strip_suffix(", c[0x0][0x208]"))
        {
            let prefix = !crossings.iter().any(|&(a, b)| a < *pc && b > *pc);
            let r = num(ur)?;
            pass(
                prefix && descriptor.is_none() && (0..62).contains(&r) && r % 2 == 0,
                "SM90 descriptor load",
            )?;
            descriptor = Some(r);
            *text = "NOP".into();
            continue;
        }
        if text.contains("desc[") && !text.contains("gdesc[") {
            let r = descriptor.ok_or("missing SM90 global descriptor")?;
            let token = format!("desc[UR{r}][");
            pass(
                matches!(op.split('.').next(), Some("LDG" | "STG" | "REDG" | "ATOMG"))
                    && text.contains(&token),
                "SM90 descriptor operand",
            )?;
            *text = text.replace(&token, "[").replace("REDG.", "RED.");
        }
        if recycle && *pc > final_pc && !text.contains("desc[") {
            descriptor = None;
        }
        if let Some(r) = descriptor {
            for token in text.split(|c: char| !c.is_ascii_alphanumeric()) {
                if let Some(digits) = token.strip_prefix("UR").filter(|s| *s != "Z") {
                    let u = num(digits)?;
                    pass(
                        u != r && u != r + 1 && !(u == r - 1 && text.contains(".64")),
                        "SM90 descriptor alias",
                    )?;
                }
            }
        }
        if text == "LDC R1, c[0x0][0x28]" {
            *text = "MOV R1, c[0x0][0x28]".into();
        } else if let Some((head, tail)) = text.split_once("c[0x0][") {
            let raw = tail.strip_suffix(']').ok_or("SM90 constant form")?;
            let offset = if raw == "RZ" { 0 } else { num(raw)? };
            let offset = match offset {
                0..=20 | 44 => offset,
                0x210..=0x120f => offset - 0x210 + 0x160,
                _ => return Err("unsupported SM90 constant".into()),
            };
            *text = format!("{}c[0x0][{offset:#x}]", head.replacen("ULDC", "LDC", 1));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOAD: &str = "ULDC.64 UR4, c[0x0][0x208]";
    const STORE: &str = "STG.E desc[UR4][R2.64], R5";

    #[test]
    fn rejects_unproven_descriptors() {
        for ops in [
            vec![STORE],
            vec![LOAD, "UMOV UR5, 0x1", STORE],
            vec![LOAD, "LDG.E R0, desc[UR6][R2.64]"],
            vec!["@P0 BRA 0x20", LOAD, STORE],
            vec!["LDC R0, c[0x0][0x160]"],
        ] {
            let mut ins: Vec<_> = ops
                .iter()
                .enumerate()
                .map(|(i, s)| (16 * i as i64, s.to_string(), 0))
                .collect();
            assert!(normalize(&mut ins).is_err(), "{ops:?}");
        }
    }

    #[test]
    fn hopper_add() {
        // CUDA 12.8: if (i < n) p[i] += x
        let ops = [
            "LDC R1, c[0x0][0x28]",
            "S2R R5, SR_TID.X",
            "ULDC UR4, c[0x0][0x0]",
            "S2R R0, SR_CTAID.X",
            "IMAD R5, R0, UR4, R5",
            "ULDC UR4, c[0x0][0x21c]",
            "ISETP.GE.AND P0, PT, R5, UR4, PT",
            "@P0 EXIT",
            "LDC.64 R2, c[0x0][0x210]",
            LOAD,
            "ULDC UR6, c[0x0][0x218]",
            "IMAD.WIDE.U32 R2, R5, 0x4, R2",
            "LDG.E R0, desc[UR4][R2.64]",
            "IADD3 R5, R0, UR6, RZ",
            STORE,
            "EXIT",
        ];
        let listing: String = ops
            .iter()
            .enumerate()
            .map(|(i, s)| format!("/*{:04x}*/ {s} ; /* 0x0 */\n/* 0x0 */\n", 16 * i))
            .collect();
        let info = [
            4, 23, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 0, 4, 23, 12, 0, 0, 0, 0, 0, 1, 0, 8,
            0, 0, 0, 16, 0,
        ];
        let info = [
            info.as_slice(),
            &[4, 23, 12, 0, 0, 0, 0, 0, 2, 0, 12, 0, 0, 0, 16, 0],
        ]
        .concat();
        let ptx = super::super::lower_with_callees(
            "add",
            &listing,
            &info,
            &[],
            None,
            None,
            None,
            &[],
            &[],
            true,
        )
        .unwrap();
        for s in [
            "ld.param.u64 %wide, [arg0+0]",
            "[arg1+0]",
            "ld.global.u32",
            "add.u32 %tmp, %r0, %u6",
            "st.global.u32",
        ] {
            assert!(ptx.contains(s), "{ptx}");
        }
    }
}

use super::{address, next, reg, Emitter};

impl Emitter<'_> {
    pub(super) fn integer_simd(&mut self, op: &str, x: &[&str]) -> Res<()> {
        let relu = op.ends_with(".RELU");
        let op = op.strip_suffix(".RELU").unwrap_or(op);
        let (root, ty) = op.split_once('.').unwrap_or((op, "S32"));
        pass(!relu || ty.starts_with('S'), "unsigned SIMD ReLU")?;
        let packed = matches!(ty, "16x2" | "U16x2" | "S16x2");
        pass(packed || matches!(ty, "U32" | "S32"), "SIMD type")?;
        let signed = ty.starts_with('S');
        let count = if matches!(root, "VIADD" | "VIMNMX") {
            2
        } else {
            3
        };
        let predicates = if root == "VIMNMX" && packed && x.len() == 6 {
            2
        } else {
            0
        };
        pass(
            x.len() == count + 1 + predicates + usize::from(root != "VIADD"),
            "SIMD operands",
        )?;
        let dst = reg(x[0])?;
        let sources = x[1 + predicates..=count + predicates]
            .iter()
            .map(|s| self.val(s, false))
            .collect::<Res<Vec<_>>>()?;
        let kind = if signed { "s32" } else { "u32" };
        let cmp = match x.last().copied() {
            Some("PT") => "min",
            Some("!PT") => "max",
            _ if root == "VIADD" => "",
            _ => return Err("SIMD predicate".into()),
        };
        for lane in 0..=usize::from(packed) {
            let mut v = sources.clone();
            if packed {
                for src in &mut v {
                    let t = self.temp();
                    self.line(format!("bfe.{kind} {t}, {src}, {}, 16", 16 * lane));
                    *src = t;
                }
            }
            let t = self.temp();
            if root.starts_with("VIADD") {
                self.line(format!("add.u32 {t}, {}, {}", v[0], v[1]));
                if packed && count == 3 {
                    self.line(format!("bfe.{kind} {t}, {t}, 0, 16"));
                }
            } else {
                self.line(format!("{cmp}.{kind} {t}, {}, {}", v[0], v[1]));
            }
            // VIMNMX writes the low-half selection predicate first. Ties
            // select the first input, as required by __vibmin/max.
            if predicates != 0 && x[1 + lane] != "PT" {
                let pred = reg(x[1 + lane])?;
                pass(pred.starts_with("%p"), "SIMD output predicate")?;
                self.line(format!("setp.eq.b32 {pred}, {t}, {}", v[0]));
            }
            if count == 3 {
                self.line(format!("{cmp}.{kind} {t}, {t}, {}", v[2]));
            }
            if relu {
                self.line(format!("max.s32 {t}, {t}, 0"));
            }
            if !packed {
                self.line(format!("mov.b32 {dst}, {t}"));
            } else if lane == 0 {
                self.line(format!("and.b32 %tmp, {t}, 65535"));
            } else {
                self.line(format!("shl.b32 {t}, {t}, 16"));
                self.line(format!("or.b32 {dst}, %tmp, {t}"));
            }
        }
        Ok(())
    }

    pub(super) fn store_matrix(&mut self, op: &str, x: &[&str]) -> Res<()> {
        let (trans, count) = match op {
            "STSM.16.M88" => (false, 1),
            "STSM.16.M88.2" => (false, 2),
            "STSM.16.M88.4" => (false, 4),
            "STSM.16.MT88" => (true, 1),
            "STSM.16.MT88.2" => (true, 2),
            "STSM.16.MT88.4" => (true, 4),
            _ => return Err("STSM form".into()),
        };
        pass(x.len() == 2, "STSM operands")?;
        let (base, disp) = address(
            x[0].strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .ok_or("STSM address")?,
        )?;
        self.shared = true;
        self.line(format!("add.u32 %ptr, %smem, {}", reg(base)?));
        if disp != 0 {
            self.line(format!("add.u32 %ptr, %ptr, {disp}"));
        }
        // Four lanes supply each row. Lane 8*m + row provides its address.
        self.line("mov.u32 %tmp, %laneid".into());
        self.line("shr.u32 %nt, %tmp, 2".into());
        self.line("and.b32 %tmp, %tmp, 3".into());
        if trans {
            self.line("shl.b32 %tmp, %tmp, 1".into());
            self.line("shl.b32 %nt, %nt, 1".into());
        } else {
            self.line("shl.b32 %tmp, %tmp, 2".into());
        }
        for m in 0..count {
            let value = next(x[1], m)?;
            if trans {
                self.line(format!("mov.b32 {{%ha, %hb}}, {value}"));
            }
            for half in 0..=usize::from(trans) {
                let (row, col) = if trans {
                    ("%tmp", "%nt")
                } else {
                    ("%nt", "%tmp")
                };
                self.line(format!("add.u32 %t1, {row}, {}", 8 * m + half as i64));
                self.line("shfl.sync.idx.b32 %t2, %ptr, %t1, 31, 0xffffffff".into());
                self.line(format!("add.u32 %t2, %t2, {col}"));
                if trans {
                    self.line(format!("st.shared.u16 [%t2], {}", ["%ha", "%hb"][half]));
                } else {
                    self.line(format!("st.shared.u32 [%t2], {value}"));
                }
            }
        }
        Ok(())
    }
}
