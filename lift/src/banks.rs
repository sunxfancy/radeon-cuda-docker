// SPDX-License-Identifier: MPL-2.0
//! SM80 module constants and relocated device addresses.
use object::{Object, ObjectSection, ObjectSymbol, SymbolKind};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

struct Symbol {
    name: String,
    start: u64,
    size: u64,
    align: u64,
    constant: bool,
    initial: Vec<u8>,
}

pub(super) struct Banks {
    pub(super) textures: BTreeMap<i64, String>,
    symbols: Vec<Symbol>,
    pointers: BTreeMap<u64, (usize, u64)>,
}

pub(super) fn read(elf: &object::File<'_>, kernel: &str) -> Result<Banks, String> {
    let mut banks = Banks {
        textures: BTreeMap::new(),
        symbols: Vec::new(),
        pointers: BTreeMap::new(),
    };
    if let Some(rel) = elf.section_by_name(&format!(".rel.nv.constant0.{kernel}")) {
        let mut records = rel.data().map_err(|e| e.to_string())?.chunks_exact(16);
        for record in &mut records {
            // ELF64_Rel with R_CUDA_TEX_HEADER_INDEX (6) or the surface header (0x34).
            if !matches!(
                u32::from_le_bytes(record[8..12].try_into().unwrap()),
                6 | 0x34
            ) {
                continue;
            }
            let slot = i64::from_le_bytes(record[..8].try_into().unwrap());
            let idx = u32::from_le_bytes(record[12..].try_into().unwrap());
            let sym = elf
                .symbol_by_index(object::SymbolIndex(idx as usize))
                .map_err(|e| e.to_string())?;
            let name = sym.name().map_err(|e| e.to_string())?;
            if name.is_empty()
                || !name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$'))
            {
                return Err("invalid texture symbol".into());
            }
            banks.textures.insert(slot, name.into());
        }
        if !records.remainder().is_empty() {
            return Err("partial texture relocation".into());
        }
    }
    let mut indices = BTreeMap::new();
    for sym in elf
        .symbols()
        .filter(|s| s.kind() == SymbolKind::Data && s.size() > 0)
    {
        let Some(index) = sym.section_index() else {
            continue;
        };
        let section = elf.section_by_index(index).map_err(|e| e.to_string())?;
        let segment = section.name().unwrap_or("");
        if !matches!(segment, ".nv.constant3" | ".nv.global" | ".nv.global.init") {
            continue;
        }
        // A byte initializer alone cannot represent nested pointer relocations.
        if [".rel", ".rela"]
            .iter()
            .any(|prefix| elf.section_by_name(&format!("{prefix}{segment}")).is_some())
        {
            continue;
        }
        let name = sym.name().map_err(|e| e.to_string())?;
        if name.is_empty()
            || !name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'$'))
        {
            continue;
        }
        let start = sym
            .address()
            .checked_sub(section.address())
            .ok_or("symbol address")?;
        let end = start
            .checked_add(sym.size())
            .filter(|end| *end <= section.size())
            .ok_or("symbol bounds")?;
        let initial = if segment == ".nv.global" {
            Vec::new()
        } else {
            let data = section
                .data()
                .map_err(|e| e.to_string())?
                .get(start as usize..end as usize)
                .ok_or("initializer bounds")?;
            if data.iter().any(|b| *b != 0) {
                data.to_vec()
            } else {
                Vec::new()
            }
        };
        let align = section.align().clamp(1, 16).min(if start == 0 {
            16
        } else {
            1 << start.trailing_zeros().min(4)
        });
        indices.insert(sym.index().0, banks.symbols.len());
        banks.symbols.push(Symbol {
            name: name.into(),
            start,
            size: sym.size(),
            align,
            constant: segment == ".nv.constant3",
            initial,
        });
    }
    if let (Some(rel), Some(bank)) = (
        elf.section_by_name(".rel.nv.constant4"),
        elf.section_by_name(".nv.constant4"),
    ) {
        let data = bank.data().map_err(|e| e.to_string())?;
        for record in rel.data().map_err(|e| e.to_string())?.chunks_exact(16) {
            let slot = u64::from_le_bytes(record[..8].try_into().unwrap());
            let kind = u32::from_le_bytes(record[8..12].try_into().unwrap());
            let target = u32::from_le_bytes(record[12..].try_into().unwrap()) as usize;
            if kind != 2 {
                continue;
            }
            if let Some(&idx) = indices.get(&target) {
                let raw = data
                    .get(slot as usize..)
                    .and_then(|s| s.get(..8))
                    .ok_or("relocation bounds")?;
                banks
                    .pointers
                    .insert(slot, (idx, u64::from_le_bytes(raw.try_into().unwrap())));
            }
        }
    }
    Ok(banks)
}

impl Banks {
    pub(super) fn declarations(&self, used: &BTreeSet<usize>) -> String {
        let mut out = String::new();
        for &idx in used {
            let s = &self.symbols[idx];
            let space = if s.constant { "const" } else { "global" };
            write!(
                out,
                ".visible .{space} .align {} .b8 {}[{}]",
                s.align, s.name, s.size
            )
            .unwrap();
            if !s.initial.is_empty() {
                out.push_str(" = {");
                for (i, v) in s.initial.iter().enumerate() {
                    if i != 0 {
                        out.push(',')
                    }
                    write!(out, "{v}").unwrap();
                }
                out.push('}');
            }
            out.push_str(";\n");
        }
        out
    }

    pub(super) fn load(
        &self,
        bank: i64,
        base: &str,
        off: i64,
        bytes: i64,
        kind: &str,
        dst: &str,
        used: &mut BTreeSet<usize>,
    ) -> Result<String, String> {
        let mut out = String::new();
        if bank == 4 {
            if !base.is_empty() || off < 0 {
                return Err("indexed bank4 pointer".into());
            }
            let offset = off as u64;
            let (&slot, &(idx, addend)) = self
                .pointers
                .range(..=offset)
                .next_back()
                .ok_or("unresolved bank4 relocation")?;
            let part = offset - slot;
            if !matches!((part, bytes), (0, 8) | (0 | 4, 4)) {
                return Err("unsupported relocated pointer slice".into());
            }
            let s = &self.symbols[idx];
            used.insert(idx);
            writeln!(
                out,
                "mov.u64 %symbol_addr, {};\ncvta.{}.u64 %symbol_addr, %symbol_addr;",
                s.name,
                if s.constant { "const" } else { "global" }
            )
            .unwrap();
            if addend != 0 {
                writeln!(out, "add.u64 %symbol_addr, %symbol_addr, {addend};").unwrap();
            }
            if bytes == 8 {
                writeln!(out, "mov.b64 {dst}, %symbol_addr;").unwrap();
            } else {
                out.push_str("mov.b64 {%sym_part, %sym_other}, %symbol_addr;\n");
                writeln!(
                    out,
                    "mov.b32 {dst}, {};",
                    if part == 0 { "%sym_part" } else { "%sym_other" }
                )
                .unwrap();
            }
            return Ok(out);
        }
        let index = if base.is_empty() {
            None
        } else {
            Some(super::listing::reg(base)?)
        };
        if let Some(index) = &index {
            writeln!(out, "add.u32 %sym_index, {index}, {};", off as u32).unwrap();
        }
        let mut found = false;
        for (i, s) in self
            .symbols
            .iter()
            .enumerate()
            .filter(|(_, s)| s.constant && s.size >= bytes as u64)
        {
            if index.is_some() {
                writeln!(out, "sub.u32 %sym_part, %sym_index, {};", s.start).unwrap();
                writeln!(
                    out,
                    "setp.le.u32 %sym_pred, %sym_part, {};",
                    s.size - bytes as u64
                )
                .unwrap();
                writeln!(out, "mov.u64 %symbol_addr, {};", s.name).unwrap();
                out.push_str("cvt.u64.u32 %sym_offset, %sym_part;\n");
                out.push_str("add.u64 %symbol_addr, %symbol_addr, %sym_offset;\n");
                writeln!(out, "@%sym_pred ld.const.{kind} {dst}, [%symbol_addr];").unwrap();
            } else if off >= 0
                && (off as u64)
                    .checked_sub(s.start)
                    .is_some_and(|d| d <= s.size - bytes as u64)
            {
                writeln!(
                    out,
                    "ld.const.{kind} {dst}, [{}+{}];",
                    s.name,
                    off as u64 - s.start
                )
                .unwrap();
            } else {
                continue;
            }
            used.insert(i);
            found = true;
        }
        if !found {
            return Err("unresolved bank3 constant".into());
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relocated_pointer_slices_respect_addend_and_slot_bounds() {
        let banks = Banks {
            textures: BTreeMap::new(),
            symbols: vec![Symbol {
                name: "array".into(),
                start: 0,
                size: 32,
                align: 8,
                constant: false,
                initial: Vec::new(),
            }],
            pointers: BTreeMap::from([(16, (0, 8))]),
        };
        let mut used = BTreeSet::new();
        for (offset, part) in [(16, "%sym_part"), (20, "%sym_other")] {
            let code = banks
                .load(4, "", offset, 4, "u32", "%out", &mut used)
                .unwrap();
            assert!(code.contains("add.u64 %symbol_addr, %symbol_addr, 8;"));
            assert!(code.ends_with(&format!("mov.b32 %out, {part};\n")));
        }
        assert_eq!(
            banks.declarations(&used),
            ".visible .global .align 8 .b8 array[32];\n"
        );
        assert!(banks.load(4, "", 24, 4, "u32", "%out", &mut used).is_err());
    }

    #[test]
    fn indexed_constants_resolve_by_original_byte_offset() {
        let symbols = [(0, "left"), (16, "right")].map(|(start, name)| Symbol {
            name: name.into(),
            start,
            size: 8,
            align: 8,
            constant: true,
            initial: Vec::new(),
        });
        let banks = Banks {
            textures: BTreeMap::new(),
            symbols: symbols.into(),
            pointers: BTreeMap::new(),
        };
        let mut used = BTreeSet::new();
        assert!(banks.load(3, "", 6, 4, "u32", "%out", &mut used).is_err());
        let code = banks.load(3, "", 20, 4, "u32", "%out", &mut used).unwrap();
        assert_eq!(code, "ld.const.u32 %out, [right+4];\n");
        let code = banks
            .load(3, "R2", -4, 4, "u32", "%out", &mut used)
            .unwrap();
        assert!(code.contains("sub.u32 %sym_part, %sym_index, 16;"));
        assert!(code.contains("mov.u64 %symbol_addr, left;"));
        assert_eq!(used.len(), 2);
    }
}
