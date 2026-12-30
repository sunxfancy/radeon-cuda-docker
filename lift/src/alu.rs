// SPDX-License-Identifier: MPL-2.0
//! Additional SM80 forms, with explicit operands for checking dataflow.
use super::*;
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Extra {
    Shift(u8, u8, u32),
    Remaining(u8, u8),
    CmpReg(u8, u8),
    ZeroPair(u8),
    WideParam(u8, u8, u8, u32, bool),
    WideOffset(u8, u8, u32, u8, bool),
    VectorMem(u8, u8, bool),
    FmaParam(u8, u8, u8),
    Pack(u8, u8, u8),
    Half(u8, u8, bool),
    Bfloat(u8, u8, bool),
    Or(u8, u8, u8),
    Load(u8, u8, i32),
    Mad(u8, u8, u8, u8),
    Imm(u8, u8, u32, &'static str),
    Add3(u8, u8, u8, u8),
    Fma(u8, u8, u8, u32),
    Convert(u8, u8),
    Literal(u8, u32),
    Compare(u8, u32, &'static str),
    NotEqual(u8, u8, u32),
    Pred(bool),
    Branch(i32),
    Join(i32),
    Sync,
    SharedStore(u8, u8),
    SharedLoad(u8, u8),
    Barrier,
    Base(u8, u8),
    ParamCmp(u8, u16),
    GuardExit,
    MulHi(u8, u8, u32),
    AddrLow(u8, u8, u8, u16),
    AddrHigh(u8, u8, u8, u16),
    Wide(u8, u8, u8),
    Iadd(u8, u8, u8),
}
use Extra::*;
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Inst(pub u8, pub Extra);

pub(super) fn parse(lo: u64, h: u64) -> Option<Op> {
    let pred = ((lo >> 12) & 15) as u8;
    if !matches!(pred, 0 | 1 | 7 | 8 | 9) {
        return None;
    }
    let (d, a, b, c) = (
        (lo >> 16) as u8,
        (lo >> 24) as u8,
        (lo >> 32) as u8,
        h as u8,
    );
    let imm = (lo >> 32) as u32;
    let x = match (lo & 4095, h) {
        (0x23e, 255) if imm <= 255 => Pack(d, a, b),
        (0x230, 0x4100 | 0x6100) if a == 255 && imm >> 8 == 0x200000 => Half(d, b, h == 0x6100),
        (0x304, 0x202000) if a == 0 && (imm & 0x7fffff00) == 0 => Bfloat(d, b, imm >> 31 != 0),
        (0x212, 0x78e33ff) if a == 255 && imm <= 255 => Imm(d, b, u32::MAX, "xor.b32"),
        (0x212, 0x78efcff) if imm <= 255 => Or(d, a, b),
        (0x421, 0x10000) => Imm(d, a, imm, "add.ftz.f32"),
        (0x819, 0x6ff) if imm < 32 => Shift(d, a, imm),
        (0xa10, 0x7ffe1ff) if imm == 0x5800 => Remaining(d, a),
        (0x20c, 0x3f06270) if imm < 255 && d == 0 => CmpReg(a, b),
        (0x805, 0x1ff00) if lo >> 24 == 0 => ZeroPair(d),
        (0x202, 0xf00) if imm == 255 && a == 0 => Literal(d, 0),
        (0x424, 0x78e00ff) if a == 255 => Literal(d, imm),
        (0x625, _)
            if matches!(imm, 0x5a00 | 0x5c00 | 0x5e00) && matches!(h >> 8, 0x78e00 | 0x78e02) =>
        {
            WideParam(d, a, c, (imm - 0x5a00) >> 6, h & 512 != 0)
        }
        (0x825, _) if matches!(h >> 8, 0x78e00 | 0x78e02) => WideOffset(d, a, imm, c, h & 512 != 0),
        (0x981, 0xc1e1d00) if imm == 4 => VectorMem(a, d, false),
        (0x986, 0xc101d04) if imm < 255 && d == 0 => VectorMem(a, b, true),
        (0xa23, _) if imm == 0x5900 && h < 255 => FmaParam(d, a, c),
        (0x981, 0xc1e1900) if b == 4 => Load(d, a, (imm as i32) >> 8),
        (0x224, 0x78e00ff) if imm == 255 && a == 255 => Literal(d, 0),
        (0x224, _) if h >> 8 == 0x78e02 && imm <= 255 => Mad(d, a, b, c),
        (0x824, 0x78e00ff) => Imm(d, a, imm, "mul.lo.u32"),
        (0x824, _) if h >> 8 == 0x78e02 && imm == 1 => Iadd(d, a, c),
        (0x824, _) if h >> 8 == 0x78e0a && imm == 1 => Imm(d, a, c.into(), "sub.u32"),
        (0x810, 0x7ffe0ff) => Imm(d, a, imm, "add.u32"),
        (0x210, _) if h >> 8 == 0x7ffe0 && imm <= 255 => Add3(d, a, b, c),
        (0x812, 0x78ec0ff) => Imm(d, a, imm, "and.b32"),
        (0x812, 0x78e3cff) => Imm(d, a, imm, "xor.b32"),
        (0x435, 0x1ff) if a == 255 && matches!(imm, 0 | 4 | 0x40000000) => Literal(d, imm),
        (0x306, 0x201000) if a == 0 && imm <= 255 => Convert(d, b),
        (0x423, _) if h < 255 => Fma(d, a, c, imm),
        (0x80c, 0x3f06070) if d == 0 => Compare(a, imm, "ge.u32"),
        (0x80c, _) if d == 0 && h & !0xe0000 == 0x3f05270 && h & 0xe0000 != 0xe0000 => {
            NotEqual(((h >> 17) & 7) as u8, a, imm)
        }
        (0x80c, 0x3f24270) if d == 0 => Compare(a, imm, "gt.s32"),
        (0x20c, 0x3f24270) if d == 0 && imm == 255 => Compare(a, 0, "gt.s32"),
        (0x20c, 0x706670) if d == 0 && imm == 255 => Compare(a, 0, "ge.or.s32"),
        (0x81c, 0x3f0f070 | 0x3f0e170) if lo >> 16 == 0 => Pred(h == 0x3f0f070),
        (0x947, _)
            if d == 0 && a == 0 && h == 0x3800000 + if imm >> 31 == 1 { 0x3ffff } else { 0 } =>
        {
            Branch(imm as i32)
        }
        (0x945, 0x3800000) if d == 0 && a == 0 && imm >> 31 == 0 => Join(imm as i32),
        (0x941, 0x3800000) if lo >> 16 == 0 => Sync,
        (0x388, 0x4800) if d == 0 && imm <= 255 => SharedStore(a, b),
        (0x984, 0x800) if imm == 0 => SharedLoad(d, a),
        (0xb1d, 0x10000) if lo >> 16 == 0 => Barrier,
        (0x625, _) if imm == 0x5800 && h >> 8 == 0x78e00 => Wide(d, a, c),
        (0xa0c, 0x3f06070) if d == 0 && imm & 255 == 0 && (0x5800..0x40000).contains(&imm) => {
            ParamCmp(a, ((imm - 0x5800) >> 6) as u16)
        }
        (0x94d, 0x3800000) if lo >> 16 == 0 => GuardExit,
        (0x827, 0x78e00ff) => MulHi(d, a, imm),
        (0xa10, _)
            if h & !0x60000 == 0x7f1e0ff && imm & 255 == 0 && (0x5800..0x40000).contains(&imm) =>
        {
            AddrLow(d, a, ((h >> 17) & 3) as u8, ((imm - 0x5800) >> 6) as u16)
        }
        (0xa10, _)
            if h & !0x1800000 == 0x7fe4ff && imm & 255 == 0 && (0x5900..0x40000).contains(&imm) =>
        {
            AddrHigh(d, a, ((h >> 23) & 3) as u8, ((imm - 0x5900) >> 6) as u16)
        }
        _ => return None,
    };
    Some(Op::Extra(Inst(pred, x)))
}

fn float_reg(r: u8) -> String {
    if r == 255 {
        "0f00000000".into()
    } else {
        reg(r)
    }
}
fn reg(r: u8) -> String {
    if r == 255 {
        "0".into()
    } else {
        format!("%r{r}")
    }
}
pub(super) fn emit(Inst(p, x): Inst, i: usize) -> String {
    let g = match p {
        7 => String::new(),
        0..=6 => format!("@%p{p} "),
        _ => format!("@!%p{} ", p - 8),
    };
    let target = |offset: i32| (i as i64 + 1) * 16 + offset as i64;
    let code = match x {
        Pack(d,a,b)=>format!("{{ .reg .b16 %lo; .reg .b16 %hi; cvt.rn.f16.f32 %lo, {}; cvt.rn.f16.f32 %hi, {}; mov.b32 %r{d}, {{%lo, %hi}}; }}",float_reg(b),float_reg(a)),
 Half(d,a,high)=>format!("{{ .reg .b16 %lo; .reg .b16 %hi; mov.b32 {{%lo, %hi}}, %r{a}; cvt.f32.f16 %r{d}, %{}; }}",if high{"hi"}else{"lo"}),
 Bfloat(d,a,neg)=>format!("{{ .reg .b16 %bf; {} cvt.rn.bf16.f32 %bf, %tmp; mov.b32 %r{d}, {{%bf, 0}}; }}",if neg{format!("neg.f32 %tmp, %r{a};")}else{format!("mov.b32 %tmp, %r{a};")}),
 Or(d,a,b)=>format!("or.b32 %r{d}, {}, {};",reg(a),reg(b)),
 Imm(d,a,b,"add.ftz.f32")=>format!("add.ftz.f32 %r{d}, %r{a}, 0f{b:08x};"),
 Load(d, a, k) => format!("ld.global.u32 %r{d}, [%a{a}{k:+}];"),
        Mad(d, a, b, c) => format!("mad.lo.u32 %r{d}, {}, {}, {};", reg(a), reg(b), reg(c)),
        Imm(d, a, b, "sub.u32") => format!("sub.u32 %r{d}, {}, {};", reg(a), reg(b as u8)),
        Imm(d, a, b, op) => format!("{op} %r{d}, {}, {b};", reg(a)),
        Wide(d,a,b)=>format!("mad.wide.u32 %a{d}, {}, {}, %base;",reg(a),reg(b)),
Iadd(d,a,b)|Add3(d, a, b, 255) => format!("add.u32 %r{d}, {}, {};", reg(a), reg(b)),
        Add3(d, a, b, c) => format!(
            "add.u32 %tmp, {}, {};\n{g}add.u32 %r{d}, %tmp, {};",
            reg(a),
            reg(b),
            reg(c)
        ),
        Literal(d, v) => format!("mov.b32 %r{d}, {v};"),
        Convert(d, a) => format!("cvt.rn.f32.u32 %r{d}, {};", reg(a)),
        Fma(d, a, b, c) => format!("fma.rn.f32 %r{d}, {}, {}, 0f{c:08x};", reg(a), reg(b)),
        NotEqual(dst, a, k) => format!("setp.ne.s32 %p{dst}, {}, {k:#x};", reg(a)),
        Compare(a, k, "ge.or.s32") => format!("setp.ge.or.s32 %p0, {}, {k}, %p0;", reg(a)),
        Compare(a, k, op) => format!("setp.{op} %p{}, {}, {k};", u8::from(op == "gt.s32"), reg(a)),
        Pred(v) => format!("setp.eq.u32 %p0, 1, {};", u8::from(v)),
        Branch(k) => format!("bra L{};", target(k)),
        Join(_) | Sync => String::new(),
        SharedStore(a, b) => format!("mad.lo.u32 %sa, %r{a}, 4, %sb;\nst.shared.u32 [%sa], %r{b};"),
        SharedLoad(d, a) => format!("add.u32 %sa, %r{a}, %sb;\nld.shared.u32 %r{d}, [%sa];"),
        Barrier => "bar.sync 0;".into(),
        ParamCmp(a,off)=>format!("ld.param.u32 %tmp, [arg{off}];\nsetp.ge.u32 %p0, %r{a}, %tmp;"),
 GuardExit=>"ret;".into(),
 MulHi(d,a,k)=>format!("mul.hi.u32 %r{d}, %r{a}, {k};"),
 AddrLow(d,a,_,off)=>format!("{{ .reg .b64 %ptr; ld.param.u64 %ptr, [arg{off}]; cvt.u64.u32 %a{d}, %r{a}; add.u64 %a{d}, %a{d}, %ptr; }}"),
 AddrHigh(d,a,_,_)=>format!("{{ .reg .b64 %top; mov.b64 %top, {{0, %r{a}}}; add.u64 %a{lo}, %a{lo}, %top; }}",lo=d-1),
 Base(..) => String::new(),
 _=>unreachable!("vector-only instruction"),
    };
    format!("{g}{code}")
}
pub(super) fn sass(Inst(p, x): Inst, pc: usize) -> String {
    let g = match p {
        7 => String::new(),
        0..=6 => format!("@P{p} "),
        _ => format!("@!P{} ", p - 8),
    };
    let target = |k: i32| pc as i64 + 16 + k as i64;
    let r = |n: u8| {
        if n == 255 {
            "RZ".into()
        } else {
            format!("R{n}")
        }
    };
    let f = |bits| f32::from_bits(bits).to_string();
    let code = match x {
        Load(d, a, k) => format!(
            "LDG.E R{d}, [R{a}.64{}]",
            if k == 0 {
                String::new()
            } else if k < 0 {
                format!("-{:#x}", k.unsigned_abs())
            } else {
                format!("+{k:#x}")
            }
        ),
        Pack(d, a, b) => format!("F2FP.PACK_AB R{d}, {}, {}", r(a), r(b)),
        Half(d, a, high) => format!(
            "HADD2.F32 R{d}, -RZ, R{a}.{}",
            if high { "H1_H1" } else { "H0_H0" }
        ),
        Bfloat(d, a, neg) => format!("F2F.BF16.F32 R{d}, {}R{a}", if neg { "-" } else { "" }),
        Or(d, a, b) => format!("LOP3.LUT R{d}, R{a}, R{b}, RZ, 0xfc, !PT"),
        Mad(d, a, b, c) => format!("IMAD R{d}, {}, {}, {}", r(a), r(b), r(c)),
        Imm(d, a, b, "sub.u32") => format!("IMAD.IADD R{d}, R{a}, 0x1, -R{b}"),
        Imm(d, a, b, "mul.lo.u32") => format!("IMAD.SHL.U32 R{d}, R{a}, {b:#x}, RZ"),
        Imm(d, a, b, "add.u32") => format!(
            "IADD3 R{d}, R{a}, {}, RZ",
            if b as i32 >= 0 {
                format!("{b:#x}")
            } else {
                format!("-{:#x}", b.wrapping_neg())
            }
        ),
        Imm(d, a, b, "add.ftz.f32") => format!("FADD.FTZ R{d}, R{a}, {}", f(b)),
        Imm(d, a, u32::MAX, "xor.b32") => format!("LOP3.LUT R{d}, RZ, R{a}, RZ, 0x33, !PT"),
        Imm(d, a, b, op) => format!(
            "LOP3.LUT R{d}, R{a}, {b:#x}, RZ, {}, !PT",
            if op == "and.b32" { "0xc0" } else { "0x3c" }
        ),
        Wide(d, a, b) => format!("IMAD.WIDE.U32 R{d}, R{a}, R{b}, c[0x0][0x160]"),
        Iadd(d, a, b) => format!("IMAD.IADD R{d}, R{a}, 0x1, R{b}"),
        Add3(d, a, b, c) => format!("IADD3 R{d}, R{a}, R{b}, {}", r(c)),
        Literal(d, 0) => format!("IMAD.MOV.U32 R{d}, RZ, RZ, RZ"),
        Literal(d, 4) => format!("HFMA2.MMA R{d}, -RZ, RZ, 0, 2.384185791015625e-07"),
        Literal(d, _) => format!("HFMA2.MMA R{d}, -RZ, RZ, 2, 0"),
        Convert(d, a) => format!("I2F.U32 R{d}, R{a}"),
        Fma(d, a, b, c) => format!("FFMA R{d}, R{a}, R{b}, {}", f(c)),
        Compare(a, _, "ge.or.s32") => format!("ISETP.GE.OR P0, PT, R{a}, RZ, P0"),
        Compare(a, k, "ge.u32") => format!("ISETP.GE.U32.AND P0, PT, R{a}, {k:#x}, PT"),
        NotEqual(dst, a, k) => format!("ISETP.NE.AND P{dst}, PT, R{a}, {k:#x}, PT"),
        Compare(a, k, _) => format!(
            "ISETP.GT.AND P1, PT, R{a}, {}, PT",
            if k == 0 {
                "RZ".into()
            } else {
                format!("{k:#x}")
            }
        ),
        Pred(v) => format!(
            "PLOP3.LUT P0, PT, PT, PT, PT, {}, 0x0",
            if v { "0x80" } else { "0x8" }
        ),
        Branch(k) => format!("BRA {:#x}", target(k)),
        Join(k) => format!("BSSY B0, {:#x}", target(k)),
        Sync => "BSYNC B0".into(),
        SharedStore(a, b) => format!("STS [R{a}.X4], R{b}"),
        SharedLoad(d, a) => format!("LDS R{d}, [R{a}]"),
        Barrier => "BAR.SYNC.DEFER_BLOCKING 0x0".into(),
        ParamCmp(a, off) => format!(
            "ISETP.GE.U32.AND P0, PT, R{a}, c[0x0][{:#x}], PT",
            off + 0x160
        ),
        GuardExit => "EXIT".into(),
        MulHi(d, a, k) => format!("IMAD.HI.U32 R{d}, R{a}, {k:#x}, RZ"),
        AddrLow(d, a, k, off) => format!("IADD3 R{d}, P{k}, R{a}, c[0x0][{:#x}], RZ", off + 0x160),
        AddrHigh(d, a, k, off) => format!(
            "IADD3.X R{d}, R{a}, c[0x0][{:#x}], RZ, P{k}, !PT",
            off + 0x164
        ),
        Shift(d, a, k) => format!("SHF.L.U32 R{d}, R{a}, {k:#x}, RZ"),
        Remaining(d, a) => format!("IADD3 R{d}, -R{a}, c[0x0][0x160], RZ"),
        CmpReg(a, b) => format!("ISETP.GE.AND P0, PT, R{a}, R{b}, PT"),
        ZeroPair(d) => format!("CS2R R{d}, SRZ"),
        WideParam(d, a, b, off, signed) => format!(
            "IMAD.WIDE{} R{d}, R{a}, R{b}, c[0x0][{:#x}]",
            if signed { "" } else { ".U32" },
            off + 0x168
        ),
        WideOffset(d, a, k, b, signed) => format!(
            "IMAD.WIDE{} R{d}, R{a}, {k:#x}, R{b}",
            if signed { "" } else { ".U32" }
        ),
        VectorMem(a, b, true) => format!("STG.E.128 [R{a}.64], R{b}"),
        VectorMem(a, b, false) => format!("LDG.E.128 R{b}, [R{a}.64]"),
        FmaParam(d, a, b) => format!("FFMA R{d}, R{a}, c[0x0][0x164], R{b}"),
        Base(d, a) => format!("IADD3 R{d}, P0, R{a}, c[0x0][0x160], RZ"),
    };
    format!("{g}{code}")
}
