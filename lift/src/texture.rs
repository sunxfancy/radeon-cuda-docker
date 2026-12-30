// SPDX-License-Identifier: MPL-2.0
//! Opt-in PTX sampling for the descriptor in hook/src/experimental/texture.c.
use regex::Regex;
use std::fmt::Write;

pub fn lower(ptx: &str) -> Result<String, Box<dyn std::error::Error>> {
    if !ptx.contains("tex.") {
        return Ok(ptx.into());
    }
    let op = Regex::new(
        r"(?m)^[ \t]*tex\.(1d\.v4\.(?:f32|s32|u32)\.s32|2d\.v4\.f32\.f32)\s+\{(%\w+),\s*(%\w+),\s*(%\w+),\s*(%\w+)\},\s*\[(%\w+),\s*\{(%\w+)(?:,\s*(%\w+))?\}\];",
    )?;
    let mut code = String::new();
    let mut start = 0;
    for c in op.captures_iter(ptx) {
        let m = c.get(0).unwrap();
        code.push_str(&ptx[start..m.start()]);
        start = m.end();
        let (handle, x) = (&c[6], &c[7]);
        let two = c[1].starts_with("2d");
        if two != c.get(8).is_some() {
            return Err("wrong number of texture coordinates".into());
        }
        writeln!(
            code,
            "{{
.reg .b64 %txd<5>;
.reg .b32 %txr<20>;
.reg .pred %txp<6>;
.reg .f32 %txf<24>;
ld.global.u64 %txd0, [{handle}];
ld.global.u32 %txr0, [{handle}+12];
ld.global.u32 %txr1, [{handle}+20];
sub.s32 %txr2, %txr0, 1;"
        )?;
        if two {
            let y = c.get(8).ok_or("missing texture y")?.as_str();
            writeln!(
                code,
                "ld.global.u32 %txr3, [{handle}+8];
ld.global.u32 %txr4, [{handle}+16];
ld.global.u32 %txr5, [{handle}+24];
ld.global.u32 %txr6, [{handle}+28];
sub.s32 %txr7, %txr4, 1;
setp.ne.u32 %txp0, %txr6, 0;
setp.ne.u32 %txp1, %txr5, 0;
selp.f32 %txf0, 0f3f000000, 0f00000000, %txp0;"
            )?;
            for (i, coord) in [(0, x), (1, y)] {
                let r = i + 8;
                let f = i + 1;
                writeln!(
                    code,
                    "sub.f32 %txf{f}, {coord}, %txf0;
cvt.rmi.s32.f32 %txr{r}, %txf{f};
cvt.rn.f32.s32 %txf3, %txr{r};
sub.f32 %txf{f}, %txf{f}, %txf3;
selp.f32 %txf{f}, %txf{f}, 0f00000000, %txp0;"
                )?;
            }
        }
        for tap in 0..if two { 4 } else { 1 } {
            if two {
                writeln!(
                    code,
                    "add.s32 %txr10, %txr8, {};
add.s32 %txr11, %txr9, {};
setp.lt.u32 %txp2, %txr10, %txr0;
setp.lt.u32 %txp3, %txr11, %txr4;
and.pred %txp2, %txp2, %txp3;
or.pred %txp2, %txp2, %txp1;
max.s32 %txr11, %txr11, 0;
min.s32 %txr11, %txr11, %txr7;
mul.wide.u32 %txd1, %txr11, %txr3;
add.u64 %txd1, %txd1, %txd0;",
                    tap % 2,
                    tap / 2
                )?;
            } else {
                writeln!(
                    code,
                    "mov.b32 %txr10, {x};
setp.lt.u32 %txp2, %txr10, %txr0;
mov.b64 %txd1, %txd0;"
                )?;
            }
            writeln!(
                code,
                "max.s32 %txr10, %txr10, 0;
min.s32 %txr10, %txr10, %txr2;
mov.u32 %txr12, %txr10;
mul.lo.u32 %txr10, %txr10, %txr1;
mul.wide.u32 %txd2, %txr10, 4;
add.u64 %txd2, %txd2, %txd1;"
            )?;
            for k in 0..4 {
                let f = 4 + tap * 4 + k;
                let dest = if two {
                    format!("%txf{f}")
                } else {
                    c[2 + k].to_string()
                };
                writeln!(
                    code,
                    "setp.gt.u32 %txp4, %txr1, {k};
and.pred %txp4, %txp4, %txp2;
mov.b32 {dest}, 0;
@%txp4 ld.global.b32 {dest}, [%txd2+{}];",
                    4 * k
                )?;
                if two && k == 0 {
                    writeln!(
                        code,
                        "setp.eq.u32 %txp5, %txr1, 0;
and.pred %txp5, %txp5, %txp2;
cvt.u64.u32 %txd3, %txr12;
add.u64 %txd3, %txd1, %txd3;
@%txp5 ld.global.u8 %txr13, [%txd3];
@%txp5 cvt.rn.f32.u32 {dest}, %txr13;
@%txp5 mul.f32 {dest}, {dest}, 0f3b808081;"
                    )?;
                }
            }
        }
        if two {
            for k in 0..4 {
                let (a, b, d, e) = (4 + k, 8 + k, 12 + k, 16 + k);
                writeln!(
                    code,
                    "sub.f32 %txf20, %txf{b}, %txf{a};
fma.rn.f32 %txf20, %txf20, %txf1, %txf{a};
sub.f32 %txf21, %txf{e}, %txf{d};
fma.rn.f32 %txf21, %txf21, %txf1, %txf{d};
sub.f32 %txf21, %txf21, %txf20;
fma.rn.f32 {}, %txf21, %txf2, %txf20;",
                    &c[2 + k]
                )?;
            }
        }
        code.push_str("}\n");
    }
    code.push_str(&ptx[start..]);
    if code
        .lines()
        .any(|l| l.split_whitespace().any(|s| s.starts_with("tex.")))
    {
        return Err("unsupported software texture instruction".into());
    }
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_forms() {
        let line = "tex.1d.v4.u32.s32 {%r1, %r2, %r3, %r4}, [%rd5, {%r6}];";
        let image = "tex.2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5, %f6}];";
        let out = lower(&format!("{line}\n{image}\nret;")).unwrap();
        assert!(!out.contains("tex."));
        assert_eq!(out.matches("ld.global.b32").count(), 20);
        assert!(out.ends_with("ret;"));
        assert!(lower(&line.replace("1d", "3d")).is_err());
        assert!(lower(&image.replace(", %f6", "")).is_err());
        assert!(lower(&format!("@%p {image}")).is_err());
    }
}
