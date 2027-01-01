// SPDX-License-Identifier: MPL-2.0
//! PTX sampling for the descriptor in hook/src/experimental/texture.c.
use regex::Regex;
use std::fmt::Write;

pub fn lower(ptx: &str) -> Result<String, Box<dyn std::error::Error>> {
    if !ptx.contains("tex.") {
        return Ok(ptx.into());
    }
    let op = Regex::new(
        r"(?m)^[ \t]*tex\.(1d\.v4\.(?:f32|s32|u32)\.s32|(?:a?2d|3d)\.v4\.f32\.f32)\s+\{(%\w+),\s*(%\w+),\s*(%\w+),\s*(%\w+)\},\s*\[(%\w+),\s*\{(%\w+)(?:,\s*(%\w+))?(?:,\s*(%\w+),\s*%\w+)?\}\];",
    )?;
    let mut code = String::new();
    let mut start = 0;
    for c in op.captures_iter(ptx) {
        let m = c.get(0).unwrap();
        code.push_str(&ptx[start..m.start()]);
        start = m.end();
        let handle = &c[6];
        if c[1].starts_with("3d") {
            if c.get(8).is_none() || c.get(9).is_none() {
                return Err("wrong number of volume coordinates".into());
            }
            volume(&mut code, &c)?;
            continue;
        }
        let layered = c[1].starts_with("a2d");
        let two = layered || c[1].starts_with("2d");
        if two != c.get(8).is_some() || layered != c.get(9).is_some() {
            return Err("wrong number of texture coordinates".into());
        }
        let x = if layered { &c[8] } else { &c[7] };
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
            let y = c
                .get(if layered { 9 } else { 8 })
                .ok_or("missing texture y")?
                .as_str();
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
            if layered {
                // a2d uses an integer layer followed by x, y and a padding lane.
                // Clamp the layer before computing the byte offset in 64 bits.
                writeln!(
                    code,
                    "ld.global.u32 %txr14, [{handle}+32];
sub.u32 %txr14, %txr14, 1;
max.s32 %txr15, {}, 0;
min.s32 %txr15, %txr15, %txr14;
mul.lo.u32 %txr15, %txr15, %txr4;
mul.wide.u32 %txd4, %txr15, %txr3;
add.u64 %txd0, %txd0, %txd4;",
                    &c[7]
                )?;
            }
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

// A volume has a pitched row and height rows per slice. Resolve two indices
// per axis once, then reuse them for the eight neighbouring texels.
fn volume(code: &mut String, c: &regex::Captures<'_>) -> std::fmt::Result {
    let handle = &c[6];
    writeln!(
        code,
        "{{
.reg .b64 %vd<4>;
.reg .b32 %vr<24>;
.reg .pred %vp<16>;
.reg .f32 %vf<8>;
.reg .f32 %vs<32>;
ld.global.u64 %vd0, [{handle}];
ld.global.u32 %vr0, [{handle}+8];
ld.global.u32 %vr1, [{handle}+20];
ld.global.u32 %vr2, [{handle}+24];
ld.global.u32 %vr3, [{handle}+28];
ld.global.u32 %vr4, [{handle}+36];
setp.ne.u32 %vp0, %vr3, 0;
setp.ne.u32 %vp1, %vr4, 0;
selp.f32 %vf3, 0f3f000000, 0f00000000, %vp0;"
    )?;
    for (axis, offset) in [12, 16, 32].into_iter().enumerate() {
        let coord = &c[7 + axis];
        let dim = 5 + axis;
        writeln!(
            code,
            "ld.global.u32 %vr{dim}, [{handle}+{offset}];
cvt.rn.f32.u32 %vf4, %vr{dim};
mul.f32 %vf5, {coord}, %vf4;
selp.f32 %vf5, %vf5, {coord}, %vp1;
sub.f32 %vf5, %vf5, %vf3;
cvt.rmi.s32.f32 %vr8, %vf5;
cvt.rn.f32.s32 %vf6, %vr8;
sub.f32 %vf6, %vf5, %vf6;
selp.f32 %vf{axis}, %vf6, 0f00000000, %vp0;
and.b32 %vr9, %vr2, 3;
shr.u32 %vr2, %vr2, 2;
setp.eq.u32 %vp2, %vr9, 0;
setp.eq.u32 %vp3, %vr9, 2;
setp.ne.u32 %vp4, %vr9, 3;
sub.s32 %vr10, %vr{dim}, 1;
add.s32 %vr11, %vr{dim}, %vr{dim};"
        )?;
        for side in 0..2 {
            let index = 12 + 2 * axis + side;
            let valid = 5 + 2 * axis + side;
            // Reduce modulo twice the extent. The second half is either
            // reflected (mirror) or translated back by one extent (wrap).
            writeln!(
                code,
                "add.s32 %vr18, %vr8, {side};
setp.lt.u32 %vp{valid}, %vr18, %vr{dim};
or.pred %vp{valid}, %vp{valid}, %vp4;
max.s32 %vr{index}, %vr18, 0;
min.s32 %vr{index}, %vr{index}, %vr10;
rem.s32 %vr19, %vr18, %vr11;
setp.lt.s32 %vp11, %vr19, 0;
@%vp11 add.s32 %vr19, %vr19, %vr11;
setp.ge.s32 %vp11, %vr19, %vr{dim};
sub.s32 %vr20, %vr19, %vr{dim};
sub.s32 %vr21, %vr10, %vr20;
selp.b32 %vr20, %vr20, %vr19, %vp11;
selp.b32 %vr21, %vr21, %vr19, %vp11;
selp.b32 %vr{index}, %vr20, %vr{index}, %vp2;
selp.b32 %vr{index}, %vr21, %vr{index}, %vp3;"
            )?;
        }
    }
    // Reduce pairs along x, y, z as soon as both operands are available.
    // Keep the final values separate until all source registers are read.
    for tap in 0usize..8 {
        let (x, y, z) = (tap & 1, (tap >> 1) & 1, tap >> 2);
        writeln!(
            code,
            "and.pred %vp12, %vp{}, %vp{};
and.pred %vp12, %vp12, %vp{};
mad.lo.u32 %vr18, %vr{}, %vr6, %vr{};
mul.wide.u32 %vd1, %vr18, %vr0;
mul.lo.u32 %vr19, %vr{}, %vr1;
mul.wide.u32 %vd2, %vr19, 4;
add.u64 %vd1, %vd1, %vd2;
add.u64 %vd1, %vd1, %vd0;",
            5 + x,
            7 + y,
            9 + z,
            16 + z,
            14 + y,
            12 + x
        )?;
        for channel in 0..4 {
            let dest = 4 * tap + channel;
            writeln!(
                code,
                "setp.gt.u32 %vp13, %vr1, {channel};
and.pred %vp13, %vp13, %vp12;
mov.b32 %vs{dest}, 0;
@%vp13 ld.global.f32 %vs{dest}, [%vd1+{}];",
                channel * 4
            )?;
        }
        let mut right = tap;
        for axis in 0..tap.trailing_ones() {
            let left = right - (1 << axis);
            for channel in 0..4 {
                let a = left * 4 + channel;
                let b = right * 4 + channel;
                writeln!(
                    code,
                    "sub.f32 %vf7, %vs{b}, %vs{a};
@%vp0 fma.rn.f32 %vs{a}, %vf7, %vf{axis}, %vs{a};"
                )?;
            }
            right = left;
        }
    }
    for k in 0..4 {
        writeln!(code, "mov.f32 {}, %vs{k};", &c[2 + k])?;
    }
    writeln!(code, "}}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_forms() {
        let line = "tex.1d.v4.u32.s32 {%r1, %r2, %r3, %r4}, [%rd5, {%r6}];";
        let image = "tex.2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%f5, %f6}];";
        let layered = "tex.a2d.v4.f32.f32 {%f1, %f2, %f3, %f4}, [%rd1, {%r7, %f5, %f6, %f6}];";
        let volume = layered.replace("a2d", "3d").replace("%r7", "%f7");
        let out = lower(&volume).unwrap();
        assert_eq!(out.matches("ld.global.f32").count(), 32);
        assert_eq!(out.matches("fma.rn.f32").count(), 28);
        assert!(lower(&image.replace("2d", "3d")).is_err());
        let sample = lower(layered).unwrap();
        assert!(sample.contains("max.s32 %txr15, %r7, 0"));
        assert!(sample.contains("sub.f32 %txf1, %f5, %txf0"));
        assert!(sample.contains("sub.f32 %txf2, %f6, %txf0"));
        assert!(lower(&layered.replace("a2d", "2d")).is_err());
        assert!(lower(&image.replace("2d", "a2d")).is_err());
        let out = lower(&format!("{line}\n{image}\nret;")).unwrap();
        assert!(!out.contains("tex."));
        assert_eq!(out.matches("ld.global.b32").count(), 20);
        assert!(out.ends_with("ret;"));
        assert!(lower(&line.replace("1d", "3d")).is_err());
        assert!(lower(&image.replace(", %f6", "")).is_err());
        assert!(lower(&format!("@%p {image}")).is_err());
    }
}
