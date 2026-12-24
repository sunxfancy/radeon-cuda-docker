// SPDX-License-Identifier: MPL-2.0
//! Text fixtures for the two SM80 frontends. Only the ignored updater writes.
use super::{alu, decode, listing, lower_args, Op};
use std::{fmt::Write, fs, path::Path};

#[derive(Debug)]
struct Header<'a> {
    name: &'a str,
    format: &'a str,
    kernel: &'a str,
    args: Vec<u16>,
    shared: u64,
    expect: &'a str,
}

fn parse_header(line: &str) -> Result<Header<'_>, String> {
    let mut parts = line.split_whitespace();
    let name = parts.next().ok_or("missing case name")?;
    let mut fields = std::collections::BTreeMap::new();
    for token in parts {
        let (key, value) = token
            .split_once('=')
            .ok_or_else(|| format!("expected key=value: {token}"))?;
        if value.is_empty() || fields.insert(key, value).is_some() {
            return Err(format!("empty or duplicate {key}"));
        }
    }
    let mut field = |key: &str| fields.remove(key).ok_or_else(|| format!("missing {key}"));
    let format = field("format")?;
    if field("arch")? != "sm80" {
        return Err("only sm80 is supported".into());
    }
    let kernel = field("kernel")?;
    let args = match field("args")? {
        "-" => vec![],
        list => list
            .split(',')
            .map(|n| {
                n.parse::<u16>()
                    .ok()
                    .filter(|v| *v > 0 && *v <= 4096)
                    .ok_or_else(|| format!("invalid argument width {n}"))
            })
            .collect::<Result<Vec<_>, _>>()?,
    };
    let shared = field("shared")?
        .parse()
        .map_err(|_| "invalid shared size")?;
    let expect = field("expect")?;
    if let Some(key) = fields.keys().next() {
        return Err(format!("unknown field {key}"));
    }
    if !matches!(
        (format, expect),
        ("hex", "ptx") | ("sass", "body" | "ptx" | "error")
    ) {
        return Err(format!("unsupported format={format} expect={expect}"));
    }
    Ok(Header {
        name,
        format,
        kernel,
        args,
        shared,
        expect,
    })
}

// Encode the argument widths as CUDA KPARAM_INFO records for the listing frontend.
fn metadata(widths: &[u16]) -> Vec<u8> {
    let mut data = Vec::new();
    let mut offset = 0usize;
    for (i, &width) in widths.iter().enumerate() {
        let align = 1usize << width.trailing_zeros().min(3);
        offset = offset.next_multiple_of(align);
        assert!(
            offset + width as usize <= 4096,
            "parameter block exceeds 4096 bytes"
        );
        data.extend([4, 23, 12, 0, 0, 0, 0, 0]);
        data.extend((i as u16).to_le_bytes());
        data.extend((offset as u16).to_le_bytes());
        data.extend((u32::from(width) << 18).to_le_bytes());
        offset += width as usize;
    }
    data
}

fn module(body: &str, h: &Header<'_>) -> String {
    let mut ops = Vec::new();
    for (i, line) in body.lines().enumerate() {
        let (hex, annotation) = line
            .split_once("  ")
            .expect("hex and SASS separated by two spaces");
        assert!(hex.is_ascii() && hex.len() == 32);
        let word: Vec<u8> = (0..32)
            .step_by(2)
            .map(|j| u8::from_str_radix(&hex[j..j + 2], 16).unwrap())
            .collect();
        let pc = i * 16;
        let op = decode(&word).unwrap_or_else(|| panic!("unsupported word at {pc:#x}: {hex}"));
        let sass = match op {
            Op::Extra(inst) => alu::sass(inst, pc),
            Op::Spin => format!("BRA {pc:#x}"),
            _ => op.to_string(),
        };
        // These disassemblies were independently checked against NBAssembler.
        // Never replace the annotated input from the decoder under test.
        assert_eq!(
            annotation,
            format!("/*{pc:04x}*/ {sass};"),
            "SASS mismatch at {pc:#x}"
        );
        ops.push(op);
    }
    lower_args(h.kernel, &ops, h.shared, &h.args).expect("module lowering")
}

fn instructions(input: &str, h: &Header<'_>) -> String {
    let mut listing = String::new();
    let mut code = Vec::new();
    for line in input.lines() {
        assert!(!line.trim().is_empty(), "empty SASS line");
        writeln!(
            listing,
            "/*{:04x}*/ {} ; /* 0x0000000000000000 */\n/* 0x0000000000000000 */",
            code.len(),
            line.trim_end_matches(';')
        )
        .unwrap();
        code.extend([0u8; 16]);
    }
    let result = listing::lower(
        h.kernel,
        &listing,
        &metadata(&h.args),
        &[],
        Some(&code),
        (h.shared != 0).then_some(h.shared),
        None,
    );
    if h.expect == "error" {
        return format!("error: {}", result.expect_err("invalid input accepted"));
    }
    let output = result.expect("SASS lowering");
    if h.expect == "ptx" {
        return output;
    }
    let body = output
        .split_once("setp.eq.u32 %yes, 0, 0;\n")
        .unwrap()
        .1
        .strip_suffix("}\n")
        .unwrap();
    assert!(!body.trim().is_empty(), "empty PTX");
    body.trim_end().to_owned()
}

fn evaluate(group: &str, source: &str, update: bool) -> String {
    let mut result = String::new();
    let mut names = std::collections::BTreeSet::new();
    let text = source
        .strip_prefix("<<< ")
        .expect("first line must be <<< case_name");
    for block in text.split("\n<<< ") {
        let (header, rest) = block.split_once('\n').expect("missing case input");
        let h = parse_header(header).unwrap_or_else(|e| panic!("{group}: {header}: {e}"));
        let name = h.name;
        assert!(
            !name.trim().is_empty() && names.insert(name),
            "invalid or duplicate case {name}"
        );
        let (input, expected) = rest
            .split_once("\n>>>\n")
            .or_else(|| rest.strip_suffix("\n>>>").map(|input| (input, "")))
            .unwrap_or_else(|| panic!("{group}/{name}: missing >>>"));
        assert!(
            !input.trim().is_empty()
                && !expected
                    .lines()
                    .any(|line| line.starts_with("<<<") || line.starts_with(">>>"))
                && !input
                    .lines()
                    .any(|line| line.starts_with("<<<") || line.starts_with(">>>")),
            "{group}/{name}: malformed block"
        );
        let actual = if h.format == "hex" {
            module(input, &h)
        } else {
            instructions(input, &h)
        };
        let actual = actual.trim_end_matches('\n');
        if !update {
            let expected = expected.trim_end_matches('\n');
            let mut left = expected.lines();
            let mut right = actual.lines();
            for line in 1.. {
                let pair = (left.next(), right.next());
                assert_eq!(
                    pair.0, pair.1,
                    "{group}.gold / {name} / output line {line} (left = gold)"
                );
                if pair.0.is_none() {
                    break;
                }
            }
        }
        if !result.is_empty() {
            result.push('\n');
        }
        writeln!(result, "<<< {header}\n{input}\n>>>\n{actual}").unwrap();
    }
    result
}

fn directory() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden"))
}

macro_rules! groups {
    ($($name:ident),+ $(,)?) => {
        const GROUPS:&[&str]=&[$(stringify!($name)),+];
        $(#[test] fn $name(){
            let name=stringify!($name);
            let source=fs::read_to_string(directory().join(format!("{name}.gold"))).unwrap();
            evaluate(name,&source.replace("\r\n","\n"),false);
        })+
    }
}
groups!(
    integer,
    floating,
    control,
    memory,
    predicates,
    math,
    bits,
    synchronization,
    rejections,
    registers,
    arithmetic,
    shifts,
    logic,
    comparison,
    rounding,
    conversion,
    global,
    shared,
    parameters,
    warp,
    invalid,
    embedding
);

#[test]
fn all_files_registered() {
    let mut actual = Vec::new();
    for entry in fs::read_dir(directory()).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|s| s == "gold") {
            actual.push(path.file_stem().unwrap().to_str().unwrap().to_owned());
        }
    }
    actual.sort();
    let mut expected = GROUPS.to_vec();
    expected.sort();
    assert_eq!(actual, expected, "add new directions to groups!()");
}

#[test]
#[ignore = "explicit maintenance only: python lift/tools/update_golden.py --all"]
fn update() {
    let group = std::env::var("RCD_UPDATE_GOLD").expect("use lift/tools/update_golden.py");
    assert!(
        group == "*" || GROUPS.contains(&group.as_str()),
        "unknown group {group}"
    );
    let mut changes = Vec::new();
    for &name in GROUPS {
        if group != "*" && group != name {
            continue;
        }
        let path = directory().join(format!("{name}.gold"));
        let old = fs::read_to_string(&path).unwrap().replace("\r\n", "\n");
        let new = evaluate(name, &old, true);
        if old != new {
            changes.push((path, new));
        }
    }
    for (path, new) in changes {
        println!("Updating {}", path.display());
        fs::write(path, new).unwrap();
    }
}

#[test]
fn header_drives_lowering() {
    let line = "abi format=sass arch=sm80 kernel=sample args=4,8 shared=0 expect=ptx";
    let h = parse_header(line).unwrap();
    let ptx = instructions("EXIT", &h);
    assert!(
        ptx.contains(".entry sample(") && ptx.contains("arg0") && ptx.contains("arg1"),
        "{ptx}"
    );
    assert_eq!(&metadata(&h.args)[26..28], &8u16.to_le_bytes());
    for bad in [
        line.replace("sm80", "sm90"),
        line.replace("4,8", "0"),
        format!("{line} shared=1"),
        format!("{line} typo=1"),
        line.replace("kernel=sample", ""),
    ] {
        assert!(parse_header(&bad).is_err(), "{bad}");
    }
}

// PTX ISA §9.7.9.6: bit i of immLut selects the result for input tuple
// (i >> 2, i >> 1 & 1, i & 1). Interpret only the emitted bitwise subset.
// This oracle never reads a golden file or uses the translator's LUT logic.
fn execute_logic(ptx: &str, inputs: [u32; 3]) -> u32 {
    let mut regs = std::collections::HashMap::from([
        ("%r1", inputs[0]),
        ("%r2", inputs[1]),
        ("%r3", inputs[2]),
        ("0", 0),
        ("0xffffffff", u32::MAX),
    ]);
    for line in ptx.lines() {
        let (op, rest) = line.strip_suffix(';').unwrap().split_once(' ').unwrap();
        let args: Vec<_> = rest.split(", ").collect();
        let val = match (op, args.as_slice()) {
            ("not.b32", [_, a]) => !regs[a],
            ("mov.b32", [_, a]) => regs[a],
            ("and.b32", [_, a, b]) => regs[a] & regs[b],
            ("or.b32", [_, a, b]) => regs[a] | regs[b],
            ("xor.b32", [_, a, b]) => regs[a] ^ regs[b],
            _ => panic!("unhandled logic statement: {line}"),
        };
        regs.insert(args[0], val);
    }
    regs["%r0"]
}

#[test]
fn all_lop3_truth_tables() {
    let h =
        parse_header("lut format=sass arch=sm80 kernel=probe args=- shared=0 expect=body").unwrap();
    for lut in 0..=255u32 {
        let input = format!("LOP3.LUT R0, R1, R2, R3, 0x{lut:02x}, !PT");
        let ptx = instructions(&input, &h);
        for abc in [
            [0xf0f0f0f0u32, 0xcccccccc, 0xaaaaaaaa],
            [0x80000001, 0x01234567, 0xfedcba98],
        ] {
            let mut expected = 0u32;
            for bit in 0..32 {
                let index = abc
                    .into_iter()
                    .fold(0u32, |acc, x| (acc << 1) | ((x >> bit) & 1));
                expected |= ((lut >> index) & 1) << bit;
            }
            assert_eq!(execute_logic(&ptx, abc), expected, "{input} {abc:x?}");
        }
    }
}

// Optional offline syntax/type validation, separate from ordinary cargo test.
// Compile whole entries, including the prologue hidden by expect=body.
#[test]
#[ignore = "requires CUDA ptxas on PATH, no GPU needed"]
fn assemble_successes() {
    let tmp = tempfile::tempdir().unwrap();
    let mut count = 0;
    for &group in GROUPS {
        let text = fs::read_to_string(directory().join(format!("{group}.gold")))
            .unwrap()
            .replace("\r\n", "\n");
        evaluate(group, &text, false);
        for block in text.strip_prefix("<<< ").unwrap().split("\n<<< ") {
            let (header, rest) = block.split_once('\n').unwrap();
            let (input, _) = rest.split_once("\n>>>\n").unwrap();
            let mut h = parse_header(header).unwrap();
            if h.expect == "error" {
                continue;
            }
            h.expect = "ptx";
            let ptx = if h.format == "hex" {
                module(input, &h)
            } else {
                instructions(input, &h)
            };
            fs::write(tmp.path().join("input.ptx"), &ptx).unwrap();
            let output = std::process::Command::new("ptxas")
                .current_dir(tmp.path())
                .args(["-arch=sm_80", "input.ptx", "-o", "output.cubin"])
                .output()
                .expect("ptxas on PATH");
            assert!(
                output.status.success(),
                "{group}/{}: {}{}\n{ptx}",
                h.name,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            count += 1;
        }
    }
    assert!(count > 0);
    println!("{count} SM80 PTX programs assembled");
}

#[path = "roundtrip.rs"]
mod roundtrip;
