// SPDX-License-Identifier: MPL-2.0
//! Compare PTX before assembly with PTX recovered from the compiled SM80
//! instruction stream. The CPU evaluator is deliberately limited to these
//! fixtures. Unsupported operations fail instead of silently passing through.
use super::{directory, module, parse_header};
use object::{Object, ObjectSection};
use std::{
    collections::HashMap,
    fs,
    io::{Read, Seek, SeekFrom},
    path::Path,
    process::Command,
};

const N: usize = 256;
// Qwen2.5-0.5B-Instruct, greedy R9700 run of the public counting prompt,
// including EOS. Retain only generated IDs, never the model weights.
const TOKENS: [u32; 20] = [
    14777, 5373, 40820, 5373, 44991, 5373, 63703, 5373, 75108, 5373, 99566, 5373, 99612, 5373,
    99568, 5373, 99609, 5373, 94498, 151645,
];

struct Program {
    ops: Vec<Vec<String>>,
    labels: HashMap<String, usize>,
}
impl Program {
    fn parse(text: &str) -> Self {
        let mut ops = Vec::new();
        let mut labels = HashMap::new();
        for line in text
            .split_once('\n')
            .unwrap()
            .1
            .split_once('{')
            .unwrap()
            .1
            .lines()
        {
            let line = line.trim().trim_start_matches('{').trim();
            for statement in line.split(';') {
                let mut stmt = statement.trim();
                if stmt.is_empty()
                    || stmt == "}"
                    || stmt.starts_with(".reg ")
                    || stmt.starts_with(".shared ")
                {
                    continue;
                }
                if let Some((label, tail)) = stmt.split_once(':') {
                    assert!(labels.insert(label.to_owned(), ops.len()).is_none());
                    stmt = tail.trim();
                    if stmt.is_empty() {
                        continue;
                    }
                }
                let tokens = stmt
                    .split(|c: char| c.is_whitespace() || ",{}[]".contains(c))
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect();
                ops.push(tokens);
            }
        }
        Self { ops, labels }
    }

    fn run(&self, a: &[u32; N], b: &[u32; N], size: usize) -> Vec<u32> {
        let mut global = [vec![0xdeadbeef; N], a.to_vec(), b.to_vec()].concat();
        let mut shared = [None; N];
        let mut resume = Vec::new();
        for tid in 0..N {
            let mut regs = HashMap::from([("%tid.x", tid as u64), ("buf", 0), ("scratch", 0)]);
            if let Some(next) = self.lane(0, &mut regs, &mut global, &mut shared, size) {
                resume.push((next, regs));
            }
        }
        // The shared-memory fixture has one block-wide barrier. Resume only
        // after all 256 lanes have reached it.
        if !resume.is_empty() {
            assert_eq!(resume.len(), N);
            for (next, mut regs) in resume {
                assert!(self
                    .lane(next, &mut regs, &mut global, &mut shared, size)
                    .is_none());
            }
        }
        global[..N].to_vec()
    }

    fn lane<'a>(
        &'a self,
        mut pc: usize,
        r: &mut HashMap<&'a str, u64>,
        mem: &mut [u32],
        sh: &mut [Option<u32>],
        size: usize,
    ) -> Option<usize> {
        for _ in 0..1024 {
            let mut t = &self.ops[pc][..];
            pc += 1;
            if let Some(guard) = t[0].strip_prefix('@') {
                if (r[guard.trim_start_matches('!')] != 0) == guard.starts_with('!') {
                    continue;
                }
                t = &t[1..];
            }
            let op = t[0].as_str();
            if op == "ret" {
                return None;
            }
            let d = t[1].as_str();
            let val = |s: &str| -> u64 {
                if let Some(hex) = s.strip_prefix("0f") {
                    u64::from_str_radix(hex, 16).unwrap()
                } else if s.starts_with('%') || matches!(s, "buf" | "scratch") {
                    r[s]
                } else {
                    s.parse().unwrap_or_else(|_| panic!("bad operand {s}"))
                }
            };
            let u = |i: usize| val(&t[i]) as u32;
            let f = |i: usize| f32::from_bits(u(i));
            let addr = |s: &str| {
                let idx = s.split('+').map(val).sum::<u64>();
                assert_eq!(idx % 4, 0);
                (idx / 4) as usize
            };
            let word = match op {
                "bra" => {
                    pc = self.labels[d];
                    continue;
                }
                "bar.sync" => {
                    assert_eq!(d, "0");
                    return Some(pc);
                }
                "ld.param.u64" | "ld.param.u32" => match t[2].as_str() {
                    "out_ptr" | "arg0" => 0,
                    "a" | "arg8" => 1024,
                    "b" | "arg16" => 2048,
                    "size" | "arg24" => size as u32,
                    x => panic!("unknown argument {x}"),
                },
                "ld.global.u32" => mem[addr(&t[2])],
                "st.global.u32" => {
                    let idx = addr(d);
                    assert!(idx < N);
                    mem[idx] = u(2);
                    continue;
                }
                "ld.shared.u32" => sh[addr(&t[2])].expect("read before shared store"),
                "st.shared.u32" => {
                    sh[addr(d)] = Some(u(2));
                    continue;
                }
                "mov.b32" if t.len() == 4 && d == "%lo" => {
                    let bits = u(3);
                    r.insert(d, (bits & 65535) as u64);
                    r.insert(&t[2], (bits >> 16) as u64);
                    continue;
                }
                "mov.b32" if t.len() == 4 => u(2) | (u(3) << 16),
                "mov.u32" | "mov.b32" | "cvt.u32.u16" => u(2),
                "mov.b64" | "cvt.u64.u32" | "add.u64" | "mad.wide.u32" => {
                    let v = match op {
                        "mov.b64" => val(&t[2]) | (val(&t[3]) << 32),
                        "add.u64" => val(&t[2]) + val(&t[3]),
                        "mad.wide.u32" => u(2) as u64 * u(3) as u64 + val(&t[4]),
                        _ => u(2) as u64,
                    };
                    r.insert(d, v);
                    continue;
                }
                "mul.hi.u32" => ((u(2) as u64 * u(3) as u64) >> 32) as u32,
                "mul.lo.u32" => u(2).wrapping_mul(u(3)),
                "mad.lo.u32" => u(2).wrapping_mul(u(3)).wrapping_add(u(4)),
                "add.u32" => u(2).wrapping_add(u(3)),
                "sub.u32" | "sub.s32" => u(2).wrapping_sub(u(3)),
                "shl.b32" => u(2) << u(3),
                "and.b32" => u(2) & u(3),
                "or.b32" => u(2) | u(3),
                "xor.b32" => u(2) ^ u(3),
                "not.b32" => !u(2),
                "setp.lt.u32" => (u(2) < u(3)) as u32,
                "setp.ge.u32" => (u(2) >= u(3)) as u32,
                "setp.eq.u32" => (u(2) == u(3)) as u32,
                "setp.gt.s32" => ((u(2) as i32) > (u(3) as i32)) as u32,
                "setp.ge.s32" | "setp.ge.or.s32" => {
                    ((u(2) as i32 >= u(3) as i32) || (t.len() == 5 && u(4) != 0)) as u32
                }
                "selp.u32" => {
                    if u(4) != 0 {
                        u(2)
                    } else {
                        u(3)
                    }
                }
                "cvt.rn.f32.u32" => (u(2) as f32).to_bits(),
                "neg.f32" => (-f(2)).to_bits(),
                "fma.rn.f32" => f(2).mul_add(f(3), f(4)).to_bits(),
                "add.ftz.f32" => {
                    let flush = |x: f32| {
                        if x.is_subnormal() {
                            0f32.copysign(x)
                        } else {
                            x
                        }
                    };
                    flush(flush(f(2)) + flush(f(3))).to_bits()
                }
                "cvt.rn.bf16.f32" => {
                    let v = u(2);
                    assert!(f(2).is_finite());
                    (v + 0x7fff + ((v >> 16) & 1)) >> 16
                }
                // This fixture uses only exactly representable integers.
                "cvt.rn.f16.f32" => {
                    let v = f(2);
                    assert!(v.fract() == 0.0 && (0.0..=2048.0).contains(&v));
                    if v == 0.0 {
                        0
                    } else {
                        (u(2) >> 13) - (112 << 10)
                    }
                }
                "cvt.f32.f16" => {
                    let v = u(2);
                    if v == 0 {
                        0
                    } else {
                        (v + (112 << 10)) << 13
                    }
                }
                _ => panic!("unsupported PTX statement {t:?}"),
            };
            r.insert(d, word as u64);
        }
        panic!("instruction budget exceeded");
    }
}

fn compare(name: &str, source: &str, lifted: &str, real: Option<&[u32; N]>) {
    let src = Program::parse(source);
    let dst = Program::parse(lifted);
    for tokens in [false, true] {
        let a = std::array::from_fn(|i| {
            let v = if tokens {
                TOKENS[i % TOKENS.len()]
            } else {
                i as u32
            };
            match name {
                "embedding" => {
                    real.map_or_else(|| ((v as f32 - 128.) / 1024.).to_bits(), |row| row[i])
                }
                "half" => v % 2048,
                _ => v,
            }
        });
        let b = std::array::from_fn(|i| {
            if tokens {
                TOKENS[(i + 1) % TOKENS.len()]
            } else {
                3 * i as u32 + 1
            }
        });
        let before = src.run(&a, &b, 193);
        let after = dst.run(&a, &b, 193);
        for i in 0..N {
            let x = a[i];
            let y = b[i];
            let expected = match name {
                "tid" => i as u32,
                "vector" => x + y,
                "multi" => {
                    if i < 193 {
                        x + y
                    } else {
                        0xdeadbeef
                    }
                }
                "float" => (2.0 * x as f32 + 1.0).to_bits(),
                "embedding" => (2.0 * f32::from_bits(x) + 1.0).to_bits(),
                "branch" => {
                    if x < 128 {
                        y.wrapping_sub(x)
                    } else {
                        x.wrapping_mul(y)
                    }
                }
                "loop" => (1 + (x & 7)) * y,
                "shared" => a[i ^ 1],
                "matmul" => (0..16).fold(0u32, |sum, k| {
                    sum.wrapping_add(a[i / 16 * 16 + k].wrapping_mul(b[k * 16 + i % 16]))
                }),
                "ftz" => (x as f32 + 0.5).to_bits(),
                "half" => (x as f32).to_bits(),
                "bf16" => {
                    let v = (-(x as f32)).to_bits();
                    let hi = v >> 16;
                    hi + u32::from(v & 65535 > 32768 || (v & 65535 == 32768 && hi % 2 == 1))
                }
                "bit_not" => !x,
                "select" => {
                    if x >= 128 {
                        x
                    } else {
                        y
                    }
                }
                "boolean" => x | y,
                "shift" => x << 3,
                _ => panic!("missing CPU reference: {name}"),
            };
            assert_eq!(
                before[i], expected,
                "source {name}, tokens={tokens}, lane={i}"
            );
            assert_eq!(
                after[i], expected,
                "lifted {name}, tokens={tokens}, lane={i}"
            );
        }
        if real.is_some() {
            break;
        }
    }
}

fn assemble(ptx: &str, root: &Path) -> (Vec<u8>, Vec<u8>) {
    fs::write(root.join("input.ptx"), ptx).unwrap();
    let out = Command::new("ptxas")
        .current_dir(root)
        .args(["-arch=sm_80", "input.ptx", "-o", "out.cubin"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let bytes = fs::read(root.join("out.cubin")).unwrap();
    let elf = object::File::parse(&bytes[..]).unwrap();
    assert!(elf.sections().all(|s| !s.name().unwrap().contains("ptx")));
    let text = elf
        .section_by_name(".text.store_tid")
        .unwrap()
        .data()
        .unwrap()
        .to_vec();
    (bytes, text)
}

fn check(fresh: bool, weights: Option<&[u32; N]>) {
    let mut seen = std::collections::BTreeSet::new();
    let mut exact = 0;
    let cases = include_str!("../tests/roundtrip.gold").replace("\r\n", "\n");
    for block in cases.strip_prefix("<<< ").unwrap().split("\n<<< ") {
        let (header, rest) = block.split_once('\n').unwrap();
        let name = header.split_whitespace().next().unwrap();
        if weights.is_some() && name != "embedding" {
            continue;
        }
        assert!(seen.insert(name));
        let (source, reference) = rest.split_once("\n>>>\n").unwrap();
        let (file, requirement) = reference.trim().split_once(" text=").unwrap();
        let (path, key) = file.split_once('/').unwrap();
        assert_eq!(key, name);
        let gold = fs::read_to_string(directory().join(path))
            .unwrap()
            .replace("\r\n", "\n");
        let entry = gold
            .strip_prefix("<<< ")
            .unwrap()
            .split("\n<<< ")
            .find(|c| c.split_whitespace().next() == Some(name))
            .unwrap();
        let (meta, data) = entry.split_once('\n').unwrap();
        let h = parse_header(meta).unwrap();
        assert_eq!(
            meta,
            header.replace("format=ptx", "format=hex") + " expect=ptx"
        );
        let (words, expected) = data.split_once("\n>>>\n").unwrap();
        let recovered = module(words, &h);
        assert_eq!(recovered.trim(), expected.trim(), "{name}");
        compare(name, source, &recovered, weights);
        if fresh {
            let dir = tempfile::tempdir().unwrap();
            let (bytes, original) = assemble(source, dir.path());
            let captured: Vec<u8> = words
                .lines()
                .flat_map(|line| {
                    (0..32)
                        .step_by(2)
                        .map(move |i| u8::from_str_radix(&line[i..i + 2], 16).unwrap())
                })
                .collect();
            assert_eq!(
                original, captured,
                "source SASS changed for {name}, check ptxas version"
            );
            let actual = super::super::selected(&bytes, true, Some(h.kernel)).unwrap();
            assert_eq!(
                actual.trim(),
                recovered.trim(),
                "{name}: full CUBIN recovery"
            );
            let (_, rebuilt) = assemble(&actual, dir.path());
            let equal = original == rebuilt;
            if equal {
                exact += 1;
            }
            match requirement {
                "exact" => assert!(equal, "{name}: machine code changed"),
                "numeric" => (),
                _ => panic!("unknown requirement {requirement}"),
            }
            println!("{name}: numerical match, identical .text = {equal}");
        }
    }
    assert_eq!(seen.len(), if weights.is_some() { 1 } else { 16 });
    if fresh {
        println!("{exact}/{} identical code sections", seen.len())
    }
}

#[test]
fn replay() {
    check(false, None)
}

#[test]
#[ignore = "needs ptxas 12.9.86, no GPU"]
fn compile() {
    check(true, None)
}

#[test]
#[ignore = "needs local Qwen2.5-0.5B weights and ptxas, no GPU"]
fn qwen_embeddings() {
    let mut file = fs::File::open(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../.local/llm/model.safetensors"),
    )
    .unwrap();
    let mut prefix = [0; 8];
    file.read_exact(&mut prefix).unwrap();
    let len = u64::from_le_bytes(prefix);
    assert!(len < 16 << 20);
    let mut header = vec![0; len as usize];
    file.read_exact(&mut header).unwrap();
    let json: serde_json::Value = serde_json::from_slice(&header).unwrap();
    let table = &json["model.embed_tokens.weight"];
    assert_eq!(table["dtype"], "BF16");
    assert_eq!(table["shape"], serde_json::json!([151936, 896]));
    let start = 8 + len + table["data_offsets"][0].as_u64().unwrap();
    let mut data = [0u32; N];
    for (i, &token) in TOKENS.iter().enumerate() {
        let mut buf = [0; N * 2];
        file.seek(SeekFrom::Start(start + u64::from(token) * 896 * 2))
            .unwrap();
        file.read_exact(&mut buf).unwrap();
        for (v, pair) in data.iter_mut().zip(buf.chunks_exact(2)) {
            *v = (u16::from_le_bytes([pair[0], pair[1]]) as u32) << 16;
            assert!(f32::from_bits(*v).is_finite());
        }
        if i == 0 {
            check(true, Some(&data))
        } else {
            check(false, Some(&data))
        }
    }
    println!("{} real embedding values", TOKENS.len() * N);
}
