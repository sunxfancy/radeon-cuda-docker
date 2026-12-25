// SPDX-License-Identifier: MPL-2.0
//! Exercise the shipped binary, without relying on a CUDA installation.
use object::{Object, ObjectSection};
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

const FIXTURE: &[u8] = include_bytes!("../../examples/store_tid.cubin");
const TOOL: &str = env!("CARGO_BIN_EXE_rcd-het");

fn invoke(mode: &str, src: &Path, kernel: Option<&str>) -> Output {
    Command::new(TOOL)
        .arg(mode)
        .arg(src)
        .args(kernel)
        .env("PATH", "")
        .output()
        .unwrap()
}

fn reject(output: Output, context: &str) {
    let reason = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{context}: {reason}");
    assert!(output.stdout.is_empty(), "partial output: {context}");
    assert!(
        !reason.trim().is_empty() && !reason.contains("panicked"),
        "{context}: {reason}"
    );
}

#[test]
fn selected_and_whole_image_are_deterministic() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("module with spaces.cubin");
    fs::write(&path, FIXTURE).unwrap();
    for mode in ["--ptx", "--sass"] {
        let baseline = invoke(mode, &path, None);
        assert!(baseline.status.success(), "{baseline:?}");
        let text = std::str::from_utf8(&baseline.stdout).unwrap();
        assert_eq!(text.matches("store_tid").count(), 1);
        if mode == "--ptx" {
            assert!(text.contains(".entry store_tid(.param .u64 arg0)"));
            assert!(text.contains("st.global.u32 [%a2], %r5;"));
        } else {
            let obj = object::File::parse(FIXTURE).unwrap();
            let size = obj.section_by_name(".text.store_tid").unwrap().size();
            let pcs: Vec<_> = text
                .lines()
                .skip(1)
                .map(|line| {
                    usize::from_str_radix(
                        line.strip_prefix("/*").unwrap().split_once("*/").unwrap().0,
                        16,
                    )
                    .unwrap()
                })
                .collect();
            assert_eq!(pcs, (0..size as usize).step_by(16).collect::<Vec<_>>());
        }
        for key in [Some("store_tid"), None] {
            let result = invoke(mode, &path, key);
            assert!(result.status.success(), "{result:?}");
            assert_eq!(result.stdout, baseline.stdout);
        }
        reject(
            invoke(mode, &path, Some("store_ti")),
            "prefix is not a kernel name",
        );
    }
    assert_eq!(fs::read(path).unwrap(), FIXTURE);
}

#[test]
fn corrupt_images_never_emit_partial_programs() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("bad.cubin");
    let mut cases = vec![];
    for n in [0, 1, 4, 16, 48, 63, 64, FIXTURE.len() / 2] {
        cases.push((format!("truncate {n}"), FIXTURE[..n].to_vec()));
    }
    for (offset, value) in [
        (0, 0),
        (4, 1),
        (5, 2),
        (16, 1),
        (18, 62),
        (48, 75),
        (48, 86),
        (48, 90),
    ] {
        let mut image = FIXTURE.to_vec();
        image[offset] = value;
        cases.push((format!("header[{offset}]={value}"), image));
    }
    let obj = object::File::parse(FIXTURE).unwrap();
    let (start, size) = obj
        .section_by_name(".text.store_tid")
        .unwrap()
        .file_range()
        .unwrap();
    for pc in [0, 16, (size / 32) * 16, size - 16] {
        let mut image = FIXTURE.to_vec();
        let i = (start + pc) as usize;
        image[i..i + 16].fill(0);
        cases.push((format!("invalid instruction at {pc}"), image));
    }
    for (label, bytes) in cases {
        fs::write(&src, &bytes).unwrap();
        for mode in ["--ptx", "--sass"] {
            reject(invoke(mode, &src, None), &format!("{mode}: {label}"));
        }
    }
}

#[test]
fn invalid_command_line_is_an_error() {
    for args in [
        &["--ptx"][..],
        &["--sass"],
        &["--worker"],
        &["--worker", "file"],
        &["--bad", "file"],
        &["--ptx", "file", "kernel", "extra"],
    ] {
        reject(
            Command::new(TOOL).args(args).output().unwrap(),
            &format!("{args:?}"),
        );
    }
}

#[test]
#[ignore = "requires ptxas and cuobjdump on PATH"]
fn relocated_global_and_indexed_constant_survive_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let cubin = dir.path().join("input.cubin");
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/bank_sum.ptx");
    let assemble = |src: &Path, dest: &Path| {
        let result = Command::new("ptxas")
            .arg("-arch=sm_80")
            .arg(src)
            .arg("-o")
            .arg(dest)
            .output()
            .unwrap();
        assert!(result.status.success(), "{result:?}");
    };
    assemble(&source, &cubin);
    let output = Command::new(TOOL)
        .arg("--ptx")
        .arg(cubin)
        .arg("bank_sum")
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let text = String::from_utf8(output.stdout).unwrap();
    for fragment in [
        ".const .align 8 .b8 weights[24]",
        ".b8 bias[8]",
        "add.rn.f64",
        "ld.const.u64",
    ] {
        assert!(text.contains(fragment), "{fragment} missing in {text}");
    }
    let recovered = dir.path().join("recovered.ptx");
    fs::write(&recovered, text).unwrap();
    assemble(&recovered, &dir.path().join("roundtrip.cubin"));
}

#[test]
#[ignore = "requires ptxas and cuobjdump on PATH"]
fn texture_relocations_are_scoped_to_the_entry() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("textures.ptx");
    let cubin = dir.path().join("textures.cubin");
    let mut module = String::from(".version 7.1\n.target sm_80\n.address_size 64\n");
    for name in ["left", "right"] {
        module.push_str(&format!(
            r#"
.global .texref {name};
.visible .entry read_{name}(.param .u64 output, .param .s32 coord) {{
    .reg .b32 x, a, b, c, d;
    .reg .u64 p;
    ld.param.u64 p, [output];
    ld.param.s32 x, [coord];
    tex.1d.v4.f32.s32 {{a,b,c,d}}, [{name}, {{x}}];
    st.global.v4.b32 [p], {{a,b,c,d}};
    ret;
}}
"#
        ));
    }
    fs::write(&src, module).unwrap();
    let result = Command::new("ptxas")
        .arg("-arch=sm_80")
        .arg(src)
        .arg("-o")
        .arg(&cubin)
        .output()
        .unwrap();
    assert!(result.status.success(), "{result:?}");
    for (name, other) in [("left", "right"), ("right", "left")] {
        let result = Command::new(TOOL)
            .arg("--ptx")
            .arg(&cubin)
            .arg(format!("read_{name}"))
            .output()
            .unwrap();
        assert!(result.status.success(), "{result:?}");
        let text = String::from_utf8(result.stdout).unwrap();
        assert!(text.contains(&format!(".global .texref {name};")));
        assert!(text.contains(&format!("[{name}, {{")));
        assert!(!text.contains(other));
    }
}

#[test]
#[ignore = "requires ptxas and cuobjdump on PATH"]
fn recovered_instruction_forms_reassemble() {
    let dir = tempfile::tempdir().unwrap();
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/instruction_roundtrip.ptx");
    let cubin = dir.path().join("input.cubin");
    let assemble = |src: &Path, dest: &Path| {
        let result = Command::new("ptxas")
            .arg("-arch=sm_80")
            .arg(src)
            .arg("-o")
            .arg(dest)
            .output()
            .unwrap();
        assert!(result.status.success(), "{result:?}");
    };
    assemble(&source, &cubin);
    for (kernel, fragments) in [
        (
            "half_ops",
            &["add.f16x2", "fma.rn.f64", "setp.geu.f16x2"][..],
        ),
        ("integer_ops", &["dp4a.", "dp2a.lo", "sad."]),
        (
            "specials",
            &["%lanemask_eq", "%nsmid", "%warpid", "%clock64"][..],
        ),
        (
            "atomics",
            &[
                "atom.global.max.u32",
                "atom.global.and.b32",
                "atom.global.add.f32",
            ][..],
        ),
        (
            "shared_ops",
            &["atom.shared.cas.b32", "mbarrier.arrive.shared.b64"][..],
        ),
        (
            "warp_matrix",
            &[
                "match.all.sync.b32",
                "movmatrix.sync.aligned.m8n8.trans.b16",
                "mma.sync.aligned.m16n8k16",
                ".version 7.8",
            ][..],
        ),
        ("gather", &[".global .texref tex0;", "tld4.r.2d.v4.f32.f32"]),
        (
            "surface",
            &[".global .surfref surf0;", "suld.b.2d.b32.trap"],
        ),
    ] {
        let output = Command::new(TOOL)
            .arg("--ptx")
            .arg(&cubin)
            .arg(kernel)
            .output()
            .unwrap();
        assert!(output.status.success(), "{kernel}: {output:?}");
        let text = String::from_utf8(output.stdout).unwrap();
        for fragment in fragments {
            assert!(
                text.contains(fragment),
                "{kernel} missing {fragment} in {text}"
            );
        }
        let recovered = dir.path().join(format!("{kernel}.ptx"));
        fs::write(&recovered, text).unwrap();
        assemble(&recovered, &dir.path().join(format!("{kernel}.cubin")));
    }
}
