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
