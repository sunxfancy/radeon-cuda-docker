// SPDX-License-Identifier: MPL-2.0
//! Linux and WSL2 OCI wrapper. All mount sources are fixed by the administrator.
//! No image queries, Docker socket, or container-provided host paths.
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const ROOT: &str = "/var/lib/docker/radeon-cuda";
const LOADER: &str = "/rcd/noble/ld-linux-x86-64.so.2";
const LIBS:&str="/dnn/opt/rocm-7.2.1/lib:/blas/opt/rocm-7.2.1/lib:/aot/lib:/hook:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/usr/local/cuda/lib64:/opt/conda/lib";
const TORCH26_PRELOAD:&str="/hook/register.so:/rcd/zluda/libcublasLt.so.12:/rcd/zluda/libcublas.so.12:/opt/conda/lib/python3.11/site-packages/torch/lib/libc10.so:/hook/torch-router.so:/aot/lib/flash.so:/hook/graph.so:/dnn/opt/rocm-7.2.1/lib/librocrand.so.1:/hook/dnn.so:/rcd/zluda/libcudnn.so.9";
const CUDNN_PRELOAD:&str="/hook/register.so:/rcd/zluda/libcublasLt.so.12:/rcd/zluda/libcublas.so.12:/aot/lib/flash.so:/hook/graph.so:/dnn/opt/rocm-7.2.1/lib/librocrand.so.1:/hook/dnn.so:/rcd/zluda/libcudnn.so.9";

fn bundle(args: &[String]) -> Option<PathBuf> {
    let mut it = args.iter();
    loop {
        let arg = it.next()?;
        match arg.as_str() {
            "create" | "run" => break,
            "--root" | "--log" | "--log-format" | "--rootless" | "--criu" => {
                it.next()?;
            }
            _ if arg.starts_with('-') => (),
            _ => return None,
        }
    }
    while let Some(arg) = it.next() {
        if arg == "--bundle" || arg == "-b" {
            return it.next().map(PathBuf::from);
        }
        if let Some(dir) = arg.strip_prefix("--bundle=") {
            return Some(dir.into());
        }
    }
    Some(".".into())
}

#[cfg(test)]
fn configure(spec: &mut Value, major: u64, minor: u64) -> Result<()> {
    configure_gpu(spec, &[("/dev/dxg".into(), major, minor)])
}

fn configure_gpu(spec: &mut Value, nodes: &[(String, u64, u64)]) -> Result<()> {
    let wsl = nodes.iter().any(|n| n.0 == "/dev/dxg");
    if !wsl && (nodes.len() < 2 || nodes[0].0 != "/dev/kfd") {
        return Err("expected /dev/kfd and AMD render nodes".into());
    }
    let process = &mut spec["process"];
    let args = process["args"].as_array_mut().ok_or("missing argv")?;
    let exe = args
        .first()
        .and_then(Value::as_str)
        .ok_or("missing executable")?;
    let python = matches!(
        exe,
        "python"
            | "python3"
            | "python3.11"
            | "/opt/conda/bin/python"
            | "/opt/conda/bin/python3"
            | "/opt/conda/bin/python3.11"
    );
    let env = process["env"].as_array_mut().ok_or("missing env")?;
    let lookup = |name: &str| {
        env.iter()
            .filter_map(Value::as_str)
            .find_map(|v| v.strip_prefix(name))
            .map(str::to_owned)
    };
    let profile = lookup("RCD_PROFILE=").unwrap_or_else(|| "base".into());
    let accelerated = match profile.as_str() {
        "torch26" | "cudnn" if python => true,
        "torch26" | "cudnn" => {
            return Err("Accelerated profile needs a direct conda Python command".into())
        }
        "base" => false,
        _ => return Err("unknown RCD_PROFILE".into()),
    };
    let experimental =
        profile == "cudnn" && lookup("RCD_EXPERIMENTAL_SM90=").as_deref() == Some("1");
    let preload = if profile == "cudnn" {
        CUDNN_PRELOAD
    } else {
        TORCH26_PRELOAD
    };
    let textures = lookup("RCD_SOFT_TEXTURE=").as_deref() != Some("0");
    let preload = if textures {
        format!("/hook/texture.so:{preload}")
    } else {
        preload.to_owned()
    };
    let user_preload = lookup("LD_PRELOAD=");
    let old = lookup("LD_LIBRARY_PATH=")
        .map(|v| format!(":{v}"))
        .unwrap_or_default();
    let libs = if accelerated {
        LIBS
    } else {
        "/hook:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps"
    };
    let dirs;
    let libs = if experimental {
        dirs = format!("/hook/sm90:{libs}");
        &dirs
    } else {
        libs
    };
    let libs = if wsl {
        libs.to_owned()
    } else {
        libs.replace(":/usr/lib/wsl/lib", "")
    };
    env.retain(|v| !v.as_str().unwrap_or("").starts_with("LD_LIBRARY_PATH="));
    env.push(json!(format!("LD_LIBRARY_PATH={libs}{old}")));
    // Base keeps the original command, including shell entrypoints. Accelerated
    // profiles use the loader's --preload below, scoped to the target process.
    if !accelerated && textures {
        let mut libs = String::from("/hook/texture.so");
        if let Some(value) = user_preload.filter(|s| !s.is_empty()) {
            libs.push(':');
            libs.push_str(&value);
        }
        env.retain(|v| !v.as_str().unwrap_or("").starts_with("LD_PRELOAD="));
        env.push(json!(format!("LD_PRELOAD={libs}")));
    }
    for value in [
        "HSA_ENABLE_DXG_DETECTION=1",
        "RCD_NOBLE_WORKER=1",
        "RCD_CONTEXT_OWNS_MODULES=1",
        "RCD_PER_KERNEL=1",
        "RCD_LIFTER=nbas",
        "CUDA_LAUNCH_BLOCKING=1",
        "ROCBLAS_TENSILE_LIBPATH=/blas/opt/rocm-7.2.1/lib/rocblas/library",
        "HIPBLASLT_TENSILE_LIBPATH=/blas/opt/rocm-7.2.1/lib/hipblaslt/library",
    ] {
        if !wsl && value.starts_with("HSA_ENABLE_DXG_DETECTION=") {
            continue;
        }
        let key = value.split_once('=').unwrap().0;
        if !env
            .iter()
            .any(|x| x.as_str().and_then(|x| x.split_once('=')).map(|p| p.0) == Some(key))
        {
            env.push(json!(value))
        }
    }
    if accelerated {
        let args = process["args"].as_array_mut().unwrap();
        let path = if args[0].as_str().unwrap().starts_with('/') {
            args[0].clone()
        } else {
            json!(format!("/opt/conda/bin/{}", args[0].as_str().unwrap()))
        };
        let original = args[0].clone();
        args.splice(
            0..1,
            [
                json!(LOADER),
                json!("--library-path"),
                json!(format!("/rcd/noble:{libs}{old}")),
                json!("--preload"),
                json!(preload),
                json!("--argv0"),
                original,
                path,
            ],
        );
    }
    let mounts = spec["mounts"].as_array_mut().ok_or("missing mounts")?;
    let mut sources = vec![
        ("/usr/lib/wsl/lib", "/usr/lib/wsl/lib"),
        (
            "/rcd",
            "/var/lib/docker/volumes/rcd-wsl-721-zluda-caa2cea/_data",
        ),
        ("/hook", "hook"),
        ("/rcdpy", "/var/lib/docker/volumes/rcd-python312-v1/_data"),
    ];
    if accelerated {
        sources.extend([
            ("/blas", "/var/lib/docker/volumes/rcd-blas-721/_data"),
            ("/dnn", "/var/lib/docker/volumes/rcd-dnn-721/_data"),
            ("/aot", "aot"),
        ]);
    }
    if wsl && cfg!(feature = "bundled") {
        sources.retain(|(dest, _)| *dest != "/rcdpy");
    } else if !wsl {
        sources.retain(|(dest, _)| !matches!(*dest, "/usr/lib/wsl/lib" | "/rcdpy"));
    }
    for (dest, source) in sources {
        if mounts.iter().any(|m| m["destination"] == dest) {
            return Err(format!("reserved mount {dest}").into());
        }
        let src = if wsl && (!cfg!(feature = "bundled") || dest == "/usr/lib/wsl/lib") {
            Path::new(ROOT).join(source)
        } else {
            PathBuf::from(format!("{ROOT}/native{dest}"))
        };
        mounts.push(json!({"type":"bind","source":src,"destination":dest,"options":["rbind","ro","nosuid","nodev"]}));
    }
    if !mounts.iter().any(|m| m["destination"] == "/rcdcache") {
        mounts.push(json!({"type":"tmpfs","source":"tmpfs","destination":"/rcdcache","options":["nosuid","nodev","mode=1777","size=512m"]}));
    }
    for (path, major, minor) in nodes {
        let linux = &mut spec["linux"];
        if linux["devices"].is_null() {
            linux["devices"] = json!([])
        }
        let devices = linux["devices"].as_array_mut().ok_or("bad devices")?;
        if let Some(d) = devices.iter().find(|d| d["path"] == path.as_str()) {
            if d["type"] != "c" || d["major"] != *major || d["minor"] != *minor {
                return Err("GPU device collision".into());
            }
        } else {
            devices.push(json!({"path":path,"type":"c","major":major,"minor":minor,"fileMode":438,"uid":0,"gid":0}));
        }
        let res = &mut linux["resources"];
        if res["devices"].is_null() {
            res["devices"] = json!([])
        }
        res["devices"]
            .as_array_mut()
            .ok_or("bad device policy")?
            .push(json!({"allow":true,"type":"c","major":major,"minor":minor,"access":"rw"}));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn main() -> Result<()> {
    use std::{
        env, fs,
        os::unix::{
            fs::{FileTypeExt, MetadataExt, OpenOptionsExt},
            process::CommandExt,
        },
        process::Command,
    };
    let args: Vec<_> = env::args_os().skip(1).collect();
    let strings: Vec<_> = args
        .iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
    if let Some(dir) = bundle(&strings) {
        let file = dir.join("config.json");
        let mut spec: Value = serde_json::from_slice(&fs::read(&file)?)?;
        let mut paths = Vec::new();
        if Path::new("/dev/dxg").exists() {
            paths.push("/dev/dxg".to_string());
        } else {
            paths.push("/dev/kfd".to_string());
            for entry in fs::read_dir("/sys/class/drm")? {
                let entry = entry?;
                let name = entry.file_name().to_string_lossy().into_owned();
                if name
                    .strip_prefix("renderD")
                    .is_some_and(|id| id.parse::<u32>().is_ok())
                    && fs::read_to_string(entry.path().join("device/vendor"))
                        .unwrap_or_default()
                        .trim()
                        == "0x1002"
                {
                    paths.push(format!("/dev/dri/{name}"));
                }
            }
        }
        let mut nodes = Vec::new();
        for path in paths {
            let meta = fs::symlink_metadata(&path)?;
            if !meta.file_type().is_char_device() {
                return Err(format!("expected character device {path}").into());
            }
            let dev = meta.rdev();
            nodes.push((
                path,
                (dev >> 8) & 4095,
                (dev & 255) | ((dev >> 12) & 0xfff00),
            ));
        }
        configure_gpu(&mut spec, &nodes)?;
        let temp = dir.join(format!(".rcd-{}", std::process::id()));
        let output = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&temp)?;
        serde_json::to_writer(output, &spec)?;
        fs::rename(temp, file)?;
    }
    Err(Command::new("/usr/bin/runc").args(args).exec().into())
}
#[cfg(not(target_os = "linux"))]
fn main() {
    panic!("Linux OCI runtime only")
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> Value {
        json!({"process":{"args":["python","-c","print('x y')"],"env":["MY_APP=1","LD_LIBRARY_PATH=/app"]},
          "mounts":[{"destination":"/app"}],"linux":{"resources":{"memory":{"limit":123}}}})
    }
    #[test]
    fn only_create_and_run() {
        let parse = |s: &str| bundle(&s.split_whitespace().map(str::to_owned).collect::<Vec<_>>());
        assert_eq!(
            parse("--log /tmp/runc --root /run create --bundle /tmp/demo id"),
            Some("/tmp/demo".into())
        );
        assert_eq!(parse("run --bundle=/tmp/b id"), Some("/tmp/b".into()));
        for cmd in [
            "exec id create",
            "delete --force id",
            "state id",
            "kill id TERM",
            "--version",
        ] {
            assert!(parse(cmd).is_none());
        }
    }
    #[test]
    fn base_preserves_user_process() {
        let mut v = sample();
        let args = v["process"]["args"].clone();
        configure(&mut v, 10, 258).unwrap();
        assert_eq!(v["process"]["args"], args);
        assert_eq!(v["linux"]["devices"][0]["minor"], 258);
        assert_eq!(v["linux"]["resources"]["memory"]["limit"], 123);
        assert!(v["process"]["env"]
            .as_array()
            .unwrap()
            .contains(&json!("MY_APP=1")));
        assert!(v["process"]["env"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x.as_str().unwrap().ends_with(":/app")));
        assert!(v["mounts"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["type"] == "tmpfs"));
    }
    #[test]
    fn default_texture_and_opt_out() {
        for profile in ["base", "torch26", "cudnn"] {
            for enabled in [true, false] {
                let mut v = sample();
                let mut env = vec![
                    format!("RCD_PROFILE={profile}"),
                    "LD_PRELOAD=/user.so".into(),
                ];
                if !enabled {
                    env.push("RCD_SOFT_TEXTURE=0".into());
                }
                v["process"]["env"] = json!(env);
                configure(&mut v, 10, 258).unwrap();
                let proc = v["process"].to_string();
                assert_eq!(proc.matches("/hook/texture.so").count(), enabled as usize);
                assert_eq!(proc.matches("/user.so").count(), 1);
                if profile == "base" && enabled {
                    assert!(proc.contains("LD_PRELOAD=/hook/texture.so:/user.so"));
                }
            }
        }
    }
    #[test]
    fn native_linux_devices() {
        let mut v = sample();
        v["process"]["env"] = json!(["RCD_PROFILE=cudnn"]);
        let nodes = [
            ("/dev/kfd".into(), 235, 0),
            ("/dev/dri/renderD129".into(), 226, 129),
        ];
        assert!(configure_gpu(&mut v.clone(), &nodes[..1]).is_err());
        configure_gpu(&mut v, &nodes).unwrap();
        assert_eq!(v["linux"]["devices"][1]["path"], "/dev/dri/renderD129");
        assert_eq!(v["linux"]["resources"]["devices"][1]["minor"], 129);
        let spec = v.to_string();
        assert!(spec.contains("/native/rcd") && spec.contains("/native/dnn"));
        assert!(!spec.contains("wsl") && !spec.contains("DXG") && !spec.contains("/dev/dxg"));
    }
    #[test]
    fn torch_preserves_argv_and_cache() {
        let mut v = sample();
        v["process"]["env"] = json!(["RCD_PROFILE=torch26"]);
        v["mounts"] = json!([{"destination":"/rcdcache"}]);
        configure(&mut v, 10, 258).unwrap();
        let args = v["process"]["args"].as_array().unwrap();
        assert_eq!(args[0], LOADER);
        assert_eq!(args.last().unwrap(), "print('x y')");
        assert_eq!(
            v["mounts"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|m| m["destination"] == "/rcdcache")
                .count(),
            1
        );
    }
    #[test]
    fn cudnn_without_torch_abi() {
        for sm90 in [false, true] {
            let mut v = sample();
            v["process"]["env"] = json!([
                "RCD_PROFILE=cudnn",
                format!("RCD_EXPERIMENTAL_SM90={}", sm90 as u8)
            ]);
            configure(&mut v, 10, 258).unwrap();
            let args = v["process"]["args"].to_string();
            assert_eq!(args.contains("/hook/sm90"), sm90);
            for name in ["libc10", "torch-router", "site-packages", "sitecustomize"] {
                assert!(!args.contains(name));
            }
            assert!(args.contains("graph.so") && args.contains("flash.so"));
        }
    }
    #[test]
    fn reject_collisions_and_unknown_profiles() {
        let mut v = sample();
        v["mounts"][0]["destination"] = json!("/hook");
        assert!(configure(&mut v, 10, 258).is_err());
        let mut v = sample();
        v["process"]["env"] = json!(["RCD_PROFILE=/host/path"]);
        assert!(configure(&mut v, 10, 258).is_err());
    }
}
