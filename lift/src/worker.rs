// SPDX-License-Identifier: MPL-2.0
//! Native worker for the driver shim. Each cache belongs to one trusted image.
use regex::Regex;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
    process::Command,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Names = BTreeSet<String>;
const LIMIT: usize = 128 << 20;
const HEADER: &[u8] = b"\x50\xed\x55\xba\x01\x00\x10\x00";

struct Record<'a> {
    raw: &'a [u8],
    sm: u32,
    ptx: bool,
}
fn records(b: &[u8]) -> Result<Vec<Record<'_>>> {
    if !(16..=LIMIT).contains(&b.len())
        || !b.starts_with(HEADER)
        || b[8..16] != ((b.len() - 16) as u64).to_le_bytes()
    {
        return Err("Bad Fatbin header".into());
    }
    let mut rest = &b[16..];
    let mut out = vec![];
    let mut count = 0;
    let mut seen = BTreeSet::new();
    while !rest.is_empty() {
        if rest.len() < 64 || count >= 1024 {
            return Err("Invalid Fatbin table".into());
        }
        count += 1;
        let kind = u16::from_le_bytes(rest[..2].try_into()?);
        let h = u32::from_le_bytes(rest[4..8].try_into()?) as usize;
        let n = usize::try_from(u64::from_le_bytes(rest[8..16].try_into()?))?;
        if rest[2..4] != [1, 1]
            || h < 64
            || h > rest.len()
            || n == 0
            || n > rest.len() - h
            || u64::from_le_bytes(rest[56..64].try_into()?) > LIMIT as u64
        {
            return Err("Invalid Fatbin record".into());
        }
        let sm = u32::from_le_bytes(rest[28..32].try_into()?);
        if kind == 1 || (kind == 2 && sm == 80) {
            if !seen.insert((kind, sm)) {
                return Err("Ambiguous architecture images".into());
            }
            out.push(Record {
                raw: &rest[..h + n],
                sm,
                ptx: kind == 1,
            });
        }
        rest = &rest[h + n..];
    }
    Ok(out)
}
fn bounded(path: &Path) -> Result<Vec<u8>> {
    let m = fs::symlink_metadata(path)?;
    if !m.is_file() || !(1..=LIMIT as u64).contains(&m.len()) {
        return Err("Invalid module size".into());
    }
    Ok(fs::read(path)?)
}
/// Bound execution in the child, including cuobjdump's listing mode.
pub(super) fn output(cmd: &mut Command) -> std::io::Result<std::process::Output> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: alarm is async-signal-safe and survives exec. The parent
        // keeps its own timers and waits normally for the tool to exit.
        unsafe {
            cmd.pre_exec(|| {
                libc::alarm(30);
                Ok(())
            });
        }
    }
    if cmd.get_current_dir().is_none()
        && std::env::args_os().nth(2).as_deref() == Some(std::ffi::OsStr::new("--memfd"))
    {
        cmd.current_dir(std::env::temp_dir());
    }
    cmd.output()
}
fn tool(cmd: &mut Command) -> Result<Vec<u8>> {
    let out = output(cmd)?;
    if !out.status.success() {
        return Err(format!(
            "{:?}: {}",
            cmd.get_program(),
            String::from_utf8_lossy(&out.stderr)
                .chars()
                .take(400)
                .collect::<String>()
        )
        .into());
    }
    Ok(out.stdout)
}
fn extract(r: &Record, root: &Path) -> Result<Vec<u8>> {
    let (ext, flag) = if r.ptx {
        ("ptx", "-xptx")
    } else {
        ("cubin", "-xelf")
    };
    let dir = root.join(ext);
    fs::create_dir(&dir)?;
    let mut f = fs::File::create(dir.join("module.fatbin"))?;
    f.write_all(HEADER)?;
    f.write_all(&(r.raw.len() as u64).to_le_bytes())?;
    f.write_all(r.raw)?;
    drop(f);
    tool(
        Command::new("cuobjdump")
            .current_dir(&dir)
            .args([flag, "all", "module.fatbin"]),
    )?;
    let mut paths = vec![];
    for item in fs::read_dir(dir)? {
        let p = item?.path();
        if p.extension() == Some(ext.as_ref()) {
            paths.push(p)
        }
    }
    if paths.len() != 1 {
        return Err("Invalid extraction result".into());
    }
    let mut data = bounded(&paths[0])?;
    if r.ptx {
        while data.last() == Some(&0) {
            data.pop();
        }
        if !Regex::new(r"(?m)^\s*\.version\s")?.is_match(std::str::from_utf8(&data)?) {
            let major = u16::from_le_bytes(r.raw[26..28].try_into()?);
            let minor = u16::from_le_bytes(r.raw[24..26].try_into()?);
            data.splice(..0, format!(".version {major}.{minor}\n").bytes());
        }
    } else if data.len() < 64 || !data.starts_with(b"\x7fELF") || !crate::native::is_sm80(&data) {
        return Err("CUBIN payload mismatch".into());
    }
    Ok(data)
}
fn entries(ptx: &str) -> Names {
    let code = Regex::new(r"(?s)//[^\n]*|/\*.*?\*/")
        .unwrap()
        .replace_all(ptx, "");
    Regex::new(r"\.entry\s+([\w$]+)")
        .unwrap()
        .captures_iter(&code)
        .map(|c| c[1].to_owned())
        .collect()
}
fn half_eq(ptx: &str) -> String {
    if ptx.contains("%rcd_") {
        return ptx.to_owned();
    }
    Regex::new(r"(?m)^[ \t]*set\.eq\.(f16x2|f16)\.(f16x2|f16)[ \t]+([%\w$]+)\s*,\s*([%\w$]+)\s*,\s*([%\w$]+)\s*;").unwrap().replace_all(ptx,|c:&regex::Captures|{
 if c[1]!=c[2]{return c[0].to_owned()}
 let (d,a,b)=(&c[3],&c[4],&c[5]);
 let code=if &c[1]=="f16"{format!("setp.eq.f16 %rcd_p,{a},{b}; selp.b16 {d},0x3c00,0,%rcd_p;")}else{
 format!(".reg .b16 %rcd_v<4>;
mov.b32 {{%rcd_v0,%rcd_v1}},{a};
mov.b32 {{%rcd_v2,%rcd_v3}},{b};
setp.eq.f16 %rcd_p,%rcd_v0,%rcd_v2; selp.b16 %rcd_v0,0x3c00,0,%rcd_p;
setp.eq.f16 %rcd_p,%rcd_v1,%rcd_v3; selp.b16 %rcd_v1,0x3c00,0,%rcd_p;
mov.b32 {d},{{%rcd_v0,%rcd_v1}};")
 };
 format!("{{\n.reg .pred %rcd_p;\n{code}\n}}")
 }).into_owned()
}
// Restrict work to the requested CUDA entry in compiler-generated PTX.
// Preserve globals, shared functions and declarations between entries.
fn scoped_ptx(ptx: &str, name: &str) -> Result<String> {
    let no_comments = Regex::new(r"(?s)//[^\n]*|/\*.*?\*/")?.replace_all(ptx, " ");
    let ptx = no_comments.as_ref();
    let entry = Regex::new(r"(?m)^(?:\.visible )?\.entry ([\w$]+)\(")?;
    let mut out = String::new();
    let mut prev = 0;
    let mut entries = std::collections::HashMap::new();
    for c in entry.captures_iter(ptx) {
        let start = c.get(0).unwrap().start();
        if start < prev {
            return Err("nested PTX entry".into());
        }
        out.push_str(&ptx[prev..start]);
        let mut depth = 0;
        let mut end = None;
        for (i, b) in ptx.as_bytes()[start..].iter().enumerate() {
            match b {
                b';' if depth == 0 => {
                    end = Some(start + i + 1);
                    break;
                }
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(start + i + 1);
                        break;
                    }
                }
                _ => (),
            }
        }
        prev = end.ok_or_else(|| {
            format!(
                "incomplete PTX entry at {start}/{} depth {depth}: {:.110}",
                ptx.len(),
                &ptx[start..]
            )
        })?;
        if ptx[start..prev].ends_with(';') {
            continue;
        }
        entries.insert(c.get(1).unwrap().as_str(), &ptx[start..prev]);
    }
    out.push_str(&ptx[prev..]);
    let Some(body) = entries.get(name) else {
        return Ok(ptx.into());
    };
    // CUDA 13 sm_120 PTX has empty vec8 stubs. The same functor's vec4
    // specialization uses identical arguments and block work size.
    if body
        .split_once('{')
        .is_some_and(|(_, b)| b.trim_end_matches('}').trim() == "ret;")
        && name.contains("29vectorized_elementwise_kernelILi8E")
    {
        let sibling = name.replacen("kernelILi8E", "kernelILi4E", 1);
        let alt = entries
            .get(sibling.as_str())
            .ok_or("missing vec4 entry")?
            .replace(&sibling, name);
        if alt.split('{').next() != body.split('{').next() {
            return Err("vec4 signature mismatch".into());
        }
        out.push_str(&alt);
    } else {
        out.push_str(body);
    }
    Ok(out)
}

fn translate(blob: &[u8], root: &Path, kernel: Option<&str>) -> Result<String> {
    let mut required = Names::new();
    let src = root.join("input.cubin");
    let extracted;
    let mut bytes = blob;
    if blob.starts_with(&HEADER[..4]) {
        let table = records(blob)?;
        let cubin = table.iter().find(|r| !r.ptx);
        if let Some(r) = cubin {
            extracted = extract(r, root)?;
            bytes = &extracted;
            fs::write(&src, bytes)?;
            let syms = tool(Command::new("cuobjdump").arg("-symbols").arg(&src))?;
            required = Regex::new(r"\bENTRY[ \t]+([\w$]+)")?
                .captures_iter(std::str::from_utf8(&syms)?)
                .map(|c| c[1].to_owned())
                .collect();
            if required.is_empty() {
                return Err("No kernel symbols in SM80 image".into());
            }
        }
        if let Some(r) = table
            .iter()
            .filter(|r| r.ptx)
            .max_by_key(|r| (r.sm == 80, r.sm))
        {
            let ptx = String::from_utf8(extract(r, root)?)?;
            let names = entries(&ptx);
            if !names.is_empty()
                && (required.is_subset(&names)
                    || (kernel.is_some() && std::env::var_os("RCD_EXPERIMENTAL_SM90").is_some()))
                && kernel.is_none_or(|k| names.contains(k))
            {
                eprintln!("[rcd] Fatbin -> PTX sm_{}", r.sm);
                if std::env::var_os("RCD_EXPERIMENTAL_SM90").is_some() {
                    if let Some(name) = kernel {
                        return Ok(half_eq(&scoped_ptx(&ptx, name)?));
                    }
                }
                return Ok(half_eq(&ptx));
            }
            if !names.is_subset(&required) {
                return Err("Disjoint PTX and CUBIN modules".into());
            }
        }
        if cubin.is_none() {
            return Err("No usable PTX or SM80 image".into());
        }
        eprintln!("[rcd] Fatbin -> SM80 CUBIN ({} kernels)", required.len());
    } else {
        fs::write(&src, bytes)?;
    }
    if let Some(k) = kernel {
        if !required.is_empty() && !required.contains(k) {
            return Err("Requested entry absent from SM80 image".into());
        }
        required = Names::from([k.to_owned()]);
        eprintln!("[rcd] selected {k}");
    }
    let data = super::native::recover(bytes, src.as_os_str(), kernel)?;
    if !required.is_subset(&entries(&data)) {
        return Err("Incomplete Rust PTX".into());
    }
    let candidate = root.join("native.ptx");
    fs::write(&candidate, &data)?;
    tool(
        Command::new("ptxas")
            .arg("-arch=sm_80")
            .arg(candidate)
            .arg("-o")
            .arg(root.join("check.cubin")),
    )?;
    eprintln!("[rcd] lift rust");
    Ok(data)
}
// Linux workers use tmpfs for tools which require real paths. Never silently
// redirect intermediates to a disk-backed temporary directory.
#[cfg(target_os = "linux")]
fn scratch() -> Result<tempfile::TempDir> {
    use std::os::fd::AsRawFd;
    let dir = tempfile::Builder::new()
        .prefix("rcd-")
        .tempdir_in("/dev/shm")?;
    let fd = fs::File::open(dir.path())?;
    let mut info = std::mem::MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: fd is live, and fstatfs initializes info on success.
    if unsafe { libc::fstatfs(fd.as_raw_fd(), info.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    if unsafe { info.assume_init() }.f_type as u64 != libc::TMPFS_MAGIC as u64 {
        return Err("/dev/shm must be tmpfs".into());
    }
    Ok(dir)
}

#[cfg(not(target_os = "linux"))]
fn scratch() -> Result<tempfile::TempDir> {
    // Offline cache tests only. The driver shim requires Linux.
    Ok(tempfile::tempdir()?)
}

fn lookup(target: &Path, tag: &str) -> Result<Option<Vec<u8>>> {
    if target.exists() {
        let file = fs::File::open(target)?;
        if file.metadata()?.len() <= (LIMIT + 32) as u64 {
            use std::io::Read;
            let mut raw = Vec::new();
            file.take((LIMIT + 33) as u64).read_to_end(&mut raw)?;
            if (33..=LIMIT + 32).contains(&raw.len()) && Sha256::digest(&raw[32..])[..] == raw[..32]
            {
                eprintln!("[rcd] hit {tag}");
                return Ok(Some(raw.split_off(32)));
            }
        }
    }
    Ok(None)
}

fn cached(
    cache: &Path,
    parts: &[&[u8]],
    build: impl FnOnce(&Path) -> Result<String>,
) -> Result<Vec<u8>> {
    let mut hash = Sha256::new();
    hash.update(b"rust-worker-v1");
    for part in parts {
        hash.update((part.len() as u64).to_le_bytes());
        hash.update(part)
    }
    let key = format!("{:x}", hash.finalize());
    let tag = &key[..16];
    let target = cache.join(format!("{key}.entry"));
    if let Some(data) = lookup(&target, tag)? {
        return Ok(data);
    }
    // Readers never block. Serialize cold builds on the volume directory
    // itself, so failed conversions leave no persistent lock files.
    #[cfg(unix)]
    let lock = fs::File::open(cache)?;
    #[cfg(not(unix))]
    let lock = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(cache.join(format!("{key}.lock")))?;
    lock.lock()?;
    if let Some(data) = lookup(&target, tag)? {
        return Ok(data);
    }
    if target.exists() {
        eprintln!("[rcd] invalid cache entry {tag}");
    }
    eprintln!("[rcd] miss {tag}");
    let dir = scratch()?;
    let data = build(dir.path())?.into_bytes();
    if !(1..=LIMIT).contains(&data.len()) {
        return Err("Invalid PTX size".into());
    }
    // Stage only the final checksummed result on the destination filesystem.
    let mut f = tempfile::NamedTempFile::new_in(cache)?;
    f.write_all(&Sha256::digest(&data))?;
    f.write_all(&data)?;
    f.persist(target)?;
    Ok(data)
}
fn run() -> Result<()> {
    let mut args = std::env::args().skip(2);
    let path = args.next().ok_or("missing worker input")?;
    let kernel = args.next();
    let spec = std::env::var("RCD_SPECIALIZE").unwrap_or_default();
    if args.next().is_some()
        || spec.len() > 32
        || spec.len() % 2 != 0
        || !spec.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err("Invalid worker arguments".into());
    }
    if path != "--memfd" {
        return Err("expected Hook memfd".into());
    }
    let path = "/proc/self/fd/3";
    let mut input = fs::File::open(path)?;
    let size = input.metadata()?.len();
    if !(1..=LIMIT as u64).contains(&size) {
        return Err("Invalid memfd size".into());
    }
    let mut blob = vec![0; size as usize];
    std::io::Read::read_exact(&mut input, &mut blob)?;
    drop(input);
    let version = bounded(Path::new("/hook/version"))?;
    let key = kernel.as_deref();
    let data = cached(
        Path::new("/rcdcache"),
        &[
            &version,
            if std::env::var_os("RCD_EXPERIMENTAL_SM90").is_some() {
                b"scope2"
            } else {
                b"base1"
            },
            key.unwrap_or("").as_bytes(),
            spec.as_bytes(),
            &blob,
        ],
        |root| {
            // This single-use worker has no threads. Route tool-created files
            // (including nested nvdisasm calls) into its private tmpfs tree.
            for var in ["TMPDIR", "TMP", "TEMP", "HOME"] {
                std::env::set_var(var, root);
            }
            translate(&blob, root, key)
        },
    )?;
    // The parent retains the original descriptor across posix_spawn.
    fs::write(path, data)?;
    Ok(())
}
pub fn cli() -> std::result::Result<(), String> {
    eprintln!("[rcd] worker native");
    run().map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn malformed_images() {
        let mut rec = [0u8; 65];
        rec[..9].copy_from_slice(&[2, 0, 1, 1, 64, 0, 0, 0, 1]);
        rec[28] = 80;
        let blob = |n: usize| [HEADER, &((65 * n) as u64).to_le_bytes(), &rec.repeat(n)].concat();
        assert_eq!(records(&blob(1)).unwrap().len(), 1);
        assert!(records(&blob(2)).is_err());
        let mut bad = blob(1);
        bad[24..32].fill(255);
        assert!(records(&bad).is_err());
        let mut other = blob(1025);
        for x in other[16..].chunks_exact_mut(65) {
            x[28] = 86;
        }
        assert!(records(&other).is_err());
    }
    #[test]
    fn cuda13_scoped_entries() {
        let name = "29vectorized_elementwise_kernelILi8Efoo";
        let body = ".entry 29vectorized_elementwise_kernelILi8Efoo() { ret; }\n.visible .entry other() { ret; }";
        assert!(scoped_ptx(body, name).is_err());
        let src = format!(
            "{body}\n.entry 29vectorized_elementwise_kernelILi4Efoo() {{ mov.b32 %r1, 1; ret; }}"
        );
        let out = scoped_ptx(&src, name).unwrap();
        assert!(out.contains(name) && out.contains("mov.b32") && !out.contains("other"));
        assert!(scoped_ptx(&src.replace("4Efoo()", "4Efoo(.param .u32 x)"), name).is_err());
    }

    #[test]
    fn ptx_checks() {
        assert_eq!(
            entries("// .entry fake\n.entry real() /* .entry skip */"),
            Names::from(["real".into()])
        );
        let s = half_eq("set.eq.f16.f16 %a,%b,%c;\nset.eq.f16x2.f16x2 %d,%e,%f;");
        assert_eq!(s.matches("selp.b16").count(), 3);
        assert_eq!(half_eq(&s), s);
    }
    #[test]
    fn cache_integrity() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path();
        let key: &[&[u8]] = &[b"ab", b"c"];
        assert!(cached(path, key, |_| Err("transient".into())).is_err());
        cached(path, key, |_| Ok("original".into()))?;
        assert_eq!(cached(path, key, |_| panic!())?, b"original");
        let file = fs::read_dir(path)?
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension() == Some("entry".as_ref()))
            .unwrap();
        fs::write(file, [0; 40])?;
        assert_eq!(cached(path, key, |_| Ok("fixed".into()))?, b"fixed");
        assert_eq!(
            cached(path, &[b"a", b"bc"], |_| Ok("other".into()))?,
            b"other"
        );
        Ok(())
    }
    #[test]
    #[cfg(target_os = "linux")]
    fn only_final_output_persists() -> Result<()> {
        let cache = tempfile::tempdir()?;
        let root = cache.path();
        let failed = cached(root, &[b"fail"], |dir| {
            assert!(dir.starts_with("/dev/shm"));
            fs::write(dir.join("test.cubin"), b"temporary")?;
            assert_eq!(fs::read_dir(root)?.count(), 0);
            Err("intentional rejection".into())
        });
        assert!(failed.is_err());
        assert_eq!(fs::read_dir(root)?.count(), 0);
        cached(root, &[b"ok"], |dir| {
            assert!(dir.starts_with("/dev/shm"));
            assert_eq!(fs::read_dir(root)?.count(), 0);
            Ok("PTX".into())
        })?;
        let files = fs::read_dir(root)?.collect::<std::io::Result<Vec<_>>>()?;
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].path().extension().unwrap(), "entry");
        Ok(())
    }
    #[test]
    fn concurrent_cache() {
        let root = tempfile::tempdir().unwrap();
        let runs = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..6 {
                scope.spawn(|| {
                    cached(root.path(), &[b"kernel"], |_| {
                        runs.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        Ok("data".into())
                    })
                    .unwrap();
                });
            }
        });
        assert_eq!(runs.into_inner(), 1);
    }
}

#[cfg(test)]
#[path = "worker_regression.rs"]
mod regression;
