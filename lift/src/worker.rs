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
        if kind == 1 || (kind == 2 && matches!(sm, 80 | 90)) {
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
    // cuobjdump can return success after a short write on a full tmpfs.
    // Release the archive and extracted file before staging the next image.
    let scratch = tempfile::tempdir_in(root)?;
    let dir = scratch.path();
    let mut f = fs::File::create(dir.join("module.fatbin"))?;
    f.write_all(HEADER)?;
    f.write_all(&(r.raw.len() as u64).to_le_bytes())?;
    f.write_all(r.raw)?;
    drop(f);
    tool(
        Command::new("cuobjdump")
            .current_dir(dir)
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
    } else if data.len() < 64 || !data.starts_with(b"\x7fELF") || crate::native::sm_version(&data).map(u32::from) != Some(r.sm) {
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
// The WSL backend can return a whole-wave ballot for a partial member mask.
// Preserve the mask until the AND even when d aliases membermask.
fn mask_ballots(ptx: &str) -> std::borrow::Cow<'_, str> {
    if !ptx.contains("vote.sync.ballot.b32") {
        return ptx.into();
    }
    let ballot = Regex::new(
        r"(?m)^[ \t]*(?P<guard>@!?%[\w$]+[ \t]+)?vote\.sync\.ballot\.b32[ \t]+(?P<d>%[\w$]+)\s*,\s*(?P<p>!?%[\w$]+)\s*,\s*(?P<m>%[\w$]+|-?\d+|0[xX][a-fA-F0-9]+)\s*;",
    ).unwrap();
    ballot.replace_all(ptx, |c: &regex::Captures| {
        let (d, p, m) = (&c["d"], &c["p"], &c["m"]);
        if matches!(m, "-1" | "4294967295" | "0xffffffff" | "0xFFFFFFFF") {
            return c[0].to_owned();
        }
        let guard = c.name("guard").map_or("", |g| g.as_str());
        if d == m {
            let mut tmp = "%rcd_ballot".to_owned();
            while tmp == d || p.trim_start_matches('!') == tmp || guard.contains(&tmp) {
                tmp.push('_');
            }
            format!("{{\n.reg .b32 {tmp};\n{guard}vote.sync.ballot.b32 {tmp}, {p}, {m};\n{guard}and.b32 {d}, {tmp}, {m};\n}}")
        } else {
            format!("{}\n{guard}and.b32 {d}, {d}, {m};", &c[0])
        }
    })
}

fn prepare_ptx(ptx: &str) -> String {
    let mut code = half_eq(ptx);
    // RAFT emits single-register tuples for scalar shared transfers. ZLUDA
    // accepts the scalar spelling. Keep vector operands and other braces intact.
    if code.contains("{%") && code.contains(".shared.f32") {
        code = Regex::new(
            r"(?m)^([ \t]*(?:@!?%[\w$]+[ \t]+)?(?:ld\.shared\.f32[ \t]+|st\.shared\.f32[ \t]+\[[^\]\r\n]+\],[ \t]*))\{(%[\w$]+)\}",
        )
        .unwrap()
        .replace_all(&code, "$1$2")
        .into_owned();
    }
    // Missing PTX operations can cause ZLUDA to omit the entire CSR kernel.
    // Reuse the destination so these expansions need no extra registers.
    if code.contains("bfind.u32") {
        // 31 - clz(0) wraps to the required 0xffffffff sentinel.
        code = Regex::new(r"(?m)^[ \t]*(@!?%[\w$]+[ \t]+)?bfind\.u32[ \t]+(%[\w$]+)[ \t]*,[ \t]*(%[\w$]+)[ \t]*;")
            .unwrap()
            .replace_all(&code, "${1}clz.b32 $2, $3;\n${1}sub.u32 $2, 31, $2;")
            .into_owned();
    }
    if code.contains("%lanemask_gt") {
        code = Regex::new(r"(?m)^[ \t]*(@!?%[\w$]+[ \t]+)?mov\.u32[ \t]+(%[\w$]+)[ \t]*,[ \t]*%lanemask_gt[ \t]*;")
            .unwrap()
            .replace_all(&code, "${1}mov.u32 $2, %laneid;\n${1}shl.b32 $2, 0xfffffffe, $2;")
            .into_owned();
    }
    // ZLUDA rejects an entire CUB module for this advisory cache hint.
    // Do not touch prefetchu, cp.async, or loads with cache qualifiers.
    if code.contains("prefetch.global.L2") {
        code = Regex::new(r"(?m)^[ \t]*prefetch\.global\.L2[ \t]+\[%[\w$]+\][ \t]*;")
            .unwrap()
            .replace_all(&code, "")
            .into_owned();
    }
    if code.contains("fence.sc.sys") {
        // PTX defines membar.sys as the legacy spelling of fence.sc.sys.
        code = Regex::new(r"(?m)^([ \t]*(?:@!?%[\w$]+[ \t]+)?)fence\.sc\.sys[ \t]*;")
            .unwrap()
            .replace_all(&code, "${1}membar.sys;")
            .into_owned();
    }
    if code.contains("bar.red.popc.u32") && !code.contains("__rcd_popc") {
        // Only unpredicated, full CTA reductions. A counted barrier may have
        // independent participants and must not be widened to the whole CTA.
        let popc = Regex::new(
            r"(?m)^[ \t]*bar\.red\.popc\.u32[ \t]+(%[\w$]+)\s*,\s*0\s*,\s*(!?%[\w$]+)\s*;",
        )
        .unwrap();
        let mut index = 0;
        code = popc
            .replace_all(&code, |c: &regex::Captures| {
                index += 1;
                let (dst, pred) = (&c[1], &c[2]);
                format!(
                    "{{
.shared .align 4 .u32 __rcd_popc{index};
.reg .b32 %__rcd_popc_x, %__rcd_popc_y;
.reg .pred %__rcd_popc_first;
mov.u32 %__rcd_popc_x, %tid.x;
mov.u32 %__rcd_popc_y, %tid.y;
or.b32 %__rcd_popc_x, %__rcd_popc_x, %__rcd_popc_y;
mov.u32 %__rcd_popc_y, %tid.z;
or.b32 %__rcd_popc_x, %__rcd_popc_x, %__rcd_popc_y;
setp.eq.u32 %__rcd_popc_first, %__rcd_popc_x, 0;
@%__rcd_popc_first st.shared.u32 [__rcd_popc{index}], 0;
bar.sync 0;
@{pred} atom.shared.add.u32 %__rcd_popc_x, [__rcd_popc{index}], 1;
bar.sync 0;
ld.shared.u32 {dst}, [__rcd_popc{index}];
bar.sync 0;
}}"
                )
            })
            .into_owned();
    }
    match mask_ballots(&code) {
        std::borrow::Cow::Borrowed(_) => code,
        std::borrow::Cow::Owned(result) => result,
    }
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

fn cubin_entries(symbols: &str) -> Names {
    // CUDA 12.8 prints STO_ENTRY, newer cuobjdump releases print ENTRY.
    Regex::new(r"\b(?:STO_)?ENTRY[ \t]+([\w$]+)")
        .unwrap()
        .captures_iter(symbols)
        .map(|c| c[1].to_owned())
        .collect()
}

fn translate(blob: &[u8], root: &Path, kernel: Option<&str>) -> Result<String> {
    let mut required = Names::new();
    let src = root.join("input.cubin");
    let extracted;
    let mut bytes = blob;
    if blob.starts_with(&HEADER[..4]) {
        let table = records(blob)?;
        let ptx_record = table
            .iter()
            .filter(|r| r.ptx)
            .max_by_key(|r| (r.sm == 80, r.sm));
        let ptx_data = ptx_record
            .map(|r| -> Result<_> {
                let text = String::from_utf8(extract(r, root)?)?;
                let names = entries(&text);
                Ok((r.sm, text, names))
            })
            .transpose()?;
        // Scoped experimental loads only need the requested PTX entry.
        // An unrelated CUBIN may use an ELF version rejected by cuobjdump.
        if let (Some(name), Some((sm, text, names))) = (kernel, &ptx_data) {
            if std::env::var_os("RCD_EXPERIMENTAL_SM90").is_some() && names.contains(name) {
                eprintln!("[rcd] scoped PTX sm_{sm}");
                return Ok(prepare_ptx(&scoped_ptx(text, name)?));
            }
        }
        let cubin = table.iter().filter(|r| !r.ptx).min_by_key(|r| r.sm);
        if let Some(r) = cubin {
            extracted = extract(r, root)?;
            bytes = &extracted;
            fs::write(&src, bytes)?;
            let syms = tool(Command::new("cuobjdump").arg("-symbols").arg(&src))?;
            required = cubin_entries(std::str::from_utf8(&syms)?);
            if required.is_empty() {
                return Err("No kernel symbols in CUDA image".into());
            }
        }
        if let Some((sm, ptx, names)) = ptx_data {
            if !names.is_empty()
                && required.is_subset(&names)
                && kernel.is_none_or(|k| names.contains(k))
            {
                eprintln!("[rcd] Fatbin -> PTX sm_{sm}");
                return Ok(prepare_ptx(&ptx));
            }
            if !names.is_subset(&required) {
                return Err("Disjoint PTX and CUBIN modules".into());
            }
        }
        if cubin.is_none() {
            return Err("No usable PTX or CUDA image".into());
        }
        eprintln!("[rcd] Fatbin -> SM{} CUBIN ({} kernels)", cubin.unwrap().sm, required.len());
    } else {
        fs::write(&src, bytes)?;
    }
    let scoped = !blob.starts_with(&HEADER[..4]) && super::native::sm_version(bytes) == Some(86);
    if scoped {
        for name in kernel.ok_or("missing SM86 selection")?.split(',') {
            if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                || required.len() >= 16 || !required.insert(name.to_owned()) {
                return Err("invalid SM86 entry selection".into());
            }
        }
    } else if let Some(k) = kernel {
        if !required.is_empty() && !required.contains(k) {
            return Err("Requested entry absent from CUDA image".into());
        }
        required = Names::from([k.to_owned()]);
        eprintln!("[rcd] selected {k}");
    }
    // NVRTC loads a complete CUBIN without a requested symbol. For a single
    // text section, the selected-entry decoder still covers the whole image.
    let single = if kernel.is_none() && !blob.starts_with(&HEADER[..4]) {
        use object::{Object, ObjectSection};
        let elf = object::File::parse(bytes)?;
        let mut names = elf.sections().filter_map(|s| {
            s.name().ok()?.strip_prefix(".text.").map(str::to_owned)
        });
        names.next().filter(|name| !name.is_empty() && names.next().is_none())
    } else {
        None
    };
    let multi = std::env::var_os("RCD_MULTI_CUBIN").is_some();
    let data = if scoped {
        eprintln!("[rcd] SM86 CUBIN ({} selected entries)", required.len());
        super::native::recover_set(bytes, src.as_os_str(), required.iter().map(String::as_str))?
    } else {
        match super::native::recover(bytes, src.as_os_str(), kernel.or(single.as_deref())) {
            Err(_) if multi && kernel.is_none() && !required.is_empty() => {
                eprintln!("[rcd] disassembling {} entries", required.len());
                super::native::recover_set(bytes, src.as_os_str(), required.iter().map(String::as_str))?
            }
            result => result?,
        }
    };
    // The provider has dense virtual compute-unit IDs, but lacks %nsmid.
    // Only fold the generated SM-count operand, never a physical %smid.
    let data = if multi && data.contains(", %nsmid;") {
        let count = std::env::var("RCD_SM_COUNT")?.parse::<u32>()?;
        if count == 0 || data.contains("%smid") {
            return Err("unsupported SM index mapping".into());
        }
        data.replace(", %nsmid;", &format!(", {count};"))
    } else {
        data
    };
    if !required.is_subset(&entries(&data)) {
        return Err("Incomplete Rust PTX".into());
    }
    let candidate = root.join("native.ptx");
    fs::write(&candidate, &data)?;
    tool(
        Command::new("ptxas")
            .arg("-arch=sm_80")
            .args(multi.then_some("-O0"))
            .arg(candidate)
            .arg("-o")
            .arg(root.join("check.cubin")),
    ).inspect_err(|err| {
        let text = err.to_string();
        if let Some((_, rest)) = text.split_once(", line ") {
            if let Ok(line) = rest.split(';').next().unwrap_or("").parse::<usize>() {
                for (i, op) in data.lines().enumerate().skip(line.saturating_sub(4)).take(6) {
                    eprintln!("[rcd] PTX {}: {:.180}", i + 1, op);
                }
            }
        }
    })?;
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
    let texture = std::env::var_os("RCD_SOFT_TEXTURE").is_some();
    let data = cached(
        Path::new("/rcdcache"),
        &[
            &version,
            if super::native::sm_version(&blob) == Some(86) {
                b"sm86-ret1"
            } else if std::env::var_os("RCD_MULTI_CUBIN").is_some() {
                b"multi2"
            } else {
                b""
            },
            std::env::var("RCD_SM_COUNT").unwrap_or_default().as_bytes(),
            if texture { b"texture2" } else { b"" },
            if std::env::var_os("RCD_EXPERIMENTAL_SM90").is_some() {
                b"scope5"
            } else {
                b"base4"
            },
            if std::env::var_os("RCD_GMMA_SCALAR").is_some() {
                b"gmma-scalar-v20"
            } else {
                b"gmma-mma-v20"
            },
            if std::env::var_os("RCD_GFX12_SW128").is_some() { b"gfx12" } else { b"ptx" },
            if std::env::var("RCD_TMA_ROLL").as_deref() == Ok("1") && std::env::var_os("RCD_TMA_BANK").is_none() { b"roll" } else { b"bank" },
            if std::env::var_os("RCD_TMA_PREFIX").is_some() { b"prefix" } else { b"full" },
            if std::env::var_os("RCD_TMA_CYCLES").is_some() { b"cycles" } else { b"normal" },
            if std::env::var_os("RCD_TMA_SYNC").is_some() { b"sync" } else { b"pipe" },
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
            let ptx = translate(&blob, root, key)?;
            if texture { crate::texture::lower(&ptx) } else { Ok(ptx) }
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
    #[test]
    fn scalar_shared_tuples_preserve_vectors_and_guards() {
        let src = "@!%p ld.shared.f32 {%f1}, [%rd1];\nst.shared.f32 [%rd1+4], {%f1};";
        let scalar = "@!%p ld.shared.f32 %f1, [%rd1];\nst.shared.f32 [%rd1+4], %f1;";
        assert_eq!(prepare_ptx(src), scalar);
        let other = "ld.shared.v2.f32 {%f1,%f2}, [%rd1];\nst.shared.f32 [%rd1], {%f1,%f2};\nmov.b32 %r, {%h1,%h2};";
        assert_eq!(prepare_ptx(other), other);
    }

    #[test]
    fn cubin_entry_spellings() {
        let symbols = "STT_FUNC STB_GLOBAL STO_ENTRY  legacy\nSTT_FUNC STB_GLOBAL ENTRY\tnewer\nSTT_FUNC STB_WEAK STV_DEFAULT helper\nNOT_ENTRY ignored";
        assert_eq!(
            cubin_entries(symbols),
            Names::from(["legacy".into(), "newer".into()])
        );
    }

    #[test]
    fn csr_bit_operations_preserve_guards_and_aliases() {
        let input = "@!%p bfind.u32 %r1, %r1;\nmov.u32 %r2, %lanemask_gt;";
        assert_eq!(
            super::prepare_ptx(input),
            "@!%p clz.b32 %r1, %r1;\n@!%p sub.u32 %r1, 31, %r1;\nmov.u32 %r2, %laneid;\nshl.b32 %r2, 0xfffffffe, %r2;"
        );
    }

    use super::*;
    #[test]
    fn omit_cub_l2_hint_only() {
        let rest = "add.s64 %rd160, %rd160, 16384;\nld.global.u32 %r1, [%rd160];\nprefetchu.L1 [%rd160];";
        let input = format!("loop:\n  prefetch.global.L2 [%rd160];\n{rest}");
        assert_eq!(prepare_ptx(&input), format!("loop:\n\n{rest}"));
    }

    #[test]
    fn ballot_respects_groups_predicates_and_aliases() {
        let full = "vote.sync.ballot.b32 %r1, %p1, -1;";
        assert_eq!(prepare_ptx(full), full);
        let masked = prepare_ptx("@!%p0 vote.sync.ballot.b32 %r1, !%p1, %r2;");
        assert!(masked.contains("@!%p0 and.b32 %r1, %r1, %r2;"));
        let alias = prepare_ptx("vote.sync.ballot.b32 %r1,%p0,%r1;");
        assert!(alias.contains("vote.sync.ballot.b32 %rcd_ballot, %p0, %r1;"));
        assert!(alias.contains("and.b32 %r1, %rcd_ballot, %r1;"));
    }

    #[test]
    fn full_block_count_only_and_preserve_system_scope() {
        let ptx = prepare_ptx(
            "bar.red.popc.u32 %r1, 0, %p1;\nbar.red.popc.u32 %r2, 0, !%p2;\n@%p0 fence.sc.sys;",
        );
        assert_eq!(ptx.matches("bar.sync 0;").count(), 6);
        assert!(ptx.contains("@!%p2 atom.shared.add.u32"));
        assert!(ptx.contains("ld.shared.u32 %r2, [__rcd_popc2];"));
        assert!(ptx.contains("@%p0 membar.sys;"));
        let partial =
            "bar.red.popc.u32 %r1, 0, 32, %p1;\n@%p2 bar.red.popc.u32 %r1, 0, %p1;\nfence.sc.cta;";
        assert_eq!(prepare_ptx(partial), partial);
    }

    #[test]
    fn malformed_images() {
        let mut rec = [0u8; 65];
        rec[..9].copy_from_slice(&[2, 0, 1, 1, 64, 0, 0, 0, 1]);
        rec[28] = 80;
        let blob = |n: usize| [HEADER, &((65 * n) as u64).to_le_bytes(), &rec.repeat(n)].concat();
        assert_eq!(records(&blob(1)).unwrap().len(), 1);
        assert!(records(&blob(2)).is_err());
        let mut hopper = blob(1);
        hopper[16 + 28] = 90;
        assert_eq!(records(&hopper).unwrap()[0].sm, 90);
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
