// SPDX-License-Identifier: MPL-2.0
use super::*;

#[test]
fn fatbin_record_bounds() {
    let mut blob = [0u8; 88];
    blob[..8].copy_from_slice(HEADER);
    blob[8] = 72;
    blob[16..25].copy_from_slice(&[2, 0, 1, 1, 64, 0, 0, 0, 8]);
    blob[44] = 80;
    let parsed = records(&blob).unwrap();
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].raw, &blob[16..]);
    assert_eq!(parsed[0].sm, 80);
    assert!(!parsed[0].ptx);
    let dup = [HEADER, &144u64.to_le_bytes(), &blob[16..], &blob[16..]].concat();
    assert!(matches!(records(&dup), Err(e) if e.to_string().contains("Ambiguous")));
    assert!(records(&[]).is_err());
    assert!(records(&blob[..87]).is_err());
    for (offset, size) in [(24, 0u64), (24, 9), (72, LIMIT as u64 + 1)] {
        let mut bad = blob;
        bad[offset..offset + 8].copy_from_slice(&size.to_le_bytes());
        assert!(records(&bad).is_err(), "offset={offset}, size={size}");
    }
}

#[test]
fn half_eq_variants() {
    let s = half_eq("set.eq.f16x2.f16x2 p,h, spc;\nset.eq.f16.f16 %h1,%h2,%h3;");
    assert_eq!(s.matches("setp.eq.f16").count(), 3);
    assert_eq!(s.matches("0x3c00").count(), 3);
    assert_eq!(half_eq(&s), s);
    for other in ["set.eq.ftz.f16.f16 p,h,x;", "set.eq.f32.f32 p,h,x;"] {
        assert_eq!(half_eq(other), other);
    }
}
#[test]

fn cache_isolates_legacy_entries_and_retries_failures() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path();
    // Reproduce the former Python worker's key and valid checksum.
    let legacy = b".entry legacy() {}";
    let hash = Sha256::digest(b"v1\0backend=nbaself");
    let old = path.join(format!("{hash:x}.entry"));
    fs::write(&old, [&Sha256::digest(legacy)[..], legacy].concat())?;
    let key: [&[u8]; 5] = [b"v1", b"base1", b"", b"", b"elf"];
    for reason in [
        "unsupported instruction",
        "transient",
        "transient",
        "invalid PTX",
    ] {
        let err = cached(path, &key, |_| Err(reason.into())).unwrap_err();
        assert_eq!(err.to_string(), reason);
        assert_eq!(
            fs::read_dir(path)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension() == Some("entry".as_ref()))
                .collect::<Vec<_>>(),
            vec![old.clone()]
        );
    }
    let native = ".entry native() {}";
    assert_eq!(
        cached(path, &key, |_| Ok(native.into()))?,
        native.as_bytes()
    );
    assert_eq!(cached(path, &key, |_| panic!("miss"))?, native.as_bytes());
    for i in 0..key.len() {
        let mut changed = key;
        changed[i] = b"v2";
        assert_eq!(cached(path, &changed, |_| Ok("new".into()))?, b"new");
    }
    Ok(())
}
