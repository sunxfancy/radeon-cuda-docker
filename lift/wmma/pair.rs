// SPDX-License-Identifier: MPL-2.0
// Included by llvm_zluda/src/compile.rs in the optional gfx1201 build.
use llvm_sys::prelude::{LLVMModuleRef, LLVMValueRef};

unsafe fn pair_mma(module: LLVMModuleRef) -> Result<(), String> {
    let mut persistent = std::collections::BTreeSet::new();
    let mut full = std::collections::BTreeSet::new();
    let mut lds = std::collections::BTreeMap::new();
    let mut chains = std::collections::BTreeMap::new();
    let mut f = LLVMGetFirstFunction(module);
    while !f.is_null() {
        let mut len = 0;
        let raw = LLVMGetValueName2(f, &mut len);
        if len > 0 {
            let symbol = std::slice::from_raw_parts(raw.cast::<u8>(), len);
            let mut tag = b"__rcd_sw128_v1_".to_vec();
            tag.extend_from_slice(symbol);
            tag.push(0);
            if !LLVMGetNamedGlobal(module, tag.as_ptr().cast()).is_null() {
                let mut marker = b"__rcd_swfull_v1_".to_vec();
                marker.extend_from_slice(symbol);
                marker.push(0);
                if !LLVMGetNamedGlobal(module, marker.as_ptr().cast()).is_null() {
                    full.insert(f);
                }
                let mut marker = b"__rcd_swloop_v1_".to_vec();
                marker.extend_from_slice(symbol);
                marker.push(0);
                if !LLVMGetNamedGlobal(module, marker.as_ptr().cast()).is_null() {
                    persistent.insert(f);
                }
                let mut width = 0usize;
                for n in 1..=16 {
                    let mut cycle = format!("__rcd_swcycle_{n}_").into_bytes();
                    cycle.extend_from_slice(symbol);
                    cycle.push(0);
                    if !LLVMGetNamedGlobal(module, cycle.as_ptr().cast()).is_null() {
                        width = n * 4;
                        break;
                    }
                }
                lds.insert(f, (width, 0usize, 0usize));
            }
            if symbol.ends_with(b"__rcd_gfx12_chain_v1") {
                chains.insert(f, (0usize, ptr::null_mut()));
            }
        }
        f = LLVMGetNextFunction(f);
    }
    let ctx = LLVMGetModuleContext(module);
    let builder = LLVMCreateBuilderInContext(ctx);
    let blank = c"".as_ptr();
    for (name, fused) in [
        (
            c"__zluda_ptx_impl_mma_sync_aligned_m16n8k16_row_col_f32_f16_f16_f32",
            c"rcd_pair_f16",
        ),
        (
            c"__zluda_ptx_impl_mma_sync_aligned_m16n8k16_row_col_f32_bf16_bf16_f32",
            c"rcd_pair_bf16",
        ),
        (
            c"__zluda_ptx_impl_mma_sync_aligned_m16n8k32_row_col_s32_s8_s8_s32",
            c"rcd_pair_s8",
        ),
    ] {
        let single = LLVMGetNamedFunction(module, name.as_ptr());
        let pair = LLVMGetNamedFunction(module, fused.as_ptr());
        if single.is_null() || pair.is_null() {
            continue;
        }
        let mut calls = Vec::new();
        let mut u = LLVMGetFirstUse(single);
        while !u.is_null() {
            let inst = LLVMGetUser(u);
            if !LLVMIsACallInst(inst).is_null() && LLVMGetCalledValue(inst) == single {
                let bb = LLVMGetInstructionParent(inst);
                if let Some((count, block)) = chains.get_mut(&LLVMGetBasicBlockParent(bb)) {
                    *block = bb;
                    *count += 1;
                }
                if let Some((_, total, _)) = lds.get_mut(&LLVMGetBasicBlockParent(bb)) {
                    *total += 1;
                }
                calls.push(inst);
            }
            u = LLVMGetNextUse(u);
        }
        // Walk in program order. Never cross a control-flow edge, barrier
        // or another call. Only delay pure unpack operations, and only if
        // neither the second MMA nor any intervening effect consumes them.
        let mut blocks: std::collections::BTreeSet<_> =
            calls.iter().map(|&i| LLVMGetInstructionParent(i)).collect();
        // The lifter rejects branches in a chain. Descriptor traps may
        // split its fall-through path, so use emission order, not pointers.
        let mut ordered = Vec::new();
        for &parent in chains.keys().chain(lds.keys()) {
            let mut bb = LLVMGetFirstBasicBlock(parent);
            while !bb.is_null() {
                if blocks.remove(&bb) {
                    ordered.push(bb);
                }
                bb = LLVMGetNextBasicBlock(bb);
            }
        }
        ordered.extend(blocks);
        for bb in ordered {
            let mut load: LLVMValueRef = ptr::null_mut();
            let mut unpack = Vec::new();
            let mut first: LLVMValueRef = ptr::null_mut();
            let mut pending = Vec::new();
            let mut i = LLVMGetFirstInstruction(bb);
            while !i.is_null() {
                let next = LLVMGetNextInstruction(i);
                let call = !LLVMIsACallInst(i).is_null();
                // The SW128 emitter produces a single independent vector
                // read immediately before each set of four fused pairs.
                if full.contains(&LLVMGetBasicBlockParent(bb)) {
                    let ty = LLVMTypeOf(i);
                    if !LLVMIsALoadInst(i).is_null()
                        && LLVMGetTypeKind(ty) == llvm_sys::LLVMTypeKind::LLVMVectorTypeKind
                        && LLVMGetVectorSize(ty) == 4
                        && LLVMGetElementType(ty) == LLVMInt32TypeInContext(ctx)
                        && LLVMGetPointerAddressSpace(LLVMTypeOf(LLVMGetOperand(i, 0))) == 1
                        && LLVMGetVolatile(i) == 0
                    {
                        load = i;
                        unpack.clear();
                    } else if !load.is_null() {
                        let uses = (0..LLVMGetNumOperands(i)).any(|k| {
                            let x = LLVMGetOperand(i, k as u32);
                            x == load || unpack.contains(&x)
                        });
                        if uses
                            && (!LLVMIsAExtractElementInst(i).is_null()
                                || !LLVMIsABitCastInst(i).is_null())
                        {
                            unpack.push(i);
                        } else if uses
                            || !LLVMIsAStoreInst(i).is_null()
                            || (call && LLVMGetCalledValue(i) != single)
                        {
                            load = ptr::null_mut();
                        }
                    }
                }
                let mma = call && LLVMGetCalledValue(i) == single;
                let dependent = !first.is_null()
                    && (0..LLVMGetNumOperands(i)).any(|j| {
                        let x = LLVMGetOperand(i, j as u32);
                        x == first || pending.contains(&x)
                    });
                if dependent
                    && (!LLVMIsAExtractElementInst(i).is_null()
                        || !LLVMIsABitCastInst(i).is_null()
                        || !LLVMIsAShuffleVectorInst(i).is_null())
                {
                    pending.push(i);
                } else if mma
                    && !dependent
                    && !first.is_null()
                    && LLVMGetOperand(first, 0) == LLVMGetOperand(i, 0)
                {
                    LLVMPositionBuilderBefore(builder, i);
                    let mut args = [
                        LLVMGetOperand(i, 0),
                        LLVMGetOperand(first, 1),
                        LLVMGetOperand(first, 2),
                        LLVMGetOperand(i, 1),
                        LLVMGetOperand(i, 2),
                    ];
                    let parent = LLVMGetBasicBlockParent(bb);
                    let pair = if let Some((remaining, _)) = chains.get_mut(&parent) {
                        *remaining -= 2;
                        let helper = match (fused.to_bytes(), *remaining == 0) {
                            (b"rcd_pair_f16", false) => c"rcd_pair_f16_step",
                            (b"rcd_pair_f16", true) => c"rcd_pair_f16_last",
                            (b"rcd_pair_bf16", false) => c"rcd_pair_bf16_step",
                            (b"rcd_pair_bf16", true) => c"rcd_pair_bf16_last",
                            _ => return Err("unsupported GMMA chain".into()),
                        };
                        let fun = LLVMGetNamedFunction(module, helper.as_ptr());
                        if fun.is_null() {
                            return Err("missing GMMA chain helper".into());
                        }
                        fun
                    } else if lds.contains_key(&parent) && fused.to_bytes() == b"rcd_pair_f16" {
                        let (width, total, done) = lds.get_mut(&parent).unwrap();
                        let helper = if persistent.contains(&parent) {
                            c"rcd_pair_f16_step"
                        } else if *width == 0 {
                            c"rcd_pair_f16_lds"
                        } else if *done < *width {
                            c"rcd_pair_f16_first"
                        } else if *done + *width >= *total / 2 {
                            c"rcd_pair_f16_last"
                        } else {
                            c"rcd_pair_f16_step"
                        };
                        *done += 1;
                        let fun = LLVMGetNamedFunction(module, helper.as_ptr());
                        if fun.is_null() {
                            return Err("missing SW128 helper".into());
                        }
                        fun
                    } else {
                        pair
                    };
                    let both = if !load.is_null() && fused.to_bytes() == b"rcd_pair_f16" {
                        let mut n = 0;
                        let raw = LLVMGetValueName2(pair, &mut n);
                        let mut tag = std::slice::from_raw_parts(raw.cast::<u8>(), n).to_vec();
                        tag.extend_from_slice(b"_load\0");
                        let helper = LLVMGetNamedFunction(module, tag.as_ptr().cast());
                        if helper.is_null() {
                            return Err("missing SW128 packet".into());
                        }
                        let addr = LLVMBuildPtrToInt(
                            builder,
                            LLVMGetOperand(load, 0),
                            LLVMInt64TypeInContext(ctx),
                            blank,
                        );
                        let mut operands = args.to_vec();
                        operands.push(addr);
                        let packet = LLVMBuildCall2(
                            builder,
                            LLVMGlobalGetValueType(helper),
                            helper,
                            operands.as_mut_ptr(),
                            6,
                            blank,
                        );
                        let data = LLVMBuildExtractValue(builder, packet, 1, blank);
                        LLVMReplaceAllUsesWith(load, data);
                        for x in unpack.drain(..) {
                            LLVMInstructionRemoveFromParent(x);
                            LLVMInsertIntoBuilder(builder, x);
                        }
                        LLVMInstructionEraseFromParent(load);
                        load = ptr::null_mut();
                        LLVMBuildExtractValue(builder, packet, 0, blank)
                    } else {
                        LLVMBuildCall2(
                            builder,
                            LLVMGlobalGetValueType(pair),
                            pair,
                            args.as_mut_ptr(),
                            5,
                            blank,
                        )
                    };
                    for (half, old) in [first, i].into_iter().enumerate() {
                        let mut mask = [0, 1, 2, 3].map(|j| {
                            LLVMConstInt(LLVMInt32TypeInContext(ctx), 4 * half as u64 + j, 0)
                        });
                        let value = LLVMBuildShuffleVector(
                            builder,
                            both,
                            both,
                            LLVMConstVector(mask.as_mut_ptr(), 4),
                            blank,
                        );
                        LLVMReplaceAllUsesWith(old, value);
                    }
                    for x in pending.drain(..) {
                        LLVMInstructionRemoveFromParent(x);
                        LLVMInsertIntoBuilder(builder, x);
                    }
                    LLVMInstructionEraseFromParent(first);
                    LLVMInstructionEraseFromParent(i);
                    first = ptr::null_mut();
                } else if call || dependent {
                    first = if mma { i } else { ptr::null_mut() };
                    pending.clear();
                }
                i = next;
            }
        }
    }
    let mut groups = Vec::new();
    for parent in &full {
        let mut bb = LLVMGetFirstBasicBlock(*parent);
        while !bb.is_null() {
            let mut i = LLVMGetFirstInstruction(bb);
            while !i.is_null() {
                let next = LLVMGetNextInstruction(i);
                if !LLVMIsACallInst(i).is_null() {
                    let mut n = 0;
                    let name = LLVMGetValueName2(LLVMGetCalledValue(i), &mut n);
                    if n > 0 {
                        let symbol = std::slice::from_raw_parts(name.cast::<u8>(), n);
                        if symbol.starts_with(b"rcd_pair_f16_") && symbol.ends_with(b"_load") {
                            groups.push((i, symbol[..n - 5].to_vec(), persistent.contains(parent)));
                        }
                    }
                }
                i = next;
            }
            bb = LLVMGetNextBasicBlock(bb);
        }
    }
    for (i, base, tied) in groups {
        combine_load_group(module, builder, i, &base, tied)?;
    }
    LLVMDisposeBuilder(builder);
    if lds.values().any(|&(width, total, done)| {
        done * 2 != total || total == 0 || (width != 0 && (done < 2 * width || done % width != 0))
    }) {
        return Err("incomplete SW128 pair sequence".into());
    }
    if chains.values().any(|(n, block)| *n != 0 || block.is_null()) {
        return Err("incomplete RCD native WMMA lowering".into());
    }
    Ok(())
}

// Hoist only the pure inputs of the next three independent matrix pairs.
// Preserve a single-pair packet when there is a use or side effect in between.
unsafe fn combine_load_group(
    module: LLVMModuleRef,
    builder: llvm_sys::prelude::LLVMBuilderRef,
    first: LLVMValueRef,
    base: &[u8],
    tied: bool,
) -> Result<(), String> {
    let mut name = base.to_vec();
    name.push(0);
    let expected = LLVMGetNamedFunction(module, name.as_ptr().cast());
    let mut args = vec![LLVMGetOperand(first, 5)];
    args.extend((0..5).map(|j| LLVMGetOperand(first, j)));
    let mut calls = vec![first];
    let mut span = Vec::new();
    let mut i = LLVMGetNextInstruction(first);
    while calls.len() < 4 {
        if i.is_null() {
            return Ok(());
        }
        if !LLVMIsACallInst(i).is_null() {
            if LLVMGetCalledValue(i) != expected {
                return Ok(());
            }
            calls.push(i);
            args.extend((0..5).map(|j| LLVMGetOperand(i, j)));
        } else {
            span.push(i);
        }
        i = LLVMGetNextInstruction(i);
    }
    let mut needed = args.clone();
    let mut move_up = Vec::new();
    for &inst in span.iter().rev() {
        if !needed.contains(&inst) {
            continue;
        }
        if LLVMIsACastInst(inst).is_null()
            && LLVMIsAInsertElementInst(inst).is_null()
            && LLVMIsAExtractElementInst(inst).is_null()
            && LLVMIsAShuffleVectorInst(inst).is_null()
            && LLVMIsASelectInst(inst).is_null()
            && LLVMIsABinaryOperator(inst).is_null()
        {
            return Ok(());
        }
        needed.extend((0..LLVMGetNumOperands(inst)).map(|j| LLVMGetOperand(inst, j as u32)));
        move_up.push(inst);
    }
    if calls.iter().any(|v| needed.contains(v)) {
        return Ok(());
    }
    LLVMPositionBuilderBefore(builder, first);
    for inst in move_up.into_iter().rev() {
        LLVMInstructionRemoveFromParent(inst);
        LLVMInsertIntoBuilder(builder, inst);
    }
    let mut tag = base.to_vec();
    tag.extend_from_slice(if tied { b"_tied\0" } else { b"_group\0" });
    let group = LLVMGetNamedFunction(module, tag.as_ptr().cast());
    if group.is_null() {
        return Err("missing SW128 load group".into());
    }
    let blank = c"".as_ptr();
    let packet = LLVMBuildCall2(
        builder,
        LLVMGlobalGetValueType(group),
        group,
        args.as_mut_ptr(),
        21,
        blank,
    );
    let data = LLVMBuildExtractValue(builder, packet, 0, blank);
    let result = LLVMBuildExtractValue(builder, packet, 1, blank);
    let first_value =
        LLVMBuildInsertValue(builder, LLVMGetUndef(LLVMTypeOf(first)), result, 0, blank);
    let first_value = LLVMBuildInsertValue(builder, first_value, data, 1, blank);
    LLVMReplaceAllUsesWith(first, first_value);
    for j in 1..4 {
        let result = LLVMBuildExtractValue(builder, packet, j + 1, blank);
        LLVMReplaceAllUsesWith(calls[j as usize], result);
        LLVMInstructionEraseFromParent(calls[j as usize]);
    }
    LLVMInstructionEraseFromParent(first);
    Ok(())
}
