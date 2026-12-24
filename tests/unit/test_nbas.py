# SPDX-License-Identifier: MPL-2.0
import unittest
from nb_lift import normalize, lower_pointwise


class AdapterTests(unittest.TestCase):
    def test_pointwise_helper(self):
        code = """.entry generatedNativePointwise(
/* BAR.SYNC.DEFER_BLOCKING 0x0;*/
/* CALL.REL.NOINC `(L_2);*/
L_2:
/* FMNMX.FTZ R2, RZ, R3, !PT;*/
/* RET.REL.NODEC R4 0x0;*/"""
        output = lower_pointwise(code)
        self.assertIn("max.ftz.f32 %r2", output)
        self.assertIn("bra RCD_helper_return;", output)
        for unsafe in (code+" SHFL ", code.replace("generatedNativePointwise", "other"),
                       code+"/* RET.REL.NODEC R4 0x0;*/"):
            self.assertEqual(unsafe, lower_pointwise(unsafe))

    def test_ftz_add(self):
        self.assertEqual(normalize("/* @!P1 FADD.FTZ R0, R0, R9;*/"),
                         "@!%p1 add.rn.ftz.f32 %r0, %r0, %r9;")
        with self.assertRaises(ValueError):
            normalize("/* FADD.FTZ R0, R1, UR3;*/")

    def test_counter_width(self):
        self.assertEqual(normalize("mov.b64 %dr0, %clocklo;"), "mov.b64 %dr0, %clock64;")
        self.assertEqual(normalize("mov.u32 %r0, %clocklo;"), "mov.u32 %r0, %clock;")

    def test_extended_predicates(self):
        eq = normalize("/* ISETP.EQ.OR.EX P0, PT, R3, RZ, !P4, P0;*/")
        self.assertIn("setp.eq.and.s32 %cmp, %r3, 0, %p0;", eq)
        self.assertIn("or.pred %p0, %cmp, !%p4;", eq)
        ge = normalize("/* ISETP.GE.OR.EX P1, PT, R10, UR5, !P1, P2;*/")
        self.assertIn("setp.gt.or.s32 %cmp, %r10, %ur5, %cmp;", ge)
        self.assertIn("or.pred %p1, %cmp, !%p1;", ge)
        lut = "/* PLOP3.LUT P0, PT, P0, P1, PT, 0xa8, 0x0;*/"
        self.assertEqual(normalize(lut), "or.pred %p0, %p0, %p1;")
        with self.assertRaisesRegex(ValueError, "PLOP3"):
            normalize(lut.replace("0xa8", "0xa9"))

    def test_boolean_and(self):
        self.assertEqual(normalize('/* PLOP3.LUT P0, PT, P0, P1, PT, 0x80, 0x0;*/'),
                         'and.pred %p0, %p0, %p1;')

    def test_guarded_merge(self):
        result=normalize('@!%p2 lop3.b32 %r1, %r2, 0xff, %r3, 0xc8;')
        self.assertIn('@!%p2 and.b32 %r1, %merged, 0xff;',result)

    def test_pool_unordered_predicate(self):
        self.assertEqual(normalize('/* FSETP.LEU.AND P0, PT, R8, R13, !P0;*/'),
                         'setp.leu.and.f32 %p0, %r8, %r13, !%p0;')

    def test_guarded_shared(self):
        code=normalize('.shared .b8 %s[768];\n@!%p1 ld.shared.u32 %r4, [%r2+4];')
        self.assertIn('add.u32 %sa, %sb, %r2;',code)
        self.assertIn('@!%p1 ld.shared.u32 %r4, [%sa+4];',code)

    def test_resize_floor(self):
        self.assertEqual(normalize('/* @P0 F2I.FLOOR.NTZ R3, R3;*/'),
                         '@%p0 cvt.rmi.s32.f32 %r3, %r3;')

    def test_texture(self):
        self.assertEqual(normalize('.target sm_80, texmode_unified\n'), '.target sm_80\n')
        with self.assertRaises(ValueError):
            normalize('tex.2d.v4.f32.f32 {%r0}, [%t];')

    def test_sync(self):
        for code in ['// MEMBAR.CTA;', '// BSYNC B0;', '/* UNKNOWN;*/',
                     '// BSSY B0, \x60(L_0);\n// SHFL R1;\n// BSYNC B0;\nmov.b32 %r0, %r0;\nL_0:']:
            with self.assertRaises(ValueError):
                normalize(code)

    def test_fp(self):
        self.assertEqual(normalize('/* HFMA2.MMA R7, -RZ, RZ, 2, 0;*/'),
                         'mov.b32 %r7, 0x40000000;')
        self.assertIn('0f3f800000', normalize('/* FFMA R2, R1, R0, 1;*/'))

    def test_lut(self):
        self.assertEqual(normalize('lop3.b32 %r1, %r2, 0x4, 0, 0x3c;'),
                         'xor.b32 %r1, %r2, 0x4;')
    def test_indirect_argument_offset(self):
        code = """// RCD_ARG 0 0x160
// RCD_ARG 1 0x168
.param .align 8 .b8 ARG_0[8],
.param .align 16 .b8 ARG_1[32]
.reg .b64 %dr<2>;
@%up1 sub.s32 %r3, %ur1, 0x160;
@%up1 ld.param.v2.u32 {%ur2, %ur3}, [%r3+360];"""
        result = normalize(code)
        self.assertIn('[ARG_1+0]; st.local.u32 [rcd_params+8]', result)
        self.assertIn('@%up1 ld.local.v2.u32', result)
        with self.assertRaises(ValueError):
            normalize(code.replace('0x168', '0x164'))

    def test_specialization(self):
        from specialize import specialize, NeedBytes
        code = """.param .b8 ARG_0[8]
ld.param.u8 %r0, [ARG_0+4];
setp.eq.u32 %p1, %r0, 6;
@%p1 bra L_1;
/* CALL.ABS.NOINC R2;*/
L_1:
ret;"""
        with self.assertRaises(NeedBytes):
            specialize(code, '')
        with self.assertRaises(ValueError):
            specialize(code, '07')
        self.assertNotIn('CALL', specialize(code, '06'))
        with self.assertRaises(ValueError):
            specialize(code.replace('ret;', 'bra L_1;'), '06')

    def test_negation_and_select(self):
        result = normalize('/* FSEL R2, -R3, 1, !P1;*/')
        self.assertIn('neg.f32', result)
        self.assertIn('selp.f32 %r2, 0f3f800000, %ft0, %p1;', result)

    def test_bit_index(self):
        result = normalize('bfind.u32 %r2, %ur4;')
        self.assertIn('clz.b32', result)
        self.assertIn('sub.s32 %r2, 31, %lz;', result)
    def test_boolean_merge(self):
        ptx=normalize('lop3.b32 %r4, %r5, 0xff, %r6, 0xc8;')
        self.assertIn('or.b32 %merged, %r5, %r6;', ptx)
        self.assertIn('and.b32 %r4, %merged, 0xff;', ptx)
    def test_register_complement(self):
        from types import SimpleNamespace
        from vendor.nbassembler.nbas.ptx import ptx_r
        for modifier, mnemonic in [('~','not'), ('-','neg')]:
            ops=[]
            kernel=SimpleNamespace(reg_count=0,reg_set=set())
            instr=SimpleNamespace(add_ptx=lambda name,args: ops.append(name))
            ptx_r(kernel,{'ra':'R4','raneg':modifier},instr,'ra')
            self.assertEqual(ops,[mnemonic])
    def test_guarded_predicate_complement(self):
        src = ('// @!P1 PLOP3.LUT P0, PT, P2, PT, PT, 0x8, 0x0;\n'
               '@!%p1 and.pred %p0, %p2, 0;')
        self.assertEqual(normalize(src), '@!%p1 not.pred %p0, %p2;')

    def test_absolute_float_selector(self):
        src = ('// FSEL R11, -|R8|, R8, P4;\nabs.s32 %r282, %r8;\n'
               'neg.s32 %r283, %r282;\nselp.f32 %r11, %r283, %r8, %p4;')
        self.assertIn('neg.f32',normalize(src))
        self.assertIn('abs.f32',normalize(src))

    def test_negated_zero_no_borrow(self):
        from types import SimpleNamespace
        from vendor.nbassembler.nbas.ptx import ptx_iadd3
        ops=[]
        kernel=SimpleNamespace(reg_count=0,reg_set=set(),reg64_count=0,
                               upred_regs=set(),pred_regs=set(),pred_reg_count=0)
        instr=SimpleNamespace(add_ptx=lambda name,args: ops.append(name+args))
        ptx_iadd3(kernel,dict(rd='UR4',ra='URZ',rb='UR4',rbneg='-',rc='URZ',pcc1='UP0'),instr)
        self.assertIn('setp.eq.u32 %p8, %r256, 0;',ops)
        self.assertIn('selp.b32 %ux0, 1, %ux0, %p8;',ops)

    def test_unknown_divergence_rejected(self):
        from nb_lift import lower_collectives
        with self.assertRaises(ValueError):
            normalize(lower_collectives('/* BRA.DIV ~URZ, (L_5);*/'))

    def test_guarded_three_way_and(self):
        out=normalize('/* @!P2 PLOP3.LUT P2, PT, P0, P1, P2, 0x80, 0x0;*/')
        self.assertIn('and.pred %pair, %p0, %p1;',out)
        self.assertIn('@!%p2 and.pred %p2, %pair, %p2;',out)

    def test_warp_barrier(self):
        from nb_lift import lower_collectives
        prefix='shfl.sync.down.b32 %r0, %r0, 1, 31, 0xffffffff;\n'
        warp='// WARPSYNC 0xffffffff;\nbar.warp.sync 0xffffffff;'
        block='/* BAR.SYNC.DEFER_BLOCKING 0x0;*/'
        self.assertIn('bar.warp.sync',lower_collectives(prefix+warp))
        self.assertEqual(normalize(lower_collectives(prefix+warp+'\n'+block)).strip(),prefix+'\nbar.sync 0;')

    def test_pack_alias_and_predication(self):
        for mode,fmt in [('', 'f16'),('.BF16','bf16')]:
            result=normalize('/* @!P0 F2FP'+mode+'.PACK_AB R4, R5, R4;*/')
            self.assertIn('cvt.rn.'+fmt+'.f32 %lo, %r4;',result)
            self.assertIn('cvt.rn.'+fmt+'.f32 %hi, %r5;',result)
            self.assertTrue(result.endswith('@!%p0 mov.b32 %r4, {%lo, %hi}; }'))

    def test_half_widening(self):
        self.assertIn('cvt.f32.f16 %r2, %lo;',normalize('/* HADD2.F32 R2, -RZ, R2.H0_H0;*/'))
        with self.assertRaises(ValueError):
            normalize('/* HADD2.F32 R2, R3, R2.H0_H0;*/')

    def test_guarded_high_half(self):
        s=normalize('/* @!P0 HADD2.F32 R7, -RZ, R7.reuse.H1_H1;*/')
        self.assertIn('@!%p0 cvt.f32.f16 %r7, %hi;',s)
        with self.assertRaises(ValueError):
            normalize('/* HADD2.F32 R7, -RZ, R7.H1_H0;*/')

    def test_bf16_negative(self):
        s=normalize('/* F2F.BF16.F32 R7, -R4;*/')
        self.assertIn('neg.f32 %src, %r4;',s)
        self.assertIn('cvt.rn.bf16.f32 %val, %src;',s)
