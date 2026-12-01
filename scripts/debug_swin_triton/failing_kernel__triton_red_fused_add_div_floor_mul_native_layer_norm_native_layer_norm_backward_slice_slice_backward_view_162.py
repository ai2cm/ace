
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 16384, 'r0_': 512},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'out_ptr3': '*fp32', 'out_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_div_floor_mul_native_layer_norm_native_layer_norm_backward_slice_slice_backward_view_162', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 14, 'num_store': 4, 'num_reduction': 2, 'backend_hash': 'D1670D28DE244E2E3F72E33F48DF60470534E9DD0E611D9CD47DE4460C472CC9', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 110592, 'r0_': 176947200}}
)
@triton.jit
def triton_red_fused_add_div_floor_mul_native_layer_norm_native_layer_norm_backward_slice_slice_backward_view_162(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr3, out_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 9216
    r0_numel = 320
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x4 = xindex
    x1 = ((xindex // 96) % 48)
    x0 = (xindex % 96)
    x2 = xindex // 4608
    tmp59 = tl.load(in_ptr2 + (x2), xmask, eviction_policy='evict_last')
    _tmp69 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    tmp72 = tl.load(in_ptr4 + (x4), xmask, eviction_policy='evict_last')
    tmp74 = tl.load(in_ptr5 + (x4), xmask, eviction_policy='evict_last')
    _tmp78 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_3 = r0_index
        tmp0 = tl.load(in_ptr0 + (320 + r0_3 + 640*x4), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp66 = tl.load(in_out_ptr0 + (r0_3 + 320*x4), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp71 = tl.load(in_ptr3 + (r0_3 + 320*x4), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = x1
        tmp2 = tl.full([1, 1], 1, tl.int64)
        tmp3 = tmp1 >= tmp2
        tmp4 = (((-1) + x1) % 2)
        tmp5 = tl.full([1, 1], 0, tl.int64)
        tmp6 = tmp4 == tmp5
        tmp7 = tmp3 & tmp6
        tmp8 = tl.broadcast_to(x0, [XBLOCK, R0_BLOCK])
        tmp9 = tl.full([1, 1], 1, tl.int64)
        tmp10 = tmp8 >= tmp9
        tmp11 = tl.broadcast_to((((-1) + x0) % 2), [XBLOCK, R0_BLOCK])
        tmp12 = tl.full([1, 1], 0, tl.int64)
        tmp13 = tmp11 == tmp12
        tmp14 = tmp10 & tmp13
        tmp15 = tmp14 & tmp7
        tmp16 = tl.load(in_ptr1 + (960 + r0_3 + 1280*(triton_helpers.div_floor_integer((-1) + x0,  2)) + 61440*(triton_helpers.div_floor_integer((-1) + x1,  2)) + 1474560*x2), r0_mask & tmp15 & xmask, eviction_policy='evict_last', other=0.0)
        tmp17 = 0.0
        tmp18 = tl.where(tmp14, tmp16, tmp17)
        tmp19 = tl.full(tmp18.shape, 0.0, tmp18.dtype)
        tmp20 = tl.where(tmp7, tmp18, tmp19)
        tmp21 = 0.0
        tmp22 = tl.where(tmp7, tmp20, tmp21)
        tmp23 = tmp0 + tmp22
        tmp24 = ((((x4 // 96) % 48)) % 2)
        tmp25 = tmp24 == tmp5
        tmp26 = tl.broadcast_to(x0, [XBLOCK, R0_BLOCK])
        tmp27 = tl.full([1, 1], 1, tl.int64)
        tmp28 = tmp26 >= tmp27
        tmp29 = tl.broadcast_to((((-1) + x0) % 2), [XBLOCK, R0_BLOCK])
        tmp30 = tl.full([1, 1], 0, tl.int64)
        tmp31 = tmp29 == tmp30
        tmp32 = tmp28 & tmp31
        tmp33 = tmp32 & tmp25
        tmp34 = tl.load(in_ptr1 + (640 + r0_3 + 1280*(triton_helpers.div_floor_integer((-1) + x0,  2)) + 61440*(x1 // 2) + 1474560*x2), r0_mask & tmp33 & xmask, eviction_policy='evict_last', other=0.0)
        tmp35 = 0.0
        tmp36 = tl.where(tmp32, tmp34, tmp35)
        tmp37 = tl.full(tmp36.shape, 0.0, tmp36.dtype)
        tmp38 = tl.where(tmp25, tmp36, tmp37)
        tmp39 = tl.where(tmp25, tmp38, tmp21)
        tmp40 = tmp23 + tmp39
        tmp41 = tl.broadcast_to((x4 % 2), [XBLOCK, R0_BLOCK])
        tmp42 = tmp41 == tmp12
        tmp43 = tmp42 & tmp7
        tmp44 = tl.load(in_ptr1 + (320 + r0_3 + 1280*(x0 // 2) + 61440*(triton_helpers.div_floor_integer((-1) + x1,  2)) + 1474560*x2), r0_mask & tmp43 & xmask, eviction_policy='evict_last', other=0.0)
        tmp45 = tl.where(tmp42, tmp44, tmp17)
        tmp46 = tl.full(tmp45.shape, 0.0, tmp45.dtype)
        tmp47 = tl.where(tmp7, tmp45, tmp46)
        tmp48 = tl.where(tmp7, tmp47, tmp21)
        tmp49 = tmp40 + tmp48
        tmp50 = tl.broadcast_to((x4 % 2), [XBLOCK, R0_BLOCK])
        tmp51 = tmp50 == tmp30
        tmp52 = tmp51 & tmp25
        tmp53 = tl.load(in_ptr1 + (r0_3 + 1280*(x0 // 2) + 61440*(x1 // 2) + 1474560*x2), r0_mask & tmp52 & xmask, eviction_policy='evict_last', other=0.0)
        tmp54 = tl.where(tmp51, tmp53, tmp35)
        tmp55 = tl.full(tmp54.shape, 0.0, tmp54.dtype)
        tmp56 = tl.where(tmp25, tmp54, tmp55)
        tmp57 = tl.where(tmp25, tmp56, tmp21)
        tmp58 = tmp49 + tmp57
        tmp60 = 0.9857142856344581
        tmp61 = tmp59 + tmp60
        tmp62 = libdevice.floor(tmp61)
        tmp63 = tmp58 * tmp62
        tmp64 = 1.0144927537053468
        tmp65 = tmp63 * tmp64
        tmp67 = tmp65 * tmp66
        tmp68 = tl.broadcast_to(tmp67, [XBLOCK, R0_BLOCK])
        tmp70 = _tmp69 + tmp68
        _tmp69 = tl.where(r0_mask & xmask, tmp70, _tmp69)
        tmp73 = tmp71 - tmp72
        tmp75 = tmp73 * tmp74
        tmp76 = tmp67 * tmp75
        tmp77 = tl.broadcast_to(tmp76, [XBLOCK, R0_BLOCK])
        tmp79 = _tmp78 + tmp77
        _tmp78 = tl.where(r0_mask & xmask, tmp79, _tmp78)
        tmp80 = tmp65 * tmp75
        tl.store(out_ptr0 + (r0_3 + 320*x4), tmp49, r0_mask & xmask)
        tl.store(out_ptr3 + (r0_3 + 320*x4), tmp80, r0_mask & xmask)
    tmp69 = tl.sum(_tmp69, 1)[:, None]
    tmp78 = tl.sum(_tmp78, 1)[:, None]
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_3 = r0_index
        tmp81 = tl.load(out_ptr0 + (r0_3 + 320*x4), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp103 = tl.load(in_out_ptr0 + (r0_3 + 320*x4), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp108 = tl.load(in_ptr3 + (r0_3 + 320*x4), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp82 = ((((x4 // 96) % 48)) % 2)
        tmp83 = tl.full([1, 1], 0, tl.int64)
        tmp84 = tmp82 == tmp83
        tmp85 = tl.broadcast_to((x4 % 2), [XBLOCK, R0_BLOCK])
        tmp86 = tl.full([1, 1], 0, tl.int64)
        tmp87 = tmp85 == tmp86
        tmp88 = tmp87 & tmp84
        tmp89 = tl.load(in_ptr1 + (r0_3 + 1280*(x0 // 2) + 61440*(x1 // 2) + 1474560*x2), r0_mask & tmp88 & xmask, eviction_policy='evict_first', other=0.0)
        tmp90 = 0.0
        tmp91 = tl.where(tmp87, tmp89, tmp90)
        tmp92 = tl.full(tmp91.shape, 0.0, tmp91.dtype)
        tmp93 = tl.where(tmp84, tmp91, tmp92)
        tmp94 = 0.0
        tmp95 = tl.where(tmp84, tmp93, tmp94)
        tmp96 = tmp81 + tmp95
        tmp97 = 0.9857142856344581
        tmp98 = tmp59 + tmp97
        tmp99 = libdevice.floor(tmp98)
        tmp100 = tmp96 * tmp99
        tmp101 = 1.0144927537053468
        tmp102 = tmp100 * tmp101
        tmp104 = tmp102 * tmp103
        tmp105 = 320.0
        tmp106 = tmp104 * tmp105
        tmp107 = tmp106 - tmp69
        tmp109 = tmp108 - tmp72
        tmp110 = tmp109 * tmp74
        tmp111 = tmp110 * tmp78
        tmp112 = tmp107 - tmp111
        tmp113 = 0.003125
        tmp114 = tmp74 * tmp113
        tmp115 = tmp114 * tmp112
        tl.store(out_ptr4 + (r0_3 + 320*x4), tmp102, r0_mask & xmask)
        tl.store(in_out_ptr0 + (r0_3 + 320*x4), tmp115, r0_mask & xmask)
