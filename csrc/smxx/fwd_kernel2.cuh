#pragma once

// TMA_DISABLE_ALL: when defined, disable load/store warps entirely
// and let MMA warps work without pipeline synchronization
// #define TMA_DISABLE_ALL

#include "utils.cuh"

template <int D, int CHUNK = 16>
struct K2Layouts {
    using MMALayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<CHUNK>{}, Int<D>{}),
        LayoutLeft{}
    ));
    using TransposedMMALayout = decltype(tile_to_shape(
        GMMA::Layout_MN_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<D>{}, Int<CHUNK>{}),
        LayoutRight{}
    ));
    using VOLayout = MMALayout;
    using TransposedVOLayout = TransposedMMALayout;
    // Plain row-major [CHUNK, D] layout for the output staging buffer so the
    // store warp can read it with vector LDS and write coalesced STG.
    using OutLayout = decltype(make_layout(make_shape(Int<CHUNK>{}, Int<D>{}), make_stride(Int<D + 8>{}, Int<1>{})));
    static constexpr int kOutStride = D + 8;
    using BetaSmemLayout = Layout<Shape<Int<32>>, Stride<Int<1>>>;
    using StateSmemLayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<D>{}, Int<D>{}),
        LayoutLeft{}
    ));
    using TransposedStateSmemLayout = decltype(tile_to_shape(
        GMMA::Layout_MN_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<D>{}, Int<D>{}),
        LayoutRight{}
    ));
    using GTotalLayout = Layout<Shape<Int<D>>, Stride<Int<1>>>;
    using LMLayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<CHUNK>{}, Int<CHUNK>{}),
        LayoutLeft{}
    ));

    using TMABetaSmemLayout = BetaSmemLayout;  // 1D TMA, no dummy dim
    using TMAVOLayout = decltype(composition(
        VOLayout{}.layout_a(),
        VOLayout{}.offset(),
        prepend(VOLayout{}.layout_b())
    ));
    using TMAStateSmemLayout = decltype(composition(
        StateSmemLayout{}.layout_a(),
        StateSmemLayout{}.offset(),
        prepend(StateSmemLayout{}.layout_b())
    ));
    using TMALMLayout = decltype(composition(
        LMLayout{}.layout_a(),
        LMLayout{}.offset(),
        prepend(LMLayout{}.layout_b())
    ));
    using TMAGTotalSmemLayout = decltype(prepend(GTotalLayout{}));

    // FP32 state layout (K_SW32 atom, same 8x8 atom structure as K_INTER bf16)
    using FP32StateSmemLayout = decltype(tile_to_shape(
        GMMA::Layout_K_SW32_Atom<float>{},
        make_shape(Int<D>{}, Int<D>{}),
        LayoutLeft{}
    ));
    using TransposedFP32StateSmemLayout = decltype(composition(
        FP32StateSmemLayout{},
        make_layout(make_shape(Int<D>{}, Int<D>{}), GenRowMajor{})
    ));
    using TMAFP32StateSmemLayout = decltype(composition(
        FP32StateSmemLayout{}.layout_a(),
        FP32StateSmemLayout{}.offset(),
        prepend(FP32StateSmemLayout{}.layout_b())
    ));
};

template <class Layouts, int InputStages, int OutputStages>
struct SharedStorageK2 {
    using BF16 = cutlass::bfloat16_t;
    using VOLayout = typename Layouts::VOLayout;
    using OutLayout = typename Layouts::OutLayout;
    using BetaSmemLayout = typename Layouts::BetaSmemLayout;
    using StateSmemLayout = typename Layouts::StateSmemLayout;
    using GTotalLayout = typename Layouts::GTotalLayout;
    using LMLayout = typename Layouts::LMLayout;
    using MMALayout = typename Layouts::MMALayout;

    struct InputStorage {
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<VOLayout>> v;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<BetaSmemLayout>> beta;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> k_decayed;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> q_decayed;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> k_restored;
        alignas(128) cute::ArrayEngine<float, cute::cosize_v<GTotalLayout>> g_total;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<LMLayout>> INV;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<LMLayout>> Mqk;
    };

    struct OutputStorage {
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<typename Layouts::OutLayout>> out;
    };

    // Anonymous union: pipeline buffers share space with the state IO buffers.
    // State load/store happens before/after the pipeline loop, so no overlap.
    union {
        struct {
            InputStorage input[InputStages];
            OutputStorage output[OutputStages];
        };
        alignas(128) char state_fp32_buf[cute::cosize_v<StateSmemLayout> * sizeof(float)];
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<StateSmemLayout>> state_acc;
    };

    typename cutlass::PipelineTmaAsync<InputStages>::SharedStorage load_pipeline;
    alignas(16) cutlass::arch::ClusterTransactionBarrier state_acc_tma_barrier;
};

// ==================== Kernel 2: Recurrence ====================
template <
    class TmaLoadV,
    class TmaLoadBeta,
    class TmaLoadWsKD, class TmaLoadWsQD, class TmaLoadWsKR,
    class TmaLoadWsGT, class TmaLoadWsINV, class TmaLoadWsMqk,
    class TmaLoadState,
    class TmaStoreState,
    int CHUNK,
    int D,
    int InputStages,
    int OutputStages,
    int NumThreads,
    bool HasStateIn = true,
    bool HasStateOut = true,
    bool StateFP32 = false,
    bool IsVarlen = true
>
__global__ void __launch_bounds__(NumThreads) _flash_kda_fwd_recurrence(
    CUTE_GRID_CONSTANT TmaLoadV const tma_load_v,
    CUTE_GRID_CONSTANT TmaLoadBeta const tma_load_beta,
    CUTE_GRID_CONSTANT TmaLoadWsKD const tma_load_ws_kd,
    CUTE_GRID_CONSTANT TmaLoadWsQD const tma_load_ws_qd,
    CUTE_GRID_CONSTANT TmaLoadWsKR const tma_load_ws_kr,
    CUTE_GRID_CONSTANT TmaLoadWsGT const tma_load_ws_gt,
    CUTE_GRID_CONSTANT TmaLoadWsINV const tma_load_ws_inv,
    CUTE_GRID_CONSTANT TmaLoadWsMqk const tma_load_ws_mqk,
    CUTE_GRID_CONSTANT TmaLoadState const tma_load_initial_state,
    CUTE_GRID_CONSTANT TmaStoreState const tma_store_final_state,
    cutlass::bfloat16_t* out_raw_ptr,
    void* final_state_raw_ptr,
    int T_total,
    int H,
    int N,
    int64_t const* cu_seqlens,
    int total_tiles
) {
    using BF16 = cutlass::bfloat16_t;
    using FP16 = cutlass::half_t;
    using Layouts = K2Layouts<D, CHUNK>;
    using MMALayout = typename Layouts::MMALayout;
    using TransposedMMALayout = typename Layouts::TransposedMMALayout;
    using VOLayout = typename Layouts::VOLayout;
    using TransposedVOLayout = typename Layouts::TransposedVOLayout;
    using OutLayout = typename Layouts::OutLayout;
    using BetaSmemLayout = typename Layouts::BetaSmemLayout;
    using StateSmemLayout = typename Layouts::StateSmemLayout;
    using TransposedStateSmemLayout = typename Layouts::TransposedStateSmemLayout;
    using GTotalLayout = typename Layouts::GTotalLayout;
    using LMLayout = typename Layouts::LMLayout;
    using TMAVOLayout = typename Layouts::TMAVOLayout;
    using TMABetaSmemLayout = typename Layouts::TMABetaSmemLayout;
    using TMAStateSmemLayout = typename Layouts::TMAStateSmemLayout;
    using TMALMLayout = typename Layouts::TMALMLayout;
    using TMAGTotalSmemLayout = typename Layouts::TMAGTotalSmemLayout;
    constexpr int kWarpSize = 32;
    constexpr int kComputeThreads = NumThreads - kWarpSize;
    constexpr int kComputeWarps = kComputeThreads / kWarpSize;
    constexpr int kVSplits = (D / 16) / kComputeWarps;
    static_assert(kVSplits * kComputeWarps == D / 16, "invalid V split");

    // Transaction bytes: v + beta + k_decayed + q_decayed + k_restored + g_total + INV + Mqk
    constexpr uint32_t kTmaTransactionBytes =
#ifndef TMA_DISABLE_ALL
        uint32_t(cute::cosize_v<VOLayout>) * uint32_t(sizeof(BF16)) +
        uint32_t(32) * uint32_t(sizeof(BF16)) +  // beta (bf16, sigmoid fused)
        uint32_t(cute::cosize_v<MMALayout>) * uint32_t(sizeof(BF16)) * 3 +  // k_decayed, q_decayed, k_restored
        uint32_t(cute::cosize_v<GTotalLayout>) * uint32_t(sizeof(float)) +    // g_total
        uint32_t(cute::cosize_v<LMLayout>) * uint32_t(sizeof(BF16)) * 2 +    // INV, Mqk
#endif
        0u;

    // --- shared memory
    extern __shared__ __align__(128) unsigned char shared_mem[];
    using SharedStorageT = SharedStorageK2<Layouts, InputStages, OutputStages>;
    SharedStorageT& shared_storage = *reinterpret_cast<SharedStorageT*>(shared_mem);

    // --- warp specialization
    int warp_id = threadIdx.x / kWarpSize;
    WarpRole warp_role = WarpRole::NonParticipant;
    if (warp_id < kComputeThreads / kWarpSize) {
        warp_role = WarpRole::MMA;
    } else if (warp_id < kComputeThreads / kWarpSize + 1) {
        warp_role = WarpRole::LOAD_QKG;
    }

#ifndef TMA_DISABLE_ALL
    using LoadPipelineState = cutlass::PipelineState<InputStages>;
    using LoadPipeline = cutlass::PipelineTmaAsync<InputStages>;
    LoadPipeline load_pipeline = make_load_pipeline<InputStages>(
        shared_storage.load_pipeline,
        kTmaTransactionBytes,
        warp_role, 1, kComputeThreads / kWarpSize
    );
#endif

    // --- per-block sequence info
    int seq_idx  = blockIdx.x / kVSplits;
    int split_idx = blockIdx.x % kVSplits;
    int head_idx = blockIdx.y;
    int64_t bos, eos;
    int tile_base;

    if constexpr (IsVarlen) {
        bos = cu_seqlens[seq_idx];
        eos = cu_seqlens[seq_idx + 1];
        // Compute tile_base via linear scan (no host-precomputed table)
        tile_base = 0;
        for (int i = 0; i < seq_idx; i++) {
            tile_base += (int(cu_seqlens[i + 1] - cu_seqlens[i]) + CHUNK - 1) / CHUNK;
        }
    } else {
        if (N == 1) {
            bos = 0;
            eos = T_total;
            tile_base = 0;
        } else {
            int T_seq = T_total / N;
            bos = seq_idx * T_seq;
            eos = bos + T_seq;
            tile_base = seq_idx * ((T_seq + CHUNK - 1) / CHUNK);
        }
    }
    int seq_len  = int(eos - bos);
    int t_tiles  = (seq_len + CHUNK - 1) / CHUNK;
    bool lane_predicate = cute::elect_one_sync();

    // --- Load initial state
#ifndef TMA_DISABLE_ALL
    if constexpr (HasStateIn) {
        using TMAFP32StateSmemLayout = typename Layouts::TMAFP32StateSmemLayout;
        if (warp_role == WarpRole::LOAD_QKG && lane_predicate) {
            using BarrierType = cutlass::arch::ClusterTransactionBarrier::ValueType;
            constexpr uint32_t kStateTransactionBytes =
                cute::cosize_v<StateSmemLayout> * (StateFP32 ? sizeof(float) : sizeof(BF16));

            shared_storage.state_acc_tma_barrier.init(1);
            cutlass::arch::fence_barrier_init();  // generic init -> visible to async proxy (TMA complete-tx)
            shared_storage.state_acc_tma_barrier.arrive_and_expect_tx(kStateTransactionBytes);

            Tensor g_init = tma_load_initial_state.get_tma_tensor(make_shape(N * H, D, D));
            auto init_off = g_init.layout()(seq_idx * H + head_idx, 0, 0);
            Tensor g_init_tile = make_tensor(g_init.data() + init_off,
                make_layout(make_shape(Int<1>{}, Int<D>{}, Int<D>{}), stride(g_init.layout())));

            auto cta_tma_load_state = tma_load_initial_state.get_slice(Int<0>{});
            if constexpr (StateFP32) {
                Tensor s_fp32 = make_tensor(
                    make_smem_ptr(reinterpret_cast<float*>(shared_storage.state_fp32_buf)),
                    TMAFP32StateSmemLayout{});
                cute::copy(
                    tma_load_initial_state.with(reinterpret_cast<BarrierType&>(shared_storage.state_acc_tma_barrier)),
                    cta_tma_load_state.partition_S(g_init_tile),
                    cta_tma_load_state.partition_D(s_fp32)
                );
            } else {
                Tensor s_state = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()), TMAStateSmemLayout{});
                cute::copy(
                    tma_load_initial_state.with(reinterpret_cast<BarrierType&>(shared_storage.state_acc_tma_barrier)),
                    cta_tma_load_state.partition_S(g_init_tile),
                    cta_tma_load_state.partition_D(s_state)
                );
            }
        }
        __syncthreads();
        shared_storage.state_acc_tma_barrier.wait(0);
        cutlass::arch::fence_view_async_shared();
    }
#endif

    auto mma = make_tiled_mma(
        MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>{},
        Layout<Shape<_1,_1>>{},
        Tile<_16,_16,_16>{}
    );
    ThrMMA thr_mma = mma.get_slice(threadIdx.x % kWarpSize);
    using AccFragT = decltype(partition_fragment_C(mma, make_shape(_16{}, _16{})));
    using SFragT = decltype(make_fragment_like<BF16>(partition_fragment_C(mma, make_shape(_16{}, _16{}))));


    // [key block] per warp; each of the 8 compute warps owns one 16-column
    // value block. Carry stays in fp32 registers; the bf16 view for the next
    // chunk's GEMM is produced in-register with MOVM_T.
    AccFragT state_regs[D / 16];
#ifndef TMA_DISABLE_ALL
    __syncthreads();
    if (threadIdx.x < kComputeThreads) {
        if constexpr (HasStateIn) {
            // State IO is [value, key]; the update MMA's C operand is [key, value].
            auto initial_T = [&] {
                if constexpr (StateFP32)
                    return make_tensor(make_smem_ptr(reinterpret_cast<float*>(shared_storage.state_fp32_buf)),
                        typename Layouts::TransposedFP32StateSmemLayout{});
                else
                    return make_tensor(make_smem_ptr(shared_storage.state_acc.begin()), TransposedStateSmemLayout{});
            }();
            #pragma unroll
            for (int m = 0; m < D / 16; ++m) {
                int vblock = split_idx * kComputeWarps + warp_id;
                auto block = local_tile(initial_T, make_shape(_16{}, _16{}), make_coord(m, vblock));
                cute::transform(thr_mma.partition_C(block), state_regs[m],
                    [] __device__ (auto x) { return float(x); });
            }
        } else {
            #pragma unroll
            for (int m = 0; m < D / 16; ++m) clear(state_regs[m]);
        }
    }
    __syncthreads();  // all initial-state reads finish before pipeline reuse

    // --- LOAD warp: issue TMA loads for v, beta, and workspace intermediates
    if (warp_role == WarpRole::LOAD_QKG && lane_predicate) {
        Tensor g_v = tma_load_v.get_tma_tensor(make_shape(H, T_total, D));
        Tensor g_beta = tma_load_beta.get_tma_tensor(make_shape(H * T_total));

        auto g_ws_kd = tma_load_ws_kd.get_tma_tensor(make_shape(H * total_tiles, CHUNK, D));
        auto g_ws_qd = tma_load_ws_qd.get_tma_tensor(make_shape(H * total_tiles, CHUNK, D));
        auto g_ws_kr = tma_load_ws_kr.get_tma_tensor(make_shape(H * total_tiles, CHUNK, D));
        auto g_ws_gt = tma_load_ws_gt.get_tma_tensor(make_shape(H * total_tiles, D));
        auto g_ws_inv = tma_load_ws_inv.get_tma_tensor(make_shape(H * total_tiles, CHUNK, CHUNK));
        auto g_ws_mqk = tma_load_ws_mqk.get_tma_tensor(make_shape(H * total_tiles, CHUNK, CHUNK));

        LoadPipelineState load_write = cutlass::make_producer_start_state<LoadPipeline>();
        auto cta_tma_load_v = tma_load_v.get_slice(Int<0>{});
        auto cta_tma_load_beta = tma_load_beta.get_slice(Int<0>{});
        auto cta_ws_kd = tma_load_ws_kd.get_slice(Int<0>{});
        auto cta_ws_qd = tma_load_ws_qd.get_slice(Int<0>{});
        auto cta_ws_kr = tma_load_ws_kr.get_slice(Int<0>{});
        auto cta_ws_gt = tma_load_ws_gt.get_slice(Int<0>{});
        auto cta_ws_inv = tma_load_ws_inv.get_slice(Int<0>{});
        auto cta_ws_mqk = tma_load_ws_mqk.get_slice(Int<0>{});

        for (int t = 0; t < t_tiles; ++t) {
            load_pipeline.producer_acquire(load_write);
            using LoadBarrierType = typename LoadPipeline::ProducerBarrierType;
            LoadBarrierType* tma_barrier = load_pipeline.producer_get_barrier(load_write);
            int stage = load_write.index();
            int ws_idx = head_idx * total_tiles + tile_base + t;

            auto v_off = g_v.layout()(head_idx, int(bos) + t * CHUNK, 0);
            Tensor g_v_tile = make_tensor(g_v.data() + v_off,
                make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{}), stride(g_v.layout())));
            Tensor s_v_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].v.begin()), TMAVOLayout{});
            cute::copy(tma_load_v.with(*tma_barrier),
                cta_tma_load_v.partition_S(g_v_tile), cta_tma_load_v.partition_D(s_v_tile));

            int beta_linear = head_idx * T_total + (int(bos) + t * CHUNK);
            int beta_aligned = beta_linear & ~7;
            auto beta_off = g_beta.layout()(beta_aligned);
            Tensor g_beta_tile = make_tensor(g_beta.data() + beta_off, BetaSmemLayout{});
            Tensor s_beta_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].beta.begin()), TMABetaSmemLayout{});
            cute::copy(tma_load_beta.with(*tma_barrier),
                cta_tma_load_beta.partition_S(g_beta_tile), cta_tma_load_beta.partition_D(s_beta_tile));

            {
                auto off = g_ws_kd.layout()(ws_idx, 0, 0);
                Tensor g_tile = make_tensor(g_ws_kd.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{}), stride(g_ws_kd.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].k_decayed.begin()), TMAVOLayout{});
                cute::copy(tma_load_ws_kd.with(*tma_barrier), cta_ws_kd.partition_S(g_tile), cta_ws_kd.partition_D(s_tile));
            }
            {
                auto off = g_ws_qd.layout()(ws_idx, 0, 0);
                Tensor g_tile = make_tensor(g_ws_qd.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{}), stride(g_ws_qd.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].q_decayed.begin()), TMAVOLayout{});
                cute::copy(tma_load_ws_qd.with(*tma_barrier), cta_ws_qd.partition_S(g_tile), cta_ws_qd.partition_D(s_tile));
            }
            {
                auto off = g_ws_kr.layout()(ws_idx, 0, 0);
                Tensor g_tile = make_tensor(g_ws_kr.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{}), stride(g_ws_kr.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].k_restored.begin()), TMAVOLayout{});
                cute::copy(tma_load_ws_kr.with(*tma_barrier), cta_ws_kr.partition_S(g_tile), cta_ws_kr.partition_D(s_tile));
            }
            {
                auto off = g_ws_gt.layout()(ws_idx, 0);
                Tensor g_tile = make_tensor(g_ws_gt.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<D>{}), stride(g_ws_gt.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].g_total.begin()), TMAGTotalSmemLayout{});
                cute::copy(tma_load_ws_gt.with(*tma_barrier), cta_ws_gt.partition_S(g_tile), cta_ws_gt.partition_D(s_tile));
            }
            {
                auto off = g_ws_inv.layout()(ws_idx, 0, 0);
                Tensor g_tile = make_tensor(g_ws_inv.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<CHUNK>{}), stride(g_ws_inv.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].INV.begin()), TMALMLayout{});
                cute::copy(tma_load_ws_inv.with(*tma_barrier), cta_ws_inv.partition_S(g_tile), cta_ws_inv.partition_D(s_tile));
            }
            {
                auto off = g_ws_mqk.layout()(ws_idx, 0, 0);
                Tensor g_tile = make_tensor(g_ws_mqk.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<CHUNK>{}), stride(g_ws_mqk.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].Mqk.begin()), TMALMLayout{});
                cute::copy(tma_load_ws_mqk.with(*tma_barrier), cta_ws_mqk.partition_S(g_tile), cta_ws_mqk.partition_D(s_tile));
            }
            ++load_write;
        }
        load_pipeline.producer_tail(load_write);
    }
#endif

    // --- MMA warps
    if (warp_role == WarpRole::MMA) {
#ifndef TMA_DISABLE_ALL
        LoadPipelineState load_read;
#endif
        int compute_tid = threadIdx.x;

        for (int t = 0; t < t_tiles; ++t) {
#ifndef TMA_DISABLE_ALL
            load_pipeline.consumer_wait(load_read);
            int load_stage = load_read.index();
#else
            constexpr int load_stage = 0;
#endif

            int actual_len = min(CHUNK, seq_len - t * CHUNK);
            Tensor v_tile = make_tensor(make_smem_ptr(shared_storage.input[load_stage].v.begin()), VOLayout{});
            Tensor beta_tile = make_tensor(make_smem_ptr(shared_storage.input[load_stage].beta.begin()), BetaSmemLayout{});
            int beta_smem_offset = (head_idx * T_total + int(bos) + t * CHUNK) & 7;
            Tensor out_tile = make_tensor(make_smem_ptr(shared_storage.output[0].out.begin()), OutLayout{});

            Tensor k_decayed = make_tensor(make_smem_ptr(shared_storage.input[load_stage].k_decayed.begin()), MMALayout{});
            Tensor q_decayed = make_tensor(make_smem_ptr(shared_storage.input[load_stage].q_decayed.begin()), MMALayout{});
            Tensor k_restored = make_tensor(make_smem_ptr(shared_storage.input[load_stage].k_restored.begin()), MMALayout{});
            Tensor INV = make_tensor(make_smem_ptr(shared_storage.input[load_stage].INV.begin()), LMLayout{});
            Tensor Mqk = make_tensor(make_smem_ptr(shared_storage.input[load_stage].Mqk.begin()), LMLayout{});
            const int gid_early = ((compute_tid % 32) / 4) % 8;
            float beta0 = sigmoid_approx_f32(float(beta_tile(beta_smem_offset + gid_early)));
            float beta1 = sigmoid_approx_f32(float(beta_tile(beta_smem_offset + gid_early + 8)));

            // Fused MMA: v_sub, v_beta, U=INV@v, out=q@s, out+=Mqk@U, state update
            // Each warp handles ONE 16x16 value block (N=128 / 8 warps = 16).
            // State stays in fp32 registers; U and the state B operand stay in
            // registers via SM75_U32x1_MOVM_T (no smem round-trip).
            {
            Tensor k_restored_t = make_tensor(make_smem_ptr(shared_storage.input[load_stage].k_restored.begin()), TransposedMMALayout{});

            const int warp_id = compute_tid / 32;
            const int vblock = split_idx * kComputeWarps + warp_id;
            const int lane_id = compute_tid % 32;
            const int group_id = (lane_id / 4) % 8;

            // A copy: K_INTER -> LDSM_N (for k_decayed, q_decayed, INV, Mqk)
            auto smem_tiled_copy_A = make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, BF16>{}, mma);
            auto smem_thr_copy_A   = smem_tiled_copy_A.get_thread_slice(lane_id);

            // A copy: MN_INTER -> LDSM_T (for k_restored_t in Phase 6)
            auto smem_tiled_copy_A_T = make_tiled_copy_A(Copy_Atom<SM75_U16x8_LDSM_T, BF16>{}, mma);
            auto smem_thr_copy_A_T   = smem_tiled_copy_A_T.get_thread_slice(lane_id);

            // C load/store
            auto smem_tiled_load_C  = make_tiled_copy_C(Copy_Atom<SM75_U32x4_LDSM_N, BF16>{}, mma);
            auto smem_thr_load_C    = smem_tiled_load_C.get_slice(lane_id);
            auto smem_tiled_store_C = make_tiled_copy_C(Copy_Atom<SM90_U32x4_STSM_N, BF16>{}, mma);
            auto smem_thr_store_C   = smem_tiled_store_C.get_slice(lane_id);

            Tensor A_ref = local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0));
            Tensor B_ref = local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0));
            Tensor C_ref = local_tile(v_tile, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0));

            auto tCrC_ref = thr_mma.partition_C(C_ref);

            using AFragT = decltype(thr_mma.partition_fragment_A(A_ref));
            using BFragT = decltype(thr_mma.partition_fragment_B(B_ref));

            // Double-buffered A fragments: LDSM writes the next k-block directly
            // into the alternate fragment (no register-copy transform step).
            AFragT A_k[2], A_q[2];
            auto A_k0_view = smem_thr_copy_A.retile_D(A_k[0]);
            auto A_k1_view = smem_thr_copy_A.retile_D(A_k[1]);
            auto A_q0_view = smem_thr_copy_A.retile_D(A_q[0]);
            auto A_q1_view = smem_thr_copy_A.retile_D(A_q[1]);
            AFragT tCrA_inv = thr_mma.partition_fragment_A(A_ref);
            auto tCrA_inv_view = smem_thr_copy_A.retile_D(tCrA_inv);
            AFragT tCrA_mqk = thr_mma.partition_fragment_A(A_ref);
            auto tCrA_mqk_view = smem_thr_copy_A.retile_D(tCrA_mqk);

            AFragT ring_A_kr[3];
            auto kr_v0 = smem_thr_copy_A_T.retile_D(ring_A_kr[0]);
            auto kr_v1 = smem_thr_copy_A_T.retile_D(ring_A_kr[1]);
            auto kr_v2 = smem_thr_copy_A_T.retile_D(ring_A_kr[2]);
            {
                Tensor kr0 = local_tile(k_restored_t, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0));
                copy(smem_tiled_copy_A_T, smem_thr_copy_A_T.partition_S(kr0), kr_v0);
                Tensor kr1 = local_tile(k_restored_t, make_shape(Int<16>{}, Int<16>{}), make_coord(1, 0));
                copy(smem_tiled_copy_A_T, smem_thr_copy_A_T.partition_S(kr1), kr_v1);
            }

            constexpr int K_BLOCKS = decltype(cute::size<1>(k_decayed))::value / 16;
            constexpr int S_M_BLOCKS = decltype(cute::size<0>(k_restored_t))::value / 16;

            AccFragT u_acc, out_acc;
            u_acc = thr_mma.make_fragment_C(tCrC_ref); clear(u_acc);
            out_acc = thr_mma.make_fragment_C(tCrC_ref); clear(out_acc);

            // ======== Phase 1: Dual GEMM k@s and q@s (k-loop, 1 block per warp) ========
            copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0))), A_k0_view);
            copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                local_tile(q_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0))), A_q0_view);

            #pragma unroll
            for (int k = 0; k < K_BLOCKS; ++k) {
                const int cur = k & 1;
                const int nxt = cur ^ 1;

                if (k + 1 < K_BLOCKS) {
                    if (nxt == 0) {
                        copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                            local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, k + 1))), A_k0_view);
                        copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                            local_tile(q_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, k + 1))), A_q0_view);
                    } else {
                        copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                            local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, k + 1))), A_k1_view);
                        copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                            local_tile(q_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, k + 1))), A_q1_view);
                    }
                }

                // State C fragment [K_block, V_block] -> BF16 -> transpose to B
                // operand B_logical[V, K] = state[V, K] in registers.
                uint32_t st_b[4];
                {
                    SFragT st_bf16;
                    cute::transform(state_regs[k], st_bf16,
                        [] __device__ (float x) { return BF16(x); });
                    uint32_t* st_c = reinterpret_cast<uint32_t*>(&st_bf16(0));
                    SM75_U32x1_MOVM_T::copy(st_c[0], st_b[0]);
                    SM75_U32x1_MOVM_T::copy(st_c[1], st_b[1]);
                    SM75_U32x1_MOVM_T::copy(st_c[2], st_b[2]);
                    SM75_U32x1_MOVM_T::copy(st_c[3], st_b[3]);
                }
                BFragT b_state = thr_mma.partition_fragment_B(B_ref);
                {
                    uint32_t* b_dst = reinterpret_cast<uint32_t*>(&b_state(0));
                    b_dst[0] = st_b[0]; b_dst[1] = st_b[1];
                    b_dst[2] = st_b[2]; b_dst[3] = st_b[3];
                }

                if (cur == 0) {
                    gemm(thr_mma, A_k[0](_,_,Int<0>{}), b_state(_,_,Int<0>{}), u_acc);
                    gemm(thr_mma, A_q[0](_,_,Int<0>{}), b_state(_,_,Int<0>{}), out_acc);
                } else {
                    gemm(thr_mma, A_k[1](_,_,Int<0>{}), b_state(_,_,Int<0>{}), u_acc);
                    gemm(thr_mma, A_q[1](_,_,Int<0>{}), b_state(_,_,Int<0>{}), out_acc);
                }
            }

            // ======== Phase 2: Keep FP32 output, load v/INV/Mqk/beta ========
            SFragT out_bf16;

            SFragT v_bf16;
            {
                Tensor v_block = local_tile(v_tile, make_shape(Int<16>{}, Int<16>{}), make_coord(0, vblock));
                copy(smem_tiled_load_C, smem_thr_load_C.partition_S(v_block), smem_thr_load_C.retile_D(v_bf16));
            }

            copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(INV), tCrA_inv_view);
            copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(Mqk), tCrA_mqk_view);

            // g_total is stored transposed as [c=16][m=8]: two 16 B loads per
            // lane cover all 8 K blocks (broadcast across 4 lanes per group).
            const float* gptr = shared_storage.input[load_stage].g_total.begin();
            float4 ga0 = *reinterpret_cast<float4 const*>(gptr + group_id * 8);
            float4 ga1 = *reinterpret_cast<float4 const*>(gptr + group_id * 8 + 4);
            float4 gb0 = *reinterpret_cast<float4 const*>(gptr + group_id * 8 + 64);
            float4 gb1 = *reinterpret_cast<float4 const*>(gptr + group_id * 8 + 68);
            float g0_all[S_M_BLOCKS] = {ga0.x, ga0.y, ga0.z, ga0.w, ga1.x, ga1.y, ga1.z, ga1.w};
            float g1_all[S_M_BLOCKS] = {gb0.x, gb0.y, gb0.z, gb0.w, gb1.x, gb1.y, gb1.z, gb1.w};


            // ======== Phase 3: u = (v - u) * beta; u = INV @ u ========
            SFragT u_bf16;
            uint32_t u_b_regs[4];

            #pragma unroll
            for (int a = 0; a < 2; ++a) {
                #pragma unroll
                for (int d = 0; d < 2; ++d) {
                    auto c0 = make_coord(make_coord(a, 0), 0, d);
                    auto c1 = make_coord(make_coord(a, 1), 0, d);
                    u_bf16(c0) = BF16((float(v_bf16(c0)) - u_acc(c0)) * beta0);
                    u_bf16(c1) = BF16((float(v_bf16(c1)) - u_acc(c1)) * beta1);
                }
            }
            {
                uint32_t* u_c = reinterpret_cast<uint32_t*>(&u_bf16(0));
                SM75_U32x1_MOVM_T::copy(u_c[0], u_b_regs[0]);
                SM75_U32x1_MOVM_T::copy(u_c[1], u_b_regs[1]);
                SM75_U32x1_MOVM_T::copy(u_c[2], u_b_regs[2]);
                SM75_U32x1_MOVM_T::copy(u_c[3], u_b_regs[3]);
            }
            {
                BFragT tCrB_u_tmp = thr_mma.partition_fragment_B(B_ref);
                uint32_t* b_dst = reinterpret_cast<uint32_t*>(&tCrB_u_tmp(0));
                b_dst[0] = u_b_regs[0]; b_dst[1] = u_b_regs[1];
                b_dst[2] = u_b_regs[2]; b_dst[3] = u_b_regs[3];

                clear(u_acc);
                gemm(thr_mma, tCrA_inv(_,_,Int<0>{}), tCrB_u_tmp(_,_,Int<0>{}), u_acc);
            }
            cute::transform(u_acc, u_bf16, [] __device__ (float x) { return BF16(x); });

            // ======== Phase 4: MOVM_T -> tCrB_u, Mqk@U + add out ========
            BFragT tCrB_u = thr_mma.partition_fragment_B(B_ref);
            {
                uint32_t* u_c = reinterpret_cast<uint32_t*>(&u_bf16(0));
                SM75_U32x1_MOVM_T::copy(u_c[0], u_b_regs[0]);
                SM75_U32x1_MOVM_T::copy(u_c[1], u_b_regs[1]);
                SM75_U32x1_MOVM_T::copy(u_c[2], u_b_regs[2]);
                SM75_U32x1_MOVM_T::copy(u_c[3], u_b_regs[3]);

                uint32_t* b_dst = reinterpret_cast<uint32_t*>(&tCrB_u(0));
                b_dst[0] = u_b_regs[0]; b_dst[1] = u_b_regs[1];
                b_dst[2] = u_b_regs[2]; b_dst[3] = u_b_regs[3];
            }
            gemm(thr_mma, tCrA_mqk(_,_,Int<0>{}), tCrB_u(_,_,Int<0>{}), out_acc);
            cute::transform(out_acc, out_bf16, [] __device__ (float x) { return BF16(x); });

            // ======== Phase 5: Store final out ========
            {
                Tensor out_block = local_tile(out_tile, make_shape(Int<16>{}, Int<16>{}), make_coord(0, vblock));
                copy(smem_tiled_store_C, smem_thr_store_C.retile_S(out_bf16), smem_thr_store_C.partition_D(out_block));
            }
            __syncwarp();
            // Each warp stores its own 16-column slice to global memory
            // (2 lanes per row x 16 rows = 32 x 16 B stores = 16 full sectors).
            {
                int out_row = lane_id >> 1;
                int out_col8 = vblock * 16 + (lane_id & 1) * 8;
                if (out_row < actual_len) {
                    BF16* stage_ptr = shared_storage.output[0].out.begin();
                    uint4 val = *reinterpret_cast<uint4 const*>(stage_ptr + out_row * (D + 8) + out_col8);
                    int64_t gbase = (bos + t * CHUNK + out_row) * H * D + head_idx * D + out_col8;
                    *reinterpret_cast<uint4*>(out_raw_ptr + gbase) = val;
                }
            }

            // ======== Phase 6: state update ========
            // state[K, V] = state * g_total + k_restored_t[K, 16] @ U[16, V]
            AccFragT u_state[2];
            #pragma unroll
            for (int m = 0; m < S_M_BLOCKS; ++m) {
                const int slot = m % 3;
                const int cur = m & 1;

                clear(u_state[cur]);
                if (slot == 0)
                    gemm(thr_mma, ring_A_kr[0](_,_,Int<0>{}), tCrB_u(_,_,Int<0>{}), u_state[cur]);
                else if (slot == 1)
                    gemm(thr_mma, ring_A_kr[1](_,_,Int<0>{}), tCrB_u(_,_,Int<0>{}), u_state[cur]);
                else
                    gemm(thr_mma, ring_A_kr[2](_,_,Int<0>{}), tCrB_u(_,_,Int<0>{}), u_state[cur]);

                if (m + 2 < S_M_BLOCKS) {
                    Tensor kr_next = local_tile(k_restored_t, make_shape(Int<16>{}, Int<16>{}), make_coord(m + 2, 0));
                    const int nslot = (m + 2) % 3;
                    if (nslot == 0)
                        copy(smem_tiled_copy_A_T, smem_thr_copy_A_T.partition_S(kr_next), kr_v0);
                    else if (nslot == 1)
                        copy(smem_tiled_copy_A_T, smem_thr_copy_A_T.partition_S(kr_next), kr_v1);
                    else
                        copy(smem_tiled_copy_A_T, smem_thr_copy_A_T.partition_S(kr_next), kr_v2);
                }

                if (m > 0) {
                    const int prev = (m - 1) & 1;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float decay = (j / 2 % 2) ? g1_all[m - 1] : g0_all[m - 1];
                        state_regs[m - 1](j) = fmaf(state_regs[m - 1](j), decay, u_state[prev](j));
                    }
                }
            }
            {
                constexpr int m = S_M_BLOCKS - 1;
                const int prev = m & 1;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float decay = (j / 2 % 2) ? g1_all[m] : g0_all[m];
                    state_regs[m](j) = fmaf(state_regs[m](j), decay, u_state[prev](j));
                }
            }
            }
#ifndef TMA_DISABLE_ALL
            __syncwarp();
            if (lane_predicate) load_pipeline.consumer_release(load_read);
            ++load_read;
#endif
        }
    }

#ifndef TMA_DISABLE_ALL
    if constexpr (HasStateOut) {
        // Publish the register state carry to smem and TMA-store it once the
        // pipeline buffers (union'd with the state buffers) are free.
        using TMAFP32StateSmemLayout = typename Layouts::TMAFP32StateSmemLayout;
        __syncthreads();
        if (threadIdx.x < kComputeThreads) {
            const int vblock = split_idx * kComputeWarps + (threadIdx.x / 32);
            if constexpr (StateFP32) {
                auto final_T = make_tensor(make_smem_ptr(reinterpret_cast<float*>(shared_storage.state_fp32_buf)),
                    typename Layouts::TransposedFP32StateSmemLayout{});
                #pragma unroll
                for (int m = 0; m < D / 16; ++m) {
                    auto block = local_tile(final_T, make_shape(_16{}, _16{}), make_coord(m, vblock));
                    cute::copy(state_regs[m], thr_mma.partition_C(block));
                }
            } else {
                auto final_T = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()),
                    TransposedStateSmemLayout{});
                auto smem_tiled_store_C_T = make_tiled_copy_C(Copy_Atom<SM90_U16x8_STSM_T, BF16>{}, mma);
                auto smem_thr_store_C_T = smem_tiled_store_C_T.get_slice(threadIdx.x % 32);
                #pragma unroll
                for (int m = 0; m < D / 16; ++m) {
                    SFragT rounded;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) rounded(j) = BF16(state_regs[m](j));
                    auto block = local_tile(final_T, make_shape(_16{}, _16{}), make_coord(m, vblock));
                    copy(smem_tiled_store_C_T, smem_thr_store_C_T.retile_S(rounded),
                        smem_thr_store_C_T.partition_D(block));
                }
            }
        }
        if constexpr (kVSplits > 1) {
            __syncthreads();
            constexpr int VSlice = D / kVSplits;
            const int v_start = split_idx * VSlice;
            if constexpr (StateFP32) {
                auto final_T = make_tensor(make_smem_ptr(reinterpret_cast<float*>(shared_storage.state_fp32_buf)),
                    typename Layouts::TransposedFP32StateSmemLayout{});
                float* dst = reinterpret_cast<float*>(final_state_raw_ptr)
                    + int64_t(seq_idx * H + head_idx) * (D * D);
                for (int idx = threadIdx.x; idx < VSlice * D; idx += NumThreads) {
                    int vl = idx / D;
                    int kk = idx % D;
                    dst[(v_start + vl) * D + kk] = final_T(kk, v_start + vl);
                }
            } else {
                auto final_T = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()),
                    TransposedStateSmemLayout{});
                BF16* dst = reinterpret_cast<BF16*>(final_state_raw_ptr)
                    + int64_t(seq_idx * H + head_idx) * (D * D);
                for (int idx = threadIdx.x; idx < VSlice * D; idx += NumThreads) {
                    int vl = idx / D;
                    int kk = idx % D;
                    dst[(v_start + vl) * D + kk] = final_T(kk, v_start + vl);
                }
            }
        } else {
        cutlass::arch::fence_view_async_shared();
        __syncthreads();

        if (warp_role == WarpRole::LOAD_QKG && lane_predicate) {
            Tensor g_final = tma_store_final_state.get_tma_tensor(make_shape(N * H, D, D));
            auto state_off = g_final.layout()(seq_idx * H + head_idx, 0, 0);
            Tensor g_final_tile = make_tensor(g_final.data() + state_off,
                make_layout(make_shape(Int<1>{}, Int<D>{}, Int<D>{}), stride(g_final.layout())));
            auto cta_tma_store_state = tma_store_final_state.get_slice(Int<0>{});
            if constexpr (StateFP32) {
                Tensor s_fp32 = make_tensor(
                    make_smem_ptr(reinterpret_cast<float*>(shared_storage.state_fp32_buf)),
                    TMAFP32StateSmemLayout{});
                cute::copy(
                    tma_store_final_state,
                    cta_tma_store_state.partition_S(s_fp32),
                    cta_tma_store_state.partition_D(g_final_tile)
                );
            } else {
                Tensor s_state = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()), TMAStateSmemLayout{});
                cute::copy(
                    tma_store_final_state,
                    cta_tma_store_state.partition_S(s_state),
                    cta_tma_store_state.partition_D(g_final_tile)
                );
            }
            tma_store_arrive();
            tma_store_wait<0>();
        }
        }
    }
    __syncthreads();
#endif
}
