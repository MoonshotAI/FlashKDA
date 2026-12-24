#pragma once

#include "utils.cuh"

template <int D, int CHUNK = 16>
struct K1Layouts {
    using QKLayout = decltype(make_layout(make_shape(Int<CHUNK>{}, Int<D>{}), LayoutRight{}));
    using GLayout = decltype(make_layout(make_shape(Int<CHUNK>{}, Int<D>{}), LayoutRight{}));
    using MMALayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<CHUNK>{}, Int<D>{}),
        LayoutLeft{}
    ));
    using BetaSmemLayout = Layout<Shape<Int<32>>, Stride<Int<1>>>;
    using GTotalLayout = Layout<Shape<Int<D>>, Stride<Int<1>>>;
    using LMLayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<CHUNK>{}, Int<CHUNK>{}),
        LayoutLeft{}
    ));
    using LF32Layout = decltype(make_layout(make_shape(Int<CHUNK>{}, Int<CHUNK>{}), LayoutRight{}));
    using TransposedLMLayout = decltype(tile_to_shape(
        GMMA::Layout_MN_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<CHUNK>{}, Int<CHUNK>{}),
        LayoutRight{}
    ));

    using TMABetaSmemLayout = BetaSmemLayout;  // 1D TMA, no dummy dim
    using TMAQKLayout = decltype(prepend(QKLayout{}));
    using TMAVOLayout = decltype(composition(
        MMALayout{}.layout_a(),
        MMALayout{}.offset(),
        prepend(MMALayout{}.layout_b())
    ));
    using TMAGLayout = decltype(prepend(GLayout{}));
    using TMALMLayout = decltype(composition(
        LMLayout{}.layout_a(),
        LMLayout{}.offset(),
        prepend(LMLayout{}.layout_b())
    ));
    using TMAGTotalSmemLayout = decltype(prepend(GTotalLayout{}));
};

template <class Layouts>
struct SharedStorageK1 {
    using BF16 = cutlass::bfloat16_t;
    using QKLayout = typename Layouts::QKLayout;
    using GLayout = typename Layouts::GLayout;
    using BetaSmemLayout = typename Layouts::BetaSmemLayout;
    using GTotalLayout = typename Layouts::GTotalLayout;
    using LMLayout = typename Layouts::LMLayout;
    using MMALayout = typename Layouts::MMALayout;

    // Phase A: q, k, g alive
    // Phase B: k_decayed, q_decayed, k_inv, L, INV, Mqk alive
    // These don't overlap → union saves ~14KB shared memory
    union {
        struct {
            alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<QKLayout>> q;
            alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<QKLayout>> k;
            alignas(128) cute::ArrayEngine<float, cute::cosize_v<GLayout>> g;
        };
        struct {
            alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> k_decayed;
            alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> q_decayed;
            alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> k_inv;
            alignas(128) cute::ArrayEngine<float, cute::cosize_v<LMLayout>> L;
            alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<LMLayout>> INV;
            alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<LMLayout>> Mqk;
        };
    };

    alignas(128) cute::ArrayEngine<float, cute::size<0>(QKLayout{})> q_norm;
    alignas(128) cute::ArrayEngine<float, cute::size<0>(QKLayout{})> k_norm;
    alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<BetaSmemLayout>> beta;
    // g_total transposed to [c=16][m=8] so each K2 lane reads 8 contiguous
    // floats with 16 B vector loads.
    alignas(128) cute::ArrayEngine<float, cute::cosize_v<GTotalLayout>> g_total_out;

    union {
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<QKLayout>> g_bf16;      // TMA load target
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> k_restored;
    };
    union {
        alignas(128) cute::ArrayEngine<float, cute::cosize_v<GTotalLayout>> dt_bias;  // TMA load target
        alignas(128) cute::ArrayEngine<float, cute::cosize_v<GTotalLayout>> g_total;
    };
    alignas(16) cutlass::arch::ClusterTransactionBarrier tma_load_barrier;
};

// Build prefix-sum of per-sequence tile counts, so Kernel 1 can map
// global_tile_idx -> seq_idx with an O(log N) binary search instead of an
// O(N) linear scan per CTA in varlen mode.
__global__ void _flash_kda_build_tile_prefix(
    int64_t const* __restrict__ cu_seqlens,
    int N,
    int chunk,
    int* __restrict__ tile_prefix
) {
    if (threadIdx.x == 0) {
        int acc = 0;
        tile_prefix[0] = 0;
        for (int i = 0; i < N; ++i) {
            int slen = int(cu_seqlens[i + 1] - cu_seqlens[i]);
            acc += (slen + chunk - 1) / chunk;
            tile_prefix[i + 1] = acc;
        }
    }
}

// ==================== Kernel 1: Prepare ====================
template <
    class TmaLoadQ,
    class TmaLoadK,
    class TmaLoadBeta,
    class TmaLoadG,
    class TmaLoadDtBias,
    int CHUNK,
    int D,
    int NumThreads,
    bool IsVarlen = true
>
__global__ void __launch_bounds__(NumThreads, 8) _flash_kda_fwd_prepare(
    CUTE_GRID_CONSTANT TmaLoadQ const tma_load_q,
    CUTE_GRID_CONSTANT TmaLoadK const tma_load_k,
    CUTE_GRID_CONSTANT TmaLoadBeta const tma_load_beta,
    CUTE_GRID_CONSTANT TmaLoadG const tma_load_g,
    CUTE_GRID_CONSTANT TmaLoadDtBias const tma_load_dt_bias,
    float scale,
    int T_total,
    int H,
    int N,
    int64_t const* cu_seqlens,
    int total_tiles,
    float const* A_log_ptr,
    float gate_scale,
    int const* tile_prefix,
    void* workspace_ptr
) {
    // --- constants
    using BF16 = cutlass::bfloat16_t;
    using WS = WorkspaceSizes<CHUNK, D>;
    int64_t const n_ht = int64_t(H) * total_tiles;
    char* ws_base = reinterpret_cast<char*>(workspace_ptr);
    BF16*  ws_kd  = reinterpret_cast<BF16*>(ws_base);
    BF16*  ws_qd  = reinterpret_cast<BF16*>(ws_base + n_ht * WS::kKDecayed);
    BF16*  ws_kr  = reinterpret_cast<BF16*>(ws_base + n_ht * (WS::kKDecayed + WS::kQDecayed));
    float* ws_gt  = reinterpret_cast<float*>(ws_base + n_ht * (WS::kKDecayed + WS::kQDecayed + WS::kKRestored));
    BF16*  ws_inv = reinterpret_cast<BF16*>(ws_base + n_ht * (WS::kKDecayed + WS::kQDecayed + WS::kKRestored + WS::kGTotal));
    BF16*  ws_mqk = reinterpret_cast<BF16*>(ws_base + n_ht * (WS::kKDecayed + WS::kQDecayed + WS::kKRestored + WS::kGTotal + WS::kINV));
    using Layouts = K1Layouts<D, CHUNK>;
    using MMALayout = typename Layouts::MMALayout;
    using QKLayout = typename Layouts::QKLayout;
    using GLayout = typename Layouts::GLayout;
    using BetaSmemLayout = typename Layouts::BetaSmemLayout;
    using GTotalLayout = typename Layouts::GTotalLayout;
    using LMLayout = typename Layouts::LMLayout;
    using LF32Layout = typename Layouts::LF32Layout;
    using TransposedLMLayout = typename Layouts::TransposedLMLayout;
    using TMAQKLayout = typename Layouts::TMAQKLayout;
    using TMABetaSmemLayout = typename Layouts::TMABetaSmemLayout;
    using TMAVOLayout = typename Layouts::TMAVOLayout;
    using TMALMLayout = typename Layouts::TMALMLayout;
    using TMAGTotalSmemLayout = typename Layouts::TMAGTotalSmemLayout;
    constexpr uint32_t kTmaTransactionBytes =
        uint32_t(cute::cosize_v<QKLayout>) * uint32_t(3 * sizeof(BF16)) +  // q + k + g_bf16
        uint32_t(32) * uint32_t(sizeof(BF16)) +  // beta (bf16, sigmoid fused)
        uint32_t(D) * uint32_t(sizeof(float));  // dt_bias

    // --- shared memory
    extern __shared__ __align__(128) unsigned char shared_mem[];
    using SharedStorageT = SharedStorageK1<Layouts>;
    SharedStorageT& shared_storage = *reinterpret_cast<SharedStorageT*>(shared_mem);

    // --- per-CTA tile info
    int global_tile_idx = blockIdx.x;
    int head_idx = blockIdx.y;
    int seq_idx, tiles_before, local_t;
    int64_t bos, eos;
    int seq_len, t_tiles_this_seq;

    if constexpr (IsVarlen) {
        int lo = 0, hi = N;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (tile_prefix[mid] <= global_tile_idx) lo = mid;
            else hi = mid;
        }
        seq_idx = lo;
        tiles_before = tile_prefix[lo];
        local_t = global_tile_idx - tiles_before;
        bos = cu_seqlens[seq_idx];
        eos = cu_seqlens[seq_idx + 1];
    } else {
        if (N == 1) {
            seq_idx = 0;
            tiles_before = 0;
            local_t = global_tile_idx;
            bos = 0;
            eos = T_total;
        } else {
            int T_seq = T_total / N;
            int tiles_per_seq = (T_seq + CHUNK - 1) / CHUNK;
            seq_idx = global_tile_idx / tiles_per_seq;
            tiles_before = seq_idx * tiles_per_seq;
            local_t = global_tile_idx - tiles_before;
            bos = seq_idx * T_seq;
            eos = bos + T_seq;
        }
    }
    seq_len = int(eos - bos);
    t_tiles_this_seq = (seq_len + CHUNK - 1) / CHUNK;
    // Early exit for excess CTAs (total_tiles is an upper bound)
    if (local_t >= t_tiles_this_seq) return;
    // --- TMA load inputs (single-shot, no pipeline)
    // Only thread 0 issues TMA loads (not elect_one_sync which is per-warp)
    if (threadIdx.x == 0) {
        using BarrierType = cutlass::arch::ClusterTransactionBarrier::ValueType;
        shared_storage.tma_load_barrier.init(1);
        cutlass::arch::fence_barrier_init();
        shared_storage.tma_load_barrier.arrive_and_expect_tx(kTmaTransactionBytes);

        Tensor g_q = tma_load_q.get_tma_tensor(make_shape(H, T_total, D));
        Tensor g_k = tma_load_k.get_tma_tensor(make_shape(H, T_total, D));
        Tensor g_beta = tma_load_beta.get_tma_tensor(make_shape(H * T_total));
        auto cta_tma_load_q = tma_load_q.get_slice(Int<0>{});
        auto cta_tma_load_k = tma_load_k.get_slice(Int<0>{});
        auto cta_tma_load_beta = tma_load_beta.get_slice(Int<0>{});
        auto qk_off = g_q.layout()(head_idx, int(bos) + local_t * CHUNK, 0);
        auto tile_shape_3d = make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{});
        auto tile_stride_3d = stride(g_q.layout());
        Tensor g_q_tile = make_tensor(g_q.data() + qk_off, make_layout(tile_shape_3d, tile_stride_3d));
        Tensor g_k_tile = make_tensor(g_k.data() + qk_off, make_layout(tile_shape_3d, tile_stride_3d));
        int beta_linear = head_idx * T_total + (int(bos) + local_t * CHUNK);
        int beta_aligned = beta_linear & ~7;
        auto beta_off = g_beta.layout()(beta_aligned);
        Tensor g_beta_tile = make_tensor(g_beta.data() + beta_off, BetaSmemLayout{});
        Tensor s_q_tile = make_tensor(make_smem_ptr(shared_storage.q.begin()), TMAQKLayout{});
        Tensor s_k_tile = make_tensor(make_smem_ptr(shared_storage.k.begin()), TMAQKLayout{});
        Tensor s_beta_tile = make_tensor(make_smem_ptr(shared_storage.beta.begin()), TMABetaSmemLayout{});
        cute::copy(tma_load_q.with(reinterpret_cast<BarrierType&>(shared_storage.tma_load_barrier)),
            cta_tma_load_q.partition_S(g_q_tile), cta_tma_load_q.partition_D(s_q_tile));
        cute::copy(tma_load_k.with(reinterpret_cast<BarrierType&>(shared_storage.tma_load_barrier)),
            cta_tma_load_k.partition_S(g_k_tile), cta_tma_load_k.partition_D(s_k_tile));
        cute::copy(tma_load_beta.with(reinterpret_cast<BarrierType&>(shared_storage.tma_load_barrier)),
            cta_tma_load_beta.partition_S(g_beta_tile), cta_tma_load_beta.partition_D(s_beta_tile));
        Tensor g_g = tma_load_g.get_tma_tensor(make_shape(H, T_total, D));
        auto cta_tma_load_g = tma_load_g.get_slice(Int<0>{});
        Tensor g_g_tile = make_tensor(g_g.data() + qk_off, make_layout(tile_shape_3d, tile_stride_3d));
        Tensor s_g_bf16_tile = make_tensor(make_smem_ptr(shared_storage.g_bf16.begin()), TMAQKLayout{});
        cute::copy(tma_load_g.with(reinterpret_cast<BarrierType&>(shared_storage.tma_load_barrier)),
            cta_tma_load_g.partition_S(g_g_tile), cta_tma_load_g.partition_D(s_g_bf16_tile));
        Tensor g_dt = tma_load_dt_bias.get_tma_tensor(make_shape(H, D));
        auto cta_tma_load_dt = tma_load_dt_bias.get_slice(Int<0>{});
        auto dt_off = g_dt.layout()(head_idx, 0);
        Tensor g_dt_tile = make_tensor(g_dt.data() + dt_off,
            make_layout(make_shape(Int<1>{}, Int<D>{}), stride(g_dt.layout())));
        Tensor s_dt_tile = make_tensor(make_smem_ptr(shared_storage.dt_bias.begin()), TMAGTotalSmemLayout{});
        cute::copy(tma_load_dt_bias.with(reinterpret_cast<BarrierType&>(shared_storage.tma_load_barrier)),
            cta_tma_load_dt.partition_S(g_dt_tile), cta_tma_load_dt.partition_D(s_dt_tile));
    }

    // --- Compute a_log_exp (overlaps with TMA)
    float a_log_exp = expf(A_log_ptr[head_idx]);
    // --- Wait for TMA (q, k, beta, g_bf16, dt_bias)
    __syncthreads();
    shared_storage.tma_load_barrier.wait(0);
    __syncthreads();

    // Keep normalization scales in FP32 and round only the gated MMA operands.
    int compute_tid = threadIdx.x;
    int actual_len = min(CHUNK, seq_len - local_t * CHUNK);
    {
        // 128 threads handle q rows, 128 handle k rows; each thread sums two
        // 8-element groups (group i and i+8) so the xor-8 reduction step is a
        // local add and only 3 shuffles remain (same association as the ref).
        constexpr int THREADS_PER_TENSOR = 128;
        constexpr int LANES_PER_ROW = 8;
        int is_k = (threadIdx.x >= THREADS_PER_TENSOR);
        int tid_local = is_k ? (threadIdx.x - THREADS_PER_TENSOR) : threadIdx.x;
        int my_row = tid_local / LANES_PER_ROW;
        int my_lane = tid_local % LANES_PER_ROW;

        BF16* smem_tensor = is_k ? shared_storage.k.begin() : shared_storage.q.begin();
        int col_a = my_lane * 8;
        int col_b = (my_lane + 8) * 8;
        BF16* row_ptr = smem_tensor + my_row * D;

        uint4 a4, b4;
        if (is_k && my_row >= actual_len) {
            a4 = make_uint4(0u, 0u, 0u, 0u);
            b4 = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(row_ptr + col_a) = a4;
            *reinterpret_cast<uint4*>(row_ptr + col_b) = b4;
        } else {
            a4 = *reinterpret_cast<uint4 const*>(row_ptr + col_a);
            b4 = *reinterpret_cast<uint4 const*>(row_ptr + col_b);
        }
        const uint32_t aw[4] = {a4.x, a4.y, a4.z, a4.w};
        const uint32_t bw[4] = {b4.x, b4.y, b4.z, b4.w};
        float pa = 0.0f, pb = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float a0 = bf16_bits_to_f32(uint16_t(aw[w] & 0xffff));
            float a1 = bf16_bits_to_f32(uint16_t(aw[w] >> 16));
            float b0 = bf16_bits_to_f32(uint16_t(bw[w] & 0xffff));
            float b1 = bf16_bits_to_f32(uint16_t(bw[w] >> 16));
            pa = fmaf(a0, a0, pa);
            pa = fmaf(a1, a1, pa);
            pb = fmaf(b0, b0, pb);
            pb = fmaf(b1, b1, pb);
        }
        float sq = pa + pb;
        #pragma unroll
        for (int delta = 4; delta >= 1; delta >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFF, sq, delta);
        }
        float inv = rsqrtf(sq + 1e-6f);
        if (my_lane == 0) {
            if (is_k) shared_storage.k_norm.begin()[my_row] = inv;
            else      shared_storage.q_norm.begin()[my_row] = inv;
        }
    }
    __syncthreads();

    // --- Fused gate activation + cumsum (all 256 threads) ---
    // Each warp covers 16 columns; lanes 0-15 handle rows 0-7, lanes 16-31
    // rows 8-15. The cumulative-sum association stays exactly left to right
    // (half 1 continues from half 0's sum broadcast by shuffle).
    {
        BF16 const* g_bf16_smem = shared_storage.g_bf16.begin();
        int warp = compute_tid >> 5;
        int lane = compute_tid & 31;
        int half = lane >> 4;
        int col = warp * 16 + (lane & 15);
        float dt = shared_storage.dt_bias.begin()[col];
        float* g_smem = shared_storage.g.begin();

        float gv[8];
        if (actual_len == CHUNK) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int row = half * 8 + r;
                float g_val = bf16_bits_to_f32(g_bf16_smem[row * D + col].storage) + dt;
                g_val = a_log_exp * g_val;
                g_val = gate_scale * sigmoid_approx_f32(g_val);
                gv[r] = g_val;
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int row = half * 8 + r;
                float g_val;
                if (row < actual_len) {
                    g_val = bf16_bits_to_f32(g_bf16_smem[row * D + col].storage) + dt;
                    g_val = a_log_exp * g_val;
                    g_val = gate_scale * sigmoid_approx_f32(g_val);
                } else {
                    g_val = 0.0f;
                }
                gv[r] = g_val;
            }
        }
        float running = 0.0f;
        if (half == 0) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                running += gv[r];
                g_smem[r * D + col] = running;
            }
        }
        float half0_sum = __shfl_sync(0xFFFFFFFFu, running, lane & 15);
        if (half == 1) {
            running = half0_sum;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                running += gv[r];
                g_smem[(8 + r) * D + col] = running;
            }
            float gtot = ex2_approx_ftz_f32(running);
            shared_storage.g_total.begin()[col] = gtot;
            int j = (col & 15) * 8 + (col >> 4);
            shared_storage.g_total_out.begin()[j] = gtot;
        }
    }
    __syncthreads();

    Tensor q_tile = make_tensor(make_smem_ptr(shared_storage.q.begin()), QKLayout{});
    Tensor k_tile = make_tensor(make_smem_ptr(shared_storage.k.begin()), QKLayout{});
    Tensor g_tile = make_tensor(make_smem_ptr(shared_storage.g.begin()), GLayout{});
    Tensor beta_tile = make_tensor(make_smem_ptr(shared_storage.beta.begin()), BetaSmemLayout{});
    int beta_smem_offset = (head_idx * T_total + int(bos) + local_t * CHUNK) & 7;

    Tensor k_restored = make_tensor(make_smem_ptr(shared_storage.k_restored.begin()), MMALayout{});
    Tensor k_decayed = make_tensor(make_smem_ptr(shared_storage.k_decayed.begin()), MMALayout{});
    Tensor q_decayed = make_tensor(make_smem_ptr(shared_storage.q_decayed.begin()), MMALayout{});
    Tensor k_inv = make_tensor(make_smem_ptr(shared_storage.k_inv.begin()), MMALayout{});
    Tensor g_total = make_tensor(make_smem_ptr(shared_storage.g_total.begin()), GTotalLayout{});

// decay_apply
    if (compute_tid < 256) {
        static_assert(D % 64 == 0);
        static_assert(CHUNK % 8 == 0);

        int lane = compute_tid % 32;
        int warp_id = compute_tid / 32;
        int g = lane / 4;
        int t = lane % 4;

        auto vec8_2d = make_shape(_1{}, _8{});
        auto vec8_1d = make_shape(_8{});
        auto thr2_2d = make_shape(_1{}, _2{});
        auto thr2_1d = make_shape(_2{});

        constexpr int N_M = CHUNK / 8;
        constexpr int N_N = D / 64;
        constexpr int N_TILES = N_M * N_N;

        float reg_g[N_TILES][2];
        BF16  reg_q[N_TILES][2];
        BF16  reg_k[N_TILES][2];
        float reg_gt[N_TILES][2];

        #pragma unroll
        for (int m_blk = 0; m_blk < CHUNK; m_blk += 8) {
            #pragma unroll
            for (int n_blk = 0; n_blk < D; n_blk += 64) {
                int tile_idx = (m_blk / 8) * N_N + (n_blk / 64);
                int row = m_blk + ((warp_id + g) % 8);
                int col_base = n_blk + g * 8;
                int col_tile = col_base / 8;

                Tensor tile_g  = local_tile(g_tile, vec8_2d, make_coord(row, col_tile));
                Tensor tile_q  = local_tile(q_tile, vec8_2d, make_coord(row, col_tile));
                Tensor tile_k  = local_tile(k_tile, vec8_2d, make_coord(row, col_tile));
                Tensor tile_gt = local_tile(g_total, vec8_1d, make_coord(col_tile));

                Tensor s_g  = local_tile(tile_g,  thr2_2d, make_coord(0, t));
                Tensor s_q  = local_tile(tile_q,  thr2_2d, make_coord(0, t));
                Tensor s_k  = local_tile(tile_k,  thr2_2d, make_coord(0, t));
                Tensor s_gt = local_tile(tile_gt, thr2_1d, make_coord(t));

                Tensor r_g  = make_tensor_like<float>(s_g);
                Tensor r_q  = make_tensor_like<BF16>(s_q);
                Tensor r_k  = make_tensor_like<BF16>(s_k);
                Tensor r_gt = make_tensor_like<float>(s_gt);

                cute::copy(AutoVectorizingCopy{}, s_g, r_g);
                cute::copy(AutoVectorizingCopy{}, s_q, r_q);
                cute::copy(AutoVectorizingCopy{}, s_k, r_k);
                cute::copy(AutoVectorizingCopy{}, s_gt, r_gt);

                #pragma unroll
                for (int v = 0; v < 2; ++v) {
                    reg_g[tile_idx][v]  = r_g(0, v);
                    reg_q[tile_idx][v]  = r_q(0, v);
                    reg_k[tile_idx][v]  = r_k(0, v);
                    reg_gt[tile_idx][v] = r_gt(v);
                }
            }
        }

        // Sync before writing to union'd smem (q/k/g → k_decayed/q_decayed/k_inv)
        // Safe: all 256 threads enter this if block (compute_tid < 256 always true)
        __syncthreads();

        #pragma unroll
        for (int m_blk = 0; m_blk < CHUNK; m_blk += 8) {
            #pragma unroll
            for (int n_blk = 0; n_blk < D; n_blk += 64) {
                int tile_idx = (m_blk / 8) * N_N + (n_blk / 64);
                int row = m_blk + ((warp_id + g) % 8);
                int col_base = n_blk + g * 8;
                int col_tile = col_base / 8;

                Tensor tile_qd = local_tile(q_decayed, vec8_2d, make_coord(row, col_tile));
                Tensor tile_kd = local_tile(k_decayed, vec8_2d, make_coord(row, col_tile));
                Tensor tile_kr = local_tile(k_restored, vec8_2d, make_coord(row, col_tile));
                Tensor tile_ki = local_tile(k_inv, vec8_2d, make_coord(row, col_tile));

                Tensor s_qd = local_tile(tile_qd, thr2_2d, make_coord(0, t));
                Tensor s_kd = local_tile(tile_kd, thr2_2d, make_coord(0, t));
                Tensor s_kr = local_tile(tile_kr, thr2_2d, make_coord(0, t));
                Tensor s_ki = local_tile(tile_ki, thr2_2d, make_coord(0, t));

                Tensor r_qd = make_tensor_like<BF16>(s_qd);
                Tensor r_kd = make_tensor_like<BF16>(s_kd);
                #pragma unroll
                for (int v = 0; v < 2; ++v) {
                    float g = reg_g[tile_idx][v];
                    float q = float(reg_q[tile_idx][v]) * shared_storage.q_norm.begin()[row];
                    float k = float(reg_k[tile_idx][v]) * shared_storage.k_norm.begin()[row];
                    float exp_cumsum = ex2_approx_ftz_f32(g);
                    r_qd(0, v) = BF16(float(q) * exp_cumsum * scale);
                    r_kd(0, v) = BF16(float(k) * exp_cumsum);
                }
                cute::copy(AutoVectorizingCopy{}, r_qd, s_qd);
                cute::copy(AutoVectorizingCopy{}, r_kd, s_kd);

                Tensor r_ki = make_tensor_like<BF16>(s_ki);
                Tensor r_kr = make_tensor_like<BF16>(s_kr);
                #pragma unroll
                for (int v = 0; v < 2; ++v) {
                    float g = reg_g[tile_idx][v];
                    float k = float(reg_k[tile_idx][v]) * shared_storage.k_norm.begin()[row];
                    float inv_cumsum = ex2_approx_ftz_f32(-g);
                    r_ki(0, v) = BF16(float(k) * inv_cumsum);
                    r_kr(0, v) = BF16(float(k) * inv_cumsum * reg_gt[tile_idx][v]);
                }
                cute::copy(AutoVectorizingCopy{}, r_ki, s_ki);
                cute::copy(AutoVectorizingCopy{}, r_kr, s_kr);
            }
        }

    }
    __syncthreads();
    // Direct coalesced 16 B global stores for the four decayed outputs.
    {
        int ws_idx = head_idx * total_tiles + global_tile_idx;
        int c = threadIdx.x;
        int row = c >> 4;
        int col8 = (c & 15) * 8;
        int64_t off = int64_t(ws_idx) * (CHUNK * D) + row * D + col8;
        uint4 vkd = *reinterpret_cast<uint4 const*>(&k_decayed(row, col8));
        uint4 vqd = *reinterpret_cast<uint4 const*>(&q_decayed(row, col8));
        uint4 vkr = *reinterpret_cast<uint4 const*>(&k_restored(row, col8));
        *reinterpret_cast<uint4*>(ws_kd + off) = vkd;
        *reinterpret_cast<uint4*>(ws_qd + off) = vqd;
        *reinterpret_cast<uint4*>(ws_kr + off) = vkr;
        if (c < 32) {
            uint4 vgt = *reinterpret_cast<uint4 const*>(shared_storage.g_total_out.begin() + c * 4);
            *reinterpret_cast<uint4*>(ws_gt + int64_t(ws_idx) * D + c * 4) = vgt;
        }
    }

    Tensor L_fp32 = make_tensor(make_smem_ptr(shared_storage.L.begin()), LF32Layout{});
    Tensor Mqk = make_tensor(make_smem_ptr(shared_storage.Mqk.begin()), LMLayout{});

// L_Mqk
    if (compute_tid < 32) {
        mma_m16n16_bf16bf16fp32_1warp(k_decayed, k_inv, L_fp32, compute_tid);
    } else if (compute_tid >= 32 && compute_tid < 64) {
        mma_m16n16_bf16bf16bf16_1warp(q_decayed, k_inv, Mqk, compute_tid - 32);
    }
    __syncthreads();

    Tensor INV = make_tensor(make_smem_ptr(shared_storage.INV.begin()), LMLayout{});
    // Merge matrix M is staged into the (dead) k_inv smem buffer.
    Tensor M_bf16 = make_tensor(make_smem_ptr(shared_storage.k_inv.begin()), LMLayout{});

// tril L (beta applied) + tril Mqk (merged, same thread same element)
    if (compute_tid < 256) {
        const int col_block_size = 8;
        int block_idx = compute_tid / (CHUNK * col_block_size);
        int i = (compute_tid / col_block_size) % CHUNK;
        int j = compute_tid % col_block_size + block_idx * col_block_size;
        if (i <= j) {
            L_fp32(i, j) = 0.0f;
        } else {
            L_fp32(i, j) = L_fp32(i, j) * sigmoid_approx_f32(float(beta_tile(beta_smem_offset + i)));
        }
        if (i < j) {
            Mqk(i, j) = BF16::bitcast(0);
        }
    }
    __syncthreads();

// inv (8x8 fp32 forward substitution + 16x16 bf16-HMMA merge, fused in registers)
    inv_fwd_subst_fused_1warp(L_fp32, M_bf16, INV, compute_tid);
    __syncthreads();
    // Direct coalesced 16 B stores for INV and Mqk.
    {
        int ws_idx = head_idx * total_tiles + global_tile_idx;
        int c = threadIdx.x;
        if (c < 64) {
            int cc = c & 31;
            int row = cc >> 1;
            int col8 = (cc & 1) * 8;
            int64_t off = int64_t(ws_idx) * (CHUNK * CHUNK) + row * CHUNK + col8;
            if (c < 32) {
                uint4 v = *reinterpret_cast<uint4 const*>(&INV(row, col8));
                *reinterpret_cast<uint4*>(ws_inv + off) = v;
            } else {
                uint4 v = *reinterpret_cast<uint4 const*>(&Mqk(row, col8));
                *reinterpret_cast<uint4*>(ws_mqk + off) = v;
            }
        }
    }
}
