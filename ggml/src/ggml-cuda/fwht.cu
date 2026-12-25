#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "fwht.cuh"
#include "quantize-types.cuh"

// wide FWHT blocks use one row per thread block with this many threads
#define GGML_CUDA_FWHT_BLOCK_NT 256

template <int N, typename T, bool HAS_SCALE = false, bool DO_Q8_1 = false, bool WRITE_F32 = true>
__launch_bounds__(1*ggml_cuda_get_physical_warp_size(), 1)
__global__ void fwht_cuda(const T * src, float * dst, const int64_t n_rows, const float scale,
                          const float * in_scale = nullptr, const int64_t in_scale_rows = 1,
                          block_q8_1 * dst_q8 = nullptr) {
    ggml_cuda_pdl_lc();
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;

    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const float * in_scale_r = nullptr;
    if constexpr (HAS_SCALE) {
        in_scale_r = in_scale + (r % in_scale_rows) * N;
    }

    static constexpr int el_w = N / warp_size;
    float     reg[el_w];
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        float v = ggml_cuda_cast<float>(src[i * warp_size + lane]) * scale;
        if constexpr (HAS_SCALE) {
            v *= in_scale_r[i * warp_size + lane];
        }
        reg[i] = v;
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];

                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    if constexpr (WRITE_F32) {
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            dst[i * warp_size + lane] = reg[i];
        }
    }

    if constexpr (DO_Q8_1 && warp_size == QK8_1) {
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            const float xi = reg[i];
            float amax = fabsf(xi);
            amax = warp_reduce_max<QK8_1>(amax);

            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
            const int  sum = warp_reduce_sum<QK8_1, true>((int) q);

            block_q8_1 * b = dst_q8 + r * el_w + i;
            b->qs[lane] = q;
            if (lane == 0) {
                b->ds = make_half2(d, d * sum);
            }
        }
    }
}

// Wide blocks: one row per thread block instead of per warp, so each thread keeps N/NT
// values rather than N/32. Stages below the warp width still shuffle, those up to the
// block width go through shared memory, and the rest stay in registers.
template <int N, int NT, typename T, bool HAS_SCALE = false>
__launch_bounds__(NT, 1)
__global__ void fwht_cuda_block(const T * src, float * dst, const int64_t n_rows, const float scale,
                                const float * in_scale = nullptr, const int64_t in_scale_rows = 1) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int NE        = N / NT;
    static_assert(NE >= 1 && N % NT == 0 && NT % warp_size == 0, "bad FWHT block shape");

    __shared__ float s[N];

    const int64_t r = blockIdx.x;
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const float * in_scale_r = nullptr;
    if constexpr (HAS_SCALE) {
        in_scale_r = in_scale + (r % in_scale_rows) * N;
    }

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;

    ggml_cuda_pdl_sync();

    float reg[NE];
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        float v = ggml_cuda_cast<float>(src[i * NT + tid]) * scale;
        if constexpr (HAS_SCALE) {
            v *= in_scale_r[i * NT + tid];
        }
        reg[i] = v;
    }

    // stages within a warp: partner differs in the lane bits
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

    // stages across warps: partner differs in the thread-index bits above the lane
#pragma unroll
    for (int h = warp_size; h < NT; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            s[j * NT + tid] = reg[j];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = s[j * NT + (tid ^ h)];
            reg[j] = (tid & h) == 0 ? val + val2 : val2 - val;
        }
        __syncthreads();
    }

    // stages above the block width: partner is another register of the same thread
#pragma unroll
    for (int h = NT; h < N; h *= 2) {
        const int step = h / NT;
#pragma unroll
        for (int j = 0; j < NE; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < NE; ++i) {
        dst[i * NT + tid] = reg[i];
    }
}

template <typename T, bool HAS_SCALE = false>
static bool ggml_cuda_op_fwht_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst,
                                   const float * in_scale = nullptr) {
    const int     n    = dst->ne[0];
    const int64_t rows = ggml_nelements(dst) / n;

    const T *     src_d = (const T *) src->data;
    float *       dst_d = (float *) dst->data;

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int rows_per_block = 1;

    const int64_t num_blocks = (rows + rows_per_block - 1) / rows_per_block;

    cudaStream_t                         stream = ctx.stream();
    dim3                                 grid_dims(num_blocks, 1, 1);
    dim3                                 block_dims(warp_size, rows_per_block, 1);
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    const float scale = 1 / sqrtf(n);

    const int64_t in_scale_rows = HAS_SCALE ? src->ne[0] / n : 1;
    block_q8_1 * dst_q8_null = nullptr;
    switch (n) {
        case 64:
            ggml_cuda_kernel_launch(fwht_cuda<64, T, HAS_SCALE>, launch_params, src_d, dst_d, rows, scale, in_scale, in_scale_rows, dst_q8_null);
            return true;
        case 128:
            ggml_cuda_kernel_launch(fwht_cuda<128, T, HAS_SCALE>, launch_params, src_d, dst_d, rows, scale, in_scale, in_scale_rows, dst_q8_null);
            return true;
        case 256:
            ggml_cuda_kernel_launch(fwht_cuda<256, T, HAS_SCALE>, launch_params, src_d, dst_d, rows, scale, in_scale, in_scale_rows, dst_q8_null);
            return true;
        case 512:
            ggml_cuda_kernel_launch(fwht_cuda<512, T, HAS_SCALE>, launch_params, src_d, dst_d, rows, scale, in_scale, in_scale_rows, dst_q8_null);
            return true;
        default:
            break;
    }

    // wide blocks: one row per thread block
    {
        constexpr int nt = GGML_CUDA_FWHT_BLOCK_NT;

        dim3 grid_dims_w(rows, 1, 1);
        dim3 block_dims_w(nt, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params_w =
            ggml_cuda_kernel_launch_params(grid_dims_w, block_dims_w, 0, stream);

        switch (n) {
            case 1024:
                ggml_cuda_kernel_launch(fwht_cuda_block<1024, nt, T, HAS_SCALE>, launch_params_w, src_d, dst_d, rows, scale, in_scale, in_scale_rows);
                return true;
            case 2048:
                ggml_cuda_kernel_launch(fwht_cuda_block<2048, nt, T, HAS_SCALE>, launch_params_w, src_d, dst_d, rows, scale, in_scale, in_scale_rows);
                return true;
            case 4096:
                ggml_cuda_kernel_launch(fwht_cuda_block<4096, nt, T, HAS_SCALE>, launch_params_w, src_d, dst_d, rows, scale, in_scale, in_scale_rows);
                return true;
#if !defined(GGML_USE_MUSA)
            // 32 KB of shared memory, above the MUSA limit; falls back there
            case 8192:
                ggml_cuda_kernel_launch(fwht_cuda_block<8192, nt, T, HAS_SCALE>, launch_params_w, src_d, dst_d, rows, scale, in_scale, in_scale_rows);
                return true;
#endif // !defined(GGML_USE_MUSA)
            default:
                return false;
        }
    }
}

template <typename T, bool WRITE_F32>
static bool ggml_cuda_op_fwht_scale_q8_1_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src,
                                              ggml_tensor * dst, const float * in_scale, block_q8_1 * dst_q8) {
    const int     n    = dst->ne[0];
    const int64_t rows = ggml_nelements(dst) / n;

    const T * src_d = (const T *) src->data;
    float *   dst_d = (float *) dst->data;

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    if (warp_size != QK8_1) {
        return false;
    }
    const int rows_per_block = 1;
    const int64_t num_blocks = (rows + rows_per_block - 1) / rows_per_block;

    cudaStream_t                         stream = ctx.stream();
    dim3                                 grid_dims(num_blocks, 1, 1);
    dim3                                 block_dims(warp_size, rows_per_block, 1);
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    const float scale = 1 / sqrtf(n);
    const int64_t in_scale_rows = src->ne[0] / n;

    switch (n) {
        case 64:
            ggml_cuda_kernel_launch(fwht_cuda<64, T, true, true, WRITE_F32>, launch_params, src_d, dst_d, rows, scale, in_scale, in_scale_rows, dst_q8);
            return true;
        case 128:
            ggml_cuda_kernel_launch(fwht_cuda<128, T, true, true, WRITE_F32>, launch_params, src_d, dst_d, rows, scale, in_scale, in_scale_rows, dst_q8);
            return true;
        case 256:
            ggml_cuda_kernel_launch(fwht_cuda<256, T, true, true, WRITE_F32>, launch_params, src_d, dst_d, rows, scale, in_scale, in_scale_rows, dst_q8);
            return true;
        case 512:
            ggml_cuda_kernel_launch(fwht_cuda<512, T, true, true, WRITE_F32>, launch_params, src_d, dst_d, rows, scale, in_scale, in_scale_rows, dst_q8);
            return true;
        default:
            return false;
    }
}

bool ggml_cuda_op_fwht_scale(ggml_backend_cuda_context & ctx, const ggml_tensor * src,
                             const ggml_tensor * in_scale, ggml_tensor * dst,
                             bool write_f32) {
    GGML_ASSERT(ggml_nelements(src) == ggml_nelements(dst));
    GGML_ASSERT(in_scale->type == GGML_TYPE_F32 && ggml_is_contiguous(in_scale));
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst) || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src->ne[0] != in_scale->ne[0] || ggml_nelements(in_scale) != src->ne[0] || src->ne[0] % dst->ne[0] != 0) {
        return false;
    }
    const float * scale_d = (const float *) in_scale->data;

    // [TAG_CONVERT_SCRATCH] also write q8_1 rows for the following MMVQ when a scratch was reserved
    ggml_tensor * scratch = ggml_cuda_convert_scratch(dst);
    if (scratch != nullptr && ctx.curr_stream_no == 0) {
        const int64_t n = dst->ne[0];
        const int64_t rows = ggml_nelements(dst) / n;
        const int64_t nbytes_q8 = rows * (n / QK8_1) * (int64_t) sizeof(block_q8_1);
        if ((n == 64 || n == 128 || n == 256 || n == 512) && nbytes_q8 <= (int64_t) ggml_nbytes(scratch)) {
            block_q8_1 * dst_q8 = (block_q8_1 *) scratch->data;
            bool ok = false;
            switch (src->type) {
                case GGML_TYPE_F32:
                    ok = write_f32
                        ? ggml_cuda_op_fwht_scale_q8_1_impl<float, true>(ctx, src, dst, scale_d, dst_q8)
                        : ggml_cuda_op_fwht_scale_q8_1_impl<float, false>(ctx, src, dst, scale_d, dst_q8);
                    break;
                case GGML_TYPE_F16:
                    ok = write_f32
                        ? ggml_cuda_op_fwht_scale_q8_1_impl<half, true>(ctx, src, dst, scale_d, dst_q8)
                        : ggml_cuda_op_fwht_scale_q8_1_impl<half, false>(ctx, src, dst, scale_d, dst_q8);
                    break;
                default:
                    return false;
            }
            if (ok) {
                ctx.convert_scratch_set(scratch, rows, GGML_TYPE_Q8_1);
                return true;
            }
        }
    }

    switch (src->type) {
        case GGML_TYPE_F32:
            return ggml_cuda_op_fwht_impl<float, true>(ctx, src, dst, scale_d);
        case GGML_TYPE_F16:
            return ggml_cuda_op_fwht_impl<half, true>(ctx, src, dst, scale_d);
        default:
            return false;
    }
}

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op) {
    const struct ggml_tensor * a = op->src[0];
    const struct ggml_tensor * b = op->src[1];

    // The hint means src0 is a normalized Hadamard matrix, which the transform does not need to read:
    // accept F16 as well (Loyal Puli stores the 512x512 rotation matrices as F16, like the CPU path does).
    return op->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
           (a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16) && op->type == GGML_TYPE_F32 &&
           (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
           ggml_are_same_shape(b, op);
}

bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_shape(src, dst));
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    switch (src->type) {
        case GGML_TYPE_F32:
            return ggml_cuda_op_fwht_impl<float>(ctx, src, dst);
        case GGML_TYPE_F16:
            return ggml_cuda_op_fwht_impl<half>(ctx, src, dst);
        default:
            return false;
    }
}
