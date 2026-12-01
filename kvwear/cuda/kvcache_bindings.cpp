// Bindings for kvcache_kernels.cu (GPU-resident int8 KV cache used during generation).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

void launch_append_int8(const void* k, const void* v, void* dst, int Hkv, int tnew, int D, int g, int Tmax, int t0,
                        long groups_total, cudaStream_t st);
void launch_gather_int8(const void* src, void* k, void* v, int Hkv, int T, int D, int g, int Tmax, long groups_total,
                        cudaStream_t st);

// k, v: [Hkv, tnew, D] fp16 contiguous. dst: the layer's uint8 buffer.
void append_int8(torch::Tensor k, torch::Tensor v, torch::Tensor dst, int64_t Tmax, int64_t t0, int64_t g) {
    TORCH_CHECK(k.is_cuda() && k.scalar_type() == torch::kHalf && k.is_contiguous() && k.dim() == 3, "k: [Hkv,t,D] fp16");
    TORCH_CHECK(v.sizes() == k.sizes() && v.is_contiguous() && v.scalar_type() == torch::kHalf, "v must match k");
    TORCH_CHECK(dst.is_cuda() && dst.scalar_type() == torch::kUInt8 && dst.is_contiguous(), "dst: CUDA uint8");
    long Hkv = k.size(0), tnew = k.size(1), D = k.size(2);
    TORCH_CHECK(D % g == 0 && g % 2 == 0, "group must divide head_dim");
    TORCH_CHECK(t0 + tnew <= Tmax, "int8 cache capacity exceeded");
    long groups_total = 2 * Hkv * Tmax * (D / g);
    TORCH_CHECK(dst.numel() >= 2 * groups_total + 2 * Hkv * Tmax * D, "dst too small");
    if (tnew == 0) return;
    const c10::cuda::CUDAGuard guard(k.device());
    launch_append_int8(k.data_ptr(), v.data_ptr(), dst.data_ptr(), (int)Hkv, (int)tnew, (int)D, (int)g, (int)Tmax,
                       (int)t0, groups_total, c10::cuda::getCurrentCUDAStream().stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> gather_int8(torch::Tensor src, int64_t Hkv, int64_t T, int64_t D, int64_t Tmax, int64_t g) {
    TORCH_CHECK(src.is_cuda() && src.scalar_type() == torch::kUInt8, "src: CUDA uint8");
    const c10::cuda::CUDAGuard guard(src.device());
    auto opts = src.options().dtype(torch::kHalf);
    auto k = torch::empty({Hkv, T, D}, opts), v = torch::empty({Hkv, T, D}, opts);
    if (T > 0)
        launch_gather_int8(src.data_ptr(), k.data_ptr(), v.data_ptr(), (int)Hkv, (int)T, (int)D, (int)g, (int)Tmax,
                           2 * Hkv * Tmax * (D / g), c10::cuda::getCurrentCUDAStream().stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {k, v};
}

void launch_int8_blocks_xfer(void* cache, long stride, long cache_groups, int Tmax, void* blocks, const long* boffs,
                             int nblocks, int L, int Hkv, int Tb, int D, int gpr, int t_start, int to_cache,
                             cudaStream_t st);

// cache: [L, stride] uint8 (all layers of an Int8GpuCache); blocks: uint8 payloads at byte offsets boffs[b]
// (16-byte aligned); block b covers tokens [t_start + b*Tb, ...). to_cache: 1 load, 0 export.
void int8_blocks_xfer(torch::Tensor cache, torch::Tensor blocks, torch::Tensor boffs, int64_t Hkv, int64_t Tb,
                      int64_t D, int64_t g, int64_t Tmax, int64_t t_start, bool to_cache) {
    TORCH_CHECK(cache.is_cuda() && cache.scalar_type() == torch::kUInt8 && cache.dim() == 2 && cache.is_contiguous(),
                "cache: contiguous CUDA uint8 [L, stride]");
    TORCH_CHECK(blocks.is_cuda() && blocks.scalar_type() == torch::kUInt8 && blocks.is_contiguous(), "blocks: CUDA uint8");
    TORCH_CHECK(boffs.is_cuda() && boffs.scalar_type() == torch::kLong, "boffs: CUDA int64");
    TORCH_CHECK(D % 8 == 0 && D % g == 0, "head_dim must be a multiple of 8 and of the group size");
    long nb = boffs.numel();
    TORCH_CHECK(nb <= 65535, "too many blocks for one launch");
    TORCH_CHECK(t_start >= 0 && t_start + nb * Tb <= Tmax, "blocks exceed the cache capacity");
    long L = cache.size(0), gpr = D / g, cache_groups = 2 * Hkv * Tmax * gpr;
    TORCH_CHECK(cache.size(1) >= 2 * cache_groups + 2 * Hkv * Tmax * D, "cache row too small");
    TORCH_CHECK((2 * L * 2 * Hkv * Tb * gpr) % 8 == 0 && (2 * cache_groups) % 8 == 0, "8-byte alignment");
    if (nb == 0) return;
    const c10::cuda::CUDAGuard guard(cache.device());
    launch_int8_blocks_xfer(cache.data_ptr(), cache.stride(0), cache_groups, (int)Tmax, blocks.data_ptr(),
                            boffs.data_ptr<int64_t>(), (int)nb, (int)L, (int)Hkv, (int)Tb, (int)D, (int)gpr,
                            (int)t_start, to_cache ? 1 : 0, c10::cuda::getCurrentCUDAStream().stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("append_int8", &append_int8, "quantize new K/V rows into a GPU int8 cache layer");
    m.def("gather_int8", &gather_int8, "dequantize the first T tokens of a GPU int8 cache layer");
    m.def("int8_blocks_xfer", &int8_blocks_xfer, "repack int8 KV blocks (SSD format) into / out of an int8 GPU cache");
}
