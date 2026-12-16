#include "common.cuh"

#define CUDA_CONCAT_BLOCK_SIZE 256

void ggml_cuda_op_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
#ifdef GGML_PAO_NPU
bool ggml_cuda_pao_concat_t_ok(const ggml_tensor * dst);   // PaoAI (PH1): this F32 dim-0 concat takes the transposed-src1 kernel
#endif
