#include <cuda_runtime.h>

namespace minicomm_cage_test {
cudaError_t forbidden_cuda_malloc(void** ptr, size_t bytes) {
  return cudaMalloc(ptr, bytes);
}
}  // namespace minicomm_cage_test
