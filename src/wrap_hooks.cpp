#include "minicomm/resources.hpp"

#include <cuda.h>
#include <cuda_runtime.h>
#include <pthread.h>
#include <sys/socket.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace {

void check_frozen_or_abort(const char* fn_name) noexcept {
  if (minicomm::is_runtime_frozen()) {
    std::fprintf(stderr, "[minicomm][iron-cage] FATAL: %s called after freeze_runtime()\n",
                 fn_name);
    std::fflush(stderr);
    std::abort();
  }
}

}  // namespace

extern "C" {

cudaError_t __real_cudaMalloc(void** devPtr, size_t size);
cudaError_t __wrap_cudaMalloc(void** devPtr, size_t size) {
  minicomm::g_runtime_gate.cuda_malloc_calls.fetch_add(1, std::memory_order_relaxed);
  check_frozen_or_abort("cudaMalloc");
  return __real_cudaMalloc(devPtr, size);
}

cudaError_t __real_cudaFree(void* devPtr);
cudaError_t __wrap_cudaFree(void* devPtr) {
  minicomm::g_runtime_gate.cuda_free_calls.fetch_add(1, std::memory_order_relaxed);
  check_frozen_or_abort("cudaFree");
  return __real_cudaFree(devPtr);
}

CUresult __real_cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size,
                            const CUmemAllocationProp* prop, unsigned long long flags);
CUresult __wrap_cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size,
                            const CUmemAllocationProp* prop, unsigned long long flags) {
  minicomm::g_runtime_gate.cu_mem_create_calls.fetch_add(1, std::memory_order_relaxed);
  check_frozen_or_abort("cuMemCreate");
  return __real_cuMemCreate(handle, size, prop, flags);
}

CUresult __real_cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                         CUmemGenericAllocationHandle handle, unsigned long long flags);
CUresult __wrap_cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                         CUmemGenericAllocationHandle handle, unsigned long long flags) {
  minicomm::g_runtime_gate.cu_mem_map_calls.fetch_add(1, std::memory_order_relaxed);
  check_frozen_or_abort("cuMemMap");
  return __real_cuMemMap(ptr, size, offset, handle, flags);
}

cudaError_t __real_cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  minicomm::g_runtime_gate.cuda_memcpy_calls.fetch_add(1, std::memory_order_relaxed);
  check_frozen_or_abort("cudaMemcpy");
  return __real_cudaMemcpy(dst, src, count, kind);
}

cudaError_t __real_cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind,
                                   cudaStream_t stream);
cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind,
                                   cudaStream_t stream) {
  if (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDefault) {
    minicomm::g_runtime_gate.cuda_memcpy_async_d2h_calls.fetch_add(1, std::memory_order_relaxed);
    check_frozen_or_abort("cudaMemcpyAsync(D2H)");
  }
  return __real_cudaMemcpyAsync(dst, src, count, kind, stream);
}

cudaError_t __real_cudaStreamSynchronize(cudaStream_t stream);
cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
  minicomm::g_runtime_gate.cuda_stream_sync_calls.fetch_add(1, std::memory_order_relaxed);
  check_frozen_or_abort("cudaStreamSynchronize");
  return __real_cudaStreamSynchronize(stream);
}

cudaError_t __real_cudaDeviceSynchronize(void);
cudaError_t __wrap_cudaDeviceSynchronize(void) {
  minicomm::g_runtime_gate.cuda_device_sync_calls.fetch_add(1, std::memory_order_relaxed);
  check_frozen_or_abort("cudaDeviceSynchronize");
  return __real_cudaDeviceSynchronize();
}

int __real_socket(int domain, int type, int protocol);
int __wrap_socket(int domain, int type, int protocol) {
  minicomm::g_runtime_gate.socket_calls.fetch_add(1, std::memory_order_relaxed);
  check_frozen_or_abort("socket");
  return __real_socket(domain, type, protocol);
}

int __real_pthread_create(pthread_t* thread, const pthread_attr_t* attr,
                          void* (*start_routine)(void*), void* arg);
int __wrap_pthread_create(pthread_t* thread, const pthread_attr_t* attr,
                          void* (*start_routine)(void*), void* arg) {
  minicomm::g_runtime_gate.pthread_create_calls.fetch_add(1, std::memory_order_relaxed);
  check_frozen_or_abort("pthread_create");
  return __real_pthread_create(thread, attr, start_routine, arg);
}

}  // extern "C"
