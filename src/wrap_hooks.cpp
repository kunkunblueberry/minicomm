#include <cuda.h>
#include <cuda_runtime.h>
#include <pthread.h>
#include <sys/socket.h>

extern "C" {

void minicomm_on_wrapped_call(int kind, const char* fn_name) noexcept;

cudaError_t __real_cudaMalloc(void** devPtr, size_t size);
cudaError_t __wrap_cudaMalloc(void** devPtr, size_t size) {
  minicomm_on_wrapped_call(0, "cudaMalloc");
  return __real_cudaMalloc(devPtr, size);
}

cudaError_t __real_cudaMallocAsync(void** devPtr, size_t size, cudaStream_t hStream);
cudaError_t __wrap_cudaMallocAsync(void** devPtr, size_t size, cudaStream_t hStream) {
  minicomm_on_wrapped_call(0, "cudaMallocAsync");
  return __real_cudaMallocAsync(devPtr, size, hStream);
}

cudaError_t __real_cudaHostAlloc(void** pHost, size_t size, unsigned int flags);
cudaError_t __wrap_cudaHostAlloc(void** pHost, size_t size, unsigned int flags) {
  minicomm_on_wrapped_call(0, "cudaHostAlloc");
  return __real_cudaHostAlloc(pHost, size, flags);
}

cudaError_t __real_cudaFree(void* devPtr);
cudaError_t __wrap_cudaFree(void* devPtr) {
  minicomm_on_wrapped_call(1, "cudaFree");
  return __real_cudaFree(devPtr);
}

cudaError_t __real_cudaFreeAsync(void* devPtr, cudaStream_t hStream);
cudaError_t __wrap_cudaFreeAsync(void* devPtr, cudaStream_t hStream) {
  minicomm_on_wrapped_call(1, "cudaFreeAsync");
  return __real_cudaFreeAsync(devPtr, hStream);
}

CUresult __real_cuMemAlloc_v2(CUdeviceptr* dptr, size_t bytesize);
CUresult __wrap_cuMemAlloc_v2(CUdeviceptr* dptr, size_t bytesize) {
  minicomm_on_wrapped_call(0, "cuMemAlloc_v2");
  return __real_cuMemAlloc_v2(dptr, bytesize);
}

CUresult __real_cuMemFree_v2(CUdeviceptr dptr);
CUresult __wrap_cuMemFree_v2(CUdeviceptr dptr) {
  minicomm_on_wrapped_call(1, "cuMemFree_v2");
  return __real_cuMemFree_v2(dptr);
}

CUresult __real_cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size,
                            const CUmemAllocationProp* prop, unsigned long long flags);
CUresult __wrap_cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size,
                            const CUmemAllocationProp* prop, unsigned long long flags) {
  minicomm_on_wrapped_call(2, "cuMemCreate");
  return __real_cuMemCreate(handle, size, prop, flags);
}

CUresult __real_cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment,
                                    CUdeviceptr addr, unsigned long long flags);
CUresult __wrap_cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment,
                                    CUdeviceptr addr, unsigned long long flags) {
  minicomm_on_wrapped_call(3, "cuMemAddressReserve");
  return __real_cuMemAddressReserve(ptr, size, alignment, addr, flags);
}

CUresult __real_cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                         CUmemGenericAllocationHandle handle, unsigned long long flags);
CUresult __wrap_cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                         CUmemGenericAllocationHandle handle, unsigned long long flags) {
  minicomm_on_wrapped_call(3, "cuMemMap");
  return __real_cuMemMap(ptr, size, offset, handle, flags);
}

CUresult __real_cuMemUnmap(CUdeviceptr ptr, size_t size);
CUresult __wrap_cuMemUnmap(CUdeviceptr ptr, size_t size) {
  minicomm_on_wrapped_call(3, "cuMemUnmap");
  return __real_cuMemUnmap(ptr, size);
}

cudaError_t __real_cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  minicomm_on_wrapped_call(4, "cudaMemcpy");
  return __real_cudaMemcpy(dst, src, count, kind);
}

cudaError_t __real_cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind,
                                   cudaStream_t stream);
cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind,
                                   cudaStream_t stream) {
  if (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDefault) {
    minicomm_on_wrapped_call(5, "cudaMemcpyAsync(D2H)");
  }
  return __real_cudaMemcpyAsync(dst, src, count, kind, stream);
}

cudaError_t __real_cudaMemcpyAsync_ptsz(void* dst, const void* src, size_t count,
                                        cudaMemcpyKind kind, cudaStream_t stream);
cudaError_t __wrap_cudaMemcpyAsync_ptsz(void* dst, const void* src, size_t count,
                                        cudaMemcpyKind kind, cudaStream_t stream) {
  if (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDefault) {
    minicomm_on_wrapped_call(5, "cudaMemcpyAsync_ptsz(D2H)");
  }
  return __real_cudaMemcpyAsync_ptsz(dst, src, count, kind, stream);
}

cudaError_t __real_cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                                     size_t width, size_t height, cudaMemcpyKind kind,
                                     cudaStream_t stream);
cudaError_t __wrap_cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                                     size_t width, size_t height, cudaMemcpyKind kind,
                                     cudaStream_t stream) {
  if (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDefault) {
    minicomm_on_wrapped_call(5, "cudaMemcpy2DAsync(D2H)");
  }
  return __real_cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream);
}

cudaError_t __real_cudaMemcpy2DAsync_ptsz(void* dst, size_t dpitch, const void* src, size_t spitch,
                                          size_t width, size_t height, cudaMemcpyKind kind,
                                          cudaStream_t stream);
cudaError_t __wrap_cudaMemcpy2DAsync_ptsz(void* dst, size_t dpitch, const void* src, size_t spitch,
                                          size_t width, size_t height, cudaMemcpyKind kind,
                                          cudaStream_t stream) {
  if (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDefault) {
    minicomm_on_wrapped_call(5, "cudaMemcpy2DAsync_ptsz(D2H)");
  }
  return __real_cudaMemcpy2DAsync_ptsz(dst, dpitch, src, spitch, width, height, kind, stream);
}

cudaError_t __real_cudaMemset(void* devPtr, int value, size_t count);
cudaError_t __wrap_cudaMemset(void* devPtr, int value, size_t count) {
  minicomm_on_wrapped_call(6, "cudaMemset");
  return __real_cudaMemset(devPtr, value, count);
}

cudaError_t __real_cudaMemset2D(void* devPtr, size_t pitch, int value, size_t width, size_t height);
cudaError_t __wrap_cudaMemset2D(void* devPtr, size_t pitch, int value, size_t width,
                                size_t height) {
  minicomm_on_wrapped_call(6, "cudaMemset2D");
  return __real_cudaMemset2D(devPtr, pitch, value, width, height);
}

cudaError_t __real_cudaMemset3D(struct cudaPitchedPtr pitchedDevPtr, int value,
                                struct cudaExtent extent);
cudaError_t __wrap_cudaMemset3D(struct cudaPitchedPtr pitchedDevPtr, int value,
                                struct cudaExtent extent) {
  minicomm_on_wrapped_call(6, "cudaMemset3D");
  return __real_cudaMemset3D(pitchedDevPtr, value, extent);
}

cudaError_t __real_cudaStreamSynchronize(cudaStream_t stream);
cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
  minicomm_on_wrapped_call(7, "cudaStreamSynchronize");
  return __real_cudaStreamSynchronize(stream);
}

cudaError_t __real_cudaEventSynchronize(cudaEvent_t event);
cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t event) {
  minicomm_on_wrapped_call(7, "cudaEventSynchronize");
  return __real_cudaEventSynchronize(event);
}

cudaError_t __real_cudaDeviceSynchronize(void);
cudaError_t __wrap_cudaDeviceSynchronize(void) {
  minicomm_on_wrapped_call(8, "cudaDeviceSynchronize");
  return __real_cudaDeviceSynchronize();
}

CUresult __real_cuStreamSynchronize(CUstream hStream);
CUresult __wrap_cuStreamSynchronize(CUstream hStream) {
  minicomm_on_wrapped_call(7, "cuStreamSynchronize");
  return __real_cuStreamSynchronize(hStream);
}

CUresult __real_cuEventSynchronize(CUevent hEvent);
CUresult __wrap_cuEventSynchronize(CUevent hEvent) {
  minicomm_on_wrapped_call(7, "cuEventSynchronize");
  return __real_cuEventSynchronize(hEvent);
}

CUresult __real_cuCtxSynchronize(void);
CUresult __wrap_cuCtxSynchronize(void) {
  minicomm_on_wrapped_call(8, "cuCtxSynchronize");
  return __real_cuCtxSynchronize();
}

int __real_socket(int domain, int type, int protocol);
int __wrap_socket(int domain, int type, int protocol) {
  minicomm_on_wrapped_call(9, "socket");
  return __real_socket(domain, type, protocol);
}

int __real_pthread_create(pthread_t* thread, const pthread_attr_t* attr,
                          void* (*start_routine)(void*), void* arg);
int __wrap_pthread_create(pthread_t* thread, const pthread_attr_t* attr,
                          void* (*start_routine)(void*), void* arg) {
  minicomm_on_wrapped_call(10, "pthread_create");
  return __real_pthread_create(thread, attr, start_routine, arg);
}

}  // extern "C"
