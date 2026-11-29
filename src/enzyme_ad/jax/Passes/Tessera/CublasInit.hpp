#ifndef TESSERA_CUBLAS_INIT_HPP
#define TESSERA_CUBLAS_INIT_HPP

#if defined(ENZYMEJAX_CUDA)
// #include <cublas_v2.h>
// #include <cuda_runtime.h>

#include "third_party/gpus/cuda/include/cublas_v2.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include <cstdlib>


__attribute__((tessera_op("cublas.getHandle()")))
cublasHandle_t* getHandle() {
    int deviceCount = 0;
    cudaError_t error = cudaGetDeviceCount(&deviceCount);
    if (error == cudaSuccess && deviceCount > 0) {
        cublasHandle_t* handle = static_cast<cublasHandle_t*>(std::malloc(sizeof(cublasHandle_t)));
        cublasCreate(handle);
        return handle;
    } else {
        return nullptr;
    }
}
#else
typedef void cublasHandle_t;
__attribute__((tessera_op("cublas.getHandle()")))
cublasHandle_t* getHandle() {
    return nullptr;
}
#endif
#endif // TESSERA_CUBLAS_INIT_HPP
