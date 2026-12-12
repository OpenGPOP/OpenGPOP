// Open GPU-Parallelised Orbit Propagator (OpenGPOP)
// Copyright (C) 2026 Igor Januszkiewicz, Michał Kiedrzyński
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

#pragma once
#include "gpu_utils/gpu_utils.cuh"
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_runtime_api.h>
#ifdef __CUDACC__
#include <thrust/device_ptr.h>
#include <thrust/fill.h>
#endif
#include <utility>

template <typename T> struct GpopStruct {
    T host;

    template <typename... Args>
    GpopStruct(Args&&... args)
        : host(std::forward<Args>(args)...)
    {
        gpuErrchk(cudaMalloc(&_dev, sizeof(T)));
        gpuErrchk(cudaMemcpy(_dev, &host, sizeof(T), cudaMemcpyHostToDevice));
    }
    ~GpopStruct() { CUDA_SAFE_FREE(_dev); }

    void copyToDev() { gpuErrchk(cudaMemcpy(_dev, &host, sizeof(T), cudaMemcpyHostToDevice)); }

    // Destroys the structure and constructs a new one in its place
    template <typename... Args> void emplace(Args&&... args)
    {
        host.~T();
        new (&host) T(std::forward<Args>(args)...);
        gpuErrchk(cudaMemcpy(_dev, &host, sizeof(T), cudaMemcpyHostToDevice));
    }

    T* dev() const
    {
        assert(_dev);
        return _dev;
    }

    GpopStruct(const GpopStruct&) = delete;
    GpopStruct& operator=(const GpopStruct&) = delete;

private:
    T* _dev = nullptr;
};

template <typename T> struct GpopArrayDev {
    T* ptr = nullptr;
    uint size = 0;

    __host__ void copyOut(void* hostPtr, size_t count, size_t offset = 0) const
    {
        assert(ptr);
        assert(offset + count <= size);
        gpuErrchk(cudaMemcpy(hostPtr, ptr + offset, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    __device__ T& operator[](size_t i) const { return ptr[i]; }
};

template <typename T> struct GpopArray {
    GpopArray() { }
    ~GpopArray()
    {
        if (_isDev) {
            CUDA_SAFE_FREE(_ptr);
        } else {
            delete[] _ptr;
        }
    }

    __host__ void allocDev(uint N)
    {
        assert(!_ptr);
        gpuErrchk(cudaMalloc(&_ptr, N * sizeof(T)));
        _N = N;
        _isDev = true;
    }
    __host__ void allocHost(uint N)
    {
        assert(!_ptr);
        _ptr = new T[N]();
        _N = N;
    };

    __host__ void moveToDev()
    {
        assert(_ptr);
        assert(!_isDev);
        T* hostPtr = _ptr;
        gpuErrchk(cudaMalloc(&_ptr, _N * sizeof(T)));
        gpuErrchk(cudaMemcpy(_ptr, hostPtr, _N * sizeof(T), cudaMemcpyHostToDevice));
        delete[] hostPtr;
        _isDev = true;
    }

    __host__ void moveToHost()
    {
        assert(_ptr);
        assert(_isDev);
        T* hostPtr = new T[_N];
        gpuErrchk(cudaMemcpy(hostPtr, _ptr, _N * sizeof(T), cudaMemcpyDeviceToHost));
        CUDA_SAFE_FREE(_ptr);
        _ptr = hostPtr;
        _isDev = false;
    }

    __host__ static void clone(const GpopArray& src, GpopArray& dst, bool toDev)
    {
        assert(&src != &dst);
        assert(src._ptr && src._N > 0);

        if (dst._ptr) {
            if (dst._isDev) {
                CUDA_SAFE_FREE(dst._ptr);
            } else {
                delete[] dst._ptr;
                dst._ptr = nullptr;
            }
        }

        dst._N = src._N;
        dst._isDev = toDev;
        if (toDev) {
            gpuErrchk(cudaMalloc(&dst._ptr, src._N * sizeof(T)));
            gpuErrchk(cudaMemcpy(dst._ptr, src._ptr, src._N * sizeof(T),
                src._isDev ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice));
        } else {
            dst._ptr = new T[src._N];
            if (src._isDev) {
                gpuErrchk(
                    cudaMemcpy(dst._ptr, src._ptr, src._N * sizeof(T), cudaMemcpyDeviceToHost));
            } else {
                std::copy_n(src._ptr, src._N, dst._ptr);
            }
        }
    }

    __host__ void copyIn(const void* hostPtr, size_t count, size_t offset = 0)
    {
        assert(_ptr);
        assert(offset + count <= _N);
        if (_isDev) {
            gpuErrchk(
                cudaMemcpy(_ptr + offset, hostPtr, count * sizeof(T), cudaMemcpyHostToDevice));
        } else
            std::memcpy(_ptr + offset, hostPtr, count * sizeof(T));
    }

    __host__ void copyOut(void* hostPtr, size_t count, size_t offset = 0) const
    {
        assert(_ptr);
        assert(offset + count <= _N);
        if (_isDev) {
            gpuErrchk(
                cudaMemcpy(hostPtr, _ptr + offset, count * sizeof(T), cudaMemcpyDeviceToHost));
        } else
            std::memcpy(hostPtr, _ptr + offset, count * sizeof(T));
    }

#ifdef __CUDACC__
    __host__ void fill(T value)
    {
        assert(_ptr);
        if (_isDev) {
            thrust::fill_n(thrust::device_pointer_cast(_ptr), _N, value);
        } else
            std::fill_n(_ptr, _N, value);
    }
#endif

    __host__ __device__ bool isDev() const { return _isDev; }
    __host__ __device__ T* data() const { return _ptr; }
    __host__ __device__ T& operator[](size_t i) const { return _ptr[i]; }
    __host__ __device__ uint size() const { return _N; }

    __host__ __device__ operator GpopArrayDev<T>() const
    {
        assert(_ptr && _isDev);
        return { _ptr, _N };
    }

    GpopArray(const GpopArray&) = delete;
    GpopArray& operator=(const GpopArray&) = delete;

private:
    bool _isDev = false;
    T* _ptr = nullptr;
    uint _N = 0;
};

template <typename T, unsigned N> struct GpopVectorCustom {
    T data[N];
    __host__ __device__ T& operator()(unsigned i) { return data[i]; }
    __host__ __device__ const T& operator()(unsigned i) const { return data[i]; }
};
using GpopVector = GpopVectorCustom<double, 3>;

template <typename T, unsigned N, unsigned M> struct GpopMatrixCustom {
    T data[N * M];
    __host__ __device__ T& operator()(unsigned i, unsigned j) { return data[C2IDX(i, j, N)]; }
    __host__ __device__ const T& operator()(unsigned i, unsigned j) const
    {
        return data[C2IDX(i, j, N)];
    }
};
using GpopMatrix = GpopMatrixCustom<double, 3, 3>;

__host__ inline void mul(cublasHandle_t handle, GpopArrayDev<GpopMatrix> A,
    GpopArrayDev<GpopMatrix> B, GpopArrayDev<GpopMatrix> out, bool transposeA = false,
    bool transposeB = false)
{
    assert(A.ptr && B.ptr && out.ptr);
    assert(out.ptr != A.ptr && out.ptr != B.ptr);
    assert(A.size > 0 && B.size > 0);
    assert(A.size == B.size || A.size == 1 || B.size == 1);

    const uint batchCount = std::max(A.size, B.size);
    assert(out.size == batchCount);

    const double alpha = 1.0;
    const double beta = 0.0;
    const long long strideA = (A.size == 1) ? 0 : 9;
    const long long strideB = (B.size == 1) ? 0 : 9;

    cublasErrchk(cublasDgemmStridedBatched(handle, transposeA ? CUBLAS_OP_T : CUBLAS_OP_N,
        transposeB ? CUBLAS_OP_T : CUBLAS_OP_N, 3, 3, 3, &alpha,
        reinterpret_cast<const double*>(A.ptr), 3, strideA,
        reinterpret_cast<const double*>(B.ptr), 3, strideB, &beta,
        reinterpret_cast<double*>(out.ptr), 3, 9, batchCount));
}

__host__ inline void mul(cublasHandle_t handle, GpopArrayDev<GpopMatrix> A,
    GpopArrayDev<GpopVector> x, GpopArrayDev<GpopVector> out, bool transposeA = false,
    int outStride = 1)
{
    assert(A.ptr && x.ptr && out.ptr);
    assert(out.ptr != x.ptr);
    assert(A.size > 0 && x.size > 0);
    assert(A.size == x.size || A.size == 1 || x.size == 1);
    assert(outStride > 0);

    const uint batchCount = std::max(A.size, x.size);
    assert(outStride == 1 ? out.size == batchCount : out.size >= batchCount);

    const double alpha = 1.0;
    const double beta = 0.0;
    const long long strideA = (A.size == 1) ? 0 : 9;
    const long long strideX = (x.size == 1) ? 0 : 3;
    const long long strideOut = static_cast<long long>(outStride) * 3;

    cublasErrchk(cublasDgemvStridedBatched(handle, transposeA ? CUBLAS_OP_T : CUBLAS_OP_N, 3, 3,
        &alpha, reinterpret_cast<const double*>(A.ptr), 3, strideA,
        reinterpret_cast<const double*>(x.ptr), 1, strideX, &beta,
        reinterpret_cast<double*>(out.ptr), 1, strideOut, batchCount));
}
