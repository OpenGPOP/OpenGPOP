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

template <typename T> struct GpopArrayDevHandle {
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

template <typename T> struct GpopArrayHostHandle {
    T* ptr = nullptr;
    uint size = 0;

    __host__ T& operator[](size_t i) const { return ptr[i]; }
};

template <typename T> struct GpopArrayHost;
template <typename T> struct GpopArrayDev;

template <typename T> struct IGpopArray {
    virtual ~IGpopArray() = default;

    __host__ virtual void alloc(uint N) = 0;
    __host__ virtual void free() = 0;
    __host__ virtual void cloneTo(GpopArrayHost<T>& dst) const = 0;
    __host__ virtual void cloneTo(GpopArrayDev<T>& dst) const = 0;
    __host__ virtual void copyIn(const void* hostPtr, size_t count, size_t offset = 0) = 0;
    __host__ virtual void copyOut(void* hostPtr, size_t count, size_t offset = 0) const = 0;
};

template <typename T> struct GpopArrayHost : public IGpopArray<T> {
    GpopArrayHost() { }
    ~GpopArrayHost() override { delete[] _ptr; }

    __host__ void alloc(uint N) override
    {
        assert(!_ptr);
        _ptr = new T[N]();
        _N = N;
    }
    __host__ void free() override
    {
        delete[] _ptr;
        _ptr = nullptr;
        _N = 0;
    }

    __host__ void cloneTo(GpopArrayHost& dst) const override
    {
        assert(this != &dst);
        assert(_ptr && _N > 0);

        dst.free();
        dst.alloc(_N);
        std::copy_n(_ptr, _N, dst._ptr);
    }

    __host__ void cloneTo(GpopArrayDev<T>& dst) const override;

    __host__ void copyIn(const void* hostPtr, size_t count, size_t offset = 0) override
    {
        assert(_ptr);
        assert(offset + count <= _N);
        std::memcpy(_ptr + offset, hostPtr, count * sizeof(T));
    }

    __host__ void copyOut(void* hostPtr, size_t count, size_t offset = 0) const override
    {
        assert(_ptr);
        assert(offset + count <= _N);
        std::memcpy(hostPtr, _ptr + offset, count * sizeof(T));
    }

    __host__ void fill(T value)
    {
        assert(_ptr);
        std::fill_n(_ptr, _N, value);
    }

    __host__ __device__ T* data() const { return _ptr; }
    __host__ T& operator[](size_t i) const { return _ptr[i]; }
    __host__ __device__ uint size() const { return _N; }

    __host__ operator GpopArrayHostHandle<T>() const
    {
        assert(_ptr);
        return { _ptr, _N };
    }

    GpopArrayHost(const GpopArrayHost&) = delete;
    GpopArrayHost& operator=(const GpopArrayHost&) = delete;

private:
    T* _ptr = nullptr;
    uint _N = 0;
};

template <typename T> struct GpopArrayDev : public IGpopArray<T> {
    GpopArrayDev() { }
    ~GpopArrayDev() override { CUDA_SAFE_FREE(_ptr); }

    __host__ void alloc(uint N) override
    {
        assert(!_ptr);
        gpuErrchk(cudaMalloc(&_ptr, N * sizeof(T)));
        _N = N;
    }

    __host__ void free() override
    {
        CUDA_SAFE_FREE(_ptr);
        _N = 0;
    }

    __host__ void cloneTo(GpopArrayDev& dst) const override
    {
        assert(this != &dst);
        assert(_ptr && _N > 0);

        dst.free();
        dst.alloc(_N);
        gpuErrchk(cudaMemcpy(dst._ptr, _ptr, _N * sizeof(T), cudaMemcpyDeviceToDevice));
    }

    __host__ void cloneTo(GpopArrayHost<T>& dst) const override
    {
        assert(_ptr && _N > 0);

        dst.free();
        dst.alloc(_N);
        copyOut(dst.data(), _N);
    }

    __host__ void copyIn(const void* hostPtr, size_t count, size_t offset = 0) override
    {
        assert(_ptr);
        assert(offset + count <= _N);
        gpuErrchk(cudaMemcpy(_ptr + offset, hostPtr, count * sizeof(T), cudaMemcpyHostToDevice));
    }

    __host__ void copyOut(void* hostPtr, size_t count, size_t offset = 0) const override
    {
        assert(_ptr);
        assert(offset + count <= _N);
        gpuErrchk(cudaMemcpy(hostPtr, _ptr + offset, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

#ifdef __CUDACC__
    __host__ void fill(T value)
    {
        assert(_ptr);
        thrust::fill_n(thrust::device_pointer_cast(_ptr), _N, value);
    }
#endif
    __host__ __device__ T* data() const { return _ptr; }
    __device__ T& operator[](size_t i) const { return _ptr[i]; }
    __host__ __device__ uint size() const { return _N; }

    __host__ operator GpopArrayDevHandle<T>() const
    {
        assert(_ptr);
        return { _ptr, _N };
    }

    GpopArrayDev(const GpopArrayDev&) = delete;
    GpopArrayDev& operator=(const GpopArrayDev&) = delete;

private:
    T* _ptr = nullptr;
    uint _N = 0;
};

template <typename T> __host__ inline void GpopArrayHost<T>::cloneTo(GpopArrayDev<T>& dst) const
{
    assert(_ptr && _N > 0);

    dst.free();
    dst.alloc(_N);
    dst.copyIn(_ptr, _N);
}

template <typename T> struct GpopArrayDyn : public IGpopArray<T> {
    GpopArrayDyn() = default;

    __host__ void alloc(uint N) override { _current->alloc(N); }
    __host__ void free() override { _current->free(); }

    __host__ void makeDev()
    {
        assert(!_isDev);
        _isDev = true;
        _current = &_dev;
        if (_host.size() != 0) {
            _host.cloneTo(_dev);
            _host.free();
        }
    }

    __host__ void makeHost()
    {
        assert(_isDev);
        _isDev = false;
        _current = &_host;
        if (_dev.size() != 0) {
            _dev.cloneTo(_host);
            _dev.free();
        }
    }

    __host__ void cloneTo(GpopArrayHost<T>& dst) const override { _current->cloneTo(dst); }
    __host__ void cloneTo(GpopArrayDev<T>& dst) const override { _current->cloneTo(dst); }

    __host__ void cloneTo(GpopArrayDyn& dst) const
    {
        assert(this != &dst);
        if (dst._isDev)
            cloneTo(dst._dev);
        else
            cloneTo(dst._host);
    }

    __host__ void copyIn(const void* hostPtr, size_t count, size_t offset = 0) override
    {
        _current->copyIn(hostPtr, count, offset);
    }

    __host__ void copyOut(void* hostPtr, size_t count, size_t offset = 0) const override
    {
        _current->copyOut(hostPtr, count, offset);
    }

#ifdef __CUDACC__
    __host__ void fill(T value)
    {
        if (_isDev)
            _dev.fill(value);
        else
            _host.fill(value);
    }
#endif

    __host__ __device__ bool isDev() const { return _isDev; }
    __host__ __device__ T* data() const { return _isDev ? _dev.data() : _host.data(); }
    __host__ __device__ uint size() const { return _isDev ? _dev.size() : _host.size(); }

    __host__ __device__ T& operator[](size_t i) const
    {
#ifdef __CUDA_ARCH__
        assert(_isDev);
        return _dev[i];
#else
        assert(!_isDev);
        return _host[i];
#endif
    }

    __host__ operator GpopArrayDevHandle<T>() const
    {
        assert(_isDev);
        return _dev;
    }

    __host__ operator GpopArrayHostHandle<T>() const
    {
        assert(!_isDev);
        return _host;
    }

    GpopArrayDyn(const GpopArrayDyn&) = delete;
    GpopArrayDyn& operator=(const GpopArrayDyn&) = delete;

private:
    GpopArrayHost<T> _host;
    GpopArrayDev<T> _dev;
    IGpopArray<T>* _current = &_host;
    bool _isDev = false;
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

__host__ inline void mul(cublasHandle_t handle, GpopArrayDevHandle<GpopMatrix> A,
    GpopArrayDevHandle<GpopMatrix> B, GpopArrayDevHandle<GpopMatrix> out, bool transposeA = false,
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
        reinterpret_cast<const double*>(A.ptr), 3, strideA, reinterpret_cast<const double*>(B.ptr),
        3, strideB, &beta, reinterpret_cast<double*>(out.ptr), 3, 9, batchCount));
}

__host__ inline void mul(cublasHandle_t handle, GpopArrayDevHandle<GpopMatrix> A,
    GpopArrayDevHandle<GpopVector> x, GpopArrayDevHandle<GpopVector> out, bool transposeA = false,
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
