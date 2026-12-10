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

    __host__ static void makeHostCopy(const GpopArray& src, GpopArray& dst)
    {
        assert(&src != &dst);
        assert(src._ptr && src._N > 0);

        if (dst._ptr) {
            if (dst._isDev) {
                CUDA_SAFE_FREE(dst._ptr);
            } else {
                delete[] dst._ptr;
            }
        }

        dst._ptr = new T[src._N];
        dst._N = src._N;
        dst._isDev = false;
        if (src._isDev) {
            gpuErrchk(cudaMemcpy(dst._ptr, src._ptr, src._N * sizeof(T), cudaMemcpyDeviceToHost));
        } else {
            std::copy_n(src._ptr, src._N, dst._ptr);
        }
    }

    __host__ void memcpy(const void* hostPtr, size_t count)
    {
        assert(_ptr);
        if (_isDev) {
            gpuErrchk(cudaMemcpy(_ptr, hostPtr, count * sizeof(T), cudaMemcpyHostToDevice));
        } else
            std::memcpy(_ptr, hostPtr, count * sizeof(T));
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
