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
#include <vector>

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
        copyToDev();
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
    __host__ __device__ GpopArrayDevHandle() = default;
    __host__ __device__ GpopArrayDevHandle(T* ptr, uint size)
        : _ptr(ptr)
        , _size(size)
    {
    }

    __host__ void copyOut(void* hostPtr, size_t count, size_t offset = 0) const
    {
        assert(_ptr);
        assert(offset + count <= _size);
        gpuErrchk(cudaMemcpy(hostPtr, _ptr + offset, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    __host__ void copyOut(void* hostPtr) const { copyOut(hostPtr, _size, 0); }

    __host__ __device__ T* data() const { return _ptr; }
    __host__ __device__ uint size() const { return _size; }
    __host__ __device__ T& operator[](size_t i) const { return _ptr[i]; }

private:
    T* _ptr = nullptr;
    uint _size = 0;
};

template <typename T> struct GpopArrayHost;
template <typename T> struct GpopArrayDev;

template <typename T> struct GpopArrayHost {
    GpopArrayHost() = default;
    explicit GpopArrayHost(uint N) { alloc(N); }
    ~GpopArrayHost() { delete[] _ptr; }

    __host__ void alloc(uint N)
    {
        assert(!_ptr);
        _ptr = new T[N]();
        _N = N;
    }
    __host__ void free()
    {
        delete[] _ptr;
        _ptr = nullptr;
        _N = 0;
    }

    __host__ void cloneTo(GpopArrayDev<T>& dst) const;

    __host__ void copyIn(const void* hostPtr, size_t count, size_t offset = 0)
    {
        assert(_ptr);
        assert(offset + count <= _N);
        std::memcpy(_ptr + offset, hostPtr, count * sizeof(T));
    }

    __host__ void copyIn(const void* hostPtr) { copyIn(hostPtr, _N, 0); }
    __host__ void copyIn(const std::vector<T>& vec) { copyIn(vec.data(), vec.size(), 0); }

    __host__ void copyOut(void* hostPtr, size_t count, size_t offset = 0) const
    {
        assert(_ptr);
        assert(offset + count <= _N);
        std::memcpy(hostPtr, _ptr + offset, count * sizeof(T));
    }

    __host__ void copyOut(void* hostPtr) const { copyOut(hostPtr, _N, 0); }

    __host__ void fill(T value)
    {
        assert(_ptr);
        std::fill_n(_ptr, _N, value);
    }

    __host__ __device__ T* data() const { return _ptr; }
    __host__ __device__ T& operator[](size_t i) const { return _ptr[i]; }
    __host__ __device__ uint size() const { return _N; }

    GpopArrayHost(const GpopArrayHost&) = delete;
    GpopArrayHost& operator=(const GpopArrayHost&) = delete;

private:
    T* _ptr = nullptr;
    uint _N = 0;
};

template <typename T> struct GpopArrayDev {
    GpopArrayDev() = default;
    explicit GpopArrayDev(uint N) { alloc(N); }
    ~GpopArrayDev() { CUDA_SAFE_FREE(_ptr); }

    __host__ void alloc(uint N)
    {
        assert(!_ptr);
        gpuErrchk(cudaMalloc(&_ptr, N * sizeof(T)));
        _N = N;
    }

    __host__ void free()
    {
        CUDA_SAFE_FREE(_ptr);
        _N = 0;
    }

    __host__ void cloneTo(GpopArrayHost<T>& dst) const
    {
        assert(_ptr && _N > 0);

        dst.free();
        dst.alloc(_N);
        copyOut(dst.data(), _N);
    }

    __host__ void copyIn(const void* hostPtr, size_t count, size_t offset = 0)
    {
        assert(_ptr);
        assert(offset + count <= _N);
        gpuErrchk(cudaMemcpy(_ptr + offset, hostPtr, count * sizeof(T), cudaMemcpyHostToDevice));
    }

    __host__ void copyIn(const void* hostPtr) { copyIn(hostPtr, _N, 0); }
    __host__ void copyIn(const std::vector<T>& vec) { copyIn(vec.data(), vec.size(), 0); }

    __host__ void copyOut(void* hostPtr, size_t count, size_t offset = 0) const
    {
        assert(_ptr);
        assert(offset + count <= _N);
        gpuErrchk(cudaMemcpy(hostPtr, _ptr + offset, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    __host__ void copyOut(void* hostPtr) const { copyOut(hostPtr, _N, 0); }

#ifdef __CUDACC__
    __host__ void fill(T value)
    {
        assert(_ptr);
        thrust::fill_n(thrust::device_pointer_cast(_ptr), _N, value);
    }
#endif
    __host__ __device__ T* data() const { return _ptr; }
    __host__ __device__ T& operator[](size_t i) const { return _ptr[i]; }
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
