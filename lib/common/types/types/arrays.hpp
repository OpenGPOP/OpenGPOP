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

// Owns a host-side struct alongside a mirrored device copy.
template <typename T> struct GpopStruct {
    T host;

    // Constructs the host instance and allocates/copies it to the device.
    template <typename... Args>
    GpopStruct(Args&&... args)
        : host(std::forward<Args>(args)...)
    {
        gpuErrchk(cudaMalloc(&_dev, sizeof(T)));
        gpuErrchk(cudaMemcpy(_dev, &host, sizeof(T), cudaMemcpyHostToDevice));
    }
    ~GpopStruct() { CUDA_SAFE_FREE(_dev); }

    // Copies the current host struct bytes to the device copy.
    void copyToDev() { gpuErrchk(cudaMemcpy(_dev, &host, sizeof(T), cudaMemcpyHostToDevice)); }

    // Destroys the structure, constructs a new one in its place, and syncs to device.
    template <typename... Args> void emplace(Args&&... args)
    {
        host.~T();
        new (&host) T(std::forward<Args>(args)...);
        copyToDev();
    }

    // Returns the device pointer to the mirrored struct.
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

// Non-owning view of a device array, safe to pass to CUDA kernels by value.
template <typename T> struct GpopArrayDevHandle {
    __host__ __device__ GpopArrayDevHandle() = default;
    __host__ __device__ GpopArrayDevHandle(T* ptr, uint size)
        : _ptr(ptr)
        , _size(size)
    {
    }

    // Copies `count` elements starting at `offset` from device to `hostPtr`.
    __host__ void copyOut(void* hostPtr, size_t count, size_t offset = 0) const
    {
        assert(_ptr);
        assert(offset + count <= _size);
        gpuErrchk(cudaMemcpy(hostPtr, _ptr + offset, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    // Copies the entire device array to `hostPtr`.
    __host__ void copyOut(void* hostPtr) const { copyOut(hostPtr, _size, 0); }

    // Returns the underlying device pointer.
    __host__ __device__ T* data() const { return _ptr; }

    // Returns the number of elements in the array.
    __host__ __device__ uint size() const { return _size; }

    // Indexes into the array.
    __host__ __device__ T& operator[](size_t i) const { return _ptr[i]; }

private:
    T* _ptr = nullptr;
    uint _size = 0;
};

template <typename T> struct GpopArrayHost;
template <typename T> struct GpopArrayDev;

// Owning host-side heap array.
template <typename T> struct GpopArrayHost {
    GpopArrayHost() = default;

    // Constructs and zero-allocates `N` elements on the host.
    explicit GpopArrayHost(uint N) { alloc(N); }
    ~GpopArrayHost() { delete[] _ptr; }

    // Allocates `N` value-initialized elements on the host (must not already be allocated).
    __host__ void alloc(uint N)
    {
        assert(!_ptr);
        _ptr = new T[N]();
        _N = N;
    }

    // Frees the host allocation and resets size to 0.
    __host__ void free()
    {
        delete[] _ptr;
        _ptr = nullptr;
        _N = 0;
    }

    // Reallocates `dst` on the device and copies all elements into it.
    __host__ void cloneTo(GpopArrayDev<T>& dst) const;

    // Copies `count` elements from `hostPtr` into this array starting at `offset`.
    __host__ void copyIn(const void* hostPtr, size_t count, size_t offset = 0)
    {
        assert(_ptr);
        assert(offset + count <= _N);
        std::memcpy(_ptr + offset, hostPtr, count * sizeof(T));
    }

    // Copies `size()` elements from `hostPtr` into this array.
    __host__ void copyIn(const void* hostPtr) { copyIn(hostPtr, _N, 0); }

    // Copies all elements from `vec` into this array starting at index 0.
    __host__ void copyIn(const std::vector<T>& vec) { copyIn(vec.data(), vec.size(), 0); }

    // Copies `count` elements starting at `offset` out to `hostPtr`.
    __host__ void copyOut(void* hostPtr, size_t count, size_t offset = 0) const
    {
        assert(_ptr);
        assert(offset + count <= _N);
        std::memcpy(hostPtr, _ptr + offset, count * sizeof(T));
    }

    // Copies the entire array out to `hostPtr`.
    __host__ void copyOut(void* hostPtr) const { copyOut(hostPtr, _N, 0); }

    // Sets all elements in the array to `value`.
    __host__ void fill(T value)
    {
        assert(_ptr);
        std::fill_n(_ptr, _N, value);
    }

    // Returns the underlying host pointer.
    __host__ __device__ T* data() const { return _ptr; }

    // Indexes into the array.
    __host__ __device__ T& operator[](size_t i) const { return _ptr[i]; }

    // Returns the number of allocated elements.
    __host__ __device__ uint size() const { return _N; }

    GpopArrayHost(const GpopArrayHost&) = delete;
    GpopArrayHost& operator=(const GpopArrayHost&) = delete;

private:
    T* _ptr = nullptr;
    uint _N = 0;
};

// Owning device-side CUDA array.
template <typename T> struct GpopArrayDev {
    GpopArrayDev() = default;

    // Constructs and allocates `N` elements on the device.
    explicit GpopArrayDev(uint N) { alloc(N); }
    ~GpopArrayDev() { CUDA_SAFE_FREE(_ptr); }

    // Allocates `N` uninitialized elements on the device (must not already be allocated).
    __host__ void alloc(uint N)
    {
        assert(!_ptr);
        gpuErrchk(cudaMalloc(&_ptr, N * sizeof(T)));
        _N = N;
    }

    // Frees the device allocation and resets size to 0.
    __host__ void free()
    {
        CUDA_SAFE_FREE(_ptr);
        _N = 0;
    }

    // Reallocates `dst` on the host and copies all elements from device into it.
    __host__ void cloneTo(GpopArrayHost<T>& dst) const
    {
        assert(_ptr && _N > 0);

        dst.free();
        dst.alloc(_N);
        copyOut(dst.data(), _N);
    }

    // Copies `count` elements from `hostPtr` to the device starting at `offset`.
    __host__ void copyIn(const void* hostPtr, size_t count, size_t offset = 0)
    {
        assert(_ptr);
        assert(offset + count <= _N);
        gpuErrchk(cudaMemcpy(_ptr + offset, hostPtr, count * sizeof(T), cudaMemcpyHostToDevice));
    }

    // Copies `size()` elements from `hostPtr` to the device.
    __host__ void copyIn(const void* hostPtr) { copyIn(hostPtr, _N, 0); }

    // Copies all elements from `vec` to the device starting at index 0.
    __host__ void copyIn(const std::vector<T>& vec) { copyIn(vec.data(), vec.size(), 0); }

    // Copies `count` elements starting at `offset` from device to `hostPtr`.
    __host__ void copyOut(void* hostPtr, size_t count, size_t offset = 0) const
    {
        assert(_ptr);
        assert(offset + count <= _N);
        gpuErrchk(cudaMemcpy(hostPtr, _ptr + offset, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    // Copies the entire device array to `hostPtr`.
    __host__ void copyOut(void* hostPtr) const { copyOut(hostPtr, _N, 0); }

#ifdef __CUDACC__
    // Sets all elements on the device to `value`.
    __host__ void fill(T value)
    {
        assert(_ptr);
        thrust::fill_n(thrust::device_pointer_cast(_ptr), _N, value);
    }
#endif

    // Returns the underlying device pointer.
    __host__ __device__ T* data() const { return _ptr; }

    // Indexes into the array (caller must ensure device execution context).
    __host__ __device__ T& operator[](size_t i) const { return _ptr[i]; }

    // Returns the number of allocated elements.
    __host__ __device__ uint size() const { return _N; }

    // Implicitly creates a non-owning device handle for passing to kernels.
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
