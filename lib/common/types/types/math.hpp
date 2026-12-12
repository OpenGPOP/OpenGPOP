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
#include "types/arrays.hpp"
#include <algorithm>
#include <cassert>
#include <cublas_v2.h>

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
using GpopMatrix3x9 = GpopMatrixCustom<double, 3, 9>;
using GpopMatrix3x10 = GpopMatrixCustom<double, 3, 10>;
using GpopMatrix10x9 = GpopMatrixCustom<double, 10, 9>;

__host__ inline void mul(cublasHandle_t handle, GpopArrayDevHandle<GpopMatrix> A,
    GpopArrayDevHandle<GpopMatrix> B, GpopArrayDevHandle<GpopMatrix> out, bool transposeA = false,
    bool transposeB = false)
{
    assert(A.data() && B.data() && out.data());
    assert(out.data() != A.data() && out.data() != B.data());
    assert(A.size() > 0 && B.size() > 0);
    assert(A.size() == B.size() || A.size() == 1 || B.size() == 1);

    const uint batchCount = std::max(A.size(), B.size());
    assert(out.size() == batchCount);

    const double alpha = 1.0;
    const double beta = 0.0;
    const long long strideA = (A.size() == 1) ? 0 : 9;
    const long long strideB = (B.size() == 1) ? 0 : 9;

    cublasErrchk(cublasDgemmStridedBatched(handle, transposeA ? CUBLAS_OP_T : CUBLAS_OP_N,
        transposeB ? CUBLAS_OP_T : CUBLAS_OP_N, 3, 3, 3, &alpha,
        reinterpret_cast<const double*>(A.data()), 3, strideA,
        reinterpret_cast<const double*>(B.data()), 3, strideB, &beta,
        reinterpret_cast<double*>(out.data()), 3, 9, batchCount));
}

__host__ inline void mul(cublasHandle_t handle, GpopArrayDevHandle<GpopMatrix> A,
    GpopArrayDevHandle<GpopVector> x, GpopArrayDevHandle<GpopVector> out, bool transposeA = false,
    int outStride = 1)
{
    assert(A.data() && x.data() && out.data());
    assert(out.data() != x.data());
    assert(A.size() > 0 && x.size() > 0);
    assert(A.size() == x.size() || A.size() == 1 || x.size() == 1);
    assert(outStride > 0);

    const uint batchCount = std::max(A.size(), x.size());
    assert(outStride == 1 ? out.size() == batchCount : out.size() >= batchCount);

    const double alpha = 1.0;
    const double beta = 0.0;
    const long long strideA = (A.size() == 1) ? 0 : 9;
    const long long strideX = (x.size() == 1) ? 0 : 3;
    const long long strideOut = static_cast<long long>(outStride) * 3;

    cublasErrchk(cublasDgemvStridedBatched(handle, transposeA ? CUBLAS_OP_T : CUBLAS_OP_N, 3, 3,
        &alpha, reinterpret_cast<const double*>(A.data()), 3, strideA,
        reinterpret_cast<const double*>(x.data()), 1, strideX, &beta,
        reinterpret_cast<double*>(out.data()), 1, strideOut, batchCount));
}