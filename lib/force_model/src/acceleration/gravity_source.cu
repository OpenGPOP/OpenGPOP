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

#include "force_model/acceleration/gravity_source.cuh"
#include "force_model/utility/dataset_loaders.cuh"
#include "gpu_utils/gpu_utils.cuh"
#include <cmath>
#include <cstring>
#include <thrust/execution_policy.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>

//                end of segment -> |
// in  = 0 1 2 3 4 5 6 7 8 9 ... N-1 N N+1 N+2 ...
// out = 0 0 0 0 0 0 0 0 0 0 ...  0  1  1   1  ...
struct SegmentLambda {
    int N;
    SegmentLambda(int N)
        : N(N)
    {
    }
    __host__ __device__ int operator()(int i) const { return i / N; }
};

//                          end of cycle -> |
// in  = 0 1 2 3 4 5 6 7 8 9 ...  i  ...  j  j+1 j+2 j+3 j+4 ...
// out = 0 1 1 2 2 2 3 3 3 3 ... N-1 ... N-1  0   1   1   2  ...
// where j = i + N - 1
struct TriangularCyclicLambda {
    const int N;
    const int cycleLength;
    TriangularCyclicLambda(int N)
        : N(N)
        , cycleLength(N * (N + 1) / 2) // arithmetic series
    {
    }
    __host__ __device__ int operator()(int i) const
    {
        int cycleIndex = i % cycleLength;

        // since it's an arithmetic series, we're looking for a positive solution to x(x+1)/2 == N
        double x = (sqrt(8.0 * cycleIndex + 1.0) - 1.0) / 2.0;
        return (int)floor(x);
    }
};

void GravitySource::Initialize()
{
    DatasetLoaders::LoadGravityModel(_dsFiles.gravityModel, _dataset.host);
    auto& d = _dataset.host;
    size_t size = TRI_SIZE(d.N);

    // C and S coefficients
    d.Cnm.makeDev();
    d.Snm.makeDev();

    // Time-variable flag
    d.is_gfct.makeDev();

    // Reference epoch
    d.t0_mjd.makeDev();

    // Secular trends
    d.trnd_C.makeDev();
    d.trnd_S.makeDev();

    // Annual periodic coefficients (1.0 yr)
    d.acos1_C.makeDev();
    d.asin1_C.makeDev();
    d.acos1_S.makeDev();
    d.asin1_S.makeDev();

    // Semi-annual periodic coefficients (0.5 yr)
    d.acos05_C.makeDev();
    d.asin05_C.makeDev();
    d.acos05_S.makeDev();
    d.asin05_S.makeDev();

    // Calculate the delta function and the diagonal of the normalized derived Legendre functions.
    std::vector<double> delta(d.N);
    std::vector<double> P_bar(size);
    memset(P_bar.data(), 0xEE, sizeof(double) * size);
    P_bar[TRI_C2IDX(0, 0)] = 1;
    P_bar[TRI_C2IDX(1, 1)] = sqrt(3);
    // delta[0] stays invalid but it will never be used
    delta[1] = sqrt(3);
    for (int i = 2; i < d.N; i++) {
        auto previous = P_bar[TRI_C2IDX(i - 1, i - 1)];
        double tmp = 2.0 * (double)i + 1.0;
        P_bar[TRI_C2IDX(i, i)] = previous * sqrt(tmp / (2.0 * (double)i)); // eq. 7-8
        delta[i] = previous * sqrt(tmp); // eq. 7-15
    }
    d.delta.alloc(d.N);
    d.delta.copyIn(delta.data(), delta.size());
    d.P_bar.alloc(size * _numEntities);
    d.P_bar.copyIn(P_bar.data(), P_bar.size());

    // Allocate and compute the rest of auxiliary coefficients
    d.xi.alloc(size);
    d.eta.alloc(size);
    d.zeta.alloc(size);

    // Allocate temporary vectors and arrays used for computations
    d.Cm_bar.alloc(_numEntities * d.N);
    d.Sm_bar.alloc(_numEntities * d.N);

    size = _numEntities * TRI_SIZE(d.N);
    d.G.alloc(size);
    d.K.alloc(size);
    d.H.alloc(size);
    d.J.alloc(size);

    size = _numEntities * d.N;
    d.G_temp.alloc(size);
    d.K_temp.alloc(size);
    d.H_temp.alloc(size);
    d.J_temp.alloc(size);

    _dataset.copyToDev();

    _positionInITRS.alloc(_numEntities);
    _accelerationInITRS.alloc(_numEntities);

    int threadsPerBlock = 256;
    int blockCount = TRI_SIZE(d.N) / threadsPerBlock + 1;
    ComputeAuxiliaryCoefficientsKernel<<<blockCount, threadsPerBlock>>>(_dataset.dev());
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());

    // Make copies of Pbar diagonal for all entities, for simplicity
    blockCount = (_numEntities - 1) / threadsPerBlock + 1;
    PopulatePbarDiagonalKernel<<<blockCount, threadsPerBlock>>>(_dataset.dev(), _numEntities);
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());
}

void GravitySource::ComputeAcceleration(GpopArrayDevHandle<GpopVector> devPosition,
    GpopArrayDevHandle<GpopVector> devVelocity, int stepNum, GpopArrayDevHandle<GpopVector> out,
    int outStride)
{
    auto timePoint = _time_points->GetParametersDev(stepNum);
    GpopArrayDevHandle<GpopMatrix> itrsToGcrs { timePoint.ITRS_to_GCRS, 1 };

    // Change position frame from GCRS to ITRS (using the transpose)
    mul(*_handle, itrsToGcrs, devPosition, _positionInITRS, true);

    // Compute the table of normalized derived Legendre polynomials (Pbar)
    int threadsPerBlock = 256;
    int numOfThreads = _numEntities * _dataset.host.N;
    int blockCount = numOfThreads / threadsPerBlock + 1;
    ComputePbarKernel<<<blockCount, threadsPerBlock>>>(
        _dataset.dev(), _positionInITRS, _numEntities);

    // Compute Cm_bar and Sm_bar tables
    numOfThreads = _numEntities;
    blockCount = numOfThreads / threadsPerBlock + 1;
    ComputeCmSmKernel<<<blockCount, threadsPerBlock>>>(
        _dataset.dev(), _positionInITRS, _numEntities);

    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());

    SumM(timePoint.mjd);
    SumN();

    // Calculate acceleration
    numOfThreads = _numEntities;
    blockCount = numOfThreads / threadsPerBlock + 1;
    CalculateAcceleration<<<blockCount, threadsPerBlock>>>(
        _dataset.dev(), _positionInITRS, _numEntities, _accelerationInITRS);
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());

    // Change acceleration frame from ITRS to GCRS and save to the summation matrix
    mul(*_handle, itrsToGcrs, _accelerationInITRS, out, false, outStride);
}

void GravitySource::SumM(double* devMjd)
{
    // Prepare M summation
    int threadsPerBlock = 256;
    int numOfThreads = _numEntities * TRI_SIZE(_dataset.host.N);
    int blockCount = numOfThreads / threadsPerBlock + 1;
    PrepareMSumKernel<<<blockCount, threadsPerBlock>>>(_dataset.dev(), _numEntities, devMjd);
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());

    // Sum M (eq. 4-11)
    auto counting_iter = thrust::make_counting_iterator(0);
    auto key_iter
        = thrust::make_transform_iterator(counting_iter, TriangularCyclicLambda(_dataset.host.N));

    auto arraySize = _numEntities * TRI_SIZE(_dataset.host.N);
    thrust::reduce_by_key(thrust::device, key_iter, key_iter + arraySize, _dataset.host.G.data(),
        thrust::make_discard_iterator(), _dataset.host.G_temp.data());
    thrust::reduce_by_key(thrust::device, key_iter, key_iter + arraySize, _dataset.host.H.data(),
        thrust::make_discard_iterator(), _dataset.host.H_temp.data());
    thrust::reduce_by_key(thrust::device, key_iter, key_iter + arraySize, _dataset.host.J.data(),
        thrust::make_discard_iterator(), _dataset.host.J_temp.data());
    thrust::reduce_by_key(thrust::device, key_iter, key_iter + arraySize, _dataset.host.K.data(),
        thrust::make_discard_iterator(), _dataset.host.K_temp.data());
}

void GravitySource::SumN()
{
    // Prepare N summation
    int threadsPerBlock = 256;
    int numOfThreads = _numEntities;
    int blockCount = numOfThreads / threadsPerBlock + 1;
    PrepareNSumKernel<<<blockCount, threadsPerBlock>>>(
        _dataset.dev(), _positionInITRS, _numEntities);
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());

    // Sum N (eq. 4-12)
    auto counting_iter = thrust::make_counting_iterator(0);
    auto key_iter = thrust::make_transform_iterator(counting_iter, SegmentLambda(_dataset.host.N));
    auto arraySize = _numEntities * _dataset.host.N;
    thrust::reduce_by_key(thrust::device, key_iter, key_iter + arraySize,
        _dataset.host.G_temp.data(), thrust::make_discard_iterator(), _dataset.host.G.data());
    thrust::reduce_by_key(thrust::device, key_iter, key_iter + arraySize,
        _dataset.host.H_temp.data(), thrust::make_discard_iterator(), _dataset.host.H.data());
    thrust::reduce_by_key(thrust::device, key_iter, key_iter + arraySize,
        _dataset.host.J_temp.data(), thrust::make_discard_iterator(), _dataset.host.J.data());
    thrust::reduce_by_key(thrust::device, key_iter, key_iter + arraySize,
        _dataset.host.K_temp.data(), thrust::make_discard_iterator(), _dataset.host.K.data());
}