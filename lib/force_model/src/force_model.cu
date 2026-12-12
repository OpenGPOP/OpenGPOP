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

#include "force_model/constants.cuh"
#include "force_model/force_model.cuh"
#include "gpu_utils/gpu_utils.cuh"
#include <cstring>
#include <vector>

void ForceModel::PreInitialize()
{
    gpuErrchk(cudaSetDevice(0));

    _timePoints.Initialize();
    for (const auto& source : _accelerationSources) {
        source->Initialize();
    }

    // Allocate memory for summation matrix
    auto sourcesNum = _accelerationSources.size();
    _accelerations.alloc(sourcesNum * _numEntities);
    _accelerations.fill(GpopVector { { 0.0, 0.0, 0.0 } });

    // Setup the ones vector for acceleration source summation
    _onesVector.alloc(sourcesNum);
    _onesVector.fill(1.0);
}

void ForceModel::InitializeGeneration(int beforeEpoch, int afterEpoch)
{
    int arrayLength = (beforeEpoch + afterEpoch) * CFMConst::rk8StepCount;
    _timePoints.CalculateParameters(arrayLength, true, beforeEpoch);
}

void ForceModel::InitializePropagation(int beforeEpoch, int afterEpoch)
{
    int arrayLength = beforeEpoch + afterEpoch + 1; // +1 for epoch
    _timePoints.CalculateParameters(arrayLength, false, beforeEpoch);
}

void ForceModel::ComputeGenerationAcceleration(GpopArrayDevHandle<GpopVector> devPosition,
    GpopArrayDevHandle<GpopVector> devVelocity,
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 10>> devKMatrix, int stepNum, int kIndex)
{
    if (kIndex < 0 || kIndex >= CFMConst::rk8StepCount) {
        fprintf(stderr, "kIndex must be between 0 and %d", CFMConst::rk8StepCount - 1);
        return;
    }

    int kMatrixColumnCount = CFMConst::rk8StepCount;
    // This is an index of the time parameters array
    if (stepNum > 0)
        stepNum -= 1;
    int arrayIndex = (stepNum + 4) * kMatrixColumnCount + kIndex;

    GpopVector* devSumTempPointer = _accelerations.data();
    auto sourcesNum = _accelerationSources.size();
    for (const auto& source : _accelerationSources) {
        source->ComputeAcceleration(devPosition, devVelocity, arrayIndex,
            GpopArrayDevHandle<GpopVector> { devSumTempPointer, _numEntities }, sourcesNum);
        devSumTempPointer += 1;
    }

    // Calculate sum of all acceleration sources
    double alpha = 1.0;
    double beta = 0.0;
    cublasErrchk(cublasDgemvStridedBatched(*_handle, CUBLAS_OP_N, 3, sourcesNum, &alpha,
        reinterpret_cast<double*>(_accelerations.data()), 3, sourcesNum * 3, _onesVector.data(), 1,
        0, &beta, reinterpret_cast<double*>(devKMatrix.ptr) + kIndex * 3, 1, 3 * kMatrixColumnCount,
        _numEntities));
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());
}

void ForceModel::ComputePropagationAcceleration(GpopArrayDevHandle<GpopVector> devPosition,
    GpopArrayDevHandle<GpopVector> devVelocity,
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> devAcceleration, int stepNum,
    int returnColumnIndex)
{
    GpopVector* devSumTempPointer = _accelerations.data();
    auto sourcesNum = _accelerationSources.size();
    for (const auto& source : _accelerationSources) {
        source->ComputeAcceleration(devPosition, devVelocity, stepNum,
            GpopArrayDevHandle<GpopVector> { devSumTempPointer, _numEntities }, sourcesNum);
        devSumTempPointer += 1;
    }

    // Calculate sum of all acceleration sources
    double alpha = 1.0;
    double beta = 0.0;
    const int accelerationColumnsCount = 9;
    cublasErrchk(cublasDgemvStridedBatched(*_handle, CUBLAS_OP_N, 3, sourcesNum, &alpha,
        reinterpret_cast<double*>(_accelerations.data()), 3, sourcesNum * 3, _onesVector.data(), 1,
        0, &beta, reinterpret_cast<double*>(devAcceleration.ptr) + 3 * returnColumnIndex, 1,
        3 * accelerationColumnsCount, _numEntities));
}
