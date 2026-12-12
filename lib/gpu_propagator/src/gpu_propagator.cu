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

#include "gpu_propagator/device/copy_s.cuh"
#include "gpu_propagator/device/dev_functions.cuh"
#include "gpu_propagator/device/update_smalls.cuh"
#include "gpu_propagator/gpu_propagator.cuh"

#include "gpu_utils/gpu_utils.cuh"

#include <codecvt>
#include <cstdlib>
#include <cublas_v2.h>

void GpuPropagator::Step(GpopVector* hostPositions, GpopVector* hostVelocities,
    GpopArrayDevHandle<GpopVector> devAccelerationVector)
{
    if (_stepNumber == 1) {
        _startup.Startup(_startupData);

        _smallS.alloc(_numSatellites);
        _bigS.alloc(_numSatellites);
        _prevSmallS.alloc(_numSatellites);
        _tempSum1.alloc(_numSatellites);
        _tempSum2.alloc(_numSatellites);

        CopySKernel<<<(_numSatellites + 255) / 256, 256>>>(
            _smallS, _bigS, _startupData.devSmallS, _startupData.devBigS, _numSatellites);
        gpuErrchk(cudaGetLastError());

        _predictor.SetPointers(_positions, _velocities, _startupData.devAccelerationMatrix,
            _startupData.devA, _startupData.devB, _smallS, _bigS);

        gpuErrchk(cudaDeviceSynchronize());
    }
    if (_stepNumber <= 4) {
        CopyStartupStateKernel<<<(_numSatellites + 255) / 256, 256>>>(_positions, _velocities,
            _startupData.devPositionMatrix, _startupData.devVelocityMatrix, _stepNumber + 4,
            _numSatellites);
        gpuErrchk(cudaGetLastError());
        gpuErrchk(cudaDeviceSynchronize());
    } else {
        _predictor.Predict(_stepNumber);
        Correct();
        gpuErrchk(cudaGetLastError());
        gpuErrchk(cudaDeviceSynchronize());
    }
    if (hostPositions != nullptr) {
        _positions.copyOut(hostPositions, _numSatellites);
    }
    if (hostVelocities != nullptr) {
        _velocities.copyOut(hostVelocities, _numSatellites);
    }
    if (devAccelerationVector.data() != nullptr) {

        MoveColumnToVectorKernel<<<(_numSatellites + 255) / 256, 256>>>(
            _startupData.devAccelerationMatrix, devAccelerationVector, 8, _numSatellites);
    }

    gpuErrchk(cudaDeviceSynchronize());

    _stepNumber++;
}
void GpuPropagator::CopyStateToHost(GpopVector* hostPositions, GpopVector* hostVelocities) const
{
    _positions.copyOut(hostPositions, _numSatellites);
    _velocities.copyOut(hostVelocities, _numSatellites);
}

void GpuPropagator::Correct()
{
    // Copy previous small s
    cublasErrchk(
        cublasDcopy(*_cublasHandle, 3 * _numSatellites, reinterpret_cast<double*>(_smallS.data()),
            1, reinterpret_cast<double*>(_prevSmallS.data()), 1));
    double one = 1.0;
    double zero = 0.0;
    // Calculate sums without last term
    // Step 10.(b).i
    cublasErrchk(cublasDgemvStridedBatched(*_cublasHandle, CUBLAS_OP_N, 3, 8, &one,
        reinterpret_cast<double*>(_startupData.devAccelerationMatrix.data()), 3, 3 * 9,
        reinterpret_cast<double*>(_startupData.devB.data()) + 8, 10, 0, &zero,
        reinterpret_cast<double*>(_tempSum1.data()), 1, 3, _numSatellites));
    // Step 10.(b).ii
    cublasErrchk(cublasDgemvStridedBatched(*_cublasHandle, CUBLAS_OP_N, 3, 8, &one,
        reinterpret_cast<double*>(_startupData.devAccelerationMatrix.data()), 3, 3 * 9,
        reinterpret_cast<double*>(_startupData.devA.data()) + 8, 10, 0, &zero,
        reinterpret_cast<double*>(_tempSum2.data()), 1, 3, _numSatellites));

    for (int i = 0; i < _numCorrections; i++) {
        _forceModel.ComputePropagationAcceleration(
            _positions, _velocities, _startupData.devAccelerationMatrix, _stepNumber + 4, 8);
        UpdateSmallSKernel<<<(_numSatellites + 255) / 256, 256>>>(
            _smallS, _startupData.devAccelerationMatrix, _prevSmallS, _numSatellites);
        gpuErrchk(cudaGetLastError());

        // Move part of the sum
        cublasErrchk(cublasDcopy(*_cublasHandle, 3 * _numSatellites,
            reinterpret_cast<double*>(_tempSum1.data()), 1,
            reinterpret_cast<double*>(_velocities.data()), 1));
        cublasErrchk(cublasDcopy(*_cublasHandle, 3 * _numSatellites,
            reinterpret_cast<double*>(_tempSum2.data()), 1,
            reinterpret_cast<double*>(_positions.data()), 1));

        // Step 10.(d)
        FinalizeCorrectionKernel<<<(_numSatellites + 255) / 256, 256>>>(_positions, _velocities,
            _startupData.devAccelerationMatrix, _smallS, _bigS, _startupData.devA,
            _startupData.devB, _timeStep, _numSatellites);
        gpuErrchk(cudaGetLastError());
    }
}

GpuPropagator::GpuPropagator(GpopArrayDevHandle<GpopVector> epochPositions,
    GpopArrayDevHandle<GpopVector> epochVelocities, uint numSatellites,
    cublasHandle_t* cublasHandle, double timeStep, FullPerturbationParameters* params,
    IForceModel& forceModel, int maxSteps, int numCorrections)
    : _startup(epochPositions, epochVelocities, numSatellites, cublasHandle, timeStep, forceModel,
          maxSteps, numCorrections)
    , _predictor(forceModel, cublasHandle, numSatellites, timeStep)
    , _numSatellites(numSatellites)
    , _positions(epochPositions)
    , _velocities(epochVelocities)
    , _timeStep(timeStep)
    , _forceModel(forceModel)
    , _forceModelParams(params)
    , _cublasHandle(cublasHandle)
    , _numCorrections(numCorrections)
{
}
