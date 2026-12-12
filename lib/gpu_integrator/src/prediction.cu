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

#include "gpu_integrator/device/finalize_prediction.cuh"
#include "gpu_integrator/device/move_accelerations.cuh"
#include "gpu_integrator/prediction.cuh"
#include "gpu_utils/gpu_utils.cuh"

Predictor::Predictor(
    IForceModel& forceModel, cublasHandle_t* cublasHandle, int numSatellites, double stepSize)
    : _forceModel(forceModel)
    , _cublasHandle(cublasHandle)
    , _numSatellites(numSatellites)
    , _stepSize(stepSize)
{
}
void Predictor::SetPointers(GpopArrayDevHandle<GpopVector> devPositionVector,
    GpopArrayDevHandle<GpopVector> devVelocityVector,
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> devAccelerationMatrix,
    GpopArrayDevHandle<GpopMatrixCustom<double, 10, 9>> devA,
    GpopArrayDevHandle<GpopMatrixCustom<double, 10, 9>> devB,
    GpopArrayDevHandle<GpopVector> devSmallSVector, GpopArrayDevHandle<GpopVector> devBigSVector)
{
    _devPositionVector = devPositionVector;
    _devVelocityVector = devVelocityVector;
    _devAccelerationMatrix = devAccelerationMatrix;
    _devA = devA;
    _devB = devB;
    _devSmallSVector = devSmallSVector;
    _devBigSVector = devBigSVector;
}
void Predictor::Predict(int stepNum)
{
    double one = 1.0;
    double beta = 0.0;
    cublasErrchk(cublasDgemvStridedBatched(*_cublasHandle, CUBLAS_OP_N, 3, 9, &one,
        reinterpret_cast<double*>(_devAccelerationMatrix.ptr), 3, 3 * 9,
        reinterpret_cast<double*>(_devB.ptr) + 9, 10, 0, &beta,
        reinterpret_cast<double*>(_devVelocityVector.ptr), 1, 3, _numSatellites));

    cublasErrchk(cublasDgemvStridedBatched(*_cublasHandle, CUBLAS_OP_N, 3, 9, &one,
        reinterpret_cast<double*>(_devAccelerationMatrix.ptr), 3, 3 * 9,
        reinterpret_cast<double*>(_devA.ptr) + 9, 10, 0, &beta,
        reinterpret_cast<double*>(_devPositionVector.ptr), 1, 3, _numSatellites));

    FinalizePredictionKernel<<<(_numSatellites + 255) / 256, 256>>>(_devPositionVector,
        _devVelocityVector, _devAccelerationMatrix, _devSmallSVector, _devBigSVector,
        _numSatellites, _stepSize);
    gpuErrchk(cudaGetLastError());

    MoveAccelerationsKernel<<<(_numSatellites + 255) / 256, 256>>>(
        _devAccelerationMatrix, _numSatellites);
    gpuErrchk(cudaGetLastError());

    _forceModel.ComputePropagationAcceleration(
        _devPositionVector, _devVelocityVector, _devAccelerationMatrix, stepNum + 4, 8);
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());
}
