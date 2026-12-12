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

#include "gpu_constants/gpu_constants.cuh"
#include "gpu_startup/device/calculate_all_s.cuh"
#include "gpu_startup/device/copy_prev_state.cuh"
#include "gpu_startup/device/device_functions.cuh"
#include "gpu_startup/device/initialize_memory.cuh"
#include "gpu_startup/device/move_state_to_temp.cuh"
#include "gpu_startup/device/reset_temp_vectors.cuh"
#include "gpu_startup/gpu_startup.cuh"

#include "gpu_utils/gpu_utils.cuh"

#include <assert.h>
#include <cublas_v2.h>
#include <fstream>
#include <string>

GpuStartup::GpuStartup(GpopArrayDevHandle<GpopVector> epochPositions,
    GpopArrayDevHandle<GpopVector> epochVelocities, uint numSatellites,
    cublasHandle_t* cublasHandle, double timeStep, IForceModel& forceModel, int maxPropagationSteps,
    int numCorrections)
    : _devPositions(epochPositions)
    , _devVelocities(epochVelocities)
    , _timeStep(timeStep)
    , _numSatellites(numSatellites)
    , _cublasHandle(cublasHandle)
    , _forceModel(forceModel)
    , _numCorrections(numCorrections)
    , _maxPropagationSteps(maxPropagationSteps)
{
    assert(_numSatellites > 0);
    assert(_numCorrections > 0);
    forceModel.PreInitialize();
    _devTempX.alloc(numSatellites);
    _devTempV.alloc(numSatellites);

    // cublasLoggerConfigure(1, 1, 0, nullptr);
}

void GpuStartup::Startup(FullStartupData& data)
{
    data.devAccelerationMatrix.alloc(_numSatellites);
    _forceModel.InitializeGeneration(4, 4);
    Predict(data);

    StartupCorrector corrector(
        _cublasHandle, _timeStep, _forceModel, _numSatellites, data, _devPositions, _devVelocities);
    for (int i = 0; i < _numCorrections; i++) {
        corrector.Correct();
    }
}

RK8::RK8(int numSatellites, GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> devPositionMatrix,
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> devVelocityMatrix,
    GpopArrayDevHandle<GpopVector> devTempX, GpopArrayDevHandle<GpopVector> devTempV,
    IForceModel& forceModel, double timeStep, cublasHandle_t* cublasHandle)
    : _numSatellites(numSatellites)
    , _devPositionMatrix(devPositionMatrix)
    , _devVelocityMatrix(devVelocityMatrix)
    , _devTempX(devTempX)
    , _devTempV(devTempV)
    , _forceModel(forceModel)
    , _timeStep(timeStep)
    , _cublasHandle(cublasHandle)
{
    _devKx.alloc(numSatellites);
    _devKv.alloc(numSatellites);

    // TODO: change to __constant__
    for (int i = 0; i < 9; i++) {
        for (int j = 0; j < 9; j++) {
            _devRk8aTransposed.host(i, j)
                = gpu_constants::RK8a[j][i]; // j,i swapped to transpose rk8a
        }
    }
    _devRk8aTransposed.copyToDev();
    std::memcpy(_devRk8b.host.data, gpu_constants::RK8b, sizeof(gpu_constants::RK8b));
    _devRk8b.copyToDev();
}

void RK8::step(int step)
{
    double beta = 1;
    double timeStep = step > 0 ? _timeStep : -_timeStep;
    ResetTempVectorsKernel<<<(_numSatellites + 255) / 256, 256>>>(_devTempX, _devTempV,
        _devPositionMatrix, _devVelocityMatrix, _devKx, _numSatellites, step, 0);
    CopyTempToKKernel<<<(_numSatellites + 255) / 256, 256>>>(_devTempV, _devKx, 0, _numSatellites);
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());
    _forceModel.ComputeGenerationAcceleration(_devTempX, _devTempV, _devKv, step, 0);
    gpuErrchk(cudaDeviceSynchronize());

    for (int k = 1; k <= 9; k++) {
        cublasDgemvStridedBatched(*_cublasHandle, CUBLAS_OP_N, 3, 9, &timeStep,
            reinterpret_cast<double*>(_devKx.data()), 3, 3 * 10,
            reinterpret_cast<double*>(_devRk8aTransposed.dev()) + (k - 1) * 9, 1, 0, &beta,
            reinterpret_cast<double*>(_devTempX.ptr), 1, 3, _numSatellites);
        cublasDgemvStridedBatched(*_cublasHandle, CUBLAS_OP_N, 3, 9, &timeStep,
            reinterpret_cast<double*>(_devKv.data()), 3, 3 * 10,
            reinterpret_cast<double*>(_devRk8aTransposed.dev()) + (k - 1) * 9, 1, 0, &beta,
            reinterpret_cast<double*>(_devTempV.ptr), 1, 3, _numSatellites);
        _forceModel.ComputeGenerationAcceleration(_devTempX, _devTempV, _devKv, step, k);
        CopyTempToKKernel<<<(_numSatellites + 255) / 256, 256>>>(
            _devTempV, _devKx, k, _numSatellites);
        ResetTempVectorsKernel<<<(_numSatellites + 255) / 256, 256>>>(_devTempX, _devTempV,
            _devPositionMatrix, _devVelocityMatrix, _devKx, _numSatellites, step, k);
        gpuErrchk(cudaGetLastError());
        gpuErrchk(cudaDeviceSynchronize());
    }
    CopyPrevStateKernel<<<(_numSatellites + 255) / 256, 256>>>(
        _devPositionMatrix, _devVelocityMatrix, _numSatellites, step);
    gpuErrchk(cudaGetLastError());

    cublasErrchk(cublasDgemmStridedBatched(*_cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, 3, 1, 10,
        &timeStep, reinterpret_cast<double*>(_devKv.data()), 3, 3 * 10,
        reinterpret_cast<double*>(_devRk8b.dev()), 10, 0, &beta,
        reinterpret_cast<double*>(_devVelocityMatrix.ptr) + 3 * (4 + step), 3, 3 * 9,
        _numSatellites));
    cublasErrchk(cublasDgemmStridedBatched(*_cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, 3, 1, 10,
        &timeStep, reinterpret_cast<double*>(_devKx.data()), 3, 3 * 10,
        reinterpret_cast<double*>(_devRk8b.dev()), 10, 0, &beta,
        reinterpret_cast<double*>(_devPositionMatrix.ptr) + 3 * (4 + step), 3, 3 * 9,
        _numSatellites));
    gpuErrchk(cudaDeviceSynchronize());
}

void StartupPredictor::Predict(int numSatellites, GpopArrayDevHandle<GpopVector> devPosition,
    GpopArrayDevHandle<GpopVector> devVelocity, GpopArrayDevHandle<GpopVector> devTempX,
    GpopArrayDevHandle<GpopVector> devTempV,
    GpopArrayDev<GpopMatrixCustom<double, 3, 9>>& devPositionMatrix,
    GpopArrayDev<GpopMatrixCustom<double, 3, 9>>& devVelocityMatrix, IForceModel& forceModel,
    double timeStep, cublasHandle_t* cublasHandle)
{
    devPositionMatrix.alloc(numSatellites);
    devVelocityMatrix.alloc(numSatellites);

    initialize_memory<<<(numSatellites + 255) / 256, 256>>>(devPosition, devVelocity,
        devPositionMatrix, devVelocityMatrix, devTempX, devTempV, numSatellites);
    gpuErrchk(cudaGetLastError());

    RK8 rk8(numSatellites, devPositionMatrix, devVelocityMatrix, devTempX, devTempV, forceModel,
        timeStep, cublasHandle);

    for (int i = 1; i <= 4; i++) {
        rk8.step(i); // Forward step
        rk8.step(-i); // Backward step
    }
}

void StartupCorrector::CalculateS0()
{
    // Equations (73), (75) and (86)

    double alpha = -1.0;
    double beta = 0.0;
    double timeStepInv = 1 / _timeStep;
    double timeStepSquaredInv = 1 / (_timeStep * _timeStep);
    cublasErrchk(cublasDgemvStridedBatched(*_cublasHandle, CUBLAS_OP_N, 3, 9, &alpha,
        reinterpret_cast<double*>(_data.devAccelerationMatrix.data()), 3, 3 * 9,
        reinterpret_cast<double*>(_data.devB.data()) + 4, 10, 0, &beta,
        reinterpret_cast<double*>(_data.devSmallS.data()) + 3 * 4, 1, 3 * 9, _numSatellites));

    cublasErrchk(cublasDaxpy(*_cublasHandle, _numSatellites * 3 * 9, &timeStepInv,
        reinterpret_cast<double*>(_data.devVelocityMatrix.data()), 1,
        reinterpret_cast<double*>(_data.devSmallS.data()), 1));

    cublasErrchk(cublasDgemvStridedBatched(*_cublasHandle, CUBLAS_OP_N, 3, 9, &alpha,
        reinterpret_cast<double*>(_data.devAccelerationMatrix.data()), 3, 3 * 9,
        reinterpret_cast<double*>(_data.devA.data()) + 4, 10, 0, &beta,
        reinterpret_cast<double*>(_data.devBigS.data()) + 3 * 4, 1, 3 * 9, _numSatellites));

    cublasErrchk(cublasDaxpy(*_cublasHandle, _numSatellites * 3 * 9, &timeStepSquaredInv,
        reinterpret_cast<double*>(_data.devPositionMatrix.data()), 1,
        reinterpret_cast<double*>(_data.devBigS.data()), 1));

    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());
}
void StartupCorrector::CalculateAccelerationMatrix(bool calculateForEpoch)
{

    for (int i = 0; i < 4; i++) {
        MoveStateToTempKernel<<<(_numSatellites + 255) / 256, 256>>>(_devTempX, _devTempV,
            _data.devPositionMatrix, _data.devVelocityMatrix, i, _numSatellites);
        gpuErrchk(cudaGetLastError());
        gpuErrchk(cudaDeviceSynchronize());
        _forceModel.ComputePropagationAcceleration(
            _devTempX, _devTempV, _data.devAccelerationMatrix, i, i);
    }
    if (calculateForEpoch) {
        MoveStateToTempKernel<<<(_numSatellites + 255) / 256, 256>>>(_devTempX, _devTempV,
            _data.devPositionMatrix, _data.devVelocityMatrix, 4, _numSatellites);
        gpuErrchk(cudaGetLastError());
        gpuErrchk(cudaDeviceSynchronize());
        _forceModel.ComputePropagationAcceleration(
            _devTempX, _devTempV, _data.devAccelerationMatrix, 4, 4);
    }
    for (int i = 5; i < 9; i++) {
        MoveStateToTempKernel<<<(_numSatellites + 255) / 256, 256>>>(_devTempX, _devTempV,
            _data.devPositionMatrix, _data.devVelocityMatrix, i, _numSatellites);
        gpuErrchk(cudaGetLastError());
        gpuErrchk(cudaDeviceSynchronize());
        _forceModel.ComputePropagationAcceleration(
            _devTempX, _devTempV, _data.devAccelerationMatrix, i, i);
    }
    gpuErrchk(cudaDeviceSynchronize());
}

StartupCorrector::StartupCorrector(cublasHandle_t* cublasHandle, double timeStep,
    IForceModel& forceModel, int numSatellites, FullStartupData& data,
    GpopArrayDevHandle<GpopVector> devTempX, GpopArrayDevHandle<GpopVector> devTempV)
    : _cublasHandle(cublasHandle)
    , _timeStep(timeStep)
    , _forceModel(forceModel)
    , _numSatellites(numSatellites)
    , _data(data)
    , _devTempX(devTempX)
    , _devTempV(devTempV)
{
    _data.devBigS.alloc(_numSatellites);
    _data.devSmallS.alloc(_numSatellites);

    gpu_constants::createCoefficients(_data.devA, _data.devB);

    CalculateAccelerationMatrix(true);
}

void StartupCorrector::Correct()
{
    // Step 3.(a)
    CalculateS0();
    // Step 3.(b).i
    CalculateAllSKernel<<<(_numSatellites + 255) / 256, 256>>>(
        _data.devBigS, _data.devSmallS, _data.devAccelerationMatrix, _numSatellites);
    gpuErrchk(cudaGetLastError());

    // Move epoch state as not to override it
    MoveStateToTempKernel<<<(_numSatellites + 255) / 256, 256>>>(
        _devTempX, _devTempV, _data.devPositionMatrix, _data.devVelocityMatrix, 4, _numSatellites);
    gpuErrchk(cudaGetLastError());
    double alpha = 1.0;
    double beta = 0.0;

    // Calculate sum from 3.(b).ii
    cublasErrchk(cublasDgemmStridedBatched(*_cublasHandle, CUBLAS_OP_N, CUBLAS_OP_T, 3, 9, 9,
        &alpha, reinterpret_cast<double*>(_data.devAccelerationMatrix.data()), 3, 3 * 9,
        reinterpret_cast<double*>(_data.devB.data()), 10, 0, &beta,
        reinterpret_cast<double*>(_data.devVelocityMatrix.data()), 3, 3 * 9, _numSatellites));
    // Calculate sum from 3.(b).iii
    cublasErrchk(cublasDgemmStridedBatched(*_cublasHandle, CUBLAS_OP_N, CUBLAS_OP_T, 3, 9, 9,
        &alpha, reinterpret_cast<double*>(_data.devAccelerationMatrix.data()), 3, 3 * 9,
        reinterpret_cast<double*>(_data.devA.data()), 10, 0, &beta,
        reinterpret_cast<double*>(_data.devPositionMatrix.data()), 3, 3 * 9, _numSatellites));
    // Step 3.(b).iv equation (74)
    // Add small s to sum from ii
    cublasErrchk(cublasDaxpy(*_cublasHandle, 3 * 9 * _numSatellites, &alpha,
        reinterpret_cast<double*>(_data.devSmallS.data()), 1,
        reinterpret_cast<double*>(_data.devVelocityMatrix.data()), 1));
    // Multiply by h
    cublasErrchk(cublasDscal(*_cublasHandle, 3 * 9 * _numSatellites, &_timeStep,
        reinterpret_cast<double*>(_data.devVelocityMatrix.data()), 1));
    // Step 3.(b).iv equation (87)
    // Add big S to sum from iii
    cublasErrchk(cublasDaxpy(*_cublasHandle, 3 * 9 * _numSatellites, &alpha,
        reinterpret_cast<double*>(_data.devBigS.data()), 1,
        reinterpret_cast<double*>(_data.devPositionMatrix.data()), 1));
    // Multiply by h^2
    double timeStepSquared = _timeStep * _timeStep;
    cublasErrchk(cublasDscal(*_cublasHandle, 3 * 9 * _numSatellites, &timeStepSquared,
        reinterpret_cast<double*>(_data.devPositionMatrix.data()), 1));

    // Move epoch state back to matrices
    MoveStateToMatrixKernel<<<(_numSatellites + 255) / 256, 256>>>(
        _devTempX, _devTempV, _data.devPositionMatrix, _data.devVelocityMatrix, 4, _numSatellites);
    gpuErrchk(cudaDeviceSynchronize());

    // Calculate all accelerations for updated states
    CalculateAccelerationMatrix(false);
}

void GpuStartup::Predict(FullStartupData& data)
{
    StartupPredictor predictor;
    predictor.Predict(_numSatellites, _devPositions, _devVelocities, _devTempX, _devTempV,
        data.devPositionMatrix, data.devVelocityMatrix, _forceModel, _timeStep, _cublasHandle);

    // TODO: add correct afterEpoch
    _forceModel.InitializePropagation(4, _maxPropagationSteps);
}