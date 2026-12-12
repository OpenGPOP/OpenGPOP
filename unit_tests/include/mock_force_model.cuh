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

#include "force_model/iforce_model.cuh"
#include "gpu_utils/gpu_utils.cuh"

#include <cuda_runtime.h>

// using AccelerationFunction_t = std::array<double, 3> (*)(
//     std::array<double, 3> position, std::array<double, 3> velocity, double time);

template <typename accelerationFunction, unsigned M>
__global__ void ComputeMockAccelerationKernel(int numEntities,
    GpopArrayDevHandle<GpopVector> position, GpopArrayDevHandle<GpopVector> velocity, double time,
    accelerationFunction acceleration, GpopArrayDevHandle<GpopMatrixCustom<double, 3, M>> out,
    int columnIndex)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numEntities) {
        return;
    }

    auto acc = acceleration(position[idx].data, velocity[idx].data, time);
    out[idx](0, columnIndex) = acc[0];
    out[idx](1, columnIndex) = acc[1];
    out[idx](2, columnIndex) = acc[2];
    delete[] acc;
}

template <typename accelerationFunction> class MockForceModel : public IForceModel {
public:
    MockForceModel(int numEntities, double stepSize, accelerationFunction acceleration)
        : _numEntities(numEntities)
        , _stepSize(stepSize)
        , _acceleration(acceleration)
    {
    }
    ~MockForceModel() = default;

    virtual void PreInitialize() override { }
    virtual void InitializeGeneration(int beforeEpoch, int afterEpoch) override { }

    // This method computes the acceleration for the initial point generation phase
    //
    // IMPORTANT: kIndex is indexed from 0
    //
    // Device pointers passed here are not managed by this class and should be allocated and freed
    // by the caller.
    virtual void ComputeGenerationAcceleration(GpopArrayDevHandle<GpopVector> devPosition,
        GpopArrayDevHandle<GpopVector> devVelocity,
        GpopArrayDevHandle<GpopMatrixCustom<double, 3, 10>> devKMatrix, int stepNum,
        int kIndex) override
    {
        int direction = stepNum > 0 ? -1 : 1;
        constexpr double rk8Midpoints[] = { 0.0, 4.0 / 27.0, 2.0 / 9.0, 1.0 / 3.0, 1.0 / 2.0,
            2.0 / 3.0, 1.0 / 6.0, 1.0, 5.0 / 6.0, 1.0 };
        double time = static_cast<double>(stepNum + direction) * _stepSize
            + (-direction) * rk8Midpoints[kIndex] * _stepSize;

        int threadsPerBlock = 256;
        int blockCount = _numEntities / threadsPerBlock + 1;
        ComputeMockAccelerationKernel<accelerationFunction, 10><<<blockCount, threadsPerBlock>>>(
            _numEntities, devPosition, devVelocity, time, _acceleration, devKMatrix, kIndex);
        gpuErrchk(cudaGetLastError());
        gpuErrchk(cudaDeviceSynchronize());
    }

    // ----------------------------
    // Correction and propagation phases

    // This method should be called after the generation phase and before the correction and
    // propagation phases. The device pointers passed here are not managed by this class and should
    // be allocated and freed by the caller.
    virtual void InitializePropagation(int beforeEpoch, int afterEpoch) override { }

    // TODO: steps indexed from 0
    // This method overwrites the last column of the acceleration matrix
    virtual void ComputePropagationAcceleration(GpopArrayDevHandle<GpopVector> devPosition,
        GpopArrayDevHandle<GpopVector> devVelocity,
        GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> devAccelerationMatrix, int stepNum,
        int returnColumnIndex) override
    {
        int threadsPerBlock = 256;
        int blockCount = _numEntities / threadsPerBlock + 1;
        double time = (double)(stepNum - 4) * _stepSize;

        ComputeMockAccelerationKernel<accelerationFunction, 9>
            <<<blockCount, threadsPerBlock>>>(_numEntities, devPosition, devVelocity, time,
                _acceleration, devAccelerationMatrix, returnColumnIndex);
        gpuErrchk(cudaGetLastError());
        gpuErrchk(cudaDeviceSynchronize());
    }

private:
    int _numEntities;
    double _stepSize;
    accelerationFunction _acceleration;
};