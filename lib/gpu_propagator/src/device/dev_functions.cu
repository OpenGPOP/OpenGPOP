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
#include "gpu_propagator/device/copy_s.cuh"
#include "gpu_propagator/device/dev_functions.cuh"
#include "gpu_propagator/device/update_smalls.cuh"

__global__ void CopyStartupStateKernel(GpopArrayDev<GpopVector> positions,
    GpopArrayDev<GpopVector> velocities,
    GpopArrayDev<GpopMatrixCustom<double, 3, 9>> positionMatrix,
    GpopArrayDev<GpopMatrixCustom<double, 3, 9>> velocityMatrix, int stepNum, uint numSatellites)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSatellites) {
        return;
    }

    for (int i = 0; i < 3; i++) {
        positions[idx](i) = positionMatrix[idx](i, stepNum);
        velocities[idx](i) = velocityMatrix[idx](i, stepNum);
    }
}

__global__ void UpdateSmallSKernel(GpopArrayDev<GpopVector> smallS,
    GpopArrayDev<GpopMatrixCustom<double, 3, 9>> accelerationMatrix,
    GpopArrayDev<GpopVector> prevSmallS, uint numSatellites)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSatellites) {
        return;
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        smallS[idx](i) = prevSmallS[idx](i)
            + (accelerationMatrix[idx](i, 8) + accelerationMatrix[idx](i, 7)) / 2;
    }
}

__global__ void FinalizeCorrectionKernel(GpopArrayDev<GpopVector> positions,
    GpopArrayDev<GpopVector> velocities,
    GpopArrayDev<GpopMatrixCustom<double, 3, 9>> accelerationMatrix,
    GpopArrayDev<GpopVector> smallS, GpopArrayDev<GpopVector> bigS,
    GpopArrayDev<GpopMatrixCustom<double, 10, 9>> a,
    GpopArrayDev<GpopMatrixCustom<double, 10, 9>> b, double timeStep, uint numSatellites)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSatellites)
        return;

#pragma unroll
    for (int i = 0; i < 3; ++i) {
        velocities[idx](i) = timeStep
            * (velocities[idx](i) + accelerationMatrix[idx](i, 8) * b[0](8, 8) + smallS[idx](i));
        positions[idx](i) = timeStep * timeStep
            * (positions[idx](i) + accelerationMatrix[idx](i, 8) * a[0](8, 8) + bigS[idx](i));
    }
}

__global__ void MoveColumnToVectorKernel(GpopArrayDev<GpopMatrixCustom<double, 3, 9>> matrix,
    GpopArrayDev<GpopVector> vector, int columnIndex, uint numSatellites)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSatellites) {
        return;
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        vector[idx](i) = matrix[idx](i, columnIndex);
    }
}
