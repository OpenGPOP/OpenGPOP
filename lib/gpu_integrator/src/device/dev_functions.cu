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

__global__ void MoveAccelerationsKernel(
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> accelerationMatrix, uint numSatellites)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSatellites) {
        return;
    }
    for (int n = 0; n < 8; n++) {
        for (int i = 0; i < 3; i++) {
            accelerationMatrix[idx](i, n) = accelerationMatrix[idx](i, n + 1);
        }
    }
}

__global__ void FinalizePredictionKernel(GpopArrayDevHandle<GpopVector> positions,
    GpopArrayDevHandle<GpopVector> velocities,
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> accelerationMatrix,
    GpopArrayDevHandle<GpopVector> smallS, GpopArrayDevHandle<GpopVector> bigS, uint numSatellites,
    double timeStep)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSatellites) {
        return;
    }

#pragma unroll
    for (int i = 0; i < 3; ++i) {
        bigS[idx](i) += smallS[idx](i) + accelerationMatrix[idx](i, 8) / 2;
        velocities[idx](i)
            = (velocities[idx](i) + smallS[idx](i) + accelerationMatrix[idx](i, 8) / 2) * timeStep;
        positions[idx](i) = (positions[idx](i) + bigS[idx](i)) * timeStep * timeStep;
    }
}
