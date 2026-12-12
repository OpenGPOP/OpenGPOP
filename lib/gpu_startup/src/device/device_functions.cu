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

#include "gpu_startup/device/device_functions.cuh"

__global__ void MoveStateToMatrixKernel(GpopArrayDevHandle<GpopVector> temp_x,
    GpopArrayDevHandle<GpopVector> temp_v,
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> positionMatrix,
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> velocityMatrix, int columnIndex,
    uint numSatellites)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSatellites)
        return;

#pragma unroll
    for (int i = 0; i < 3; i++) {
        positionMatrix[idx](i, columnIndex) = temp_x[idx](i);
        velocityMatrix[idx](i, columnIndex) = temp_v[idx](i);
    }
}
__global__ void CopyTempToKKernel(GpopArrayDevHandle<GpopVector> temp,
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 10>> k, int columnIndex, uint numSatellites)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSatellites)
        return;

#pragma unroll
    for (int i = 0; i < 3; i++) {
        k[idx](i, columnIndex) = temp[idx](i);
    }
}
