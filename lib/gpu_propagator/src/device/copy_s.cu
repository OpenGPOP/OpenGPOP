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

__global__ void CopySKernel(GpopArrayDevHandle<GpopVector> smallS,
    GpopArrayDevHandle<GpopVector> bigS,
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> smallSMatrix,
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> bigSMatrix, uint numSatellites)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSatellites) {
        return;
    }
    for (int i = 0; i < 3; ++i) {
        bigS[idx](i) = bigSMatrix[idx](i, 8);
        smallS[idx](i) = smallSMatrix[idx](i, 8);
    }
}