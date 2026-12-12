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

#include "gpu_utils/gpu_utils.cuh"
#include "perturbation_generator/perturbation_generator.cuh"
#include <curand_kernel.h>

__global__ void createSatellitesKernel(int numSatellites, GpopVector* epochPosition,
    GpopVector* epochVelocity, GpopArrayDevHandle<GpopVector> positions,
    GpopArrayDevHandle<GpopVector> velocities, double perturbationStrength, uint seed)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= numSatellites)
        return;
    curandState state;
    curand_init(seed, idx, 0, &state);

#pragma unroll
    for (int i = 0; i < 3; ++i) {
        positions[idx](i) = (*epochPosition)(i);
        velocities[idx](i)
            = (*epochVelocity)(i) + curand_normal_double(&state) * perturbationStrength;
    }
}

void PerturbationGenerator::generatePerturbedSatellites(int numSatellites,
    double perturbationStrength, GpopArrayDev<GpopVector>& positions,
    GpopArrayDev<GpopVector>& velocities, const GpopVector* objectPosition,
    const GpopVector* objectVelocity)
{
    uint totalCount = numSatellites;
    if (objectPosition != nullptr && objectVelocity != nullptr) {
        totalCount += 1;
    }

    GpopStruct<GpopVector> epochPosition(epochPositionHost);
    GpopStruct<GpopVector> epochVelocity(epochVelocityHost);

    positions.alloc(totalCount);
    velocities.alloc(totalCount);

    int blockSize = 256;
    int numBlocks = (numSatellites + blockSize - 1) / blockSize;

    createSatellitesKernel<<<numBlocks, blockSize>>>(numSatellites, epochPosition.dev(),
        epochVelocity.dev(), positions, velocities, perturbationStrength, 1234);
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());

    if (objectPosition != nullptr && objectVelocity != nullptr) {
        positions.copyIn(objectPosition, 1, numSatellites);
        velocities.copyIn(objectVelocity, 1, numSatellites);
    }
}
