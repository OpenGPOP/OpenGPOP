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

#include "cublas_v2.h"
#include "gpu_utils/gpu_utils.cuh"
#include "types/arrays.hpp"
#include "types/math.hpp"
#include <cuda_runtime.h>

class PerturbationGenerator {
    GpopVector epochPositionHost;
    GpopVector epochVelocityHost;

public:
    PerturbationGenerator(const GpopVector& epochPosition, const GpopVector& epochVelocity)
        : epochPositionHost(epochPosition)
        , epochVelocityHost(epochVelocity)
    {
    }

    ~PerturbationGenerator() = default;

    // In the object pointers are not null, they will be added to the end of the perturbed
    // satellites. If they are null, the perturbed satellites will be generated without them.
    void generatePerturbedSatellites(int numSatellites, double perturbationStrength,
        GpopArrayDev<GpopVector>& positions, GpopArrayDev<GpopVector>& velocities,
        const GpopVector* objectPosition = nullptr, const GpopVector* objectVelocity = nullptr);
};
