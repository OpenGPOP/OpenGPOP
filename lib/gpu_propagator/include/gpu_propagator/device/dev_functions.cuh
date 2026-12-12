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

#include "types/Memory.hpp"
#include <cuda_runtime.h>

__global__ void CopyStartupStateKernel(GpopArrayDevHandle<GpopVector> positions,
    GpopArrayDevHandle<GpopVector> velocities,
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> positionMatrix,
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> velocityMatrix, int stepNum,
    uint numSatellites);

__global__ void FinalizeCorrectionKernel(GpopArrayDevHandle<GpopVector> positions,
    GpopArrayDevHandle<GpopVector> velocities,
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> accelerationMatrix,
    GpopArrayDevHandle<GpopVector> smallS, GpopArrayDevHandle<GpopVector> bigS,
    GpopArrayDevHandle<GpopMatrixCustom<double, 10, 9>> a,
    GpopArrayDevHandle<GpopMatrixCustom<double, 10, 9>> b, double timeStep, uint numSatellites);

__global__ void MoveColumnToVectorKernel(GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> matrix,
    GpopArrayDevHandle<GpopVector> vector, int columnIndex, uint numSatellites);