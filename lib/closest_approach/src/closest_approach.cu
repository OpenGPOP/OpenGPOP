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

#include "closest_approach/closest_approach.cuh"
#include "closest_approach/utility/partition_parameters.cuh"
#include "gpu_propagator/gpu_propagator.cuh"
#include "gpu_utils/gpu_utils.cuh"
#include "types/Memory.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <iostream>
#include <limits>

void ClosestApproach::Initialize(const std::vector<std::array<double, 3>>& positions,
    const std::vector<std::array<double, 3>>& velocities, const std::vector<unsigned>& setIndices)
{
    // Initialization should be called only once
    if (_numEntities != 0) {
        std::cerr << "Error: Initialization already called (_numEntities is not 0)." << std::endl;
        std::exit(EXIT_FAILURE);
    }

    // Check input sanity
    if (positions.empty()) {
        std::cerr << "Error: Positions array is empty." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (positions.size() != velocities.size()) {
        std::cerr << "Error: Size mismatch. Positions: " << positions.size()
                  << ", Velocities: " << velocities.size() << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (positions.size() != setIndices.size()) {
        std::cerr << "Error: Size mismatch. Positions: " << positions.size()
                  << ", setIndices: " << setIndices.size() << std::endl;
        std::exit(EXIT_FAILURE);
    }

    _numEntities = setIndices.size();

    if (setIndices.front() == setIndices.back()) {
        std::cerr << "Error: Invalid setIndices. At least 2 sets are required." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (!_partitionParams.host.Calculate(setIndices)) {
        std::cerr << "Error: Failed to calculate partition parameters." << std::endl;
        std::exit(EXIT_FAILURE);
    }

    _partitionParams.host.setIds.moveToDev();
    _partitionParams.host.setOffsets.moveToDev();
    _partitionParams.host.numHigherIds.moveToDev();
    _partitionParams.host.mapOffsets.moveToDev();
    _partitionParams.copyToDev();

    // Allocate device memory and copy position and velocity data
    _positions.allocDev(positions.size());
    _velocities.allocDev(velocities.size());
    _positions.memcpy(positions.data(), _positions.size());
    _velocities.memcpy(velocities.data(), _velocities.size());

    // Allocate memory for results
    _approachParams.host.allocDev(_partitionParams.host.numPairs);

    // Initialize the closest distances to double max and closest steps to 0
    _approachParams.host.closestDistances.fill(std::numeric_limits<double>::max());
    _approachParams.host.closestSteps.fill(0);

    _approachParams.copyToDev();

    // Allocate memory for the last step's positions, velocities and accelerations
    _accelerations.allocDev(_numEntities);
    _lastPositions.allocDev(_numEntities);
    _lastVelocities.allocDev(_numEntities);
    _lastAccelerations.allocDev(_numEntities);
}

void ClosestApproach::Propagate(int numSteps, bool verbose)
{
    assert(_numEntities != 0); // Ensure initialized
    assert(numSteps > 0);

    GpuPropagator propagator(reinterpret_cast<double*>(_positions.data()),
        reinterpret_cast<double*>(_velocities.data()), _numEntities, _cublasHandle, _stepSize,
        _params, _forceModel, numSteps);

    for (int step = 0; step < numSteps; step++) {
        propagator.Step(nullptr, nullptr, reinterpret_cast<double*>(_accelerations.data()));

        int threadsPerBlock = 256;
        int blockCount = _partitionParams.host.numPairs / threadsPerBlock + 1;
        UpdateClosestApproachKernel<<<blockCount, threadsPerBlock>>>(_partitionParams.dev(),
            _positions, _velocities, _accelerations, _lastPositions, _lastVelocities,
            _lastAccelerations, _approachParams.dev(), _totalNumSteps);
        _totalNumSteps++;
        gpuErrchk(cudaGetLastError());
        gpuErrchk(cudaDeviceSynchronize());

        if (verbose) {
            std::cout << "\rPropagating step " << (step + 1) << " of " << numSteps << std::flush;
        }
    }

    if (verbose) {
        std::cout << std::endl;
    }
}

void ClosestApproach::FindClosest(ClosestApproachData& closestApproaches)
{
    assert(_totalNumSteps > 0); // Ensure that Propagate has been called

    GpopArray<double> closestTimes;
    closestTimes.allocDev(_partitionParams.host.numPairs);

    int threadsPerBlock = 256;
    int blockCount = _partitionParams.host.numPairs / threadsPerBlock + 1;
    CalculateClosestApproachesKernel<<<blockCount, threadsPerBlock>>>(
        _partitionParams.dev(), _approachParams.dev(), _stepSize, _totalNumSteps, closestTimes);
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());

    // Copy the closest distances back to the host
    GpopArray<double>::makeHostCopy(closestTimes, closestApproaches._times);
    GpopArray<double>::makeHostCopy(
        _approachParams.host.closestDistances, closestApproaches._distances);
    GpopArray<GpopVector>::makeHostCopy(
        _approachParams.host.closestPositionsA, closestApproaches._positionsA);
    GpopArray<GpopVector>::makeHostCopy(
        _approachParams.host.closestPositionsB, closestApproaches._positionsB);

    // Make a deep copy of the host partition parameters to return with the results
    closestApproaches._partParams.numSets = _partitionParams.host.numSets;
    closestApproaches._partParams.numPairs = _partitionParams.host.numPairs;
    GpopArray<unsigned>::makeHostCopy(
        _partitionParams.host.setIds, closestApproaches._partParams.setIds);
    GpopArray<unsigned>::makeHostCopy(
        _partitionParams.host.setOffsets, closestApproaches._partParams.setOffsets);
    GpopArray<unsigned>::makeHostCopy(
        _partitionParams.host.numHigherIds, closestApproaches._partParams.numHigherIds);
    GpopArray<unsigned>::makeHostCopy(
        _partitionParams.host.mapOffsets, closestApproaches._partParams.mapOffsets);
}