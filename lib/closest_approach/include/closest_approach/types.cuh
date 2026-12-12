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

#include "closest_approach/utility/partition_parameters.cuh"
#include "gpu_utils/gpu_utils.cuh"
#include "types/arrays.hpp"
#include "types/math.hpp"

struct Arrays3D {
    GpopArrayDev<double> x;
    GpopArrayDev<double> y;
    GpopArrayDev<double> z;

    void allocDev(size_t N)
    {
        x.alloc(N);
        y.alloc(N);
        z.alloc(N);
    }
};

struct ObjectData {
    Arrays3D position;
    Arrays3D velocity;
    Arrays3D acceleration;

    void allocDev(size_t N)
    {
        position.allocDev(N);
        velocity.allocDev(N);
        acceleration.allocDev(N);
    }
};

struct Objects {
    ObjectData o1;
    ObjectData o2;

    void allocDev(size_t N)
    {
        o1.allocDev(N);
        o2.allocDev(N);
    }
};

struct ApproachParameters {
    GpopArrayDev<unsigned> closestSteps;
    GpopArrayDev<double> closestDistances;
    GpopArrayDev<GpopVector> closestPositionsA;
    GpopArrayDev<GpopVector> closestPositionsB;

    Objects closest;
    Objects before;
    Objects after;

    void allocDev(unsigned pairNum)
    {
        closestSteps.alloc(pairNum);
        closestDistances.alloc(pairNum);
        closestPositionsA.alloc(pairNum);
        closestPositionsB.alloc(pairNum);

        closest.allocDev(pairNum);
        before.allocDev(pairNum);
        after.allocDev(pairNum);
    }
};

struct Approach {
    double distance;
    double time;

    double positionA[3];
    double positionB[3];
};

class ClosestApproachData {
    friend class ClosestApproach;

    GpopArrayHost<double> _distances;
    GpopArrayHost<double> _times;
    GpopArrayHost<GpopVector> _positionsA;
    GpopArrayHost<GpopVector> _positionsB;
    PartitionParameters<GpopArrayHost> _partParams;

public:
    // Returns the closest approach between objA and objB. If the pair is invalid (was not
    // included in the partition) or the structure was not populated, { -1.0, -1.0 } is returned.
    inline Approach Get(unsigned objA, unsigned objB)
    {
        if (_distances.data() == nullptr || _times.data() == nullptr) {
            return { -1.0, -1.0, { -1.0, -1.0, -1.0 }, { -1.0, -1.0, -1.0 } }; // Not populated
        }
        if (objA == objB) {
            return { 0.0, 0.0, { 0.0, 0.0, 0.0 }, { 0.0, 0.0, 0.0 } };
        }
        auto idx = _partParams.GetPartitionMapIdx(objA, objB);
        if (idx < 0) {
            return { -1.0, -1.0, { -1.0, -1.0, -1.0 }, { -1.0, -1.0, -1.0 } }; // Invalid pair
        }
        auto& posA = _positionsA[idx];
        auto& posB = _positionsB[idx];
        return { _distances[idx], _times[idx], { posA(0), posA(1), posA(2) },
            { posB(0), posB(1), posB(2) } };
    }
};