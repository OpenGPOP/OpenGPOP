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
#include "closest_approach/utility/interpolation.cuh"
#include "closest_approach/utility/partition_parameters.cuh"
#include <cstdio>

__device__ void UpdateDimensions(
    Arrays3D* arrays, GpopArrayDevHandle<GpopVector> src, unsigned tIdx, unsigned objIdx)
{
    auto& vec = src[objIdx];
    arrays->x[tIdx] = vec(0);
    arrays->y[tIdx] = vec(1);
    arrays->z[tIdx] = vec(2);
}

__device__ void UpdateApproachStates(Objects* objs, GpopArrayDevHandle<GpopVector> positions,
    GpopArrayDevHandle<GpopVector> velocities, GpopArrayDevHandle<GpopVector> accelerations,
    unsigned idx, unsigned idxA, unsigned idxB)
{
    UpdateDimensions(&objs->o1.position, positions, idx, idxA);
    UpdateDimensions(&objs->o1.velocity, velocities, idx, idxA);
    UpdateDimensions(&objs->o1.acceleration, accelerations, idx, idxA);

    UpdateDimensions(&objs->o2.position, positions, idx, idxB);
    UpdateDimensions(&objs->o2.velocity, velocities, idx, idxB);
    UpdateDimensions(&objs->o2.acceleration, accelerations, idx, idxB);
}

__device__ void UpdateLastArray(GpopArrayDevHandle<GpopVector> last,
    GpopArrayDevHandle<GpopVector> current, unsigned idxA, unsigned idxB)
{
    last[idxA] = current[idxA];
    last[idxB] = current[idxB];
}

__global__ void UpdateClosestApproachKernel(PartitionParameters<GpopArrayDev>* partitionParams,
    GpopArrayDevHandle<GpopVector> pos, GpopArrayDevHandle<GpopVector> vel,
    GpopArrayDevHandle<GpopVector> acc, GpopArrayDevHandle<GpopVector> lastPos,
    GpopArrayDevHandle<GpopVector> lastVel, GpopArrayDevHandle<GpopVector> lastAcc,
    ApproachParameters* ap, unsigned stepNum)
{
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= partitionParams->numPairs)
        return;

    unsigned idxA, idxB;
    if (!partitionParams->GetPartitionMapPair(idx, idxA, idxB))
        return; // Should never happen

    auto& posA = pos[idxA];
    auto& posB = pos[idxB];
    double dx = posA(0) - posB(0);
    double dy = posA(1) - posB(1);
    double dz = posA(2) - posB(2);
    double dist = sqrt(dx * dx + dy * dy + dz * dz);

    // New closest approach
    if (dist < ap->closestDistances[idx]) {
        ap->closestDistances[idx] = dist;
        ap->closestSteps[idx] = stepNum;
        UpdateApproachStates(&ap->closest, pos, vel, acc, idx, idxA, idxB);
        UpdateApproachStates(&ap->before, lastPos, lastVel, lastAcc, idx, idxA, idxB);
    }
    // Step after the closest approach
    else if (ap->closestSteps[idx] == stepNum - 1) {
        UpdateApproachStates(&ap->after, pos, vel, acc, idx, idxA, idxB);
    }

    // TODO: Fix race?
    UpdateLastArray(lastPos, pos, idxA, idxB);
    UpdateLastArray(lastVel, vel, idxA, idxB);
    UpdateLastArray(lastAcc, acc, idxA, idxB);
}

__global__ void CalculateClosestApproachesKernel(PartitionParameters<GpopArrayDev>* partParams,
    ApproachParameters* ap, double stepSize, unsigned totalSteps,
    GpopArrayDevHandle<double> closestTimes)
{
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= partParams->numPairs)
        return;

    // Check if first/last step was closest
    auto closestStep = ap->closestSteps[idx];
    if (closestStep == 0) {
        closestTimes[idx] = 0.0;
        return;
    }
    if (closestStep == totalSteps - 1) {
        closestTimes[idx] = (double)totalSteps * stepSize;
        return;
    }

    // Interpolate object A
    HermitePolynomial polyAx(ap->before.o1.position.x[idx], ap->before.o1.velocity.x[idx],
        ap->before.o1.acceleration.x[idx], // before
        ap->closest.o1.position.x[idx], ap->closest.o1.velocity.x[idx],
        ap->closest.o1.acceleration.x[idx], // closest
        ap->after.o1.position.x[idx], ap->after.o1.velocity.x[idx],
        ap->after.o1.acceleration.x[idx], // after
        stepSize);
    HermitePolynomial polyAy(ap->before.o1.position.y[idx], ap->before.o1.velocity.y[idx],
        ap->before.o1.acceleration.y[idx], // before
        ap->closest.o1.position.y[idx], ap->closest.o1.velocity.y[idx],
        ap->closest.o1.acceleration.y[idx], // closest
        ap->after.o1.position.y[idx], ap->after.o1.velocity.y[idx],
        ap->after.o1.acceleration.y[idx], // after
        stepSize);
    HermitePolynomial polyAz(ap->before.o1.position.z[idx], ap->before.o1.velocity.z[idx],
        ap->before.o1.acceleration.z[idx], // before
        ap->closest.o1.position.z[idx], ap->closest.o1.velocity.z[idx],
        ap->closest.o1.acceleration.z[idx], // closest
        ap->after.o1.position.z[idx], ap->after.o1.velocity.z[idx],
        ap->after.o1.acceleration.z[idx], // after
        stepSize);
    InterpolatedObject objA { polyAx, polyAy, polyAz };

    // Interpolate object B
    HermitePolynomial polyBx(ap->before.o2.position.x[idx], ap->before.o2.velocity.x[idx],
        ap->before.o2.acceleration.x[idx], // before
        ap->closest.o2.position.x[idx], ap->closest.o2.velocity.x[idx],
        ap->closest.o2.acceleration.x[idx], // closest
        ap->after.o2.position.x[idx], ap->after.o2.velocity.x[idx],
        ap->after.o2.acceleration.x[idx], // after
        stepSize);
    HermitePolynomial polyBy(ap->before.o2.position.y[idx], ap->before.o2.velocity.y[idx],
        ap->before.o2.acceleration.y[idx], // before
        ap->closest.o2.position.y[idx], ap->closest.o2.velocity.y[idx],
        ap->closest.o2.acceleration.y[idx], // closest
        ap->after.o2.position.y[idx], ap->after.o2.velocity.y[idx],
        ap->after.o2.acceleration.y[idx], // after
        stepSize);
    HermitePolynomial polyBz(ap->before.o2.position.z[idx], ap->before.o2.velocity.z[idx],
        ap->before.o2.acceleration.z[idx], // before
        ap->closest.o2.position.z[idx], ap->closest.o2.velocity.z[idx],
        ap->closest.o2.acceleration.z[idx], // closest
        ap->after.o2.position.z[idx], ap->after.o2.velocity.z[idx],
        ap->after.o2.acceleration.z[idx], // after
        stepSize);
    InterpolatedObject objB { polyBx, polyBy, polyBz };

    ApproachFunc approachFunc { objA, objB };
    double t = FindRoot(approachFunc, 0.0, stepSize);
    closestTimes[idx] = t + ap->closestSteps[idx] * stepSize;

    // Calculate the closest distance
    double dx = objA.x(t) - objB.x(t);
    double dy = objA.y(t) - objB.y(t);
    double dz = objA.z(t) - objB.z(t);
    ap->closestDistances[idx] = sqrt(dx * dx + dy * dy + dz * dz);
    auto& posA = ap->closestPositionsA[idx];
    posA(0) = objA.x(t);
    posA(1) = objA.y(t);
    posA(2) = objA.z(t);
    auto& posB = ap->closestPositionsB[idx];
    posB(0) = objB.x(t);
    posB(1) = objB.y(t);
    posB(2) = objB.z(t);

    // printf("dx: %f, dy: %f, dz: %f\n", dx, dy, dz);
    // printf("point_A = [%f, %f, %f]\n"
    //        "point_B = [%f, %f, %f]\n\n",
    //     objA.x(t), objA.y(t), objA.z(t), objB.x(t), objB.y(t), objB.z(t));
    // // Print A before, closest, after points
    // // Print sat_A (o1) in Python dictionary format
    // printf("sat_A = {\n"
    //        "    \"before\":  [%f, %f, %f],\n"
    //        "    \"closest\": [%f, %f, %f],\n"
    //        "    \"after\":   [%f, %f, %f]\n"
    //        "}\n\n",
    //     ap->before.o1.position.x[idx], ap->before.o1.position.y[idx],
    //     ap->before.o1.position.z[idx], ap->closest.o1.position.x[idx],
    //     ap->closest.o1.position.y[idx], ap->closest.o1.position.z[idx],
    //     ap->after.o1.position.x[idx], ap->after.o1.position.y[idx],
    //     ap->after.o1.position.z[idx]);

    // // Print sat_B (o2) in Python dictionary format
    // printf("sat_B = {\n"
    //        "    \"before\":  [%f, %f, %f],\n"
    //        "    \"closest\": [%f, %f, %f],\n"
    //        "    \"after\":   [%f, %f, %f]\n"
    //        "}\n\n",
    //     ap->before.o2.position.x[idx], ap->before.o2.position.y[idx],
    //     ap->before.o2.position.z[idx], ap->closest.o2.position.x[idx],
    //     ap->closest.o2.position.y[idx], ap->closest.o2.position.z[idx],
    //     ap->after.o2.position.x[idx], ap->after.o2.position.y[idx],
    //     ap->after.o2.position.z[idx]);
}