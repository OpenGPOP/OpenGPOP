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

#include "force_model/force_model.cuh"
#include "gpu_propagator/gpu_propagator.cuh"
#include "gpu_utils/gpu_utils.cuh"
#include "perturbation_generator/perturbation_generator.cuh"

#include <gtest/gtest.h>

class ForceModelTest : public ::testing::Test {
protected:
    void SetUp() { cublasCreate(&_cublasHandle); }

    void TearDown() override
    {
        cublasDestroy(_cublasHandle);
        gpuErrchk(cudaGetLastError());
        cudaDeviceReset();
    }

    cublasHandle_t _cublasHandle;
};

TEST_F(ForceModelTest, SameResultsForAllSatellites)
{
    GpopVector epochPositionHost { { -3884872, -5749111, 14723 } }; // [m]
    GpopVector epochVelocityHost { {
        -795.304,
        573.772,
        7518.179,
    } }; // [m/s]
    PerturbationGenerator perturbationGenerator(epochPositionHost, epochVelocityHost);
    const int numSatellites = 8;
    const double stepSize = 30.0;
    GpopArrayDev<GpopVector> devPositions;
    GpopArrayDev<GpopVector> devVelocities;
    perturbationGenerator.generatePerturbedSatellites(
        numSatellites, 0.0, devPositions, devVelocities, nullptr, nullptr);

    GpopArrayDev<GpopMatrixCustom<double, 3, 9>> devAccelerationMatrix;
    devAccelerationMatrix.alloc(numSatellites);

    FullPerturbationParameters params;
    params.StartTimeUTC.Year = 2015;
    params.StartTimeUTC.Month = 5;
    params.StartTimeUTC.Day = 4;
    params.StartTimeUTC.Hour = 22;
    params.StartTimeUTC.Min = 22;
    params.StartTimeUTC.Sec = 2;

    ForceModel forceModel(&_cublasHandle, numSatellites, stepSize, &params);
    int numSteps = 10;
    forceModel.PreInitialize();
    forceModel.InitializeGeneration(4, 4);
    forceModel.InitializePropagation(4, numSteps);

    forceModel.ComputePropagationAcceleration(
        devPositions, devVelocities, devAccelerationMatrix, 0, 0);

    GpopArrayHost<GpopMatrixCustom<double, 3, 9>> hostAccelerationMatrix;
    devAccelerationMatrix.cloneTo(hostAccelerationMatrix);

    for (int sat = 1; sat < numSatellites; sat++) {
        EXPECT_EQ(hostAccelerationMatrix[sat](0, 0), hostAccelerationMatrix[0](0, 0))
            << "sat num: " << sat;
        EXPECT_EQ(hostAccelerationMatrix[sat](1, 0), hostAccelerationMatrix[0](1, 0))
            << "sat num: " << sat;
        EXPECT_EQ(hostAccelerationMatrix[sat](2, 0), hostAccelerationMatrix[0](2, 0))
            << "sat num: " << sat;
    }
}
