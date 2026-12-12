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

#include "gpu_constants/gpu_constants.cuh"
#include "gpu_propagator/device/dev_functions.cuh"
#include "gpu_propagator/gpu_propagator.cuh"
#include "gpu_test_helpers.cuh"
#include "mock_force_model.cuh"

#include <gtest/gtest.h>

class IntegratorTest : public ::testing::Test {
protected:
    void TearDown() override
    {
        gpuErrchk(cudaGetLastError());
        cudaDeviceReset();
    }
};

TEST_F(IntegratorTest, MockForceModel)
{
    AccelerationFunction accelerationFunction;

    MockForceModel forceModel(1, 1, accelerationFunction);
    forceModel.PreInitialize();
    forceModel.InitializeGeneration(4, 4);
    GpopArray<GpopVector> devPosition;
    GpopArray<GpopVector> devVelocity;
    GpopArray<GpopMatrixCustom<double, 3, 10>> devKMatrix;
    devPosition.allocDev(1);
    devVelocity.allocDev(1);
    devKMatrix.allocDev(1);
    forceModel.ComputeGenerationAcceleration(devPosition, devVelocity, devKMatrix, 1, 0);
    devKMatrix.moveToHost();

    EXPECT_EQ(devKMatrix[0](0, 0), 1);
    EXPECT_EQ(devKMatrix[0](1, 0), 2);
    EXPECT_EQ(devKMatrix[0](2, 0), 3);
}

TEST_F(IntegratorTest, Stationary)
{
    NoAcceleration acceleration;
    MockForceModel forceModel(1, 1, acceleration);

    GpopVector hostPositions[2] = { { { 0, 0, 0 } }, { { 1, 1, 1 } } };
    GpopVector hostVelocities[2] = { { { 0, 0, 0 } }, { { 0, 0, 0 } } };
    GpopVector hostEpochPositions[2] = { { { 0, 0, 0 } }, { { 1, 1, 1 } } };
    GpopVector hostEpochVelocities[2] = { { { 0, 0, 0 } }, { { 0, 0, 0 } } };
    GpopArray<GpopVector> devPosition;
    GpopArray<GpopVector> devVelocity;
    devPosition.allocDev(2);
    devVelocity.allocDev(2);
    devPosition.copyIn(hostPositions, 2);
    devVelocity.copyIn(hostVelocities, 2);

    cublasHandle_t cublas;
    cublasCreate(&cublas);
    GpuPropagator propagator(devPosition, devVelocity, 2, &cublas, 1, nullptr, forceModel, 10);
    for (int i = 0; i < 10; i++) {
        propagator.Step(hostPositions, hostVelocities);
        for (int s = 0; s < 2; s++) {
            for (int j = 0; j < 3; j++) {
                EXPECT_EQ(hostPositions[s](j), hostEpochPositions[s](j));
                EXPECT_EQ(hostVelocities[s](j), hostEpochVelocities[s](j));
            }
        }
    }

    cublasDestroy(cublas);
}

TEST_F(IntegratorTest, ConstantSpeed)
{
    NoAcceleration acceleration;
    MockForceModel forceModel(1, 1, acceleration);

    GpopVector hostPositions[2] = { { { 0, 0, 0 } }, { { 1, 1, 1 } } };
    GpopVector hostVelocities[2] = { { { 1, 1, 1 } }, { { 1, 1, 1 } } };
    GpopVector hostEpochPositions[2] = { { { 0, 0, 0 } }, { { 1, 1, 1 } } };
    GpopVector hostEpochVelocities[2] = { { { 1, 1, 1 } }, { { 1, 1, 1 } } };
    GpopArray<GpopVector> devPosition;
    GpopArray<GpopVector> devVelocity;
    devPosition.allocDev(2);
    devVelocity.allocDev(2);
    devPosition.copyIn(hostPositions, 2);
    devVelocity.copyIn(hostVelocities, 2);

    cublasHandle_t cublas;
    cublasCreate(&cublas);
    GpuPropagator propagator(devPosition, devVelocity, 2, &cublas, 1, nullptr, forceModel, 10);
    for (int i = 0; i < 10; i++) {
        propagator.Step(hostPositions, hostVelocities);
        for (int s = 0; s < 2; s++) {
            for (int j = 0; j < 3; j++) {
                EXPECT_DOUBLE_EQ(hostPositions[s](j), hostEpochPositions[s](j) + i + 1);
                EXPECT_DOUBLE_EQ(hostVelocities[s](j), hostEpochVelocities[s](j));
            }
        }
    }

    cublasDestroy(cublas);
}

template <typename accelerationFunction, typename actualFunction>
double getGlobalError(int steps, double stepSize, double hostPosition[3], double hostVelocity[3],
    accelerationFunction acceleration, actualFunction actual, int numCorrections)
{
    constexpr int numSatellites = 1;
    MockForceModel model(numSatellites, stepSize, acceleration);
    constexpr int dim = 3;

    GpopArray<GpopVector> devPosition;
    GpopArray<GpopVector> devVelocity;

    devPosition.allocDev(numSatellites);
    devVelocity.allocDev(numSatellites);

    devPosition.copyIn(hostPosition, numSatellites);
    devVelocity.copyIn(hostVelocity, numSatellites);

    cublasHandle_t cublas;
    cublasCreate(&cublas);

    GpuPropagator propagator(devPosition, devVelocity, numSatellites, &cublas, stepSize, nullptr,
        model, steps, numCorrections);

    // Propagate and find the biggest error
    double err = 0;
    double expectedPosition[dim];
    for (int i = 0; i < steps; ++i) {
        GpopVector calculatedPosition;
        GpopVector calculatedVelocity;
        propagator.Step(&calculatedPosition, &calculatedVelocity);
        double exact = actual((i + 1) * stepSize);
        expectedPosition[0] = exact;
        expectedPosition[1] = exact;
        expectedPosition[2] = exact;
        double currentError = l2_error(expectedPosition, calculatedPosition.data, dim);
        if (currentError > err) {
            err = currentError;
        }
    }

    cublasDestroy(cublas);

    return err;
}

TEST_F(IntegratorTest, Poly7)
{
    int stepCount = 20;
    double stepSize = 0.1;
    double hostPosition[3] = { 0, 0, 0 };
    double hostVelocity[3] = { 0, 0, 0 };

    double err = getGlobalError(
        stepCount, stepSize, hostPosition, hostVelocity, Poly7Accel(), Exact7Position(), 1);
    EXPECT_NEAR(err, 0, 1e-13);
}

TEST_F(IntegratorTest, Poly8)
{
    int stepCount = 20;
    double stepSize = 0.1;
    double hostPosition[3] = { 0, 0, 0 };
    double hostVelocity[3] = { 0, 0, 0 };

    double err = getGlobalError(
        stepCount, stepSize, hostPosition, hostVelocity, Poly8Accel(), Exact8Position(), 1);
    EXPECT_NEAR(err, 0, 2e-13);
}

TEST_F(IntegratorTest, Convergance)
{
    int stepCount = 40;
    double stepSize = 0.1;
    double hostPosition[3] = { 1, 1, 1 };
    double hostVelocity[3] = { 0, 0, 0 };

    double prevErr = 1000000000;
    for (int numCorrections = 1; numCorrections <= 5; numCorrections++) {

        double err = getGlobalError(stepCount, stepSize, hostPosition, hostVelocity,
            DampedOscillatorAccel(), DampedOscillatorExact(), numCorrections);
        EXPECT_GT(prevErr, err) << "Num corrections: " << numCorrections;
        prevErr = err;
    }
}

TEST_F(IntegratorTest, FinalizeCorrectionKernel)
{
    double stepSize = 0.1;
    double hostPosition[3] = { 1, 1, 1 };
    double hostVelocity[3] = { 2, 2, 2 };
    double hostBigS[3] = { 3, 3, 3 };
    double hostSmallS[3] = { 4, 4, 4 };

    double hostAccelerationMatrix[27]
        = { 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9 };
    GpopArray<GpopVector> devPosition;
    GpopArray<GpopVector> devVelocity;
    GpopArray<GpopVector> devBigS;
    GpopArray<GpopVector> devSmallS;
    GpopArray<GpopMatrixCustom<double, 3, 9>> devAccelerationMatrix;
    devPosition.allocDev(1);
    devVelocity.allocDev(1);
    devBigS.allocDev(1);
    devSmallS.allocDev(1);
    devAccelerationMatrix.allocDev(1);

    devPosition.copyIn(hostPosition, 1);
    devVelocity.copyIn(hostVelocity, 1);
    devBigS.copyIn(hostBigS, 1);
    devSmallS.copyIn(hostSmallS, 1);
    devAccelerationMatrix.copyIn(hostAccelerationMatrix, 1);

    GpopArray<GpopMatrixCustom<double, 10, 9>> devA;
    GpopArray<GpopMatrixCustom<double, 10, 9>> devB;
    gpu_constants::createCoefficients(devA, devB);

    FinalizeCorrectionKernel<<<1, 1>>>(devPosition, devVelocity, devAccelerationMatrix, devSmallS,
        devBigS, devA, devB, stepSize, 1);
    gpuErrchk(cudaGetLastError());

    devPosition.moveToHost();
    devVelocity.moveToHost();

    double expectedVelocity[3] = { 0.408277901785714, 0.408277901785714, 0.408277901785714 };
    double expectedPosition[3] = { 0.045496538487554, 0.045496538487554, 0.045496538487554 };

    EXPECT_FLOAT_EQ(expectedPosition[0], devPosition[0](0));
    EXPECT_FLOAT_EQ(expectedPosition[1], devPosition[0](1));
    EXPECT_FLOAT_EQ(expectedPosition[2], devPosition[0](2));
    EXPECT_FLOAT_EQ(expectedVelocity[0], devVelocity[0](0));
    EXPECT_FLOAT_EQ(expectedVelocity[1], devVelocity[0](1));
    EXPECT_FLOAT_EQ(expectedVelocity[2], devVelocity[0](2));
}
