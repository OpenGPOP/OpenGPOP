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
#include "gpu_integrator/prediction.cuh"
#include "gpu_startup/gpu_startup.cuh"
#include "gpu_utils/gpu_utils.cuh"
#include "include/gpu_test_helpers.cuh"
#include "include/mock_force_model.cuh"

#include <gtest/gtest.h>

TEST(Prediction, HandCalculation)
{
    {
        double epochPosition[3] = { 0.0, 0.0, 0.0 };
        double epochVelocity[3] = { 0.0, 0.0, 0.0 };
        double accelerationMatrix[27]
            = { 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9 };
        double bigS[3] = { 1, 1, 1 };
        double smallS[3] = { 2, 2, 2 };
        int numSatellites = 1;
        double stepSize = 0.1;
        Poly7Accel accelFun;

        GpopArray<GpopVector> devPosition;
        GpopArray<GpopVector> devVelocity;
        GpopArray<GpopVector> devSmallSVector;
        GpopArray<GpopVector> devBigSVector;
        GpopArray<GpopMatrixCustom<double, 3, 9>> devAccelerationMatrix;

        devPosition.allocDev(numSatellites);
        devVelocity.allocDev(numSatellites);
        devAccelerationMatrix.allocDev(numSatellites);
        devSmallSVector.allocDev(numSatellites);
        devBigSVector.allocDev(numSatellites);

        devPosition.copyIn(epochPosition, 1);
        devVelocity.copyIn(epochVelocity, 1);
        devBigSVector.copyIn(bigS, 1);
        devSmallSVector.copyIn(smallS, 1);
        devAccelerationMatrix.copyIn(accelerationMatrix, 1);

        GpopArray<GpopMatrixCustom<double, 10, 9>> devA;
        GpopArray<GpopMatrixCustom<double, 10, 9>> devB;
        gpu_constants::createCoefficients(devA, devB);

        MockForceModel forceModel(numSatellites, stepSize, accelFun);
        cublasHandle_t cublas;
        cublasCreate(&cublas);
        forceModel.InitializePropagation(4, 10);

        Predictor predictor(forceModel, &cublas, numSatellites, stepSize);
        predictor.SetPointers(devPosition, devVelocity, devAccelerationMatrix, devA, devB,
            devSmallSVector, devBigSVector);

        predictor.Predict(5);

        double expectedPosition[3] = {
            0.083333333333333,
            0.083333333333333,
            0.083333333333333,
        };
        double expectedVelocity[3] = { 1.141666666666669, 1.141666666666669, 1.141666666666669 };

        devPosition.moveToHost();
        EXPECT_FLOAT_EQ(expectedPosition[0], devPosition[0](0));
        EXPECT_FLOAT_EQ(expectedPosition[1], devPosition[0](1));
        EXPECT_FLOAT_EQ(expectedPosition[2], devPosition[0](2));

        devVelocity.moveToHost();
        EXPECT_DOUBLE_EQ(expectedVelocity[0], devVelocity[0](0));
        EXPECT_DOUBLE_EQ(expectedVelocity[1], devVelocity[0](1));
        EXPECT_DOUBLE_EQ(expectedVelocity[2], devVelocity[0](2));

        cublasDestroy(cublas);
    }

    gpuErrchk(cudaGetLastError());
    cudaDeviceReset();
}
