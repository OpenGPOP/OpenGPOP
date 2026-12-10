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

#include "force_model/iforce_model.cuh"
#include "types/Memory.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <string>

struct FullStartupData {
    GpopArray<GpopMatrixCustom<double, 3, 9>> devBigS;
    GpopArray<GpopMatrixCustom<double, 3, 9>> devSmallS;
    GpopArray<GpopMatrixCustom<double, 3, 9>> devAccelerationMatrix;
    GpopArray<GpopMatrixCustom<double, 3, 9>> devPositionMatrix;
    GpopArray<GpopMatrixCustom<double, 3, 9>> devVelocityMatrix;
    GpopArray<GpopMatrixCustom<double, 10, 9>> devA;
    GpopArray<GpopMatrixCustom<double, 10, 9>> devB;
};

struct StartupPredictionData {
    GpopArray<GpopMatrixCustom<double, 3, 9>> devPositionMatrix;
    GpopArray<GpopMatrixCustom<double, 3, 9>> devVelocityMatrix;
};

class RK8 {
    int _numSatellites;
    GpopArrayDev<GpopMatrixCustom<double, 3, 9>> _devPositionMatrix;
    GpopArrayDev<GpopMatrixCustom<double, 3, 9>> _devVelocityMatrix;
    GpopArray<GpopMatrixCustom<double, 3, 10>> _devKx;
    GpopArray<GpopMatrixCustom<double, 3, 10>> _devKv;
    GpopArrayDev<GpopVector> _devTempX;
    GpopArrayDev<GpopVector> _devTempV;
    GpopStruct<GpopMatrixCustom<double, 9, 9>> _devRk8aTransposed;
    GpopStruct<GpopVectorCustom<double, 10>> _devRk8b;
    IForceModel& _forceModel;
    double _timeStep;
    cublasHandle_t* _cublasHandle;

public:
    RK8(int numSatellites, GpopArrayDev<GpopMatrixCustom<double, 3, 9>> devPositionMatrix,
        GpopArrayDev<GpopMatrixCustom<double, 3, 9>> devVelocityMatrix,
        GpopArrayDev<GpopVector> devTempX, GpopArrayDev<GpopVector> devTempV,
        IForceModel& forceModel, double timeStep, cublasHandle_t* cublasHandle);

    ~RK8() = default;

    void step(int step);
};

class StartupPredictor {

public:
    StartupPredictionData Predict(int numSatellites, GpopArrayDev<GpopVector> devPosition,
        GpopArrayDev<GpopVector> devVelocity, GpopArrayDev<GpopVector> devTempX,
        GpopArrayDev<GpopVector> devTempV, IForceModel& forceModel, double timeStep,
        cublasHandle_t* cublasHandle);
};

class StartupCorrector {
    cublasHandle_t* _cublasHandle;
    double _timeStep;
    IForceModel& _forceModel;
    int _numSatellites;
    GpopArray<GpopMatrixCustom<double, 3, 9>> _devPositionMatrix;
    GpopArray<GpopMatrixCustom<double, 3, 9>> _devVelocityMatrix;
    GpopArray<GpopMatrixCustom<double, 3, 9>> _devAccelerationMatrix;
    GpopArray<GpopMatrixCustom<double, 10, 9>>
        _devA; // Eighth-Order Gauss-Jackson Coefficients in Ordinate Form (table 6)
    GpopArray<GpopMatrixCustom<double, 10, 9>>
        _devB; // Eighth-Order Summed-Adams Coefficients in Ordinate Form (table 5)
    GpopArrayDev<GpopVector> _devTempX;
    GpopArrayDev<GpopVector> _devTempV;
    GpopArray<GpopMatrixCustom<double, 3, 9>> _devSmallS;
    GpopArray<GpopMatrixCustom<double, 3, 9>> _devBigS;

public:
    void CalculateS0();
    void CalculateAccelerationMatrix(bool calculateForEpoch);
    StartupCorrector(cublasHandle_t* cublasHandle, double timeStep, IForceModel& forceModel,
        int numSatellites, GpopArray<GpopMatrixCustom<double, 3, 9>>&& devPositionMatrix,
        GpopArray<GpopMatrixCustom<double, 3, 9>>&& devVelocityMatrix,
        GpopArray<GpopMatrixCustom<double, 3, 9>>&& devAccelerationMatrix,
        GpopArrayDev<GpopVector> devTempX, GpopArrayDev<GpopVector> devTempV);
    void Correct();
    FullStartupData getData();
};

class GpuStartup {
    GpopArrayDev<GpopVector> _devPositions;
    GpopArrayDev<GpopVector> _devVelocities;
    GpopArray<GpopMatrixCustom<double, 3, 9>> _devPositionMatrix;
    GpopArray<GpopMatrixCustom<double, 3, 9>> _devVelocityMatrix;
    GpopArray<GpopVector> _devTempX;
    GpopArray<GpopVector> _devTempV;
    double _timeStep;
    uint _numSatellites;
    cublasHandle_t* _cublasHandle;
    IForceModel& _forceModel;
    GpopArray<GpopMatrixCustom<double, 3, 9>> _devAccelerationMatrix;
    int _numCorrections;
    int _maxPropagationSteps;

    void Predict();

public:
    // Default value came to me in my dream
    GpuStartup(GpopArrayDev<GpopVector> epochPositions, GpopArrayDev<GpopVector> epochVelocities,
        uint numSatellites, cublasHandle_t* cublasHandle, double timeStep, IForceModel& forceModel,
        int maxPropagationSteps, int numCorrections = 7 /* must be at least one*/);

    FullStartupData Startup();
    ~GpuStartup() = default;
};
