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
    GpopArrayDev<GpopMatrixCustom<double, 3, 9>> devBigS;
    GpopArrayDev<GpopMatrixCustom<double, 3, 9>> devSmallS;
    GpopArrayDev<GpopMatrixCustom<double, 3, 9>> devAccelerationMatrix;
    GpopArrayDev<GpopMatrixCustom<double, 3, 9>> devPositionMatrix;
    GpopArrayDev<GpopMatrixCustom<double, 3, 9>> devVelocityMatrix;
    GpopArrayDev<GpopMatrixCustom<double, 10, 9>> devA;
    GpopArrayDev<GpopMatrixCustom<double, 10, 9>> devB;
};

class RK8 {
    int _numSatellites;
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> _devPositionMatrix;
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> _devVelocityMatrix;
    GpopArrayDev<GpopMatrixCustom<double, 3, 10>> _devKx;
    GpopArrayDev<GpopMatrixCustom<double, 3, 10>> _devKv;
    GpopArrayDevHandle<GpopVector> _devTempX;
    GpopArrayDevHandle<GpopVector> _devTempV;
    GpopStruct<GpopMatrixCustom<double, 9, 9>> _devRk8aTransposed;
    GpopStruct<GpopVectorCustom<double, 10>> _devRk8b;
    IForceModel& _forceModel;
    double _timeStep;
    cublasHandle_t* _cublasHandle;

public:
    RK8(int numSatellites, GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> devPositionMatrix,
        GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> devVelocityMatrix,
        GpopArrayDevHandle<GpopVector> devTempX, GpopArrayDevHandle<GpopVector> devTempV,
        IForceModel& forceModel, double timeStep, cublasHandle_t* cublasHandle);

    ~RK8() = default;

    void step(int step);
};

class StartupPredictor {

public:
    void Predict(int numSatellites, GpopArrayDevHandle<GpopVector> devPosition,
        GpopArrayDevHandle<GpopVector> devVelocity, GpopArrayDevHandle<GpopVector> devTempX,
        GpopArrayDevHandle<GpopVector> devTempV,
        GpopArrayDev<GpopMatrixCustom<double, 3, 9>>& devPositionMatrix,
        GpopArrayDev<GpopMatrixCustom<double, 3, 9>>& devVelocityMatrix, IForceModel& forceModel,
        double timeStep, cublasHandle_t* cublasHandle);
};

class StartupCorrector {
    cublasHandle_t* _cublasHandle;
    double _timeStep;
    IForceModel& _forceModel;
    int _numSatellites;
    FullStartupData& _data;
    GpopArrayDevHandle<GpopVector> _devTempX;
    GpopArrayDevHandle<GpopVector> _devTempV;

public:
    void CalculateS0();
    void CalculateAccelerationMatrix(bool calculateForEpoch);
    StartupCorrector(cublasHandle_t* cublasHandle, double timeStep, IForceModel& forceModel,
        int numSatellites, FullStartupData& data, GpopArrayDevHandle<GpopVector> devTempX,
        GpopArrayDevHandle<GpopVector> devTempV);
    void Correct();
};

class GpuStartup {
    GpopArrayDevHandle<GpopVector> _devPositions;
    GpopArrayDevHandle<GpopVector> _devVelocities;
    GpopArrayDev<GpopVector> _devTempX;
    GpopArrayDev<GpopVector> _devTempV;
    double _timeStep;
    uint _numSatellites;
    cublasHandle_t* _cublasHandle;
    IForceModel& _forceModel;
    int _numCorrections;
    int _maxPropagationSteps;

    void Predict(FullStartupData& data);

public:
    // Default value came to me in my dream
    GpuStartup(GpopArrayDevHandle<GpopVector> epochPositions,
        GpopArrayDevHandle<GpopVector> epochVelocities, uint numSatellites,
        cublasHandle_t* cublasHandle, double timeStep, IForceModel& forceModel,
        int maxPropagationSteps, int numCorrections = 7 /* must be at least one*/);

    void Startup(FullStartupData& data);
    ~GpuStartup() = default;
};
