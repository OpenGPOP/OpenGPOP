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

class Predictor {
    GpopArrayDevHandle<GpopVector> _devPositionVector;
    GpopArrayDevHandle<GpopVector> _devVelocityVector;
    GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> _devAccelerationMatrix;
    GpopArrayDevHandle<GpopMatrixCustom<double, 10, 9>> _devA;
    GpopArrayDevHandle<GpopMatrixCustom<double, 10, 9>> _devB;
    GpopArrayDevHandle<GpopVector> _devSmallSVector;
    GpopArrayDevHandle<GpopVector> _devBigSVector;

    IForceModel& _forceModel;
    cublasHandle_t* _cublasHandle;
    int _numSatellites;
    double _stepSize;

public:
    Predictor(
        IForceModel& forceModel, cublasHandle_t* cublasHandle, int numSatellites, double stepSize);

    void SetPointers(GpopArrayDevHandle<GpopVector> devPositionVector,
        GpopArrayDevHandle<GpopVector> devVelocityVector,
        GpopArrayDevHandle<GpopMatrixCustom<double, 3, 9>> devAccelerationMatrix,
        GpopArrayDevHandle<GpopMatrixCustom<double, 10, 9>> devA,
        GpopArrayDevHandle<GpopMatrixCustom<double, 10, 9>> devB,
        GpopArrayDevHandle<GpopVector> devSmallSVector,
        GpopArrayDevHandle<GpopVector> devBigSVector);

    void Predict(int stepNum);
};
