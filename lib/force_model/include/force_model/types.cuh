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
#include "gpu_utils/gpu_utils.cuh"
#include "types/arrays.hpp"
#include "types/math.hpp"
#include "types/exec_params.hpp"
#include <array>
#include <cstddef>
#include <cstring>
#include <cuda_runtime_api.h>
#include <utility>

struct TimePointParametersSlice {
    GpopMatrix* ITRS_to_GCRS;
    double* mjd;
};

struct TimePointParameters {
    // International Terrestrial Reference System (ITRS) to Geocentric Celestial Reference System
    // (GCRS) transformation matrix. The inverse transformation (GCRS to ITRS) is the transpose of
    // this matrix, since it's orthogonal.
    GpopArrayDev<GpopMatrix> ITRS_to_GCRS;
    GpopArrayDev<double> mjd;

    TimePointParameters() = default;
    explicit TimePointParameters(uint N)
        : ITRS_to_GCRS(N)
        , mjd(N)
    {
    }
};

struct TimePointTempParameters {
    // 4 matrices, which multiplied give the Q(t) matrix
    GpopArrayDev<GpopMatrix> Q_R1;
    GpopArrayDev<GpopMatrix> Q_R2;
    GpopArrayDev<GpopMatrix> Q_R3;
    GpopArrayDev<GpopMatrix> Q_R4;

    // 3 matrices, which multiplied give the W(t) matrix
    GpopArrayDev<GpopMatrix> W_R1;
    GpopArrayDev<GpopMatrix> W_R2;
    GpopArrayDev<GpopMatrix> W_R3;

    // The R(t) matrix
    GpopArrayDev<GpopMatrix> R;

    explicit TimePointTempParameters(uint N)
        : Q_R1(N)
        , Q_R2(N)
        , Q_R3(N)
        , Q_R4(N)
        , W_R1(N)
        , W_R2(N)
        , W_R3(N)
        , R(N)
    {
    }
};

struct NutationTerm {
    double sine_coeff_uas; // A_i (lon) or B"_i (obl)
    double cosine_coeff_uas; // A"_i (lon) or B_i (obl)
    std::array<int, 14> args;
};

template <template <typename> class ArrayT> struct NutationTables {
    ArrayT<NutationTerm> j0;
    ArrayT<NutationTerm> j1;
};

template <template <typename> class ArrayT> struct NutationDataset {
    NutationTables<ArrayT> lon;
    NutationTables<ArrayT> obl;
};

// Struct representing a single extracted row
struct EOPRecord {
    double mjd_utc;
    double xp;
    double yp;
    double ut1_utc;
};

template <template <typename> class ArrayT> struct EOPDataset {
    ArrayT<EOPRecord> records;

    // Find records by MJD_UTC using binary search and perform linear interpolation.
    // Clamps to the first or last value if out of bounds.
    __host__ __device__ EOPRecord getRecord(double target_mjd) const
    {
        const uint count = records.size();
        // Safety check for empty dataset
        if (count == 0) {
            return EOPRecord { -1.0, 0.0, 0.0, 0.0 };
        }

        // --- Out-of-bounds checks (Clamp to first/last) ---
        if (target_mjd <= records[0].mjd_utc) {
            return records[0];
        }
        if (target_mjd >= records[count - 1].mjd_utc) {
            return records[count - 1];
        }

        // --- Binary Search ---
        int left = 0;
        int right = static_cast<int>(count) - 1;

        while (left <= right) {
            int mid = left + (right - left) / 2;
            double current_mjd = records[mid].mjd_utc;

            if (current_mjd == target_mjd) {
                return records[mid]; // Exact match found
            } else if (current_mjd < target_mjd) {
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }

        // --- Linear Interpolation ---
        // At this point, exact match wasn't found, and target_mjd is strictly between
        // records[right] and records[left].
        const EOPRecord& r0 = records[right];
        const EOPRecord& r1 = records[left];

        double t0 = r0.mjd_utc;
        double t1 = r1.mjd_utc;

        // Calculate the interpolation factor [0.0, 1.0]
        double fraction = (target_mjd - t0) / (t1 - t0);

        EOPRecord result;
        result.mjd_utc = target_mjd;
        result.xp = r0.xp + fraction * (r1.xp - r0.xp);
        result.yp = r0.yp + fraction * (r1.yp - r0.yp);
        result.ut1_utc = r0.ut1_utc + fraction * (r1.ut1_utc - r0.ut1_utc);

        return result;
    }
};

template <template <typename> class ArrayT> struct LeapSecondDataset {
    ArrayT<double> mjd_utc; // Array of MJD_UTC values when leap seconds occurred
    ArrayT<double>
        leap_seconds; // Array of cumulative leap seconds corresponding to the MJD_UTC values

    // Finds the active leap second offset (TAI - UTC) for a given MJD
    __host__ __device__ double getLeapSeconds(double target_mjd) const
    {
        const uint count = mjd_utc.size();
        if (count == 0 || mjd_utc.data() == nullptr || leap_seconds.data() == nullptr) {
            return 0.0;
        }

        for (size_t i = count; i-- > 0;) {
            if (target_mjd >= mjd_utc[i]) {
                return leap_seconds[i];
            }
        }
        return leap_seconds[0];
    }
};

template <template <typename> class ArrayT> struct TimePointDatasets {
    NutationDataset<ArrayT> nutDataset;
    EOPDataset<ArrayT> eopDataset;
    LeapSecondDataset<ArrayT> lsDataset;
};

struct GravityDataset {
    unsigned N; // Max degree + 1 (because indexed from 0)
    double GM; // Earth gravity constant
    double R; // Earth radius

    // Triangular tables of harmonic coefficients (of size TRIANGULAR_SIZE(N))
    GpopArrayDev<double> Cnm;
    GpopArrayDev<double> Snm;
    GpopArrayDev<bool> is_gfct;
    GpopArrayDev<double> trnd_C;
    GpopArrayDev<double> acos1_C;
    GpopArrayDev<double> asin1_C;
    GpopArrayDev<double> acos05_C;
    GpopArrayDev<double> asin05_C;
    GpopArrayDev<double> trnd_S;
    GpopArrayDev<double> acos1_S;
    GpopArrayDev<double> asin1_S;
    GpopArrayDev<double> acos05_S;
    GpopArrayDev<double> asin05_S;
    GpopArrayDev<double> t0_mjd;

    // Sin and Cos values used for computation (eq. 3-18)
    GpopArrayDev<double> Cm_bar; // Linear, of size numEntities * (N - 1)
    GpopArrayDev<double> Sm_bar; // Linear, of size numEntities * (N - 1)

    // Tables of auxiliary coefficients
    GpopArrayDev<double> xi; // Triangular, of size TRIANGULAR_SIZE(N)
    GpopArrayDev<double> eta; // Triangular, of size TRIANGULAR_SIZE(N)
    GpopArrayDev<double> zeta; // Triangular, of size TRIANGULAR_SIZE(N)
    GpopArrayDev<double> delta; // Linear, of size N

    // Values of the normalized derived Legendre functions
    GpopArrayDev<double>
        P_bar; // Triangular for each entity, of size TRIANGULAR_SIZE(N) * numEntities

    // Intermediate tables for calculating the acceleration (eq. 4-11, 4-12)
    // Size TRIANGULAR_SIZE(N) * numEntities
    GpopArrayDev<double> G;
    GpopArrayDev<double> H;
    GpopArrayDev<double> J;
    GpopArrayDev<double> K;
    // Size N * numEntities
    GpopArrayDev<double> G_temp;
    GpopArrayDev<double> H_temp;
    GpopArrayDev<double> J_temp;
    GpopArrayDev<double> K_temp;
};
