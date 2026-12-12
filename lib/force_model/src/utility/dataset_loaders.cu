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

#include "force_model/constants.cuh"
#include "force_model/utility/dataset_loaders.cuh"
#include "force_model/utility/ref_sys_trans.cuh"
#include "gpu_utils/gpu_utils.cuh"
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace DatasetLoaders {

// A single function to load either the Longitude or Obliquity nutation tables
template <template <typename> class ArrayT>
void LoadNutationData(const std::string& filepath, NutationTables<ArrayT>& dataset)
{
    std::ifstream file(filepath);

    if (!file.is_open()) {
        std::cerr << "Error: Could not open file " << filepath << "\n";
        return;
    }

    std::string line;
    int j = 0;

    std::vector<NutationTerm> j0;
    std::vector<NutationTerm> j1;

    while (std::getline(file, line)) {
        if (line.find("j = 0") != std::string::npos) {
            j = 0;
            continue;
        } else if (line.find("j = 1") != std::string::npos) {
            j = 1;
            continue;
        }

        std::istringstream iss(line);
        int i;

        if (iss >> i) {
            NutationTerm term;

            if (iss >> term.sine_coeff_uas >> term.cosine_coeff_uas) {
                bool validRow = true;

                for (int k = 0; k < 14; ++k) {
                    if (!(iss >> term.args[k])) {
                        validRow = false;
                        break;
                    }
                }

                if (validRow) {
                    if (j == 0) {
                        j0.push_back(term);
                    } else if (j == 1) {
                        j1.push_back(term);
                    }
                } else {
                    std::cerr << "Warning: Malformed line in " << filepath << ": " << line << "\n";
                }
            }
        }
    }

    dataset.j0.alloc(j0.size());
    dataset.j1.alloc(j1.size());
    dataset.j0.copyIn(j0.data(), j0.size());
    dataset.j1.copyIn(j1.data(), j1.size());
}

template <template <typename> class ArrayT>
void LoadEOPData(const std::string& filepath, EOPDataset<ArrayT>& dataset)
{
    std::ifstream file(filepath);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open file: " + filepath);
    }

    std::string line;
    std::vector<EOPRecord> records;
    const char* whitespace = " \t\n\r\f\v";

    while (std::getline(file, line)) {
        size_t endpos = line.find_last_not_of(whitespace);
        if (endpos == std::string::npos)
            line.clear();
        else
            line.erase(endpos + 1);

        // Skip empty lines, comments, and lines too short to contain UT1-UTC (column 68)
        if (line.empty() || line[0] == '#' || line.length() < 68) {
            continue;
        }

        try {
            EOPRecord record;
            // Extract MJD_UTC (Cols 8-15 -> 0-indexed 7, length 8)
            record.mjd_utc = std::stod(line.substr(7, 8));

            // Extract Bull. A PM-x (Cols 19-27 -> 0-indexed 18, length 9)
            record.xp = std::stod(line.substr(18, 9)) / CFMConst::ArcsPerRad;

            // Extract Bull. A PM-y (Cols 38-46 -> 0-indexed 37, length 9)
            record.yp = std::stod(line.substr(37, 9)) / CFMConst::ArcsPerRad;

            // Extract Bull. A UT1-UTC (Cols 59-68 -> 0-indexed 58, length 10)
            record.ut1_utc = std::stod(line.substr(58, 10));

            records.push_back(record);
        } catch (const std::exception& e) {
            // If a line throws (e.g., missing data causing std::stod to fail), safely ignore it
            continue;
        }
    }

    dataset.size = records.size();
    if (!records.empty()) {
        dataset.records.alloc(records.size());
        dataset.records.copyIn(records.data(), records.size());
    }
}

template <template <typename> class ArrayT>
void LoadLeapSeconds(const std::string& filepath, LeapSecondDataset<ArrayT>& dataset)
{
    std::ifstream file(filepath);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open file: " + filepath);
    }

    std::string line;
    std::vector<double> mjd_utc;
    std::vector<double> leap_seconds;

    while (std::getline(file, line)) {
        if (line.empty())
            continue;

        size_t first_char = line.find_first_not_of(" \t");
        if (first_char == std::string::npos || line[first_char] == '#') {
            continue;
        }

        std::stringstream ss(line);
        long long ntp_time;
        double dtai;

        // Extract the two numbers; stringstream automatically handles whitespace
        if (ss >> ntp_time >> dtai) {
            mjd_utc.push_back(RefSysTrans::NTPToMJD(ntp_time));
            leap_seconds.push_back(dtai);
        }
    }

    dataset.size = mjd_utc.size();
    if (dataset.size > 0) {
        dataset.mjd_utc.alloc(dataset.size);
        dataset.leap_seconds.alloc(dataset.size);
        dataset.mjd_utc.copyIn(mjd_utc.data(), dataset.size);
        dataset.leap_seconds.copyIn(leap_seconds.data(), dataset.size);
    }
}

// Helper to convert ICGEM date formats ("YYYYMMDD.hhmm" or "YYYYMMDD") to MJD
static double DateToMjd(const std::string& str)
{
    if (str.length() < 8)
        return 0.0;

    int year = std::stoi(str.substr(0, 4));
    int mon = std::stoi(str.substr(4, 2));
    int day = std::stoi(str.substr(6, 2));

    int hour = 0;
    int min = 0;
    size_t dot_pos = str.find('.');
    if (dot_pos != std::string::npos && dot_pos + 1 < str.length()) {
        std::string hm = str.substr(dot_pos + 1);
        hm.resize(4, '0');
        hour = std::stoi(hm.substr(0, 2));
        min = std::stoi(hm.substr(2, 2));
    }

    return RefSysTrans::CalendarToMJD(year, mon, day, hour, min, 0.0);
}

void LoadGravityModel(const std::string& filepath, GravityDataset& dataset)
{
    std::ifstream file(filepath);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open gravity model file: " + filepath);
    }

    std::string line;
    bool endOfHeadFound = false;

    // 1. Parse Header
    while (std::getline(file, line)) {
        if (line.find("end_of_head") != std::string::npos) {
            endOfHeadFound = true;
            break;
        }

        std::istringstream iss(line);
        std::string token;
        iss >> token;

        if (token == "earth_gravity_constant") {
            iss >> dataset.GM;
        } else if (token == "radius") {
            iss >> dataset.R;
        } else if (token == "max_degree") {
            unsigned max_degree;
            iss >> max_degree;
            dataset.N = max_degree + 1; // N is now the total number of rows
        }
    }

    if (!endOfHeadFound) {
        throw std::runtime_error("Invalid ICGEM format: 'end_of_head' not found.");
    }

    // 2. Allocate Host Staging Arrays
    size_t totalElements = TRI_SIZE(dataset.N);
    GpopArrayHost<double> Cnm, Snm, trnd_C, acos1_C, asin1_C, acos05_C, asin05_C;
    GpopArrayHost<double> trnd_S, acos1_S, asin1_S, acos05_S, asin05_S, t0_mjd;
    GpopArrayHost<bool> is_gfct;

    Cnm.alloc(totalElements);
    Snm.alloc(totalElements);
    is_gfct.alloc(totalElements);
    trnd_C.alloc(totalElements);
    acos1_C.alloc(totalElements);
    asin1_C.alloc(totalElements);
    acos05_C.alloc(totalElements);
    asin05_C.alloc(totalElements);
    trnd_S.alloc(totalElements);
    acos1_S.alloc(totalElements);
    asin1_S.alloc(totalElements);
    acos05_S.alloc(totalElements);
    asin05_S.alloc(totalElements);
    t0_mjd.alloc(totalElements);

    // 3. Parse Data Lines
    bool firstDataLine = true;
    while (std::getline(file, line)) {
        if (line.empty())
            continue;

        std::istringstream iss(line);
        std::string key;
        if (!(iss >> key))
            continue;

        // Check the first data line rule
        if (firstDataLine) {
            if (key != "gfc" && key != "gfct") {
                throw std::runtime_error(
                    "Error: Only static models (gfc) are accepted. Found: " + key);
            }
            firstDataLine = false;
        }

        // Parse coefficients
        if (key != "gfc" && key != "gfct" && key != "trnd" && key != "acos" && key != "asin")
            continue;

        unsigned L, M;
        double C_val, S_val;

        // Extract L, M, C, S
        if (!(iss >> L >> M >> C_val >> S_val))
            continue;

        // Bounds check: L must be less than N (since N is max_degree + 1)
        if (L >= dataset.N || M > L)
            continue;

        size_t idx = TRI_C2IDX(L, M);

        if (key == "gfc") {
            Cnm[idx] = C_val;
            Snm[idx] = S_val;
            is_gfct[idx] = false;

        } else if (key == "gfct") {
            Cnm[idx] = C_val;
            Snm[idx] = S_val;
            is_gfct[idx] = true;
            trnd_C[idx] = 0.0;
            acos1_C[idx] = 0.0;
            asin1_C[idx] = 0.0;
            acos05_C[idx] = 0.0;
            asin05_C[idx] = 0.0;
            trnd_S[idx] = 0.0;
            acos1_S[idx] = 0.0;
            asin1_S[idx] = 0.0;
            acos05_S[idx] = 0.0;
            asin05_S[idx] = 0.0;

            double sigC, sigS;
            std::string t0_str;
            if (iss >> sigC >> sigS >> t0_str) {
                t0_mjd[idx] = DateToMjd(t0_str);
            }

        } else if (key == "trnd") {
            trnd_C[idx] = C_val;
            trnd_S[idx] = S_val;

        } else if (key == "acos") {
            if (line.find(" 1.0") != std::string::npos) {
                acos1_C[idx] = C_val;
                acos1_S[idx] = S_val;
            } else if (line.find(" 0.5") != std::string::npos) {
                acos05_C[idx] = C_val;
                acos05_S[idx] = S_val;
            }

        } else if (key == "asin") {
            if (line.find(" 1.0") != std::string::npos) {
                asin1_C[idx] = C_val;
                asin1_S[idx] = S_val;
            } else if (line.find(" 0.5") != std::string::npos) {
                asin05_C[idx] = C_val;
                asin05_S[idx] = S_val;
            }
        }
    }

    // 4. Clone to target array
    Cnm.cloneTo(dataset.Cnm);
    Snm.cloneTo(dataset.Snm);
    is_gfct.cloneTo(dataset.is_gfct);
    trnd_C.cloneTo(dataset.trnd_C);
    acos1_C.cloneTo(dataset.acos1_C);
    asin1_C.cloneTo(dataset.asin1_C);
    acos05_C.cloneTo(dataset.acos05_C);
    asin05_C.cloneTo(dataset.asin05_C);
    trnd_S.cloneTo(dataset.trnd_S);
    acos1_S.cloneTo(dataset.acos1_S);
    asin1_S.cloneTo(dataset.asin1_S);
    acos05_S.cloneTo(dataset.acos05_S);
    asin05_S.cloneTo(dataset.asin05_S);
    t0_mjd.cloneTo(dataset.t0_mjd);
}

template void LoadNutationData<GpopArrayHost>(
    const std::string& filepath, NutationTables<GpopArrayHost>& dataset);
template void LoadNutationData<GpopArrayDev>(
    const std::string& filepath, NutationTables<GpopArrayDev>& dataset);
template void LoadEOPData<GpopArrayHost>(
    const std::string& filepath, EOPDataset<GpopArrayHost>& dataset);
template void LoadEOPData<GpopArrayDev>(
    const std::string& filepath, EOPDataset<GpopArrayDev>& dataset);
template void LoadLeapSeconds<GpopArrayHost>(
    const std::string& filepath, LeapSecondDataset<GpopArrayHost>& dataset);
template void LoadLeapSeconds<GpopArrayDev>(
    const std::string& filepath, LeapSecondDataset<GpopArrayDev>& dataset);
}