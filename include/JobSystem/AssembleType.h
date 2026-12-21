//****************************************************************
//* This file is part of the PeriX framework
//* Peridynamics framework for multiphysics simulation (X)
//* MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.
//* SPDX-License-Identifier: LicenseRef-MITNC-1.0
//****************************************************************

#pragma once

#include <string>

/**
 * Residual/Jacobian assembly backends documented by PeriX.
 *
 * Availability is checked by InputSystem against the build configuration;
 * this enum records the single backend selected for one run.
 */
enum class AssembleType {
    SERIAL,
    OPENMP,
    CUDA
};

[[nodiscard]] std::string assembleTypeName(AssembleType type);
