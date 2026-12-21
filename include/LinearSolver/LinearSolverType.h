//****************************************************************
//* This file is part of the PeriX framework
//* Peridynamics framework for multiphysics simulation (X)
//* All rights reserved, Yang Bai/MM-Lab@CopyRight 2026-present
//* https://github.com/MatMechLab/PeriX
//* MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.
//* SPDX-License-Identifier: LicenseRef-MITNC-1.0
//****************************************************************
//++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
//+++ Author  : Yang Bai
//+++ Date    : 2026.04.14
//+++ Purpose: enum class for the linear solver type definition
//++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

#pragma once

/**
 * enum class for linear solver definition
 */
enum class LinearSolverType {
    DEFAULT, /**< PeriX's in-house profile LDU direct solver (default) */
    PARDISO, /**< Intel MKL PARDISO */
    CUDSS,   /**< NVIDIA cuDSS */
    AMGCL    /**< AMGCL CPU/OpenMP iterative solver */
};
