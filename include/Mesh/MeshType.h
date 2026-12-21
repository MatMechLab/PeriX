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
//+++ Function: this class defines the basic mesh type in PeriX
//++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

#pragma once

/**
 * The enum class for the different type of mesh supported in AsFem
 */
enum class MeshType{
    NULLTYPE,
    // for 0d case
    POINT,
    // for 1d case
    EDGE2,
    EDGE3,
    EDGE4,
    EDGE5,
    // for 2d case
    TRI3,
    TRI6,
    QUAD4,
    QUAD8,
    QUAD9,
    // for 3d case
    TET4,
    TET10,
    HEX8,
    HEX20,
    HEX27
};