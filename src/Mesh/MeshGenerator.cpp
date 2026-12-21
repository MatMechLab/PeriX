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
//+++ Function: the mesh generator
//++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

#include "Mesh/MeshGenerator.h"
#include "Utils/MessagePrinter.h"


//********************************************
bool MeshGenerator::createMesh(const MeshType &meshtype,MeshData &Data){
    switch (meshtype)
    {
    // for 2d
    case MeshType::QUAD4:
        return Lagrange2DQuad4MeshGenerator::generateMesh(Data);
        break;
    // for 3d
    case MeshType::HEX8:
        return Lagrange3DHex8MeshGenerator::generateMesh(Data);
        break;
    default:
        MessagePrinter::printErrorTxt("Unsupported meshtype for MeshGenerator::createMesh");
        MessagePrinter::exitPeriX();
        break;
    }
    return true;
}