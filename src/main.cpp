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
//+++ Function: program entry point for the perix executable.
//+++           Prints the project banner with the current release
//+++           tag, constructs a PDProblem, and forwards command-
//+++           line arguments to PDProblem::run().
//++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

#include "Utils/ProjectBanner.h"
#include "PDProblem/PDProblem.h"
int main(int args,char *argv[]) {
    ProjectBanner::print("0.1");

    PDProblem problem;
    problem.run(args,argv);

    return 0;
}
