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
//+++ Date    : 2026.05.25
//+++ Function: implementation of the ProjectBanner class. Composes
//+++           the fixed-width 105-column PeriX banner (version,
//+++           author, contact, website) into a
//+++           stack of printf calls and emits them to stdout.
//+++           Each metadata string (name, tagline, email, website,
//+++           author) is returned by a small accessor so unit
//+++           tests and downstream tools can read the same
//+++           constants without duplicating literals.
//++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

#include "Utils/ProjectBanner.h"

#include <cstdio>

std::string ProjectBanner::getName() {
    return "PeriX";
}

std::string ProjectBanner::getTagline() {
    return "Peridynamics framework for multiphysics simulation";
}

std::string ProjectBanner::getBugReportEmail() {
    return "yangbai90@outlook.com";
}

std::string ProjectBanner::getWebsite() {
    return "https://github.com/MatMechLab/PeriX";
}

std::string ProjectBanner::getAuthor() {
    return "Yang Bai/MMLab-members";
}

void ProjectBanner::print(const std::string &version) {
    ProjectBanner(version).print();
}

void ProjectBanner::print() const {
    std::printf("*********************************************************************************************************\n");
    std::printf("*** Welcome to use PeriX :)                                                          PX           XP  ***\n");
    std::printf("*** Peridynamics framework for multiphysic simulation                                  PX       XP    ***\n");
    std::printf("*** Version     : %10s                                                                PXP       ***\n",
                m_Version.c_str());
    std::printf("*** Bug report  : yangbai90@outlook.com                                                   PX   XP     ***\n");
    std::printf("*** Author      : Yang Bai/MMLab-members                                                PX       XP   ***\n");
    std::printf("*** Website     : https://github.com/MatMechLab/PeriX                                 PX           XP ***\n");
    std::printf("*********************************************************************************************************\n");
}
