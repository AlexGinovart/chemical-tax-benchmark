# chemical-tax-benchmark

[![ChemRxiv](https://img.shields.io/badge/ChemRxiv-10.26434%2Fchemrxiv.15013119-blue.svg)](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15013119/v1)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24688406.svg)](https://doi.org/10.5281/zenodo.24688406)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official benchmark suite, C++ engine bridges, and reproducible result tables accompanying the study:
> **Sensitivity of Modern Subgraph Isomorphism Algorithms to Chemical Constraints: A Benchmark Study**  
> Alex Ginovart Reales — Universitat Rovira i Virgili, Tarragona, Spain

## Overview
This repository evaluates five subgraph isomorphism architectures—**RDKit (VF2)**, **Whitehouse**, **VF3**, **SIGMo**, and the **Glasgow Subgraph Solver**—across four chemically distinct molecular libraries (**NCI 5k**, **ChEMBL 100k**, **ZINC 250k**, and **PubChem 3D 1M**) and ten functional probes (**Sets A–D**), quantifying the **Chemical Tax ($\tau_{\mathrm{chem}}$)** across pure topological and hybrid *filter-and-refine* pipelines.

## Repository Structure
* `src/` — Dataset preparation scripts, multi-engine benchmark runners, and figure/table generators.
* `engines/` — C++20 bitmask/MRV implementation (`whitehouse_bridge.cpp`) and FFI wrappers for `vf3lib`, `SIGMo`, and `glasgow-subgraph-solver`.
* `results/` — Aggregated benchmark CSV outputs (`rdkit_native_*.csv`, `*_benchmark_*.csv`, and `summary_by_engine_*.csv`) across 5k, 100k, 250k, and 1M molecules.
* `paper_assets/` — Vector figures (`.pdf` / `.png`) and LaTeX `booktabs` tables used in the manuscript.

## Citation & License
Released under the **MIT License**. If you use this benchmark suite or dataset splits in your research, please cite the accompanying manuscript and repository.

