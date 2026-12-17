#!/bin/bash
# ECP development matrix: seeds x models x ablations (validation only)
PY="$1"
for s in 2022 2023 2024; do
  for m in gbdt linear; do "$PY" -W ignore -m evical.ecp --model $m --seed $s --out runs_gencc/ecp; done
  for d in neighbour phenotype bma ppi prior; do "$PY" -W ignore -m evical.ecp --model gbdt --drop $d --seed $s --out runs_gencc/ecp; done
done
