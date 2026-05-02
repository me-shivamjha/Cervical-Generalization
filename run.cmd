#!/bin/bash
#PBS -e /lfs1/usrscratch/phd/ch20d404/Shivam/error.err
#PBS -o /lfs1/usrscratch/phd/ch20d404/Shivam/output.log
#PBS -l select=1:ncpus=4:ngpus=1
#PBS -q gpuq

cd /lfs1/usrscratch/phd/ch20d404/Shivam/

module load anaconda3_2024.10
module load cuda12.4

source /lfs/usrhome/phd/ch20d404/.bashrc
conda activate myenv

python run_baseline.py
