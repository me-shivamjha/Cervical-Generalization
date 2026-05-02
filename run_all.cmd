#!/bin/bash
#PBS -e /lfs1/usrscratch/phd/ch20d404/Shivam/error_all.err
#PBS -o /lfs1/usrscratch/phd/ch20d404/Shivam/output_all.log
#PBS -l select=1:ncpus=4:ngpus=1
#PBS -q gpuq

cd /lfs1/usrscratch/phd/ch20d404/Shivam/
module load anaconda3_2024.10
module load cuda12.4
source /lfs/usrhome/phd/ch20d404/.bashrc
conda activate myenv

python -u run_baseline.py 2>&1 | tee -a /lfs1/usrscratch/phd/ch20d404/Shivam/live_output.log
python -u run_dann.py 2>&1 | tee -a /lfs1/usrscratch/phd/ch20d404/Shivam/live_output.log
python -u run_pooling.py 2>&1 | tee -a /lfs1/usrscratch/phd/ch20d404/Shivam/live_output.log
python -u run_final_comparison.py 2>&1 | tee -a /lfs1/usrscratch/phd/ch20d404/Shivam/live_output.log
