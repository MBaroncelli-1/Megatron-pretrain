#!/bin/bash
#SBATCH --account= <add valid account name>
#SBATCH --error=%j.err
#SBATCH --output=%j.out
#SBATCH --partition= <pick a partition>
#SBATCH --job-name=download-FW
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --mem=30800MB


module purge
module load profile/deeplrn
module load cineca-ai


export HF_HOME=/leonardo_scratch/large/userinternal/$USER/hf_home/DATA 
export PROJECT_SPACE=$PWD
#huggingface-cli download HuggingFaceFW/fineweb-edu --repo-type dataset --local-dir /leonardo_scratch/large/userinternal/$USER/hf_home/DATA 

python download_fw_10BT.py