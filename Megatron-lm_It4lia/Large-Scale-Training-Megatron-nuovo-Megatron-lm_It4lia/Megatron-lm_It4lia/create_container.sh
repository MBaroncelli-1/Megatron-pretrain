#!/bin/bash
#SBATCH --account= <add account>
#SBATCH --error=%j.err
#SBATCH --output=%j.out
#SBATCH --partition= <pick a partition>
#SBATCH --job-name=container_download
##SBATCH --qos= <pick a qos>
#SBATCH --time=04:00:00
#SBATCH --nodes=1
##SBATCH --exclusive
#SBATCH --mem=30800MB


export NGC_API_KEY= #your NVIDIA key here, you can create it on NVIDIA website
export CONTAINER_TAG= #container you want to build, for example nvcr.io/nvidia/nemo:26.02

export SINGULARITY_CACHEDIR="$SCRATCH/.singularity/cache"
export SINGULARITY_TMPDIR="$SCRATCH/.singularity/tmp"



module load singularity

#singularity pull docker://$CONTAINER_TAG

singularity build <container_name.sif> docker://$CONTAINER_TAG  #change the container name to the desired one