#!/bin/bash
#SBATCH --account= <enter valid account>
#SBATCH --error=%j.err
#SBATCH --output=%j.out
#SBATCH --partition=boost_usr_prod
#SBATCH --job-name=megatron-tokenize
#SBATCH --exclusive
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes=2
#SBATCH --exclusive
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
##SBATCH --exclude=lrdn[1261-3456]

#module load singularity
#echo "Module loaded"
export PATH_SINGULARITY="path/to/singularity.sif"
export PATH_TOKENIZER= "path/to/tokenizer"
export PATH_JSONL= "path/to/dataset.json"
export OUTPUT_PATH= "path/to/output/folder"

mkdir -p "$OUTPUT_PATH"

echo "Export done!"
# singularity run --nv --no-home -B $PATH_TOKENIZER:/tokenizer,$PATH_DATA:/data,$PATH_RESULTS:/results,$PATH_LOGS:/logs,$PATH_CACHE:/cache $PATH_SINGULARITY bash -c "
srun -l singularity exec --nv --bind $PATH_TOKENIZER:/tokenizer \
     --bind $PATH_JSONL:/data \
     --bind $OUTPUT_PATH:/results \
     $PATH_SINGULARITY bash -c "
     python /opt/megatron-lm/tools/preprocess_data.py \
		--workers=32 \
                --input "path/to/fineweb-10BT.jsonl" \
		--output-prefix "/results/fineweb-10BT" \
		--tokenizer-type SentencePieceTokenizer \
                --tokenizer-model "/tokenizer/tokenizer.model" \
		--json-keys text \
		--append-eod "