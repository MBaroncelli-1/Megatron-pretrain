#!/bin/bash
#SBATCH --account= <insert valid account>
#SBATCH --error= <pick job .err name>
#SBATCH --output=<pick job .out name>
#SBATCH --partition=boost_usr_prod #pick appropriate partition
#SBATCH --job-name <pick job name>
#SBATCH --qos= <pick appropriate qos> 
#SBATCH --time=00:30:00
#SBATCH --nodes=8 #pick adequate number of nodes
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:4 #only 4 gpus per node


set -euo pipefail

module purge
module load cuda

# === Singularity Image Path ===
export PATH_SINGULARITY="path/to/container.sif" #check location of your .sif

# === Config path ===
export CONFIG="path/to/config_file.yaml"

# === Host Folder Bind Mount Setup ===
export PATH_TOKENIZER="path/to/tokenizer"
export PATH_DATA="path/to/data"
export PATH_TO_BIN="fineweb-10BT_text_document"

export PATH_RESULTS="path/to/result_folder"
export PATH_LOGS="path/to/logs_folder"
export PATH_CACHE="path/to/cache/folder"

#export LOAD_PATH= #insert here path to an already existing checkpoint
mkdir -p "$PATH_RESULTS" "$PATH_LOGS" "$PATH_CACHE"

# === WANDB config ===
export WANDB_MODE=offline 
export WANDB_DIR="/logs/wandb"




# === Distributed args ===
nodes=( $(scontrol show hostnames $SLURM_JOB_NODELIST) )
nodes_array=("${nodes[@]}")
head_node=${nodes_array[0]}
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address | awk '{print $1}')
export NNODES=${#nodes_array[@]}
export GPUS_PER_NODE=4
export WORLD_SIZE=$((NNODES*GPUS_PER_NODE))
echo "###NNODES: $NNODES"
export NUM_WORKERS=$((SLURM_CPUS_PER_TASK / GPUS_PER_NODE))
echo "###NUM_WORKERS: $NUM_WORKERS"

export DISTRIBUTED_ARGS="--rdzv_id=$RANDOM \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$head_node_ip:29505 \
    --nnodes=$NNODES \
    --nproc_per_node=$GPUS_PER_NODE"


export EXTRA_ARGS=" \
	--distributed-backend nccl \
    "
 

# === Resolve placeholders nel config ===
if [[ -f "$CONFIG" ]]; then
    TRAINING_PARAMS_PATH="/tmp/model_config_resolved_${SLURM_JOB_ID}.yaml"
    envsubst < "$CONFIG" > "$TRAINING_PARAMS_PATH"
else
    echo "Error: config file does not exist: $CONFIG"
    exit 1
fi

#=== FSDP block: if FSDP is True, then the config file is changed ===

FSDP=$(python3 -c "
import yaml
with open('$TRAINING_PARAMS_PATH') as f:
    cfg = yaml.safe_load(f)
print(cfg.get('FSDP', False))
")

if [[ "$FSDP" == "True" ]]; then
    python3 -c "
import yaml
with open('$TRAINING_PARAMS_PATH') as f:
    cfg = yaml.safe_load(f)
cfg['ENV_VARS']['CUDA_DEVICE_MAX_CONNECTIONS'] = 0
cfg['CHECKPOINT_ARGS'].pop('--auto-detect-ckpt-format', None)
with open('$TRAINING_PARAMS_PATH', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
"
fi


# === Load ENV_VARS ===
while IFS="=" read -r key val; do 
    export "$key"="$val"
done < <(python3 -c "
import yaml
with open('$TRAINING_PARAMS_PATH') as f:
    cfg = yaml.safe_load(f)
for k, v in cfg.get('ENV_VARS', {}).items():
    print(f'{k}={v}')
") 


# === Load MODEL_ARGS ===
MODEL_ARGS_FROM_CONFIG=$(python3 -c "
import yaml
with open('$TRAINING_PARAMS_PATH') as f:
    cfg = yaml.safe_load(f)
args = []
for k, v in cfg.get('MODEL_ARGS', {}).items():
    if v is True:
        args.append(str(k))
    elif v is False or v is None:
        pass
    else:
        args.append(f'{k} {v}')
print(' '.join(args))
")

# === Load MOE_ARGS ===
MOE=$(python3 -c "
import yaml
with open('$TRAINING_PARAMS_PATH') as f:
    cfg = yaml.safe_load(f)
print(cfg.get('MOE', False))
")

if [[ "$MOE" == "True" ]]; then
    MOE_ARGS_FROM_CONFIG=$(python3 -c "
import yaml
with open('$TRAINING_PARAMS_PATH') as f:
    cfg = yaml.safe_load(f)
args = []
for k, v in cfg.get('MOE_ARGS', {}).items():
    if v is True:
        args.append(str(k))
    elif v is False or v is None:
        pass
    else:
        args.append(f'{k} {v}')
print(' '.join(args))
")
else
    MOE_ARGS_FROM_CONFIG=""
fi


# === LOGS_ARGS ===

LOGS=$(python3 -c "
import yaml
with open('$TRAINING_PARAMS_PATH') as f:
    cfg = yaml.safe_load(f)
print(cfg.get('LOGS', False))
")

if [[ "$LOGS" == "True" ]]; then
    LOG_ARGS_FROM_CONFIG=$(python3 -c "
import yaml
with open('$TRAINING_PARAMS_PATH') as f:
    cfg = yaml.safe_load(f)
args = []
for k, v in cfg.get('LOG_ARGS', {}).items():
    if v is True:
        args.append(str(k))
    elif v is False or v is None:
        pass
    else:
        args.append(f'{k} {v}')
print(' '.join(args))
")
else
    LOG_ARGS_FROM_CONFIG=""
fi


# === FSDP ===
FSDP=$(python3 -c "
import yaml
with open('$TRAINING_PARAMS_PATH') as f:
    cfg = yaml.safe_load(f)
print(cfg.get('FSDP', False))
")

# === FSDP EXTRA_ARGS ===
if [[ "$FSDP" == "True" ]]; then
    EXTRA_ARGS+="--use-megatron-fsdp \
    --data-parallel-sharding-strategy optim_grads_params \
    --recompute-granularity full \
    --recompute-method uniform \
    --recompute-num-layers 32 \
    --calculate-per-token-loss \
    --ckpt-format fsdp_dtensor"
fi

# === Checkpoint arguments ====

CHECKPOINT=$(python3 -c "
import yaml
with open('$TRAINING_PARAMS_PATH') as f:
    cfg = yaml.safe_load(f)
print(cfg.get('CHECKPOINT', False))
")

if [[ "$CHECKPOINT" == "True" ]]; then
    CKPT_ARGS=$(python3 -c "
import yaml
with open('$TRAINING_PARAMS_PATH') as f:
    cfg = yaml.safe_load(f)
args = []
for k, v in cfg.get('CHECKPOINT_ARGS', {}).items():
    if v is True:
        args.append(str(k))
    elif v is False or v is None:
        pass
    else:
        args.append(f'{k} {v}')
print(' '.join(args))
")
else
    CKPT_ARGS=""
fi



# === Launch ===
srun -l singularity exec --nv \
    -B "$PATH_TOKENIZER:/tokenizer,$PATH_DATA:/data,$PATH_RESULTS:/results,$PATH_LOGS:/logs,$PATH_CACHE:/cache,path/to/the/folder/in_which/megatron/was/downloaded:/opt/megatron-lm" \
    $PATH_SINGULARITY \
    torchrun $DISTRIBUTED_ARGS \
    /opt/megatron-lm/pretrain_gpt.py \
    $MODEL_ARGS_FROM_CONFIG $MOE_ARGS_FROM_CONFIG $LOG_ARGS_FROM_CONFIG $EXTRA_ARGS $CKPT_ARGS