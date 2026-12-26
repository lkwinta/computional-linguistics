#!/bin/bash -l
#SBATCH --job-name=ollama
#SBATCH -A plgcompling-gpu
#SBATCH --partition=plgrid-gpu-v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=ollama-%j.log
#SBATCH --open-mode=truncate

# Submit from the directory with both scripts: sbatch run_ollama.sh

set -euo pipefail
umask 077

module load python cuda
module load zstd
module load curl

export HOME="$PLG_GROUPS_STORAGE/plggcompling/$USER/lab05-llm-eval"
export OLLAMA_MODELS="$HOME/models"
export OLLAMA_NO_CLOUD=1
export OLLAMA_HOST="$(hostname -s):${OLLAMA_PORT:-$((20000 + SLURM_JOB_ID % 40000))}"
mkdir -p "$OLLAMA_MODELS"

echo "OLLAMA_HOST=$OLLAMA_HOST"
exec python3 -u "$SLURM_SUBMIT_DIR/run_ollama.py"
