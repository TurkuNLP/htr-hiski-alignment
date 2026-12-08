#!/usr/bin/env bash
#SBATCH --job-name=toponym-cols
#SBATCH --account=project_2005072
#SBATCH --partition=gpumedium
#SBATCH --time=6:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1 --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --mem=120G
#SBATCH --output=slurm-%x-%j.out

# Usage: sbatch run-find-toponym-columns-roihu.sh -i INPUT_DIR -o OUTPUT_DIR
# Test run: sbatch --partition=gputest --time=00:15:00 run-find-toponym-columns-roihu.sh -i INPUT_DIR -o OUTPUT_DIR --test
#           or sbatch --partition=gputest --time=00:15:00 run-find-toponym-columns-roihu.sh -i INPUT_DIR -o OUTPUT_DIR --test-parishes "1,2,3"
# Download the model on a login node beforehand (e.g. hf download Qwen/Qwen3.8-27B);

# Environment created on a roihu-gpu login node (vllm, orjson, tqdm)
module load python-vllm
source /scratch/project_2005072/ejhong/churchbook-toponym-columns/venv/bin/activate

export HF_HOME=/scratch/project_2005072/ejhong/hfcache
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD:$PYTHONPATH"

export TQDM_MININTERVAL=5

srun python find_toponym_columns_with_llm.py "$@"
