#!/bin/bash
#SBATCH -J vq
#SBATCH -p gpu4090

#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50G
#SBATCH --gres=gpu:1

source /home/liuhongyuan/anaconda3/etc/profile.d/conda.sh
conda activate spinquant
nvidia-smi
conda info --env

# cd /Quantization/vq_train/gptvq/gptvq


export LLAMA2_7B_PATH=/home/liuhongyuan/work4/lamma-2-7b-chat/llama-2-7b-chat-hf
# python llama.py --columns-per-group 256 --use-vq --kmeans-iters 100 --hessian-weighted-lookups --wbits 3 --groupsize 1024 --vq-dim 1 --kmeans-init-method mahalanobis $LLAMA2_7B_PATH wikitext2 #ppl = 7.3298

# python llama.py --columns-per-group 256 --use-vq --kmeans-iters 100 --hessian-weighted-lookups --wbits 3 --groupsize 1024 --vq-dim 1 --kmeans-init-method kpp $LLAMA2_7B_PATH wikitext2 #ppl = 7.4344

python llama.py --columns-per-group 256 --use-vq --kmeans-iters 100 --hessian-weighted-lookups --wbits 3 --groupsize 1024 --vq-dim 1 --kmeans-init-method mahalanobis --include-m-step $LLAMA2_7B_PATH wikitext2 #ppl =7.3811 

python llama.py --columns-per-group 256 --use-vq --kmeans-iters 100 --only-init-kmeans --wbits 3 --groupsize 1024 --vq-dim 1 --kmeans-init-method mahalanobis --include-m-step $LLAMA2_7B_PATH wikitext2 #ppl = 7.7135