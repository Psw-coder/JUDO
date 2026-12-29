export CUDA_HOME=${JUDO_ENV:-/data/disk1/projects/miniconda3/envs/judo}
export PATH="$CUDA_HOME/bin:$PATH" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
