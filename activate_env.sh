#!/bin/bash
# Activate the Depth-Anything-3 virtual environment with correct library paths

source /home/vasu/Depth-Anything-3/venv/bin/activate
export LD_LIBRARY_PATH=/home/vasu/Depth-Anything-3/venv/lib/python3.10/site-packages/nvidia/cusparselt/lib:$LD_LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda

echo "Environment activated:"
echo "  Python: $(which python3)"
echo "  PyTorch: $(python3 -c 'import torch; print(torch.__version__)')"
echo "  CUDA: $(python3 -c 'import torch; print(torch.cuda.is_available())')"
