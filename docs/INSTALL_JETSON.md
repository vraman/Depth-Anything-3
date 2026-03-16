# Depth-Anything-3 Installation for Jetson (JetPack 6.x)

## Prerequisites
- JetPack 6.x (tested on R36.3.0)
- Python 3.10
- Build dependencies:
  ```bash
  sudo apt-get install libjpeg-dev zlib1g-dev libavcodec-dev libavformat-dev libswscale-dev
  ```

## Quick Start (If venv Already Exists)

If the venv is already set up, just activate it:
```bash
source activate_env.sh
```

## Full Installation (First Time Setup)

### 1. Create Virtual Environment

Using a venv isolates from system package changes that could break CUDA support:

```bash
cd /path/to/Depth-Anything-3
python3 -m venv venv --system-site-packages
source venv/bin/activate
```

### 2. Install PyTorch for JetPack 6

Get the latest JetPack 6 PyTorch wheel from NVIDIA:

```bash
# PyTorch 2.4.0 for JetPack 6
pip install https://developer.download.nvidia.com/compute/redist/jp/v60/pytorch/torch-2.4.0a0+3bcc3cddb5.nv24.07-cp310-cp310-linux_aarch64.whl
```

> **Note:** Check https://forums.developer.nvidia.com/t/pytorch-for-jetson for the latest wheel URLs.

### 3. Install Required Dependencies

PyTorch 2.4.0 requires the cuSPARSELt library:

```bash
pip install nvidia-cusparselt-cu12
```

NumPy 2.x has ABI incompatibility with NVIDIA's PyTorch wheel. Downgrade to 1.x:

```bash
pip install "numpy<2"
```

### 4. Build TorchVision from Source

PyPI torchvision wheels don't have CUDA ops for Jetson. Build from source:

```bash
# Clone torchvision
cd /tmp
git clone --branch v0.19.0 --depth 1 https://github.com/pytorch/vision.git torchvision
cd torchvision

# Build with CUDA support
export FORCE_CUDA=1
export CUDA_HOME=/usr/local/cuda
pip install . --no-deps

# Clean up
cd /
rm -rf /tmp/torchvision
```

> **Note:** Building takes ~10-15 minutes on Jetson AGX Orin.

### 5. Install Depth-Anything-3

```bash
cd /path/to/Depth-Anything-3
pip install addict  # Missing dependency
pip install -e .
```

### 6. Create Activation Script

The `activate_env.sh` script is already included, but here's what it does:

```bash
#!/bin/bash
source /path/to/Depth-Anything-3/venv/bin/activate
export LD_LIBRARY_PATH=/path/to/Depth-Anything-3/venv/lib/python3.10/site-packages/nvidia/cusparselt/lib:$LD_LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda
```

## Verification

```bash
source activate_env.sh

# Check PyTorch and CUDA
python3 -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

# Check torchvision
python3 -c "import torchvision; print(f'torchvision: {torchvision.__version__}')"

# Check Depth-Anything-3
XFORMERS_DISABLED=1 python3 -c "from depth_anything_3.api import DepthAnything3; print('Success!')"
```

Expected output:
```
PyTorch: 2.4.0a0+3bcc3cddb5.nv24.07, CUDA: True
torchvision: 0.19.0a0+48b1edf
Success!
```

## Usage

**Always activate the environment first:**

```bash
source activate_env.sh

# Run RTSP depth viewer
cd rtsp_depth_anything
python3 rtsp_depth_webapp.py "rtsp://your-camera-url" --mode low-latency --port 5000

# Or use the CLI
XFORMERS_DISABLED=1 da3 auto assets/examples/SOH/
```

## Troubleshooting

### libcusparseLt.so.0: cannot open shared object file
The cuSPARSELt library isn't in the library path. Make sure you're using `activate_env.sh` which sets `LD_LIBRARY_PATH`.

### A module compiled using NumPy 1.x cannot be run in NumPy 2.x
Downgrade numpy: `pip install "numpy<2"`

### operator torchvision::nms does not exist
torchvision was installed from PyPI without CUDA ops. Rebuild from source with `FORCE_CUDA=1`.

### Why use a venv?
System package updates (like `apt upgrade`) can install CPU-only PyTorch system-wide, which breaks CUDA support. The venv isolates your environment from these changes.

## Package Versions (Tested Configuration)

| Package | Version |
|---------|---------|
| JetPack | 6.x (R36.3.0) |
| PyTorch | 2.4.0a0+3bcc3cddb5.nv24.07 |
| torchvision | 0.19.0a0+48b1edf (built from source) |
| numpy | 1.26.4 |
| nvidia-cusparselt-cu12 | latest |
| CUDA | 12.2 |

## Known Issues
- **xformers**: Incompatible with PyTorch 2.4.0, must use `XFORMERS_DISABLED=1`
- **gsplat**: Cannot import due to PyTorch API incompatibility (only needed for 3DGS rendering)
