# Depth-Anything-3 Installation for Jetson (JetPack 6.0)

## Prerequisites
- JetPack 6.0
- Python 3.10
- Build dependencies (usually pre-installed):
  ```bash
  sudo apt-get install libjpeg-dev zlib1g-dev libavcodec-dev libavformat-dev libswscale-dev
  ```

## Installation Steps

### 1. Install Jetson PyTorch
```bash
pip3 install https://developer.download.nvidia.com/compute/redist/jp/v60/pytorch/torch-2.4.0a0+07cecf4168.nv24.05.14710581-cp310-cp310-linux_aarch64.whl
```

### 2. Build TorchVision from Source
```bash
cd /tmp
git clone --branch v0.17.0 --depth 1 https://github.com/pytorch/vision.git torchvision
cd torchvision

# Patch for compatibility
mv torchvision/_meta_registrations.py torchvision/_meta_registrations.py.bak
echo "# Meta registrations disabled for compatibility" > torchvision/_meta_registrations.py

# Downgrade setuptools temporarily
pip3 install 'setuptools<70' --user

# Build and install
pip3 install . --user --no-deps
```

### 3. Install Depth-Anything-3
```bash
cd /path/to/Depth-Anything-3
pip3 install addict  # Missing dependency
pip3 install -e .
```

## Verification
```bash
python3 -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
XFORMERS_DISABLED=1 python3 -c "from depth_anything_3.api import DepthAnything3; print('Success!')"
XFORMERS_DISABLED=1 da3 --help
```

## Usage
**IMPORTANT:** Always set `XFORMERS_DISABLED=1` when running Depth-Anything-3:

```bash
# Python API
XFORMERS_DISABLED=1 python3 your_script.py

# CLI
XFORMERS_DISABLED=1 da3 auto assets/examples/SOH/

# Or set it permanently in your shell
export XFORMERS_DISABLED=1
```

## Known Issues
- **xformers**: Incompatible with PyTorch 2.4.0, must use `XFORMERS_DISABLED=1`
- **torchvision.io warning**: Image I/O has limited support, but transforms work correctly
- **gsplat**: Builds successfully but cannot import due to PyTorch API incompatibility (torch.distributed.group missing). Only needed for 3D Gaussian rendering feature.

## Notes
- The pyproject.toml already has torch/torchvision commented out for Jetson compatibility
- TorchVision requires a compatibility patch to work with Jetson PyTorch 2.4.0a0
- Use Jetson-specific PyTorch wheels, not generic PyPI versions
