#!/bin/bash
# Automated setup script for Depth-Anything-3 with RTSP support

set -e  # Exit on error

echo "🚀 Depth-Anything-3 RTSP Setup Script"
echo "======================================"

# Check Python version
echo "📍 Checking Python version..."
python3 --version

# Create virtual environment
echo "📦 Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✅ Virtual environment created"
else
    echo "✅ Virtual environment already exists"
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# Clone Depth-Anything-3 if not present
echo "📥 Setting up Depth-Anything-3..."
if [ ! -d "Depth-Anything-3" ]; then
    echo "Cloning repository..."
    git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
    echo "✅ Repository cloned"
else
    echo "✅ Repository already exists"
fi

# Install Depth-Anything-3
echo "📦 Installing Depth-Anything-3 and dependencies..."
cd Depth-Anything-3
pip install -e ".[all]"
cd ..

# Install additional requirements
echo "📦 Installing OpenCV and additional dependencies..."
pip install opencv-python opencv-contrib-python

# Verify MPS support
echo "🔍 Checking Apple MPS support..."
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'MPS available: {torch.backends.mps.is_available()}')"

# Copy the RTSP processor script
echo "📋 Setting up RTSP processor..."
if [ -f "rtsp_depth_processor.py" ]; then
    echo "✅ RTSP processor script found"
else
    echo "⚠️  Please ensure rtsp_depth_processor.py is in the current directory"
fi

# Create output directory
mkdir -p output
echo "✅ Output directory created"

echo ""
echo "✅ Setup complete!"
echo ""
echo "📝 Next steps:"
echo "1. Activate the virtual environment: source venv/bin/activate"
echo "2. Test your RTSP stream with VLC or ffplay"
echo "3. Run the processor: python rtsp_depth_processor.py rtsp://YOUR_IP:554/stream"
echo ""
echo "💡 Quick test commands:"
echo "   - Basic: python rtsp_depth_processor.py rtsp://YOUR_IP:554/stream"
echo "   - Fast: python rtsp_depth_processor.py rtsp://YOUR_IP:554/stream --model depth-anything/DA3-SMALL"
echo "   - Record: python rtsp_depth_processor.py rtsp://YOUR_IP:554/stream --save-video"
echo ""
echo "📚 For more info, see SETUP_GUIDE.md"
