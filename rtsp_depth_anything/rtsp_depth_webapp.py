#!/usr/bin/env python3
"""
Web-based RTSP Depth Viewer for Jetson
Access from your MacBook via browser
"""

import os
os.environ['XFORMERS_DISABLED'] = '1'

import cv2
import torch
import numpy as np
import argparse
from datetime import datetime
import time
from pathlib import Path
from flask import Flask, Response, render_template_string, jsonify
import threading
import json
import base64

from depth_anything_3.api import DepthAnything3

app = Flask(__name__)

class DepthStreamProcessor:
    # Performance mode presets
    MODES = {
        'low-latency': {
            'buffer_flush_frames': 15,  # Flush more frames to prevent buffer buildup
            'jpeg_quality': 60,
            'use_udp': True,
            'description': 'Ultra-low latency (~500ms) with acceptable quality'
        },
        'balanced': {
            'buffer_flush_frames': 2,
            'jpeg_quality': 75,
            'use_udp': True,
            'description': 'Balanced latency (~400ms) and quality'
        },
        'quality': {
            'buffer_flush_frames': 0,
            'jpeg_quality': 85,
            'use_udp': False,
            'description': 'Maximum quality with higher latency (~1-2s)'
        }
    }

    def __init__(self, rtsp_url, model_name="depth-anything/DA3-SMALL", mode='low-latency', input_scale=1.0):
        self.rtsp_url = rtsp_url
        self.running = False
        self.current_frame = None
        self.latest_depth = None
        self.latest_rgb = None
        self.latest_intrinsics = None
        self.fps = 0
        self.inference_time = 0
        self.frame_lock = threading.Lock()
        self.input_scale = input_scale  # Scale factor for input resolution (1.0=original, 2.0=double, etc.)

        # Load mode configuration
        if mode not in self.MODES:
            raise ValueError(f"Invalid mode. Choose from: {list(self.MODES.keys())}")
        self.mode_config = self.MODES[mode]
        self.mode_name = mode

        # Setup device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"✅ Using device: {self.device}")

        # Load model
        print(f"🔄 Loading model: {model_name}...")
        self.model = DepthAnything3.from_pretrained(model_name)
        self.model = self.model.to(device=self.device)
        self.model.eval()
        print("✅ Model loaded!")

        # Enable CUDA optimizations
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            print("✅ CUDA optimizations enabled")

    def connect_stream(self):
        """Connect to RTSP stream with mode-specific settings"""
        import os

        # Configure FFmpeg options based on mode
        if self.mode_config['use_udp']:
            # UDP transport with minimal buffering for low latency
            os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;udp|fflags;nobuffer|flags;low_delay'
            transport = "UDP (low latency)"
        else:
            # TCP transport for reliability (higher latency but better quality)
            os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp'
            transport = "TCP (reliable)"

        self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)

        # Set buffer size (1 = minimal buffering)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to connect to {self.rtsp_url}")

        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"✅ Connected: {width}x{height}")
        print(f"   Transport: {transport}")

    def process_stream(self, skip_frames=1):
        """Process RTSP stream in background thread"""
        self.running = True
        self.connect_stream()

        frame_count = 0
        last_time = time.time()
        fps_count = 0

        try:
            while self.running:
                # Buffer flushing based on mode configuration
                # More frames = lower latency but lower FPS
                flush_frames = self.mode_config['buffer_flush_frames']
                for _ in range(flush_frames):
                    if not self.cap.grab():
                        break

                # Retrieve and decode the latest frame
                ret, frame = self.cap.retrieve()

                if not ret or frame is None:
                    print("⚠️ Reconnecting...")
                    self.cap.release()
                    time.sleep(2)
                    self.connect_stream()
                    continue

                frame_count += 1

                # Skip frames for performance (0 = process every frame)
                if skip_frames > 0 and frame_count % (skip_frames + 1) != 0:
                    # Even when skipping, keep flushing the buffer
                    continue

                # Process frame
                start_time = time.time()
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Scale input if requested for higher resolution depth
                if self.input_scale != 1.0:
                    h, w = frame_rgb.shape[:2]
                    new_h, new_w = int(h * self.input_scale), int(w * self.input_scale)
                    frame_rgb_scaled = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                else:
                    frame_rgb_scaled = frame_rgb

                # Run inference (model already in FP16 if enabled)
                with torch.no_grad():
                    prediction = self.model.inference([frame_rgb_scaled])

                depth = prediction.depth[0]
                self.inference_time = (time.time() - start_time) * 1000  # ms

                # Store latest data for point cloud generation
                with self.frame_lock:
                    self.latest_depth = depth.copy()
                    self.latest_rgb = frame_rgb.copy()
                    self.latest_intrinsics = prediction.intrinsics[0].copy()

                # Visualize depth
                depth_norm = ((depth - depth.min()) / (depth.max() - depth.min()) * 255).astype(np.uint8)
                depth_colored = cv2.applyColorMap(depth_norm, cv2.COLORMAP_TURBO)
                depth_colored = cv2.resize(depth_colored, (frame.shape[1], frame.shape[0]))

                # Create side-by-side
                display = np.hstack([frame, depth_colored])

                # Add info overlay
                fps_count += 1
                elapsed = time.time() - last_time
                if elapsed > 1.0:
                    self.fps = fps_count / elapsed
                    fps_count = 0
                    last_time = time.time()

                info = [
                    f"FPS: {self.fps:.1f}",
                    f"Inference: {self.inference_time:.0f}ms",
                    f"Depth: {depth.min():.1f}-{depth.max():.1f}m"
                ]

                y = 30
                for text in info:
                    cv2.putText(display, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                               0.8, (0, 255, 0), 2)
                    y += 35

                # Update current frame
                with self.frame_lock:
                    self.current_frame = display.copy()

        except Exception as e:
            print(f"❌ Error: {e}")
        finally:
            self.cap.release()
            self.running = False

    def get_frame(self):
        """Get current frame for streaming with mode-specific encoding"""
        with self.frame_lock:
            if self.current_frame is not None:
                # JPEG quality based on mode (lower = faster encoding, higher = better quality)
                quality = self.mode_config['jpeg_quality']
                ret, jpeg = cv2.imencode('.jpg', self.current_frame,
                                        [cv2.IMWRITE_JPEG_QUALITY, quality,
                                         cv2.IMWRITE_JPEG_OPTIMIZE, 0])  # No optimization for speed
                return jpeg.tobytes()
        return None

    def generate_point_cloud(self, downsample=4):
        """Generate point cloud from latest depth, RGB, and intrinsics

        Args:
            downsample: Factor to downsample point cloud (4 = every 4th pixel)

        Returns:
            dict with 'positions' and 'colors' arrays, or None if no data
        """
        with self.frame_lock:
            if self.latest_depth is None or self.latest_rgb is None or self.latest_intrinsics is None:
                return None

            depth = self.latest_depth.copy()
            rgb = self.latest_rgb.copy()
            intrinsics = self.latest_intrinsics.copy()

        # Resize RGB to match depth dimensions (depth is model output size)
        import cv2
        h, w = depth.shape
        if rgb.shape[0] != h or rgb.shape[1] != w:
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)

        # Get camera parameters
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]

        # Generate pixel coordinates (downsampled for performance)
        u_coords = np.arange(0, w, downsample)
        v_coords = np.arange(0, h, downsample)
        u_grid, v_grid = np.meshgrid(u_coords, v_coords)

        # Get depth and color values at these coordinates
        depth_sampled = depth[::downsample, ::downsample]
        rgb_sampled = rgb[::downsample, ::downsample]

        # Unproject to 3D
        z = depth_sampled
        x = (u_grid - cx) * z / fx
        y = (v_grid - cy) * z / fy

        # Flip both axes for correct orientation
        # X: mirror the horizontal axis for proper left-right orientation
        # Y: flip vertical (camera Y=down, 3D viz Y=up)
        x = -x
        y = -y

        # Flatten arrays
        positions = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
        colors = rgb_sampled.reshape(-1, 3)

        # Filter out invalid points (depth = 0 or too far)
        valid_mask = (z.ravel() > 0) & (z.ravel() < 50)  # Filter depth > 50m
        positions = positions[valid_mask]
        colors = colors[valid_mask]

        return {
            'positions': positions.tolist(),
            'colors': colors.tolist()
        }

    def generate_gaussian_splat(self, downsample=4):
        """Generate Gaussian splat data from latest depth, RGB, and intrinsics

        Args:
            downsample: Factor to downsample splats (4 = every 4th pixel)

        Returns:
            PLY format binary data, or None if no data
        """
        with self.frame_lock:
            if self.latest_depth is None or self.latest_rgb is None or self.latest_intrinsics is None:
                return None

            depth = self.latest_depth.copy()
            rgb = self.latest_rgb.copy()
            intrinsics = self.latest_intrinsics.copy()

        # Resize RGB to match depth dimensions
        import cv2
        h, w = depth.shape
        if rgb.shape[0] != h or rgb.shape[1] != w:
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)

        # Get camera parameters
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]

        # Generate pixel coordinates (downsampled)
        u_coords = np.arange(0, w, downsample)
        v_coords = np.arange(0, h, downsample)
        u_grid, v_grid = np.meshgrid(u_coords, v_coords)

        # Get depth and color values
        depth_sampled = depth[::downsample, ::downsample]
        rgb_sampled = rgb[::downsample, ::downsample]

        # Unproject to 3D
        z = depth_sampled
        x = (u_grid - cx) * z / fx
        y = (v_grid - cy) * z / fy

        # Flip axes for correct orientation
        x = -x
        y = -y

        # Flatten arrays
        positions = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1).astype(np.float32)
        colors = rgb_sampled.reshape(-1, 3).astype(np.uint8)

        # Filter valid points
        valid_mask = (z.ravel() > 0) & (z.ravel() < 50)
        positions = positions[valid_mask]
        colors = colors[valid_mask]

        n_points = len(positions)
        if n_points == 0:
            return None

        # Generate Gaussian parameters
        # Scales: uniform small size for each Gaussian
        scale = 0.02  # Small splat size for better quality
        scales = np.full((n_points, 3), scale, dtype=np.float32)

        # Rotation: identity quaternion (no rotation)
        # Format: [w, x, y, z] normalized
        rotations = np.zeros((n_points, 4), dtype=np.float32)
        rotations[:, 0] = 1.0  # w=1, x=y=z=0 (identity)

        # Opacity: full opacity
        opacities = np.ones((n_points, 1), dtype=np.float32)

        # Spherical harmonics DC component (0th order) from RGB
        # Convert RGB [0-255] to SH coefficients
        sh_dc = (colors.astype(np.float32) / 255.0 - 0.5) / 0.28209479177387814  # SH normalization constant

        # Create PLY file
        import struct
        from io import BytesIO

        buffer = BytesIO()

        # PLY header
        header = f"""ply
format binary_little_endian 1.0
element vertex {n_points}
property float x
property float y
property float z
property float nx
property float ny
property float nz
property float f_dc_0
property float f_dc_1
property float f_dc_2
property float opacity
property float scale_0
property float scale_1
property float scale_2
property float rot_0
property float rot_1
property float rot_2
property float rot_3
end_header
"""
        buffer.write(header.encode('ascii'))

        # Normals (pointing towards camera)
        normals = np.zeros((n_points, 3), dtype=np.float32)
        normals[:, 2] = -1.0  # Point towards camera

        # Write binary data
        for i in range(n_points):
            # Position
            buffer.write(struct.pack('fff', positions[i, 0], positions[i, 1], positions[i, 2]))
            # Normal
            buffer.write(struct.pack('fff', normals[i, 0], normals[i, 1], normals[i, 2]))
            # SH DC component (RGB)
            buffer.write(struct.pack('fff', sh_dc[i, 0], sh_dc[i, 1], sh_dc[i, 2]))
            # Opacity
            buffer.write(struct.pack('f', opacities[i, 0]))
            # Scale
            buffer.write(struct.pack('fff', scales[i, 0], scales[i, 1], scales[i, 2]))
            # Rotation (quaternion)
            buffer.write(struct.pack('ffff', rotations[i, 0], rotations[i, 1], rotations[i, 2], rotations[i, 3]))

        return buffer.getvalue()

    def stop(self):
        """Stop processing"""
        self.running = False

# Global processor
processor = None

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>RTSP Depth Viewer</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
    <style>
        body {
            margin: 0;
            padding: 20px;
            background: #1a1a1a;
            color: #fff;
            font-family: Arial, sans-serif;
            text-align: center;
        }
        h1 {
            color: #4CAF50;
            margin-bottom: 10px;
        }
        .info {
            color: #888;
            margin-bottom: 20px;
        }
        .stream-container {
            max-width: 100%;
            margin: 0 auto;
            position: relative;
        }
        img {
            max-width: 100%;
            height: auto;
            border: 2px solid #4CAF50;
            border-radius: 8px;
        }
        #pointcloud-container {
            width: 100%;
            max-width: 1280px;
            height: 720px;
            margin: 0 auto;
            border: 2px solid #4CAF50;
            border-radius: 8px;
            display: none;
        }
        .controls {
            margin-top: 20px;
        }
        button {
            background: #4CAF50;
            color: white;
            border: none;
            padding: 10px 20px;
            font-size: 16px;
            border-radius: 5px;
            cursor: pointer;
            margin: 5px;
        }
        button:hover {
            background: #45a049;
        }
        button.active {
            background: #2E7D32;
        }
        .status {
            margin-top: 10px;
            padding: 10px;
            background: #333;
            border-radius: 5px;
            display: inline-block;
        }
    </style>
</head>
<body>
    <h1>🚀 RTSP Depth Estimation Viewer</h1>
    <div class="info">
        <div id="view-mode-label">Original Feed | Depth Map</div>
        <div class="status">
            <span>Press F11 for fullscreen | Drag to rotate in 3D view</span>
        </div>
    </div>

    <div class="stream-container" id="stream-container">
        <img src="{{ url_for('video_feed') }}" alt="Depth Stream">
    </div>

    <div id="pointcloud-container"></div>

    <div class="controls">
        <button id="toggle-view" onclick="toggleView()">🔄 Switch to 3D</button>
        <button onclick="location.reload()">🔄 Refresh</button>
        <button onclick="window.open('{{ url_for('snapshot') }}', '_blank')">📸 Snapshot</button>
    </div>

    <div class="controls" id="3d-controls" style="display: none;">
        <button onclick="setView('front')">👁️ Front View</button>
        <button onclick="setView('top')">⬆️ Top View</button>
        <button onclick="setView('side')">↔️ Side View</button>
        <button onclick="toggleAutoRotate()">🔄 <span id="rotate-label">Auto-Rotate</span></button>
        <button onclick="resetView()">🎯 Reset View</button>
    </div>

    <div class="info" style="margin-top: 20px;">
        <small>Running on Jetson AGX | Model: DA3-SMALL</small>
    </div>

    <script>
        let scene, camera, renderer, points, controls;
        let viewMode = '2d'; // '2d' or '3d'
        let autoRotate = false;

        function init3D() {
            const container = document.getElementById('pointcloud-container');

            // Scene
            scene = new THREE.Scene();
            scene.background = new THREE.Color(0x1a1a1a);

            // Camera
            camera = new THREE.PerspectiveCamera(
                75,
                container.clientWidth / container.clientHeight,
                0.1,
                1000
            );
            // Camera slightly back from origin, looking through the lens into the scene
            camera.position.set(0, 0, -1);

            // Renderer
            renderer = new THREE.WebGLRenderer({ antialias: true });
            renderer.setSize(container.clientWidth, container.clientHeight);
            container.appendChild(renderer.domElement);

            // Controls - no rotation limits
            controls = new THREE.OrbitControls(camera, renderer.domElement);
            controls.enableDamping = true;
            controls.dampingFactor = 0.05;
            controls.screenSpacePanning = false;
            controls.minDistance = 0.1;  // Allow getting close to origin
            controls.maxDistance = 50;
            controls.autoRotate = false;
            controls.autoRotateSpeed = 2.0;
            controls.enableRotate = true;
            // Look into the scene (positive Z is depth)
            controls.target.set(0, 0, 5);

            // Add axes helper
            const axesHelper = new THREE.AxesHelper(5);
            scene.add(axesHelper);

            // Add grid helper for reference
            const gridHelper = new THREE.GridHelper(10, 10, 0x444444, 0x222222);
            scene.add(gridHelper);

            // Add ambient light
            const ambientLight = new THREE.AmbientLight(0xffffff, 0.8);
            scene.add(ambientLight);

            // Start animation loop
            animate();
        }

        function setView(viewType) {
            if (!camera || !controls) return;

            // Preset camera positions for different views
            // 'front' = camera-through-lens view
            switch(viewType) {
                case 'front':
                    // Camera slightly back, looking through the lens
                    camera.position.set(0, 0, -1);
                    controls.target.set(0, 0, 5);
                    break;
                case 'top':
                    camera.position.set(0, 10, 5);
                    controls.target.set(0, 0, 5);
                    break;
                case 'side':
                    camera.position.set(10, 0, 5);
                    controls.target.set(0, 0, 5);
                    break;
            }
            controls.update();
        }

        function resetView() {
            if (!camera || !controls) return;
            // Camera slightly back from origin, looking through the lens into the scene
            camera.position.set(0, 0, -1);
            controls.target.set(0, 0, 5);
            controls.update();
        }

        function toggleAutoRotate() {
            if (!controls) return;
            autoRotate = !autoRotate;
            controls.autoRotate = autoRotate;
            document.getElementById('rotate-label').textContent =
                autoRotate ? 'Stop Rotate' : 'Auto-Rotate';
        }

        function animate() {
            requestAnimationFrame(animate);
            controls.update();
            renderer.render(scene, camera);
        }

        function updatePointCloud() {
            if (viewMode !== '3d') return;

            fetch('{{ url_for("pointcloud") }}')
                .then(response => response.json())
                .then(data => {
                    if (data.error) {
                        console.error(data.error);
                        return;
                    }

                    // Remove old points
                    if (points) {
                        scene.remove(points);
                    }

                    // Create geometry
                    const geometry = new THREE.BufferGeometry();

                    // Convert positions and colors to Float32Array
                    const positions = new Float32Array(data.positions.flat());
                    const colors = new Float32Array(data.colors.flat().map(c => c / 255.0));

                    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
                    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

                    // Create material
                    const material = new THREE.PointsMaterial({
                        size: 0.05,
                        vertexColors: true,
                        sizeAttenuation: true
                    });

                    // Create points
                    points = new THREE.Points(geometry, material);
                    scene.add(points);

                    // Center the point cloud
                    geometry.computeBoundingBox();
                    const center = new THREE.Vector3();
                    geometry.boundingBox.getCenter(center);
                    points.position.sub(center);
                })
                .catch(error => console.error('Error fetching point cloud:', error));
        }

        function toggleView() {
            const streamContainer = document.getElementById('stream-container');
            const pointcloudContainer = document.getElementById('pointcloud-container');
            const toggleButton = document.getElementById('toggle-view');
            const viewLabel = document.getElementById('view-mode-label');
            const controls3D = document.getElementById('3d-controls');

            if (viewMode === '2d') {
                // Switch to 3D
                viewMode = '3d';
                streamContainer.style.display = 'none';
                pointcloudContainer.style.display = 'block';
                controls3D.style.display = 'block';
                toggleButton.textContent = '🔄 Switch to 2D';
                toggleButton.classList.add('active');
                viewLabel.textContent = '3D Point Cloud View';

                // Initialize 3D if not already done
                if (!renderer) {
                    init3D();
                }

                // Update point cloud immediately and then every 500ms
                updatePointCloud();
                if (window.pointCloudInterval) {
                    clearInterval(window.pointCloudInterval);
                }
                window.pointCloudInterval = setInterval(updatePointCloud, 500);
            } else {
                // Switch to 2D
                viewMode = '2d';
                streamContainer.style.display = 'block';
                pointcloudContainer.style.display = 'none';
                controls3D.style.display = 'none';
                toggleButton.textContent = '🔄 Switch to 3D';
                toggleButton.classList.remove('active');
                viewLabel.textContent = 'Original Feed | Depth Map';

                // Stop updating point cloud
                if (window.pointCloudInterval) {
                    clearInterval(window.pointCloudInterval);
                }
            }
        }

        // Handle window resize
        window.addEventListener('resize', () => {
            if (renderer && viewMode === '3d') {
                const container = document.getElementById('pointcloud-container');
                camera.aspect = container.clientWidth / container.clientHeight;
                camera.updateProjectionMatrix();
                renderer.setSize(container.clientWidth, container.clientHeight);
            }
        });
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    """Main page"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    def generate():
        while True:
            frame = processor.get_frame()
            if frame is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            else:
                time.sleep(0.01)  # Small delay only if no frame available

    return Response(generate(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/snapshot')
def snapshot():
    """Save and return current snapshot"""
    frame = processor.get_frame()
    if frame is not None:
        return Response(frame, mimetype='image/jpeg')
    return "No frame available", 404

@app.route('/stats')
def stats():
    """Return current stats as JSON"""
    return {
        'fps': processor.fps,
        'inference_ms': processor.inference_time,
        'running': processor.running
    }

@app.route('/pointcloud')
def pointcloud():
    """Return current point cloud as JSON"""
    # Get downsample parameter from query string (default: 4)
    # Lower value = more points but slower (1=no downsampling, 2=half, 4=quarter)
    from flask import request
    downsample = int(request.args.get('downsample', 2))  # Changed default to 2 for denser clouds
    pc_data = processor.generate_point_cloud(downsample=downsample)
    if pc_data is not None:
        return jsonify(pc_data)
    return jsonify({'error': 'No point cloud data available'}), 404

@app.route('/gaussian_splat.ply')
def gaussian_splat():
    """Return current Gaussian splat data as PLY file"""
    from flask import request, Response
    downsample = int(request.args.get('downsample', 2))  # Default: 2 for denser splats
    ply_data = processor.generate_gaussian_splat(downsample=downsample)
    if ply_data is not None:
        return Response(ply_data, mimetype='application/octet-stream',
                       headers={'Content-Disposition': 'attachment; filename=splat.ply'})
    return jsonify({'error': 'No Gaussian splat data available'}), 404

def main():
    parser = argparse.ArgumentParser(
        description='Web-based RTSP Depth Viewer with configurable performance modes',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Performance Modes:
  low-latency  : Ultra-low latency (~500ms) with acceptable quality
  balanced     : Balanced latency (~400ms) and quality
  quality      : Maximum quality with higher latency (~1-2s)
        """
    )
    parser.add_argument('rtsp_url', help='RTSP stream URL')
    parser.add_argument('--model', default='depth-anything/DA3-SMALL',
                       help='Model to use (default: DA3-SMALL)')
    parser.add_argument('--mode', default='low-latency',
                       choices=['low-latency', 'balanced', 'quality'],
                       help='Performance mode (default: low-latency)')
    parser.add_argument('--port', type=int, default=5000,
                       help='Web server port (default: 5000)')
    parser.add_argument('--host', default='0.0.0.0',
                       help='Host to bind to (default: 0.0.0.0)')
    parser.add_argument('--skip-frames', type=int, default=0,
                       help='Skip N frames between processing (0=process all, default: 0)')
    parser.add_argument('--input-scale', type=float, default=1.0,
                       help='Scale input resolution for higher quality depth (1.0=original 1920x1080, 2.0=double to 3840x2160, default: 1.0)')

    args = parser.parse_args()

    global processor

    print("=" * 60)
    print("🌐 RTSP Depth Viewer - Jetson Optimized")
    print("=" * 60)

    # Create processor with selected mode
    processor = DepthStreamProcessor(args.rtsp_url, args.model, mode=args.mode, input_scale=args.input_scale)

    # Start processing in background thread
    processing_thread = threading.Thread(
        target=processor.process_stream,
        args=(args.skip_frames,),
        daemon=True
    )
    processing_thread.start()

    # Wait for first frame
    print("⏳ Waiting for first frame...")
    while processor.current_frame is None:
        time.sleep(0.1)

    mode_config = processor.mode_config
    print(f"\n✅ Stream ready!")
    print(f"\n⚡ Performance Mode: {args.mode.upper()}")
    print(f"   {mode_config['description']}")
    print(f"\n🔧 Active Optimizations:")
    print(f"   • Buffer flush: {mode_config['buffer_flush_frames']} frames")
    print(f"   • JPEG quality: {mode_config['jpeg_quality']}")
    print(f"   • Transport: {'UDP (low latency)' if mode_config['use_udp'] else 'TCP (reliable)'}")
    if args.input_scale != 1.0:
        print(f"   • Input resolution scale: {args.input_scale}x (higher quality depth)")
    print(f"   • CUDA optimizations: enabled")
    print(f"   • cuDNN benchmark: enabled")
    print(f"   • TF32 math: enabled")
    print(f"\n📱 Access from your MacBook:")
    print(f"   http://<JETSON_IP>:{args.port}")
    print(f"\n   Example: http://10.0.0.100:{args.port}")
    print(f"\n💡 Tips:")
    print(f"   - Use --mode balanced for better quality")
    print(f"   - Use --mode quality for maximum quality")
    print(f"   - Press Ctrl+C to stop")
    print("\n" + "=" * 60 + "\n")

    # Run Flask app
    try:
        app.run(host=args.host, port=args.port, threaded=True, debug=False)
    except KeyboardInterrupt:
        print("\n\n⚠️ Shutting down...")
        processor.stop()
        print("✅ Done!")

if __name__ == '__main__':
    main()
