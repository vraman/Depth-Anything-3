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
import time
from flask import Flask, Response, render_template_string, jsonify
import threading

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

    def __init__(self, rtsp_url, model_name="depth-anything/DA3-SMALL", mode='low-latency', input_scale=1.0, enable_gs=False):
        self.rtsp_url = rtsp_url
        self.running = False
        self.current_frame = None
        self.latest_depth = None
        self.latest_rgb = None
        self.latest_intrinsics = None
        self.latest_gs_frame = None  # Server-rendered GS frame
        self.fps = 0
        self.inference_time = 0
        self.gs_inference_time = 0
        self.frame_lock = threading.Lock()
        self.gs_lock = threading.Lock()
        self.cap_lock = threading.Lock()  # Lock for thread-safe camera access
        self.input_scale = input_scale  # Scale factor for input resolution (1.0=original, 2.0=double, etc.)
        self.enable_gs = enable_gs
        self.gs_model = None
        self.gs_model_loaded = False

        # Pipelined GIANT inference state
        self.gs_pipeline_running = False
        self.gs_pipeline_thread = None
        self.latest_splat_data = None  # Cached .splat binary data
        self.latest_prediction = None  # Cached full prediction for stationary view
        self.latest_splat_lock = threading.Lock()
        self.gs_pipeline_interval = 1.0  # Seconds between GIANT inference runs
        self.gs_model_lock = threading.Lock()  # Lock to prevent concurrent GIANT inference

        # Current camera offsets for GS rendering (set by client, used by all renders)
        self.gs_camera_tx = 0.0
        self.gs_camera_ty = 0.0
        self.gs_camera_tz = 0.0
        self.gs_camera_lock = threading.Lock()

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

                # Thread-safe camera access
                with self.cap_lock:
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
                _, jpeg = cv2.imencode('.jpg', self.current_frame,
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

    def generate_splat_json(self, downsample=4):
        """Generate gaussian splat data as JSON for client-side rendering

        Args:
            downsample: Factor to downsample splats (4 = every 4th pixel)

        Returns:
            dict with 'positions', 'colors', and 'scales' arrays, or None if no data
        """
        with self.frame_lock:
            if self.latest_depth is None or self.latest_rgb is None or self.latest_intrinsics is None:
                return None

            depth = self.latest_depth.copy()
            rgb = self.latest_rgb.copy()
            intrinsics = self.latest_intrinsics.copy()

        # Resize RGB to match depth dimensions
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

        # Calculate scales based on depth (further = larger splats)
        z_valid = z.ravel()[valid_mask]
        scales = (z_valid * 0.01).astype(np.float32)  # Scale proportional to depth
        scales = np.clip(scales, 0.01, 0.1)  # Clamp to reasonable range

        return {
            'positions': positions.tolist(),
            'colors': colors.tolist(),
            'scales': scales.tolist()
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

    def load_gs_model(self):
        """Load DA3NESTED-GIANT-LARGE model for true Gaussian splatting (on-demand)"""
        if self.gs_model_loaded:
            return True

        try:
            gs_model_name = "depth-anything/DA3NESTED-GIANT-LARGE"
            print(f"🔄 Loading GS model: {gs_model_name}...")
            self.gs_model = DepthAnything3.from_pretrained(gs_model_name)
            self.gs_model = self.gs_model.to(device=self.device)
            self.gs_model.eval()
            print("✅ GS model loaded!")

            # Warmup inference to trigger CUDA compilation (avoids 20s delay on first real inference)
            # This is optional - if it fails, we still start the pipeline
            try:
                print("🔥 Warming up GIANT model (CUDA compilation)...")
                frame_rgb = self.capture_fresh_frame()
                if frame_rgb is not None:
                    with torch.no_grad():
                        prediction = self.gs_model.inference([frame_rgb], infer_gs=True, process_res=756)
                    # Cache warmup prediction so pipeline can use it immediately
                    if prediction.gaussians is not None:
                        self.latest_prediction = prediction
                    print("✅ GIANT warmup complete!")

                    # Also warmup the gsplat renderer to compile those CUDA kernels
                    print("🔥 Warming up gsplat renderer...")
                    from depth_anything_3.model.utils.gs_renderer import run_renderer_in_chunk_w_trj_mode
                    gaussians = prediction.gaussians
                    h, w = prediction.depth.shape[-2:]
                    extrinsics = torch.from_numpy(prediction.extrinsics).unsqueeze(0).to(self.device).float()
                    intrinsics = torch.from_numpy(prediction.intrinsics).unsqueeze(0).to(self.device).float()
                    if prediction.is_metric and prediction.scale_factor is not None:
                        extrinsics[:, :, :3, 3] /= prediction.scale_factor
                    _ = run_renderer_in_chunk_w_trj_mode(
                        gaussians=gaussians,
                        extrinsics=extrinsics,
                        intrinsics=intrinsics,
                        image_shape=(h, w),
                        chunk_size=1,
                        trj_mode='wander',
                        use_sh=True,
                        enable_tqdm=False
                    )
                    print("✅ gsplat renderer warmup complete!")
            except Exception as warmup_error:
                print(f"⚠️ Warmup failed (non-fatal): {warmup_error}")
                # Continue anyway - first real inference will be slower but should work

            # Mark as loaded and start the pipeline
            self.gs_model_loaded = True

            # Start the background pipeline thread for continuous GIANT inference
            self.start_gs_pipeline()

            return True
        except Exception as e:
            print(f"❌ Failed to load GS model: {e}")
            return False

    def start_gs_pipeline(self):
        """Start background thread for continuous GIANT inference"""
        if self.gs_pipeline_running:
            return

        self.gs_pipeline_running = True
        self.gs_pipeline_thread = threading.Thread(target=self._gs_pipeline_loop, daemon=True)
        self.gs_pipeline_thread.start()
        print("🚀 Started GIANT pipeline thread for continuous inference")

    def stop_gs_pipeline(self):
        """Stop the background GIANT inference thread"""
        self.gs_pipeline_running = False
        if self.gs_pipeline_thread:
            self.gs_pipeline_thread.join(timeout=5)
            self.gs_pipeline_thread = None

    def _gs_pipeline_loop(self):
        """Background loop that continuously runs GIANT inference and caches results"""
        import struct

        while self.gs_pipeline_running and self.gs_model_loaded:
            try:
                # Capture fresh frame
                frame_rgb = self.capture_fresh_frame()
                if frame_rgb is None:
                    time.sleep(0.1)
                    continue

                start_time = time.time()

                # Run GIANT inference (with lock to prevent concurrent access)
                # Higher process_res = more detail but slower inference
                with self.gs_model_lock:
                    with torch.no_grad():
                        prediction = self.gs_model.inference(
                            [frame_rgb],
                            infer_gs=True,
                            process_res=756
                        )

                if prediction.gaussians is None:
                    time.sleep(0.1)
                    continue

                # Cache the full prediction for stationary view rendering
                with self.latest_splat_lock:
                    self.latest_prediction = prediction

                gaussians = prediction.gaussians

                # Extract gaussian parameters (batch=0)
                means = gaussians.means[0].cpu().numpy()  # (N, 3)
                scales = gaussians.scales[0].cpu().numpy()  # (N, 3)
                rotations = gaussians.rotations[0].cpu().numpy()  # (N, 4) wxyz
                harmonics = gaussians.harmonics[0].cpu().numpy()  # (N, 3, d_sh)
                opacities = gaussians.opacities[0].cpu().numpy()  # (N,)

                n_gaussians = means.shape[0]

                # Filter out low-opacity gaussians
                opacity_threshold = 0.05
                valid_mask = opacities > opacity_threshold

                means = means[valid_mask]
                scales = scales[valid_mask]
                rotations = rotations[valid_mask]
                harmonics = harmonics[valid_mask]
                opacities = opacities[valid_mask]

                n_gaussians_filtered = means.shape[0]

                # Convert SH DC band to RGB color
                C0 = 0.28209479177387814
                sh_dc = harmonics[:, :, 0]
                colors = np.clip((0.5 + C0 * sh_dc) * 255, 0, 255).astype(np.uint8)
                alphas = np.clip(opacities * 255, 0, 255).astype(np.uint8)

                # Apply minimum scale threshold
                min_scale = 0.001
                actual_scales = np.maximum(scales, min_scale).astype(np.float32)

                # Normalize quaternions
                rot_normalized = (rotations * 127.0).clip(-128, 127).astype(np.int8)

                # Build .splat binary data
                buffer = bytearray(n_gaussians_filtered * 32)

                for i in range(n_gaussians_filtered):
                    offset = i * 32
                    struct.pack_into('fff', buffer, offset, means[i, 0], means[i, 1], means[i, 2])
                    struct.pack_into('fff', buffer, offset + 12, actual_scales[i, 0], actual_scales[i, 1], actual_scales[i, 2])
                    buffer[offset + 24] = colors[i, 0]
                    buffer[offset + 25] = colors[i, 1]
                    buffer[offset + 26] = colors[i, 2]
                    buffer[offset + 27] = alphas[i]
                    struct.pack_into('bbbb', buffer, offset + 28,
                                    rot_normalized[i, 0], rot_normalized[i, 1],
                                    rot_normalized[i, 2], rot_normalized[i, 3])

                # Cache the result
                with self.latest_splat_lock:
                    self.latest_splat_data = bytes(buffer)

                inference_time = (time.time() - start_time) * 1000
                print(f"🔄 Pipeline: {n_gaussians_filtered}/{n_gaussians} gaussians in {inference_time:.0f}ms")

                # Small sleep to prevent 100% CPU usage
                time.sleep(0.1)

            except Exception as e:
                print(f"❌ Pipeline error: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(1)

    def render_gs_frame(self, trj_mode="wander"):
        """Render GS frame using cached prediction from pipeline (no separate inference)

        Applies the current camera offsets (tx/ty/tz) to the rendering.

        Args:
            trj_mode: Trajectory mode - 'wander' or 'dolly_zoom' (default: wander)
        """
        if not self.gs_model_loaded:
            return None

        # Use cached prediction from pipeline instead of running inference again
        with self.latest_splat_lock:
            prediction = self.latest_prediction

        if prediction is None:
            # Pipeline hasn't produced a prediction yet
            return None

        try:
            from depth_anything_3.model.utils.gs_renderer import run_renderer_in_chunk_w_trj_mode

            start_time = time.time()

            if prediction.gaussians is None:
                print("⚠️ No Gaussians in cached prediction")
                return None

            # Get camera parameters for rendering
            gaussians = prediction.gaussians
            h, w = prediction.depth.shape[-2:]

            # Use predicted camera parameters with correct shape [batch, view, ...]
            # Add batch dimension with unsqueeze(0): [V, 4, 4] -> [1, V, 4, 4]
            extrinsics = torch.from_numpy(prediction.extrinsics).unsqueeze(0).to(self.device).float()
            intrinsics = torch.from_numpy(prediction.intrinsics).unsqueeze(0).to(self.device).float()

            # Scale extrinsics translation if metric depth
            if prediction.is_metric and prediction.scale_factor is not None:
                extrinsics[:, :, :3, 3] /= prediction.scale_factor

            # Apply current camera offsets
            tx, ty, tz = self.get_camera_offsets()
            if abs(tx) > 0.001 or abs(ty) > 0.001 or abs(tz) > 0.001:
                # Calculate scale based on scene extent - use a small fraction for gentle movement
                scene_extent = gaussians.means.max().item() - gaussians.means.min().item()
                scale = scene_extent * 0.02  # Full drag = 2% of scene

                # Apply offsets to extrinsics translation column
                # extrinsics shape is [1, V, 4, 4], we modify the first view
                extrinsics[0, 0, 0, 3] += tx * scale  # X translation
                extrinsics[0, 0, 1, 3] += ty * scale  # Y translation
                extrinsics[0, 0, 2, 3] += tz * scale  # Z translation (depth)

            # Render using the chunk renderer with specified trajectory mode
            rendered_color, _ = run_renderer_in_chunk_w_trj_mode(
                gaussians=gaussians,
                extrinsics=extrinsics,
                intrinsics=intrinsics,  # unnormalized intrinsics
                image_shape=(h, w),
                chunk_size=1,
                trj_mode=trj_mode,  # 'wander' or 'dolly_zoom' for n_views=1
                use_sh=True,
                enable_tqdm=False
            )

            # Convert to numpy image (H, W, 3) uint8
            # rendered_color shape: [batch, views, C, H, W]
            gs_image = rendered_color[0, 0].permute(1, 2, 0).cpu().numpy()
            gs_image = (gs_image.clip(0, 1) * 255).astype(np.uint8)

            # Get frame dimensions for resize
            with self.frame_lock:
                if self.latest_rgb is not None:
                    target_h, target_w = self.latest_rgb.shape[:2]
                else:
                    target_h, target_w = h, w

            # Resize to match original frame size
            gs_image = cv2.resize(gs_image, (target_w, target_h))

            self.gs_inference_time = (time.time() - start_time) * 1000

            # Add info overlay with offset info
            if abs(tx) > 0.001 or abs(ty) > 0.001 or abs(tz) > 0.001:
                info_text = f"GS Custom: {self.gs_inference_time:.0f}ms | X:{tx:.2f} Y:{ty:.2f} Z:{tz:.2f}"
            else:
                info_text = f"GS Render: {self.gs_inference_time:.0f}ms"
            cv2.putText(gs_image, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                       0.8, (0, 255, 0), 2)

            with self.gs_lock:
                self.latest_gs_frame = gs_image.copy()

            return gs_image

        except Exception as e:
            print(f"❌ GS render error: {e}")
            import traceback
            traceback.print_exc()
            return None

    def get_gs_frame(self):
        """Get latest GS rendered frame as JPEG"""
        with self.gs_lock:
            if self.latest_gs_frame is not None:
                # Convert RGB to BGR for cv2.imencode
                frame_bgr = cv2.cvtColor(self.latest_gs_frame, cv2.COLOR_RGB2BGR)
                _, jpeg = cv2.imencode('.jpg', frame_bgr,
                                        [cv2.IMWRITE_JPEG_QUALITY, 85])
                return jpeg.tobytes()
        return None

    def render_gs_with_offset(self, tx=0.0, ty=0.0, tz=0.0):
        """Render GS frame with camera offset - SIMPLE direct approach.

        Args:
            tx: X translation offset (positive = move view right)
            ty: Y translation offset (positive = move view down)
            tz: Z translation offset (positive = zoom out)

        Returns:
            RGB image as numpy array (H, W, 3) uint8, or None if failed
        """
        if not self.gs_model_loaded:
            return None

        # Use cached prediction from pipeline
        with self.latest_splat_lock:
            prediction = self.latest_prediction

        if prediction is None or prediction.gaussians is None:
            return None

        try:
            from depth_anything_3.model.utils.gs_renderer import render_3dgs
            from depth_anything_3.utils.geometry import as_homogeneous

            start_time = time.time()

            gaussians = prediction.gaussians
            h, w = prediction.depth.shape[-2:]

            # Get original extrinsics (w2c) from prediction
            extrinsics = torch.from_numpy(prediction.extrinsics).to(self.device).float()
            if len(extrinsics.shape) == 3:
                extrinsics = extrinsics[0:1]  # [1, 4, 4]
            else:
                extrinsics = extrinsics.unsqueeze(0)
            extrinsics = as_homogeneous(extrinsics).clone()  # ensure 4x4, make copy

            # Use the original intrinsics from prediction (normalized)
            intrinsics = torch.from_numpy(prediction.intrinsics).to(self.device).float()
            if len(intrinsics.shape) == 3:
                intrinsics = intrinsics[0:1]  # [1, 3, 3]

            # Calculate scale based on scene extent - use a small fraction for gentle movement
            # Scene extent ~1000 units, but camera should move only a few units for visible effect
            scene_extent = gaussians.means.max().item() - gaussians.means.min().item()
            scale = scene_extent * 0.02  # Much smaller: full drag = 2% of scene

            print(f"[GS_OFFSET] tx={tx:.4f}, ty={ty:.4f}, tz={tz:.4f}, scene_extent={scene_extent:.1f}, scale={scale:.1f}")
            print(f"[GS_OFFSET] extrinsics translation column BEFORE: {extrinsics[0, :3, 3].tolist()}")

            # SIMPLE: Directly add offsets to the translation column of w2c matrix
            # w2c matrix format: [R | t] where t = -R @ camera_position
            # Adding to t directly shifts where the camera "looks from"
            extrinsics[0, 0, 3] += tx * scale  # X translation
            extrinsics[0, 1, 3] += ty * scale  # Y translation
            extrinsics[0, 2, 3] += tz * scale  # Z translation (depth)

            print(f"[GS_OFFSET] extrinsics translation column AFTER: {extrinsics[0, :3, 3].tolist()}")

            # Render using render_3dgs directly
            rendered_color, rendered_depth = render_3dgs(
                extrinsics=extrinsics,
                intrinsics=intrinsics,
                image_shape=(h, w),
                gaussian=gaussians,
                use_sh=True,
                num_view=1,
            )

            # Convert to numpy image (H, W, 3) uint8
            # rendered_color shape: [views, C, H, W]
            gs_image = rendered_color[0].permute(1, 2, 0).cpu().numpy()
            gs_image = (gs_image.clip(0, 1) * 255).astype(np.uint8)

            # Get frame dimensions for resize
            with self.frame_lock:
                if self.latest_rgb is not None:
                    target_h, target_w = self.latest_rgb.shape[:2]
                else:
                    target_h, target_w = h, w

            # Resize to match original frame size
            gs_image = cv2.resize(gs_image, (target_w, target_h))

            render_time = (time.time() - start_time) * 1000

            # Add timing overlay
            info_text = f"GS Custom: {render_time:.0f}ms"
            cv2.putText(gs_image, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                       0.8, (0, 255, 0), 2)

            return gs_image

        except Exception as e:
            print(f"❌ GS custom camera render error: {e}")
            import traceback
            traceback.print_exc()
            return None

    def set_camera_offsets(self, tx=0.0, ty=0.0, tz=0.0):
        """Set the current camera offsets used by all GS rendering.

        Args:
            tx: X translation offset
            ty: Y translation offset
            tz: Z translation offset (positive = zoom out)
        """
        with self.gs_camera_lock:
            self.gs_camera_tx = tx
            self.gs_camera_ty = ty
            self.gs_camera_tz = tz

    def get_camera_offsets(self):
        """Get current camera offsets.

        Returns:
            Tuple of (tx, ty, tz)
        """
        with self.gs_camera_lock:
            return (self.gs_camera_tx, self.gs_camera_ty, self.gs_camera_tz)

    def get_base_camera(self):
        """Get the base camera extrinsics from the current prediction

        Returns:
            4x4 numpy array of camera extrinsics, or identity if not available
        """
        with self.latest_splat_lock:
            prediction = self.latest_prediction

        if prediction is None:
            return np.eye(4, dtype=np.float32)

        # Get first view's extrinsics
        extrinsics = prediction.extrinsics
        if len(extrinsics.shape) == 3:
            extrinsics = extrinsics[0]

        extrinsics = extrinsics.astype(np.float32)

        # Ensure we have a 4x4 matrix (extrinsics might be 3x4)
        if extrinsics.shape == (3, 4):
            full_matrix = np.eye(4, dtype=np.float32)
            full_matrix[:3, :] = extrinsics
            return full_matrix
        elif extrinsics.shape == (4, 4):
            return extrinsics
        else:
            print(f"Warning: unexpected extrinsics shape {extrinsics.shape}, returning identity")
            return np.eye(4, dtype=np.float32)

    def capture_fresh_frame(self):
        """Capture the absolute latest frame by flushing RTSP buffer

        This ensures we get the most recent frame, not a buffered one.
        Critical for reducing latency when GIANT model blocks the capture thread.
        """
        if not hasattr(self, 'cap') or not self.cap.isOpened():
            return None

        # Thread-safe camera access - prevents race condition with capture thread
        with self.cap_lock:
            # Aggressively flush buffer to get the freshest frame
            # Flush more frames than normal to account for accumulated buffering
            flush_count = 30  # Flush up to 1 second of 30fps video
            for _ in range(flush_count):
                if not self.cap.grab():
                    break

            # Retrieve the latest frame
            ret, frame = self.cap.retrieve()
            if not ret or frame is None:
                return None

            # Convert to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        return frame_rgb

    def export_gaussians_splat(self):
        """Export gaussians in .splat format for WebGL rendering

        .splat format (antimatter15): 32 bytes per gaussian
        - position: 3 x float32 (12 bytes)
        - scale: 3 x float32 (12 bytes) - actual scales (NOT log)
        - color: 4 x uint8 RGBA (4 bytes)
        - rotation: 4 x uint8 quaternion (4 bytes) - normalized to 0-255
        """
        if not self.gs_model_loaded:
            return None

        # Capture a fresh frame directly from camera, bypassing the buffered latest_rgb
        # This prevents using stale frames when GPU contention blocks the capture thread
        frame_rgb = self.capture_fresh_frame()
        if frame_rgb is None:
            return None

        try:
            import struct

            # Run inference with GS enabled (with lock to prevent concurrent access)
            with self.gs_model_lock:
                with torch.no_grad():
                    prediction = self.gs_model.inference(
                        [frame_rgb],
                        infer_gs=True,
                        process_res=504
                    )

            if prediction.gaussians is None:
                print("⚠️ No Gaussians generated for export")
                return None

            gaussians = prediction.gaussians

            # Extract gaussian parameters (batch=0)
            means = gaussians.means[0].cpu().numpy()  # (N, 3)
            scales = gaussians.scales[0].cpu().numpy()  # (N, 3)
            rotations = gaussians.rotations[0].cpu().numpy()  # (N, 4) wxyz
            harmonics = gaussians.harmonics[0].cpu().numpy()  # (N, 3, d_sh)
            opacities = gaussians.opacities[0].cpu().numpy()  # (N,)

            n_gaussians = means.shape[0]

            # Filter out low-opacity gaussians (they contribute little to rendering)
            opacity_threshold = 0.05  # Only keep gaussians with opacity > 5%
            valid_mask = opacities > opacity_threshold

            means = means[valid_mask]
            scales = scales[valid_mask]
            rotations = rotations[valid_mask]
            harmonics = harmonics[valid_mask]
            opacities = opacities[valid_mask]

            n_gaussians_filtered = means.shape[0]
            print(f"📦 Exporting {n_gaussians_filtered}/{n_gaussians} gaussians to .splat format (filtered by opacity>{opacity_threshold})")

            # Convert SH DC band to RGB color
            # SH DC coefficient to color: color = 0.5 + C0 * sh_dc
            # C0 = 0.28209479177387814
            C0 = 0.28209479177387814
            sh_dc = harmonics[:, :, 0]  # (N, 3)
            colors = np.clip((0.5 + C0 * sh_dc) * 255, 0, 255).astype(np.uint8)  # (N, 3)

            # Convert opacity to alpha (sigmoid already applied in model)
            alphas = np.clip(opacities * 255, 0, 255).astype(np.uint8)  # (N,)

            # Apply minimum scale threshold to avoid zero-sized gaussians
            min_scale = 0.001
            actual_scales = np.maximum(scales, min_scale).astype(np.float32)

            # Normalize quaternions to signed bytes (-128 to 127)
            # Map from [-1, 1] to [-128, 127]
            rot_normalized = (rotations * 127.0).clip(-128, 127).astype(np.int8)

            # Build .splat binary data
            # Format: position(12) + scale(12) + rgba(4) + rot(4) = 32 bytes per gaussian
            buffer = bytearray(n_gaussians_filtered * 32)

            for i in range(n_gaussians_filtered):
                offset = i * 32
                # Position (3 x float32)
                struct.pack_into('fff', buffer, offset, means[i, 0], means[i, 1], means[i, 2])
                # Actual scale (3 x float32)
                struct.pack_into('fff', buffer, offset + 12, actual_scales[i, 0], actual_scales[i, 1], actual_scales[i, 2])
                # RGBA (4 x uint8)
                buffer[offset + 24] = colors[i, 0]
                buffer[offset + 25] = colors[i, 1]
                buffer[offset + 26] = colors[i, 2]
                buffer[offset + 27] = alphas[i]
                # Quaternion (4 x int8 signed bytes) - wxyz order
                struct.pack_into('bbbb', buffer, offset + 28,
                                rot_normalized[i, 0], rot_normalized[i, 1],
                                rot_normalized[i, 2], rot_normalized[i, 3])

            return bytes(buffer)

        except Exception as e:
            print(f"❌ Gaussian export error: {e}")
            import traceback
            traceback.print_exc()
            return None

    def export_gaussians_json(self):
        """Export gaussians as JSON for Three.js point cloud rendering"""
        if not self.gs_model_loaded:
            return None

        # Capture a fresh frame directly from camera, bypassing the buffered latest_rgb
        frame_rgb = self.capture_fresh_frame()
        if frame_rgb is None:
            return None

        try:
            # Run inference with GS enabled (with lock to prevent concurrent access)
            with self.gs_model_lock:
                with torch.no_grad():
                    prediction = self.gs_model.inference(
                        [frame_rgb],
                        infer_gs=True,
                        process_res=504
                    )

            if prediction.gaussians is None:
                print("⚠️ No Gaussians generated for JSON export")
                return None

            gaussians = prediction.gaussians

            # Extract gaussian parameters
            means = gaussians.means[0].cpu().numpy()  # (N, 3)
            harmonics = gaussians.harmonics[0].cpu().numpy()  # (N, 3, d_sh)

            n_gaussians = means.shape[0]
            print(f"📦 Exporting {n_gaussians} gaussians to JSON")

            # Convert SH DC band to RGB color (normalized 0-1)
            C0 = 0.28209479177387814
            sh_dc = harmonics[:, :, 0]  # (N, 3)
            colors = np.clip(0.5 + C0 * sh_dc, 0, 1)  # (N, 3)

            return {
                'count': n_gaussians,
                'positions': means.tolist(),
                'colors': colors.tolist()
            }

        except Exception as e:
            print(f"❌ Gaussian JSON export error: {e}")
            import traceback
            traceback.print_exc()
            return None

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
        #gs-container {
            width: 100%;
            max-width: 1280px;
            margin: 0 auto;
        }
        #server-splat-container {
            width: 100%;
            min-height: 480px;
            border: 2px solid #FF9800;
            border-radius: 8px;
            background: #000;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        #server-splat-container img {
            max-width: 100%;
            max-height: 720px;
            object-fit: contain;
            border: none;
        }
        #client-gs-container {
            width: 100%;
            max-width: 1280px;
            margin: 0 auto;
        }
        #client-splat-container {
            width: 100%;
            height: 720px;
            border: 2px solid #4CAF50;
            border-radius: 8px;
            background: #000;
        }
        .splat-stats {
            font-size: 12px;
            color: #888;
            margin-top: 5px;
            text-align: center;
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
        .loading-overlay {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            color: #FF9800;
            font-size: 14px;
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

    <!-- Server-side 3DGS (default) -->
    <div id="gs-container" style="display: none;">
        <div id="server-splat-container" style="position: relative; display: inline-block; width:100%; max-width:1280px; margin:0 auto;">
            <img id="gs-image" alt="Loading..." style="display:none; max-width:100%; height:auto;">
            <div id="gs-overlay" style="position:absolute; top:0; left:0; right:0; bottom:0; cursor:grab; z-index:20; background:transparent;"></div>
            <div class="loading-overlay" id="server-loading">Loading GIANT model...</div>
        </div>
        <div class="splat-stats" id="server-stats">Model: Loading... | Drag to rotate, scroll to zoom | Inference: --ms</div>
    </div>

    <!-- Client-side 3DGS (optional) -->
    <div id="client-gs-container" style="display: none;">
        <div id="client-splat-container"></div>
        <div class="splat-stats" id="client-stats">Points: -- | FPS: --</div>
    </div>

    <div class="controls">
        <button id="toggle-view" onclick="toggleView('3d')">🔄 Switch to 3D</button>
        <button id="toggle-splat" onclick="toggleView('gs')">✨ 3DGS View</button>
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

    <div class="controls" id="gs-controls" style="display: none;">
        <button onclick="resetGSCamera()">🎯 Reset View</button>
        <button id="toggle-gs-source" onclick="toggleGSSource()">🔄 Show Client-Side</button>
        <button onclick="setTrjMode('wander')">🚶 Wander</button>
        <button onclick="setTrjMode('dolly_zoom')">🎬 Dolly Zoom</button>
        <button onclick="loadInteractiveGS()">🎮 Interactive 3D</button>
    </div>
    <div class="controls" id="gs-camera-controls" style="display: none;">
        <span style="color:#aaa; margin-right:10px;">Camera:</span>
        <button onclick="nudgeGSCamera('up')" title="Look up">⬆️</button>
        <button onclick="nudgeGSCamera('down')" title="Look down">⬇️</button>
        <button onclick="nudgeGSCamera('left')" title="Look left">⬅️</button>
        <button onclick="nudgeGSCamera('right')" title="Look right">➡️</button>
        <button onclick="nudgeGSCamera('zoomin')" title="Zoom in">🔍+</button>
        <button onclick="nudgeGSCamera('zoomout')" title="Zoom out">🔍-</button>
        <button onclick="resetGSCamera()" title="Reset to default view">🔄 Reset</button>
    </div>

    <!-- Server-side Interactive 3DGS viewer -->
    <div id="server-interactive-container" style="display: none;">
        <div style="width:100%; max-width:1280px; height:720px; margin:0 auto; border:2px solid #4CAF50; border-radius:8px; position:relative; background:#1a1a1a;">
            <img id="server-interactive-image" style="width:100%; height:100%; object-fit:contain; display:block;" />
            <div id="server-interactive-overlay" style="position:absolute; top:0; left:0; width:100%; height:100%; cursor:grab;"></div>
        </div>
        <div class="splat-stats" id="server-interactive-stats">Server Render | Drag to rotate | Scroll to zoom</div>
    </div>

    <div class="controls" id="server-interactive-controls" style="display: none;">
        <button onclick="resetServerInteractive()">🎯 Reset View</button>
        <button onclick="toggleView('gs')">⬅️ Back to Static View</button>
    </div>

    <!-- Interactive 3DGS viewer using gsplat.js -->
    <div id="interactive-gs-container" style="display: none;">
        <div id="gsplat-container" style="width:100%; max-width:1280px; height:720px; margin:0 auto; border:2px solid #9C27B0; border-radius:8px; position:relative;"></div>
        <div class="splat-stats" id="interactive-stats">Gaussians: -- | FPS: -- | Drag to rotate</div>
    </div>

    <div class="controls" id="interactive-controls" style="display: none;">
        <button onclick="resetInteractiveView()">🎯 Reset View</button>
        <button onclick="refreshGaussians()">🔄 Refresh Gaussians</button>
        <button onclick="toggleView('gs')">⬅️ Back to Server View</button>
    </div>

    <div class="info" style="margin-top: 20px;">
        <small>Running on Jetson AGX | Model: DA3-SMALL</small>
    </div>

    <script>
        // === Point Cloud Viewer (existing) ===
        let scene, camera, renderer, points, controls;
        let viewMode = '2d'; // '2d', '3d', 'gs', or 'client-gs'
        let autoRotate = false;

        // === Client-side Gaussian Splat Viewer ===
        let clientScene, clientCamera, clientRenderer, clientControls, clientSplats;
        let clientInitialized = false;
        let clientFPS = 0;
        let clientFrameCount = 0;
        let clientLastFPSTime = Date.now();

        // === Server-side GS state ===
        let gsModelLoaded = false;
        let gsLoading = false;
        let gsSource = 'server'; // 'server' or 'client'
        let currentTrjMode = 'wander'; // 'wander' or 'dolly_zoom'

        // === Interactive 3DGS viewer state (gsplat.js) ===
        // gsplat.js state is managed inside loadInteractiveGS()

        // === GS Interactive camera state (direct on GS view) ===
        let gsBaseCamera = null;      // 4x4 matrix as flat array (16 floats, row-major)
        let gsCameraTransX = 0;       // translation along X axis (left/right)
        let gsCameraTransY = 0;       // translation along Y axis (up/down)
        let gsCameraZoom = 1.0;       // zoom factor (camera distance)
        let gsDragging = false;
        let gsLastX = 0;
        let gsLastY = 0;
        let gsRenderPending = false;
        let gsInteractiveMode = false;  // true when user has interacted with camera
        let gsRenderStartTime = 0;

        // === Server-side Interactive state (legacy) ===
        let serverInteractiveActive = false;
        let serverBaseCamera = null;  // 4x4 matrix as flat array (16 floats, row-major)
        let serverCameraRotX = 0;     // rotation around X axis (pitch)
        let serverCameraRotY = 0;     // rotation around Y axis (yaw)
        let serverCameraZoom = 1.0;   // zoom factor
        let serverDragging = false;
        let serverLastX = 0;
        let serverLastY = 0;
        let serverRenderPending = false;
        let serverRenderStartTime = 0;

        // === Server-side Interactive Functions ===

        // Initialize server interactive viewer
        async function loadServerInteractive() {
            const statsEl = document.getElementById('server-interactive-stats');
            if (!statsEl) {
                console.error('server-interactive-stats element not found!');
                return;
            }
            statsEl.textContent = 'Loading GIANT model...';

            // First ensure GS model is loaded
            if (!gsModelLoaded) {
                await loadServerGS();
            }

            if (!gsModelLoaded) {
                statsEl.textContent = 'Failed to load GIANT model';
                console.error('GS model failed to load');
                return;
            }

            statsEl.textContent = 'Getting base camera...';
            console.log('Getting base camera...');

            // Get base camera from server
            try {
                const response = await fetch('/gs_camera');
                const data = await response.json();

                if (data.error) {
                    statsEl.textContent = 'Error: ' + data.error;
                    return;
                }

                serverBaseCamera = data.camera;  // 16 floats
                serverCameraRotX = 0;
                serverCameraRotY = 0;
                serverCameraZoom = 1.0;
                serverInteractiveActive = true;

            } catch (e) {
                statsEl.textContent = 'Error getting camera: ' + e.message;
                return;
            }

            // Switch to server interactive view
            toggleView('server-interactive');

            // Set up mouse event handlers on the overlay
            const overlay = document.getElementById('server-interactive-overlay');
            overlay.addEventListener('mousedown', serverMouseDown);
            overlay.addEventListener('mousemove', serverMouseMove);
            overlay.addEventListener('mouseup', serverMouseUp);
            overlay.addEventListener('mouseleave', serverMouseUp);
            overlay.addEventListener('wheel', serverMouseWheel);

            // Request initial render
            requestServerRender();
        }

        // Reset server interactive view to base camera
        function resetServerInteractive() {
            serverCameraRotX = 0;
            serverCameraRotY = 0;
            serverCameraZoom = 1.0;
            requestServerRender();
        }

        // Mouse down handler
        function serverMouseDown(e) {
            serverDragging = true;
            serverLastX = e.clientX;
            serverLastY = e.clientY;
            e.target.style.cursor = 'grabbing';
        }

        // Mouse move handler
        function serverMouseMove(e) {
            if (!serverDragging) return;

            const dx = e.clientX - serverLastX;
            const dy = e.clientY - serverLastY;
            serverLastX = e.clientX;
            serverLastY = e.clientY;

            // Update rotation (sensitivity: 0.5 degrees per pixel)
            serverCameraRotY += dx * 0.5 * Math.PI / 180;
            serverCameraRotX += dy * 0.5 * Math.PI / 180;

            // Clamp pitch to prevent gimbal lock
            serverCameraRotX = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, serverCameraRotX));

            // Request render (throttled)
            requestServerRender();
        }

        // Mouse up handler
        function serverMouseUp(e) {
            serverDragging = false;
            e.target.style.cursor = 'grab';
        }

        // Mouse wheel handler for zoom
        function serverMouseWheel(e) {
            e.preventDefault();

            // Zoom in/out
            const zoomDelta = e.deltaY > 0 ? 1.1 : 0.9;
            serverCameraZoom *= zoomDelta;
            serverCameraZoom = Math.max(0.1, Math.min(5.0, serverCameraZoom));

            requestServerRender();
        }

        // Create rotation matrix around X axis
        function rotationX(angle) {
            const c = Math.cos(angle);
            const s = Math.sin(angle);
            return [
                1, 0, 0, 0,
                0, c, -s, 0,
                0, s, c, 0,
                0, 0, 0, 1
            ];
        }

        // Create rotation matrix around Y axis
        function rotationY(angle) {
            const c = Math.cos(angle);
            const s = Math.sin(angle);
            return [
                c, 0, s, 0,
                0, 1, 0, 0,
                -s, 0, c, 0,
                0, 0, 0, 1
            ];
        }

        // Multiply two 4x4 matrices (row-major)
        function matMul4x4(a, b) {
            const result = new Array(16).fill(0);
            for (let i = 0; i < 4; i++) {
                for (let j = 0; j < 4; j++) {
                    for (let k = 0; k < 4; k++) {
                        result[i * 4 + j] += a[i * 4 + k] * b[k * 4 + j];
                    }
                }
            }
            return result;
        }

        // Apply user transformations to base camera
        function getTransformedCamera() {
            if (!serverBaseCamera) return null;

            // Start with base camera
            let camera = [...serverBaseCamera];

            // Extract rotation and translation
            // For a camera-to-world transform, we rotate around the camera center

            // Create rotation matrices for user input
            const rotX = rotationX(serverCameraRotX);
            const rotY = rotationY(serverCameraRotY);

            // Combine rotations: first Y (yaw), then X (pitch)
            const rot = matMul4x4(rotX, rotY);

            // Apply rotation to the camera's rotation part (upper-left 3x3)
            // The base camera is world-to-camera, so we need to modify it appropriately
            // We'll apply the user rotation as a pre-rotation in camera space

            // Extract the 3x3 rotation part and 3x1 translation part
            const baseRot = [
                camera[0], camera[1], camera[2],
                camera[4], camera[5], camera[6],
                camera[8], camera[9], camera[10]
            ];
            const baseTrans = [camera[3], camera[7], camera[11]];

            // Apply user rotation to base rotation
            const userRot3x3 = [
                rot[0], rot[1], rot[2],
                rot[4], rot[5], rot[6],
                rot[8], rot[9], rot[10]
            ];

            // Multiply: newRot = userRot * baseRot
            const newRot = new Array(9).fill(0);
            for (let i = 0; i < 3; i++) {
                for (let j = 0; j < 3; j++) {
                    for (let k = 0; k < 3; k++) {
                        newRot[i * 3 + j] += userRot3x3[i * 3 + k] * baseRot[k * 3 + j];
                    }
                }
            }

            // Apply zoom by scaling translation (move camera closer/further)
            const zoomedTrans = [
                baseTrans[0] * serverCameraZoom,
                baseTrans[1] * serverCameraZoom,
                baseTrans[2] * serverCameraZoom
            ];

            // Rebuild 4x4 matrix
            return [
                newRot[0], newRot[1], newRot[2], zoomedTrans[0],
                newRot[3], newRot[4], newRot[5], zoomedTrans[1],
                newRot[6], newRot[7], newRot[8], zoomedTrans[2],
                0, 0, 0, 1
            ];
        }

        // Request a server render with current camera
        async function requestServerRender() {
            if (serverRenderPending || !serverInteractiveActive) return;

            const camera = getTransformedCamera();
            if (!camera) return;

            serverRenderPending = true;
            serverRenderStartTime = Date.now();

            const statsEl = document.getElementById('server-interactive-stats');
            statsEl.textContent = 'Rendering...';

            try {
                const response = await fetch('/gs_render', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ camera: camera })
                });

                if (!response.ok) {
                    const errorData = await response.json();
                    statsEl.textContent = 'Error: ' + (errorData.error || 'Unknown error');
                    serverRenderPending = false;
                    return;
                }

                // Get the image blob and display it
                const blob = await response.blob();
                const url = URL.createObjectURL(blob);
                const imgEl = document.getElementById('server-interactive-image');

                // Clean up old URL
                if (imgEl.src && imgEl.src.startsWith('blob:')) {
                    URL.revokeObjectURL(imgEl.src);
                }

                imgEl.src = url;

                const renderTime = Date.now() - serverRenderStartTime;
                statsEl.textContent = `Server Render | ${renderTime}ms | Pitch: ${(serverCameraRotX * 180 / Math.PI).toFixed(1)}° | Yaw: ${(serverCameraRotY * 180 / Math.PI).toFixed(1)}° | Zoom: ${serverCameraZoom.toFixed(2)}x`;

            } catch (e) {
                statsEl.textContent = 'Render error: ' + e.message;
            }

            serverRenderPending = false;
        }

        // === GS View Interactive Functions (direct on static view) ===

        // Initialize GS overlay mouse handlers
        function initGSOverlay() {
            const overlay = document.getElementById('gs-overlay');
            if (!overlay) return;

            overlay.addEventListener('mousedown', gsMouseDown);
            overlay.addEventListener('mousemove', gsMouseMove);
            overlay.addEventListener('mouseup', gsMouseUp);
            overlay.addEventListener('mouseleave', gsMouseUp);
            overlay.addEventListener('wheel', gsMouseWheel, { passive: false });

            console.log('GS overlay handlers initialized');
        }

        // Mouse down handler for GS view
        function gsMouseDown(e) {
            if (!gsModelLoaded) return;
            gsDragging = true;
            gsLastX = e.clientX;
            gsLastY = e.clientY;
            e.target.style.cursor = 'grabbing';
            e.preventDefault();
        }

        // Mouse move handler for GS view
        async function gsMouseMove(e) {
            if (!gsDragging || !gsModelLoaded) return;

            // Fetch base camera if not loaded yet
            if (!gsBaseCamera) {
                try {
                    const response = await fetch('/gs_camera');
                    const data = await response.json();
                    if (!data.error) {
                        gsBaseCamera = data.camera;
                    } else {
                        return;
                    }
                } catch (err) {
                    return;
                }
            }

            const dx = e.clientX - gsLastX;
            const dy = e.clientY - gsLastY;
            gsLastX = e.clientX;
            gsLastY = e.clientY;

            // Update translation (sensitivity: 0.0005 per pixel for more visible panning)
            gsCameraTransX += dx * 0.0005;
            gsCameraTransY += dy * 0.0005;

            // Clamp translation to stay within valid view range
            const maxTrans = 0.15;
            gsCameraTransX = Math.max(-maxTrans, Math.min(maxTrans, gsCameraTransX));
            gsCameraTransY = Math.max(-maxTrans, Math.min(maxTrans, gsCameraTransY));

            // Enable interactive mode - the regular update loop will use the custom camera
            gsInteractiveMode = true;

            // Sync offsets to server so model inference also uses this view
            syncCameraToServer();
        }

        // Mouse up handler for GS view
        function gsMouseUp(e) {
            gsDragging = false;
            if (e.target) e.target.style.cursor = 'grab';
        }

        // Mouse wheel handler for GS view zoom
        async function gsMouseWheel(e) {
            if (!gsModelLoaded) return;
            e.preventDefault();

            // Fetch base camera if not loaded yet
            if (!gsBaseCamera) {
                try {
                    const response = await fetch('/gs_camera');
                    const data = await response.json();
                    if (!data.error) {
                        gsBaseCamera = data.camera;
                    } else {
                        return;
                    }
                } catch (err) {
                    return;
                }
            }

            // Zoom in/out (limited range for 2.5D scene)
            const zoomDelta = e.deltaY > 0 ? 1.05 : 0.95;
            gsCameraZoom *= zoomDelta;
            gsCameraZoom = Math.max(0.5, Math.min(2.0, gsCameraZoom));

            // Enable interactive mode - the regular update loop will use the custom camera
            gsInteractiveMode = true;

            // Sync offsets to server so model inference also uses this view
            syncCameraToServer();
        }

        // Reset GS camera to base
        function resetGSCamera() {
            gsCameraTransX = 0;
            gsCameraTransY = 0;
            gsCameraZoom = 1.0;
            gsInteractiveMode = false;
            // Sync with server so model inference also uses default view
            syncCameraToServer();
            // Resume normal trajectory mode rendering
            updateServerGS();
        }

        // Sync camera offsets to server - called when offsets change
        // This ensures model inference (background pipeline) uses the same view
        function syncCameraToServer() {
            const tx = gsCameraTransX;
            const ty = gsCameraTransY;
            const tz = (gsCameraZoom - 1.0) * 0.5;  // Convert zoom to Z translation
            fetch('/gs_set_camera', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ tx: tx, ty: ty, tz: tz })
            }).catch(err => console.error('Failed to sync camera:', err));
        }

        // Nudge GS camera by a small amount in a given direction
        // Uses TRANSLATION (not rotation) because 3DGS from monocular depth is 2.5D
        // and only supports small view changes. Translation moves camera position
        // while keeping it looking in the same direction (like the wander trajectory).
        function nudgeGSCamera(direction) {
            if (!gsModelLoaded) {
                console.log('nudgeGSCamera: model not loaded');
                return;
            }

            // Base camera should already be loaded by loadServerGS, but check anyway
            if (!gsBaseCamera) {
                console.warn('nudgeGSCamera: base camera not yet loaded, fetching...');
                // Async fetch - will work on next click
                fetch('/gs_camera')
                    .then(r => r.json())
                    .then(data => {
                        if (!data.error) {
                            gsBaseCamera = data.camera;
                            console.log('nudgeGSCamera: loaded base camera (async)');
                        }
                    });
                return;
            }

            // Translation amount - similar to wander path which uses r = max_disp/fx ≈ 0.05
            // Increased from 0.01 to 0.03 for more visible effect
            const translateStep = 0.03;  // Per click step in camera-local units
            const zoomFactor = 0.05;  // 5% zoom per click

            switch(direction) {
                case 'up':
                    gsCameraTransY -= translateStep;  // Move camera up (negative Y in camera space)
                    break;
                case 'down':
                    gsCameraTransY += translateStep;  // Move camera down
                    break;
                case 'left':
                    gsCameraTransX -= translateStep;  // Move camera left
                    break;
                case 'right':
                    gsCameraTransX += translateStep;  // Move camera right
                    break;
                case 'zoomin':
                    gsCameraZoom = Math.max(0.5, gsCameraZoom - zoomFactor);  // Move closer
                    break;
                case 'zoomout':
                    gsCameraZoom = Math.min(2.0, gsCameraZoom + zoomFactor);  // Move farther
                    break;
            }

            // Clamp translation to stay within valid view range
            // Wander uses r = max_disp/fx ≈ 24/480 ≈ 0.05, but we can allow more
            const maxTrans = 0.15;  // Max displacement in camera-local units
            gsCameraTransX = Math.max(-maxTrans, Math.min(maxTrans, gsCameraTransX));
            gsCameraTransY = Math.max(-maxTrans, Math.min(maxTrans, gsCameraTransY));

            console.log(`nudgeGSCamera: dir=${direction}, X=${gsCameraTransX.toFixed(4)}, Y=${gsCameraTransY.toFixed(4)}, zoom=${gsCameraZoom.toFixed(3)}`);

            // Enable interactive mode - the regular update loop will use the custom camera
            gsInteractiveMode = true;
            // Sync offsets to server so model inference also uses this view
            syncCameraToServer();
            // Trigger immediate update with new camera
            updateServerGS();
        }

        // Helper: 4x4 matrix multiply (row-major) A @ B
        function mat4Multiply(A, B) {
            const result = new Array(16).fill(0);
            for (let row = 0; row < 4; row++) {
                for (let col = 0; col < 4; col++) {
                    for (let k = 0; k < 4; k++) {
                        result[row * 4 + col] += A[row * 4 + k] * B[k * 4 + col];
                    }
                }
            }
            return result;
        }

        // Helper: Invert a 4x4 matrix (assumes affine transform with orthonormal rotation)
        function mat4InvertAffine(m) {
            // For affine matrix [R|t; 0|1], inverse is [R^T | -R^T*t; 0|1]
            // Extract rotation (3x3 upper-left)
            const r00 = m[0], r01 = m[1], r02 = m[2], tx = m[3];
            const r10 = m[4], r11 = m[5], r12 = m[6], ty = m[7];
            const r20 = m[8], r21 = m[9], r22 = m[10], tz = m[11];

            // R^T (transpose of rotation)
            // -R^T * t
            const itx = -(r00 * tx + r10 * ty + r20 * tz);
            const ity = -(r01 * tx + r11 * ty + r21 * tz);
            const itz = -(r02 * tx + r12 * ty + r22 * tz);

            return [
                r00, r10, r20, itx,
                r01, r11, r21, ity,
                r02, r12, r22, itz,
                0,   0,   0,   1
            ];
        }

        // Get transformed camera for GS view - apply translation to camera position
        // Uses translation instead of rotation because 3DGS from monocular depth is 2.5D
        // and only supports small view changes. This mimics the wander trajectory approach.
        //
        // The wander path applies: c2w_new = c2w @ T where T[:,:3,3] = [-x, -y, -z] * -1
        // For w2c, this becomes: w2c_new = T_inv @ w2c
        function getGSTransformedCamera() {
            if (!gsBaseCamera) return null;

            // If no translation applied, return base camera directly
            if (gsCameraTransX === 0 && gsCameraTransY === 0 && gsCameraZoom === 1.0) {
                return gsBaseCamera.slice(); // return copy
            }

            // gsBaseCamera is a 4x4 world-to-camera (w2c) matrix in row-major order
            // wander path uses: c2w_new = c2w @ T, where T is translation matrix
            // For w2c: w2c_new = T_inv @ w2c

            // Translation values (similar scale to wander path: r = max_disp/fx ≈ 0.05)
            const tx = gsCameraTransX;
            const ty = gsCameraTransY;
            const tz = (gsCameraZoom - 1.0) * 0.5;  // Zoom translates in Z

            // Create translation matrix T_inv (negated because wander uses * -1)
            // T_inv = [I | -t] in homogeneous coords
            // Actually wander does T[:,:3,3] = [x,y,z] * -1, so c2w_new = c2w @ T
            // T = [[1,0,0,-x], [0,1,0,-y], [0,0,1,-z], [0,0,0,1]]
            // T_inv = [[1,0,0,x], [0,1,0,y], [0,0,1,z], [0,0,0,1]]
            // w2c_new = T_inv @ w2c
            const T_inv = [
                1, 0, 0, tx,
                0, 1, 0, ty,
                0, 0, 1, tz,
                0, 0, 0, 1
            ];

            // Apply: w2c_new = T_inv @ w2c
            const w2c_new = mat4Multiply(T_inv, gsBaseCamera);

            return w2c_new;
        }

        // Request GS render with custom camera
        async function requestGSRender() {
            if (gsRenderPending || !gsModelLoaded || viewMode !== 'gs') {
                console.log(`requestGSRender early return: pending=${gsRenderPending}, loaded=${gsModelLoaded}, mode=${viewMode}`);
                return;
            }

            // Get base camera if not yet loaded
            if (!gsBaseCamera) {
                try {
                    const response = await fetch('/gs_camera');
                    const data = await response.json();
                    if (!data.error) {
                        gsBaseCamera = data.camera;
                    } else {
                        console.error('Failed to get base camera:', data.error);
                        return;
                    }
                } catch (e) {
                    console.error('Error fetching base camera:', e);
                    return;
                }
            }

            const camera = getGSTransformedCamera();
            if (!camera) {
                console.log('requestGSRender: getGSTransformedCamera returned null');
                return;
            }

            // Log the translation values for debugging
            console.log(`requestGSRender: tx=${gsCameraTransX.toFixed(4)}, ty=${gsCameraTransY.toFixed(4)}, zoom=${gsCameraZoom.toFixed(3)}`);
            console.log(`Camera[3,7,11] = ${camera[3].toFixed(4)}, ${camera[7].toFixed(4)}, ${camera[11].toFixed(4)}`);

            gsRenderPending = true;
            gsRenderStartTime = Date.now();

            const statsEl = document.getElementById('server-stats');
            statsEl.textContent = 'Rendering custom view...';

            try {
                console.log('requestGSRender: POSTing to /gs_render');
                const response = await fetch('/gs_render', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ camera: camera })
                });

                if (!response.ok) {
                    const errorData = await response.json();
                    statsEl.textContent = 'Error: ' + (errorData.error || 'Unknown error');
                    gsRenderPending = false;
                    return;
                }

                // Get the image blob and display it
                const blob = await response.blob();
                const url = URL.createObjectURL(blob);
                const imgEl = document.getElementById('gs-image');

                // Clean up old URL if it was a blob
                if (imgEl.src && imgEl.src.startsWith('blob:')) {
                    URL.revokeObjectURL(imgEl.src);
                }

                imgEl.src = url;

                const renderTime = Date.now() - gsRenderStartTime;
                statsEl.textContent = `Model: Loaded | ${renderTime}ms | X: ${gsCameraTransX.toFixed(3)} | Y: ${gsCameraTransY.toFixed(3)} | Zoom: ${gsCameraZoom.toFixed(2)}`;

            } catch (e) {
                statsEl.textContent = 'Render error: ' + e.message;
            }

            gsRenderPending = false;
        }

        // Initialize point cloud viewer
        function init3D() {
            const container = document.getElementById('pointcloud-container');
            scene = new THREE.Scene();
            scene.background = new THREE.Color(0x1a1a1a);

            camera = new THREE.PerspectiveCamera(75, container.clientWidth / container.clientHeight, 0.1, 1000);
            camera.position.set(0, 0, -1);

            renderer = new THREE.WebGLRenderer({ antialias: false });
            renderer.setSize(container.clientWidth, container.clientHeight);
            container.appendChild(renderer.domElement);

            controls = new THREE.OrbitControls(camera, renderer.domElement);
            controls.enableDamping = true;
            controls.dampingFactor = 0.05;
            controls.minDistance = 0.1;
            controls.maxDistance = 50;
            controls.target.set(0, 0, 5);

            const axesHelper = new THREE.AxesHelper(5);
            scene.add(axesHelper);
            const gridHelper = new THREE.GridHelper(10, 10, 0x444444, 0x222222);
            scene.add(gridHelper);

            animate();
        }

        // Initialize client-side gaussian splat viewer
        function initClientSplat() {
            if (clientInitialized) return;

            const container = document.getElementById('client-splat-container');
            clientScene = new THREE.Scene();
            clientScene.background = new THREE.Color(0x000000);

            clientCamera = new THREE.PerspectiveCamera(75, container.clientWidth / container.clientHeight, 0.1, 1000);
            clientCamera.position.set(0, 0, -1);

            clientRenderer = new THREE.WebGLRenderer({ antialias: true });
            clientRenderer.setSize(container.clientWidth, container.clientHeight);
            container.appendChild(clientRenderer.domElement);

            clientControls = new THREE.OrbitControls(clientCamera, clientRenderer.domElement);
            clientControls.enableDamping = true;
            clientControls.dampingFactor = 0.05;
            clientControls.minDistance = 0.1;
            clientControls.maxDistance = 50;
            clientControls.target.set(0, 0, 5);

            // Add grid for reference
            const gridHelper = new THREE.GridHelper(10, 10, 0x333333, 0x222222);
            clientScene.add(gridHelper);

            clientInitialized = true;
            animateClientSplat();
        }

        function animateClientSplat() {
            if (viewMode !== 'splat') return;
            requestAnimationFrame(animateClientSplat);
            clientControls.update();
            clientRenderer.render(clientScene, clientCamera);

            // Update FPS counter
            clientFrameCount++;
            const now = Date.now();
            if (now - clientLastFPSTime >= 1000) {
                clientFPS = clientFrameCount;
                clientFrameCount = 0;
                clientLastFPSTime = now;
            }
        }

        // Fetch and render gaussian splats on client side
        function updateClientSplat() {
            if (viewMode !== 'splat') return;

            fetch('/splat_data')
                .then(response => response.json())
                .then(data => {
                    if (data.error) {
                        console.error(data.error);
                        return;
                    }

                    // Remove old splats
                    if (clientSplats) {
                        clientScene.remove(clientSplats);
                        clientSplats.geometry.dispose();
                        clientSplats.material.dispose();
                    }

                    const numPoints = data.positions.length;

                    // Create geometry with gaussian splat rendering (billboard quads)
                    const geometry = new THREE.BufferGeometry();
                    const positions = new Float32Array(data.positions.flat());
                    const colors = new Float32Array(data.colors.flat().map(c => c / 255.0));
                    const scales = new Float32Array(data.scales.flat());

                    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
                    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

                    // Use point cloud with fixed pixel size
                    const material = new THREE.PointsMaterial({
                        size: .00001,
                        vertexColors: true,
                        sizeAttenuation: false
                    });

                    clientSplats = new THREE.Points(geometry, material);
                    clientScene.add(clientSplats);

                    // Center the splats
                    geometry.computeBoundingBox();
                    const center = new THREE.Vector3();
                    geometry.boundingBox.getCenter(center);
                    clientSplats.position.sub(center);

                    // Update stats
                    document.getElementById('client-stats').textContent =
                        `Points: ${numPoints.toLocaleString()} | FPS: ${clientFPS}`;
                })
                .catch(error => console.error('Error fetching splat data:', error));
        }

        // Load server-side GIANT model
        async function loadServerGS() {
            if (gsModelLoaded || gsLoading) return gsModelLoaded;
            gsLoading = true;

            document.getElementById('server-loading').textContent = 'Loading GIANT model...';
            document.getElementById('server-stats').textContent = 'Model: Loading...';

            try {
                const response = await fetch('/load_gs_model');
                const data = await response.json();
                if (data.status === 'ok') {
                    gsModelLoaded = true;
                    document.getElementById('server-loading').style.display = 'none';
                    document.getElementById('gs-image').style.display = 'block';
                    document.getElementById('server-stats').textContent = 'Model: Loaded | Drag to rotate, scroll to zoom';
                    console.log('GS model loaded successfully');
                    // Pre-fetch base camera so it's ready for interactive controls
                    try {
                        const camResponse = await fetch('/gs_camera');
                        const camData = await camResponse.json();
                        if (!camData.error) {
                            gsBaseCamera = camData.camera;
                            console.log('Base camera pre-loaded successfully');
                        }
                    } catch (e) {
                        console.warn('Could not pre-load base camera:', e);
                    }
                    // Initialize mouse handlers for interactive control
                    initGSOverlay();
                    // Start fetching frames
                    updateServerGS();
                    window.serverGSInterval = setInterval(updateServerGS, 2000);
                } else {
                    document.getElementById('server-loading').textContent = 'Failed: ' + data.message;
                    document.getElementById('server-stats').textContent = 'Model: Failed to load';
                }
            } catch (error) {
                console.error('Error loading GS model:', error);
                document.getElementById('server-loading').textContent = 'Error loading model';
            }

            gsLoading = false;
            return gsModelLoaded;
        }

        // Update server-side GS frame
        function updateServerGS() {
            if ((viewMode !== 'gs' && viewMode !== 'splat') || !gsModelLoaded) return;

            const gsImage = document.getElementById('gs-image');
            if (gsImage) {
                // Build URL with parameters
                let url = '/gs_frame?t=' + new Date().getTime();

                // If interactive mode, send tx/ty/tz offsets directly (new simplified API)
                // Server applies transformation like wander mode does
                if (gsInteractiveMode) {
                    // Send offsets - server handles the matrix math
                    const tx = gsCameraTransX;
                    const ty = gsCameraTransY;
                    const tz = (gsCameraZoom - 1.0) * 0.5;  // Convert zoom to Z translation
                    url += '&tx=' + tx.toFixed(6) + '&ty=' + ty.toFixed(6) + '&tz=' + tz.toFixed(6);
                    console.log('updateServerGS: sending offsets tx=' + tx.toFixed(4) + ', ty=' + ty.toFixed(4) + ', tz=' + tz.toFixed(4));
                } else {
                    url += '&trj_mode=' + currentTrjMode;
                }

                fetch(url)
                    .then(response => {
                        if (!response.ok) {
                            throw new Error('GS frame request failed: ' + response.status);
                        }
                        return response.blob();
                    })
                    .then(blob => {
                        const blobUrl = URL.createObjectURL(blob);
                        // Revoke old URL to prevent memory leak
                        if (gsImage.dataset.blobUrl) {
                            URL.revokeObjectURL(gsImage.dataset.blobUrl);
                        }
                        gsImage.dataset.blobUrl = blobUrl;
                        gsImage.src = blobUrl;
                        gsImage.style.display = 'block';

                        // Update stats with camera info when in interactive mode
                        if (gsInteractiveMode) {
                            document.getElementById('server-stats').textContent =
                                `Custom View | X: ${gsCameraTransX.toFixed(3)} | Y: ${gsCameraTransY.toFixed(3)} | Zoom: ${gsCameraZoom.toFixed(2)}`;
                        }
                    })
                    .catch(error => {
                        console.error('Error fetching GS frame:', error);
                        document.getElementById('server-stats').textContent =
                            `Model: Loaded | Error: ${error.message}`;
                    });
            }

            // Fetch status for timing info (only in non-interactive mode)
            if (!gsInteractiveMode) {
                fetch('/gs_status')
                    .then(response => response.json())
                    .then(data => {
                        if (data.last_inference_ms > 0) {
                            document.getElementById('server-stats').textContent =
                                `Model: Loaded | Inference: ${data.last_inference_ms.toFixed(0)}ms`;
                        }
                    })
                    .catch(() => {});
            }
        }

        // Sync cameras between client-side viewer and point cloud viewer
        function syncCameras() {
            if (clientCamera && camera) {
                clientCamera.position.copy(camera.position);
                clientCamera.rotation.copy(camera.rotation);
                clientControls.target.copy(controls.target);
                clientControls.update();
            }
        }

        // Reset splat view
        function resetSplatView() {
            if (clientCamera && clientControls) {
                clientCamera.position.set(0, 0, -1);
                clientControls.target.set(0, 0, 5);
                clientControls.update();
            }
        }

        function setView(viewType) {
            if (!camera || !controls) return;
            switch(viewType) {
                case 'front':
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

                    if (points) {
                        scene.remove(points);
                    }

                    const geometry = new THREE.BufferGeometry();
                    const positions = new Float32Array(data.positions.flat());
                    const colors = new Float32Array(data.colors.flat().map(c => c / 255.0));

                    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
                    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

                    const material = new THREE.PointsMaterial({
                        size: 0.001,
                        sizeAttenuation: true,
                        vertexColors: true
                    });

                    points = new THREE.Points(geometry, material);
                    scene.add(points);

                    geometry.computeBoundingBox();
                    const center = new THREE.Vector3();
                    geometry.boundingBox.getCenter(center);
                    points.position.sub(center);
                })
                .catch(error => console.error('Error fetching point cloud:', error));
        }

        function toggleView(targetMode) {
            const streamContainer = document.getElementById('stream-container');
            const pointcloudContainer = document.getElementById('pointcloud-container');
            const gsContainer = document.getElementById('gs-container');
            const clientGsContainer = document.getElementById('client-gs-container');
            const interactiveGsContainer = document.getElementById('interactive-gs-container');
            const serverInteractiveContainer = document.getElementById('server-interactive-container');
            const serverInteractiveControls = document.getElementById('server-interactive-controls');
            const toggleButton = document.getElementById('toggle-view');
            const toggleSplatButton = document.getElementById('toggle-splat');
            const viewLabel = document.getElementById('view-mode-label');
            const controls3D = document.getElementById('3d-controls');
            const gsControls = document.getElementById('gs-controls');
            const interactiveControls = document.getElementById('interactive-controls');

            // Clear all intervals
            if (window.pointCloudInterval) {
                clearInterval(window.pointCloudInterval);
                window.pointCloudInterval = null;
            }
            if (window.clientSplatInterval) {
                clearInterval(window.clientSplatInterval);
                window.clientSplatInterval = null;
            }
            if (window.serverGSInterval) {
                clearInterval(window.serverGSInterval);
                window.serverGSInterval = null;
            }
            // Stop live updates for interactive viewer
            stopLiveUpdates();
            // Deactivate server interactive mode
            serverInteractiveActive = false;

            // Hide all containers
            streamContainer.style.display = 'none';
            pointcloudContainer.style.display = 'none';
            gsContainer.style.display = 'none';
            clientGsContainer.style.display = 'none';
            interactiveGsContainer.style.display = 'none';
            serverInteractiveContainer.style.display = 'none';
            controls3D.style.display = 'none';
            gsControls.style.display = 'none';
            document.getElementById('gs-camera-controls').style.display = 'none';
            interactiveControls.style.display = 'none';
            serverInteractiveControls.style.display = 'none';

            // Reset button states
            toggleButton.classList.remove('active');
            toggleSplatButton.classList.remove('active');

            // If clicking the same mode, go back to 2D
            if (viewMode === targetMode) {
                targetMode = '2d';
            }

            viewMode = targetMode;

            if (viewMode === '3d') {
                // Point Cloud mode
                pointcloudContainer.style.display = 'block';
                controls3D.style.display = 'block';
                toggleButton.classList.add('active');
                toggleButton.textContent = '🔄 Back to 2D';
                toggleSplatButton.textContent = '✨ 3DGS View';
                viewLabel.textContent = '3D Point Cloud View';

                if (!renderer) {
                    init3D();
                }
                updatePointCloud();
                window.pointCloudInterval = setInterval(updatePointCloud, 500);

            } else if (viewMode === 'gs') {
                // Server-side 3DGS mode (default)
                gsContainer.style.display = 'block';
                gsControls.style.display = 'block';
                document.getElementById('gs-camera-controls').style.display = 'block';
                toggleSplatButton.classList.add('active');
                toggleButton.textContent = '🔄 Switch to 3D';
                toggleSplatButton.textContent = '✨ Back to 2D';
                viewLabel.textContent = '3DGS View (DA3NESTED-GIANT-LARGE)';
                gsSource = 'server';
                document.getElementById('toggle-gs-source').textContent = '🔄 Show Client-Side';

                // Auto-load GIANT model and start updates
                loadServerGS().then(() => {
                    updateServerGS();
                    window.serverGSInterval = setInterval(updateServerGS, 2000);
                });

            } else if (viewMode === 'client-gs') {
                // Client-side 3DGS mode
                clientGsContainer.style.display = 'block';
                gsControls.style.display = 'block';
                toggleSplatButton.classList.add('active');
                toggleButton.textContent = '🔄 Switch to 3D';
                toggleSplatButton.textContent = '✨ Back to 2D';
                viewLabel.textContent = '3DGS View (Client-Side Procedural)';
                gsSource = 'client';
                document.getElementById('toggle-gs-source').textContent = '🔄 Show Server-Side';

                // Initialize client-side splat viewer
                initClientSplat();
                updateClientSplat();
                window.clientSplatInterval = setInterval(updateClientSplat, 500);
                animateClientSplat();

            } else if (viewMode === 'interactive') {
                // Interactive 3DGS mode with OrbitControls
                interactiveGsContainer.style.display = 'block';
                interactiveControls.style.display = 'block';
                toggleSplatButton.classList.add('active');
                toggleButton.textContent = '🔄 Switch to 3D';
                toggleSplatButton.textContent = '✨ Back to 2D';
                viewLabel.textContent = '3DGS Interactive View (GIANT Model)';

            } else if (viewMode === 'server-interactive') {
                // Server-side Interactive 3DGS mode
                serverInteractiveContainer.style.display = 'block';
                serverInteractiveControls.style.display = 'block';
                toggleSplatButton.classList.add('active');
                toggleButton.textContent = '🔄 Switch to 3D';
                toggleSplatButton.textContent = '✨ Back to 2D';
                viewLabel.textContent = '3DGS Server Interactive (High Quality)';
                serverInteractiveActive = true;

            } else {
                // 2D mode
                streamContainer.style.display = 'block';
                toggleButton.textContent = '🔄 Switch to 3D';
                toggleSplatButton.textContent = '✨ 3DGS View';
                viewLabel.textContent = 'Original Feed | Depth Map';
            }
        }

        // Toggle between server-side and client-side GS
        function toggleGSSource() {
            if (gsSource === 'server') {
                toggleView('client-gs');
            } else {
                toggleView('gs');
            }
        }

        // Set trajectory mode for server-side GS
        function setTrjMode(mode) {
            currentTrjMode = mode;
            console.log('Set trj_mode to:', mode);
            // Trigger immediate update with new mode
            if (gsModelLoaded) {
                updateServerGS();
            }
        }

        // === Interactive 3D Point Cloud Viewer ===
        let interactiveScene = null;
        let interactiveCamera = null;
        let interactiveRenderer = null;
        let interactiveControls = null;
        let gsplatLoading = false;
        let SPLAT_LIB = null; // Store reference to gsplat.js library
        let liveUpdateInterval = null; // Interval for live updates
        let isUpdatingLive = false; // Flag to prevent concurrent updates

        // Load gaussians from server using gsplat.js
        async function loadInteractiveGS() {
            // First ensure GS model is loaded
            if (!gsModelLoaded) {
                document.getElementById('interactive-stats').textContent = 'Loading GIANT model...';
                await loadServerGS();
            }

            if (!gsModelLoaded) {
                document.getElementById('interactive-stats').textContent = 'Failed to load model';
                return;
            }

            if (gsplatLoading) return;
            gsplatLoading = true;

            // Switch to interactive view mode
            toggleView('interactive');

            document.getElementById('interactive-stats').textContent = 'Loading gsplat.js library...';

            try {
                // Dynamically import gsplat.js and store reference
                if (!SPLAT_LIB) {
                    SPLAT_LIB = await import('https://cdn.jsdelivr.net/npm/gsplat@1.2.9/+esm');
                }
                const SPLAT = SPLAT_LIB;

                const container = document.getElementById('gsplat-container');
                container.innerHTML = '';

                // Clear previous renderer if exists
                if (interactiveRenderer && interactiveRenderer.canvas) {
                    interactiveRenderer.canvas.remove();
                }

                document.getElementById('interactive-stats').textContent = 'Creating gsplat viewer...';

                // Create gsplat.js components
                interactiveScene = new SPLAT.Scene();
                interactiveCamera = new SPLAT.Camera();
                interactiveRenderer = new SPLAT.WebGLRenderer();
                interactiveControls = new SPLAT.OrbitControls(interactiveCamera, interactiveRenderer.canvas);

                // Set canvas size
                const width = container.clientWidth || 1280;
                const height = container.clientHeight || 720;
                interactiveRenderer.setSize(width, height);
                container.appendChild(interactiveRenderer.canvas);

                document.getElementById('interactive-stats').textContent = 'Fetching gaussian splats from server...';

                // Load the splat from our endpoint
                const url = window.location.origin + '/gs_splat';
                await SPLAT.Loader.LoadAsync(url, interactiveScene, (progress) => {
                    document.getElementById('interactive-stats').textContent =
                        `Loading splats: ${Math.round(progress * 100)}%`;
                });

                const splatCount = interactiveScene.children ? interactiveScene.children.length : 'unknown';

                // Set camera to match original camera perspective
                // In camera coordinates: camera at origin, looking down +Z axis
                // gsplat.js uses direct property assignment
                if (interactiveCamera.position) {
                    interactiveCamera.position.x = 0;
                    interactiveCamera.position.y = 0;
                    interactiveCamera.position.z = -5; // Position camera behind scene
                }
                if (interactiveCamera.rotation) {
                    interactiveCamera.rotation.x = 0;
                    interactiveCamera.rotation.y = 0;
                    interactiveCamera.rotation.z = 0;
                }

                document.getElementById('interactive-stats').textContent =
                    `Loaded ${splatCount} splats | Drag to rotate, scroll to zoom`;

                // Animation loop
                let frameCount = 0, lastTime = Date.now();
                const animate = () => {
                    if (viewMode !== 'interactive') return;
                    requestAnimationFrame(animate);
                    interactiveControls.update();
                    interactiveRenderer.render(interactiveScene, interactiveCamera);
                    frameCount++;
                    if (Date.now() - lastTime >= 1000) {
                        document.getElementById('interactive-stats').textContent =
                            `FPS: ${frameCount} | Drag to rotate, scroll to zoom`;
                        frameCount = 0;
                        lastTime = Date.now();
                    }
                };
                requestAnimationFrame(animate);

                // Start live updates (update every second)
                startLiveUpdates();

            } catch (error) {
                console.error('Interactive view error:', error);
                document.getElementById('interactive-stats').textContent = 'Error: ' + error.message;
            } finally {
                gsplatLoading = false;
            }
        }

        // Start live updates of splats
        function startLiveUpdates() {
            // Stop any existing interval
            stopLiveUpdates();

            // Update every 1000ms (1 second)
            liveUpdateInterval = setInterval(async () => {
                await updateSplatLive();
            }, 1000);
        }

        // Stop live updates
        function stopLiveUpdates() {
            if (liveUpdateInterval) {
                clearInterval(liveUpdateInterval);
                liveUpdateInterval = null;
            }
        }

        // Update splat data from server
        async function updateSplatLive() {
            if (!SPLAT_LIB || !interactiveScene || viewMode !== 'interactive' || isUpdatingLive) {
                return;
            }

            isUpdatingLive = true;
            try {
                // Remove all existing splat objects from scene
                if (interactiveScene.children && Array.isArray(interactiveScene.children)) {
                    while (interactiveScene.children.length > 0) {
                        interactiveScene.children.pop();
                    }
                }

                // Load new splat data with a cache-busting timestamp
                const url = window.location.origin + '/gs_splat?t=' + Date.now();
                await SPLAT_LIB.Loader.LoadAsync(url, interactiveScene);

            } catch (error) {
                console.error('Live update error:', error);
            } finally {
                isUpdatingLive = false;
            }
        }

        // Reset interactive view camera
        function resetInteractiveView() {
            if (interactiveControls && interactiveControls.reset) {
                // Reset controls to default view
                interactiveControls.reset();
            }
        }

        // Refresh gaussians from server
        async function refreshGaussians() {
            document.getElementById('interactive-stats').textContent = 'Refreshing...';
            gsplatLoading = false;
            await loadInteractiveGS();
        }

        // Handle window resize
        window.addEventListener('resize', () => {
            if (renderer && viewMode === '3d') {
                const container = document.getElementById('pointcloud-container');
                camera.aspect = container.clientWidth / container.clientHeight;
                camera.updateProjectionMatrix();
                renderer.setSize(container.clientWidth, container.clientHeight);
            }
            if (clientRenderer && viewMode === 'splat') {
                const container = document.getElementById('client-splat-container');
                clientCamera.aspect = container.clientWidth / container.clientHeight;
                clientCamera.updateProjectionMatrix();
                clientRenderer.setSize(container.clientWidth, container.clientHeight);
            }
            // GaussianSplats3D handles its own resize automatically
        });

        // Initialize GS overlay handlers on page load
        initGSOverlay();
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

@app.route('/splat_data')
def splat_data():
    """Return gaussian splat data as JSON for client-side rendering"""
    from flask import request
    downsample = int(request.args.get('downsample', 4))  # Default: 4 for faster updates
    splat_json = processor.generate_splat_json(downsample=downsample)
    if splat_json is not None:
        return jsonify(splat_json)
    return jsonify({'error': 'No splat data available'}), 404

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

@app.route('/load_gs_model')
def load_gs_model():
    """Load the DA3NESTED-GIANT-LARGE model for true GS rendering"""
    success = processor.load_gs_model()
    if success:
        return jsonify({'status': 'ok', 'message': 'GS model loaded'})
    return jsonify({'status': 'error', 'message': 'Failed to load GS model'}), 500

@app.route('/gs_frame')
def gs_frame():
    """Render a single GS frame using the GIANT model

    Query params:
        tx: X translation offset (float, default 0)
        ty: Y translation offset (float, default 0)
        tz: Z translation offset (float, default 0) - positive = zoom out
        trj_mode: 'wander' or 'dolly_zoom' (default: wander) - only used if no tx/ty/tz
    """
    from flask import request
    if not processor.gs_model_loaded:
        return jsonify({'error': 'GS model not loaded. Call /load_gs_model first'}), 400

    # Check if pipeline has produced a prediction yet
    if processor.latest_prediction is None:
        return jsonify({'error': 'Pipeline warming up, please wait...'}), 503

    # Check for tx/ty/tz offset parameters (new simplified API)
    tx = request.args.get('tx', None, type=float)
    ty = request.args.get('ty', None, type=float)
    tz = request.args.get('tz', None, type=float)

    # If any offset is specified, use the new offset-based rendering
    if tx is not None or ty is not None or tz is not None:
        tx = tx if tx is not None else 0.0
        ty = ty if ty is not None else 0.0
        tz = tz if tz is not None else 0.0
        gs_image = processor.render_gs_with_offset(tx=tx, ty=ty, tz=tz)
        if gs_image is not None:
            frame_bgr = cv2.cvtColor(gs_image, cv2.COLOR_RGB2BGR)
            _, jpeg = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return Response(jpeg.tobytes(), mimetype='image/jpeg')
        return jsonify({'error': 'GS render with offset failed'}), 500

    # Get trj_mode parameter (default: wander) - fallback for no offsets
    trj_mode = request.args.get('trj_mode', 'wander')
    if trj_mode not in ['wander', 'dolly_zoom']:
        trj_mode = 'wander'

    # Trigger GS rendering with trajectory mode
    gs_image = processor.render_gs_frame(trj_mode=trj_mode)
    if gs_image is not None:
        # Convert to JPEG
        frame_bgr = cv2.cvtColor(gs_image, cv2.COLOR_RGB2BGR)
        _, jpeg = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return Response(jpeg.tobytes(), mimetype='image/jpeg')
    return jsonify({'error': 'GS render failed'}), 500

@app.route('/gs_render', methods=['POST'])
def gs_render():
    """Render GS frame with custom camera matrix (server-side rendering)

    POST body should be JSON with 'camera' key containing 4x4 matrix as flat array (row-major)
    Example: {"camera": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]}

    Returns JPEG image rendered from that camera viewpoint.
    """
    from flask import request
    if not processor.gs_model_loaded:
        return jsonify({'error': 'GS model not loaded'}), 400

    if processor.latest_prediction is None:
        return jsonify({'error': 'Pipeline warming up'}), 503

    try:
        data = request.get_json()
        if not data or 'camera' not in data:
            return jsonify({'error': 'Missing camera matrix in request body'}), 400

        camera_flat = data['camera']
        if len(camera_flat) != 16:
            return jsonify({'error': 'Camera matrix must be 16 values (4x4)'}), 400

        # Convert to 4x4 numpy array (row-major)
        camera_matrix = np.array(camera_flat, dtype=np.float32).reshape(4, 4)

        # Render with custom camera
        gs_image = processor.render_gs_custom_camera(camera_matrix)
        if gs_image is not None:
            frame_bgr = cv2.cvtColor(gs_image, cv2.COLOR_RGB2BGR)
            _, jpeg = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return Response(jpeg.tobytes(), mimetype='image/jpeg')

        return jsonify({'error': 'Render failed'}), 500

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/gs_camera')
def gs_camera():
    """Get the base camera matrix from current prediction

    Returns JSON with 'camera' key containing 4x4 matrix as flat array (row-major)
    """
    if not processor.gs_model_loaded:
        return jsonify({'error': 'GS model not loaded'}), 400

    camera = processor.get_base_camera()
    return jsonify({
        'camera': camera.flatten().tolist()
    })

@app.route('/gs_status')
def gs_status():
    """Return GS model status"""
    return jsonify({
        'model_loaded': processor.gs_model_loaded,
        'last_inference_ms': processor.gs_inference_time
    })

@app.route('/gs_set_camera', methods=['POST'])
def gs_set_camera():
    """Set the current camera offsets for all GS rendering.

    POST body should be JSON with tx, ty, tz fields.
    Example: {"tx": 0.1, "ty": -0.05, "tz": 0.2}

    These offsets are applied to all GS rendering including model inference.
    """
    from flask import request
    try:
        data = request.get_json()
        tx = float(data.get('tx', 0.0))
        ty = float(data.get('ty', 0.0))
        tz = float(data.get('tz', 0.0))
        processor.set_camera_offsets(tx, ty, tz)
        return jsonify({'success': True, 'tx': tx, 'ty': ty, 'tz': tz})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/gs_get_camera')
def gs_get_camera():
    """Get the current camera offsets."""
    tx, ty, tz = processor.get_camera_offsets()
    return jsonify({'tx': tx, 'ty': ty, 'tz': tz})

@app.route('/gs_splat')
def gs_splat():
    """Export gaussians in .splat format for client-side WebGL rendering

    Uses cached data from the background pipeline for instant response.
    Falls back to synchronous export if no cached data available.
    """
    if not processor.gs_model_loaded:
        return jsonify({'error': 'GS model not loaded'}), 400

    # First try to get cached data from the pipeline (instant response)
    with processor.latest_splat_lock:
        cached_data = processor.latest_splat_data

    if cached_data is not None:
        return Response(cached_data, mimetype='application/octet-stream',
                       headers={'Content-Disposition': 'attachment; filename=scene.splat'})

    # Fallback to synchronous export if pipeline hasn't produced data yet
    splat_data = processor.export_gaussians_splat()
    if splat_data is not None:
        return Response(splat_data, mimetype='application/octet-stream',
                       headers={'Content-Disposition': 'attachment; filename=scene.splat'})
    return jsonify({'error': 'Failed to export gaussians'}), 500

@app.route('/gs_json')
def gs_json():
    """Export gaussians as JSON for Three.js point cloud rendering"""
    if not processor.gs_model_loaded:
        return jsonify({'error': 'GS model not loaded'}), 400

    json_data = processor.export_gaussians_json()
    if json_data is not None:
        return jsonify(json_data)
    return jsonify({'error': 'Failed to export gaussians'}), 500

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
