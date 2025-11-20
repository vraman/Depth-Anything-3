#!/usr/bin/env python3
"""
RTSP Feed Depth Estimation using Depth-Anything-3
Optimized for MacBook with MPS (Apple Silicon)
"""

import cv2
import torch
import numpy as np
import argparse
from datetime import datetime
import time
from pathlib import Path

# Import Depth-Anything-3
from depth_anything_3.api import DepthAnything3


class RTSPDepthProcessor:
    def __init__(self, rtsp_url, model_name="depth-anything/DA3-BASE", output_dir="output"):
        """
        Initialize RTSP Depth Processor
        
        Args:
            rtsp_url: RTSP stream URL (e.g., rtsp://192.168.1.100:554/stream)
            model_name: Model to use. Options:
                - "depth-anything/DA3-SMALL" (smallest, fastest)
                - "depth-anything/DA3-BASE" (balanced)
                - "depth-anything/DA3-LARGE" (best quality, slower)
                - "depth-anything/DA3-GIANT" (best, requires more VRAM)
            output_dir: Directory to save outputs
        """
        self.rtsp_url = rtsp_url
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup device - MPS for Apple Silicon
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("✅ Using Apple MPS (Metal Performance Shaders)")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("✅ Using CUDA")
        else:
            self.device = torch.device("cpu")
            print("⚠️  Using CPU (will be slower)")
        
        # Load model
        print(f"🔄 Loading model: {model_name}...")
        self.model = DepthAnything3.from_pretrained(model_name)
        self.model = self.model.to(device=self.device)
        print("✅ Model loaded successfully")
        
        # Stats tracking
        self.frame_count = 0
        self.fps = 0
        self.last_time = time.time()
        
    def connect_rtsp(self):
        """Connect to RTSP stream"""
        print(f"🔄 Connecting to RTSP: {self.rtsp_url}")
        self.cap = cv2.VideoCapture(self.rtsp_url)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"❌ Failed to open RTSP stream: {self.rtsp_url}")
        
        # Get stream properties
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"✅ Connected! Stream resolution: {self.width}x{self.height}")
        
    def process_frame(self, frame):
        """Process a single frame through depth estimation"""
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Run inference
        with torch.no_grad():
            prediction = self.model.inference([frame_rgb])
        
        # Get depth map
        depth = prediction.depth[0]  # [H, W]
        
        # Normalize depth for visualization (0-255)
        depth_normalized = ((depth - depth.min()) / (depth.max() - depth.min()) * 255).astype(np.uint8)
        
        # Apply colormap for better visualization
        depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_INFERNO)
        
        return depth, depth_colored, prediction
    
    def update_fps(self):
        """Update FPS counter"""
        self.frame_count += 1
        current_time = time.time()
        elapsed = current_time - self.last_time
        
        if elapsed > 1.0:  # Update every second
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.last_time = current_time
    
    def run(self, show_display=True, save_video=False, save_frames=False, 
            skip_frames=0, max_frames=None):
        """
        Run depth estimation on RTSP stream
        
        Args:
            show_display: Show live visualization window
            save_video: Save output as video file
            save_frames: Save individual frames
            skip_frames: Process every Nth frame (0 = process all)
            max_frames: Stop after N frames (None = run indefinitely)
        """
        self.connect_rtsp()
        
        # Setup video writer if needed
        video_writer = None
        if save_video:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            video_path = self.output_dir / f"depth_output_{timestamp}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            # Combined width for side-by-side display
            video_writer = cv2.VideoWriter(
                str(video_path), fourcc, 15, (self.width * 2, self.height)
            )
            print(f"💾 Saving video to: {video_path}")
        
        frame_num = 0
        processed_frames = 0
        
        try:
            print("🎬 Processing stream... Press 'q' to quit")
            
            while True:
                ret, frame = self.cap.read()
                
                if not ret:
                    print("⚠️  Failed to read frame, attempting to reconnect...")
                    self.cap.release()
                    time.sleep(2)
                    self.connect_rtsp()
                    continue
                
                frame_num += 1
                
                # Skip frames if requested
                if skip_frames > 0 and frame_num % (skip_frames + 1) != 0:
                    continue
                
                # Process frame
                depth, depth_colored, prediction = self.process_frame(frame)
                processed_frames += 1
                
                # Update FPS
                self.update_fps()
                
                # Create side-by-side visualization
                combined = np.hstack([frame, depth_colored])
                
                # Add text overlay
                cv2.putText(combined, f"FPS: {self.fps:.1f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(combined, f"Frame: {processed_frames}", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Save frame if requested
                if save_frames and processed_frames % 30 == 0:  # Save every 30th processed frame
                    frame_path = self.output_dir / f"frame_{processed_frames:06d}.png"
                    cv2.imwrite(str(frame_path), combined)
                
                # Write to video
                if video_writer:
                    video_writer.write(combined)
                
                # Display
                if show_display:
                    cv2.imshow('RTSP Depth Estimation (Original | Depth)', combined)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("🛑 Quit requested")
                        break
                    elif key == ord('s'):  # Save current frame
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        save_path = self.output_dir / f"snapshot_{timestamp}.png"
                        cv2.imwrite(str(save_path), combined)
                        print(f"📸 Saved snapshot: {save_path}")
                
                # Check max frames
                if max_frames and processed_frames >= max_frames:
                    print(f"✅ Reached max frames: {max_frames}")
                    break
                    
        except KeyboardInterrupt:
            print("\n⚠️  Interrupted by user")
        finally:
            self.cap.release()
            if video_writer:
                video_writer.release()
            cv2.destroyAllWindows()
            print(f"✅ Processed {processed_frames} frames")


def main():
    parser = argparse.ArgumentParser(description="Process RTSP feed with Depth-Anything-3")
    parser.add_argument("rtsp_url", help="RTSP stream URL (e.g., rtsp://192.168.1.100:554/stream)")
    parser.add_argument("--model", default="depth-anything/DA3-BASE",
                       choices=["depth-anything/DA3-SMALL", "depth-anything/DA3-BASE", 
                               "depth-anything/DA3-LARGE", "depth-anything/DA3-GIANT"],
                       help="Model to use (default: DA3-BASE)")
    parser.add_argument("--output-dir", default="output", help="Output directory")
    parser.add_argument("--no-display", action="store_true", help="Don't show display window")
    parser.add_argument("--save-video", action="store_true", help="Save output video")
    parser.add_argument("--save-frames", action="store_true", help="Save individual frames")
    parser.add_argument("--skip-frames", type=int, default=0, 
                       help="Process every Nth frame (0=all, 1=every other, etc)")
    parser.add_argument("--max-frames", type=int, help="Maximum frames to process")
    
    args = parser.parse_args()
    
    processor = RTSPDepthProcessor(
        rtsp_url=args.rtsp_url,
        model_name=args.model,
        output_dir=args.output_dir
    )
    
    processor.run(
        show_display=not args.no_display,
        save_video=args.save_video,
        save_frames=args.save_frames,
        skip_frames=args.skip_frames,
        max_frames=args.max_frames
    )


if __name__ == "__main__":
    main()
