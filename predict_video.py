"""
Hand gesture recognition from uploaded video file using MediaPipe Tasks API.
"""

import argparse
import json
import cv2
import numpy as np
from pathlib import Path
from tensorflow.keras.models import load_model
from collections import deque
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


def get_hand_bbox(frame, detection_result):
    """Get bounding box from HandLandmarker result."""
    if not detection_result.hand_landmarks:
        return None
        
    h, w, c = frame.shape
    x_min, y_min = w, h
    x_max, y_max = 0, 0
    
    # Get first hand
    landmarks = detection_result.hand_landmarks[0]
    
    for lm in landmarks:
        x, y = int(lm.x * w), int(lm.y * h)
        x_min = min(x_min, x)
        y_min = min(y_min, y)
        x_max = max(x_max, x)
        y_max = max(y_max, y)
        
    # Add padding
    padding = 40
    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(w, x_max + padding)
    y_max = min(h, y_max + padding)
    
    return (x_min, y_min, x_max, y_max)


def process_video_file(model_path, video_path, output_path='output_video.mp4', 
                       landmark_model_path='hand_landmarker.task',
                       img_size=(224, 224), smoothing_window=5):
    """
    Process a video file and add gesture predictions with hand detection (Tasks API).
    """
    print(f"\n📥 Loading gesture model from {model_path}...")
    model = load_model(model_path)
    
    # Load class mapping
    with open('data/class_mapping.json', 'r') as f:
        class_mapping = json.load(f)
    class_names = sorted(class_mapping.keys())
    
    # Initialize MediaPipe Tasks
    print(f"📥 Initializing MediaPipe Hand Landmarker from {landmark_model_path}...")
    base_options = python.BaseOptions(model_asset_path=landmark_model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        running_mode=vision.RunningMode.IMAGE
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    
    # Open video
    print(f"📹 Opening video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"❌ Error: Could not open video file: {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video properties: {width}x{height} @ {fps} FPS, {total_frames} frames")
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Prediction buffer for smoothing
    prediction_buffer = deque(maxlen=smoothing_window)
    
    print(f"\n🎬 Processing video...")
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Detect hands using Tasks API
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        detection_result = landmarker.detect(mp_image)
        
        # Predict gesture
        resized = cv2.resize(frame, img_size)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normalized = rgb.astype('float32') / 255.0
        batched = np.expand_dims(normalized, axis=0)
        
        raw_preds = model.predict(batched, verbose=0)
        prediction_buffer.append(raw_preds)
        smoothed = np.mean(prediction_buffer, axis=0)
        
        # Get top prediction details
        top_idx = np.argmax(smoothed[0])
        gesture = class_names[top_idx]
        confidence = smoothed[0][top_idx] * 100
        
        # Draw bounding box
        bbox = get_hand_bbox(frame, detection_result)
        if bbox:
            x_min, y_min, x_max, y_max = bbox
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            
            # Label
            label = f"{gesture} ({confidence:.1f}%)"
            (l_w, l_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x_min, y_min - 30), (x_min + l_w + 10, y_min), (0, 255, 0), -1)
            cv2.putText(frame, label, (x_min + 5, y_min - 8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        # Draw Side Panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (250, 150), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        
        cv2.putText(frame, "Top Predictions:", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        top_indices = np.argsort(smoothed[0])[-3:][::-1]
        y_offset = 40
        for i, idx in enumerate(top_indices):
            g_name = class_names[idx]
            g_conf = smoothed[0][idx] * 100
            color = (0, 255, 0) if i == 0 else (200, 200, 200)
            
            cv2.putText(frame, f"{g_name}: {g_conf:.1f}%", (20, y_offset + 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
            bar_w = int(g_conf * 1.5)
            cv2.rectangle(frame, (20, y_offset + 30), (20 + bar_w, y_offset + 35), color, -1)
            y_offset += 35
            
        # Progress
        progress = (frame_count / total_frames) * 100
        cv2.putText(frame, f"Progress: {progress:.1f}%", (width - 200, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Write frame
        out.write(frame)
        
        if frame_count % 30 == 0:
            print(f"Processed {frame_count}/{total_frames} frames ({progress:.1f}%)")
    
    # Cleanup
    cap.release()
    out.release()
    
    print(f"\n✅ Video processing complete!")
    print(f"Output saved to: {output_path}")
    print(f"Total frames processed: {frame_count}")


def main():
    parser = argparse.ArgumentParser(description='Process video file with gesture recognition')
    parser.add_argument('--model', type=str, default='baseline', help='Model type')
    parser.add_argument('--checkpoint', type=str, default='best', help='Checkpoint to use')
    parser.add_argument('--video', type=str, required=True, help='Path to input video file')
    parser.add_argument('--output', type=str, default='output_video.mp4', help='Path to output video file')
    parser.add_argument('--smoothing', type=int, default=5, help='Smoothing window size')
    
    args = parser.parse_args()
    
    model_name = f'{args.model}_model_{args.checkpoint}.keras'
    model_path = Path('models') / model_name
    
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        return
    
    process_video_file(
        model_path=model_path,
        video_path=args.video,
        output_path=args.output,
        smoothing_window=args.smoothing
    )


if __name__ == "__main__":
    main()
