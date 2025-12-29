"""
Real-time hand gesture recognition from webcam video using MediaPipe Tasks API.

This script captures video from your webcam, detects hands using MediaPipe Tasks,
and performs gesture recognition on the detected hand region.
"""

import argparse
import json
import cv2
import numpy as np
from pathlib import Path
from tensorflow.keras.models import load_model
from collections import deque
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class RealTimeGestureRecognizer:
    """Real-time gesture recognition from webcam with MediaPipe Hand Landmarker Task."""
    
    def __init__(self, model_path, landmark_model_path='hand_landmarker.task', 
                 img_size=(224, 224), smoothing_window=5):
        """
        Initialize the recognizer.
        """
        self.img_size = img_size
        self.smoothing_window = smoothing_window
        
        # Load gesture model
        print(f"📥 Loading gesture model from {model_path}...")
        self.model = load_model(model_path)
        print("✅ Gesture model loaded!")
        
        # Load class mapping
        with open('data/class_mapping.json', 'r') as f:
            class_mapping = json.load(f)
        self.class_names = sorted(class_mapping.keys())
        
        # Prediction smoothing buffer
        self.prediction_buffer = deque(maxlen=smoothing_window)
        
        # FPS calculation
        self.fps_buffer = deque(maxlen=30)
        self.last_time = time.time()
        
        # Initialize MediaPipe Hand Landmarker
        print(f"📥 Initializing MediaPipe Hand Landmarker from {landmark_model_path}...")
        base_options = python.BaseOptions(model_asset_path=landmark_model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            running_mode=vision.RunningMode.IMAGE
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        print("✅ MediaPipe Task initialized!")
    
    def preprocess_frame(self, frame):
        """Preprocess frame for gesture prediction."""
        resized = cv2.resize(frame, self.img_size)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normalized = rgb.astype('float32') / 255.0
        batched = np.expand_dims(normalized, axis=0)
        return batched
    
    def get_hand_bbox(self, frame, detection_result):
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
    
    def get_smoothed_prediction(self, predictions):
        self.prediction_buffer.append(predictions)
        return np.mean(self.prediction_buffer, axis=0)
    
    def draw_ui(self, frame, predictions, bbox, fps):
        height, width = frame.shape[:2]
        top_idx = np.argmax(predictions[0])
        gesture = self.class_names[top_idx]
        confidence = predictions[0][top_idx] * 100
        
        # Draw bounding box
        if bbox:
            x_min, y_min, x_max, y_max = bbox
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            
            # Label
            label = f"{gesture} ({confidence:.1f}%)"
            (l_w, l_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x_min, y_min - 30), (x_min + l_w + 10, y_min), (0, 255, 0), -1)
            cv2.putText(frame, label, (x_min + 5, y_min - 8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        # Stats Panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (250, 150), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        
        cv2.putText(frame, "Top Predictions:", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        top_indices = np.argsort(predictions[0])[-3:][::-1]
        y_off = 40
        for i, idx in enumerate(top_indices):
            name = self.class_names[idx]
            conf = predictions[0][idx] * 100
            color = (0, 255, 0) if i == 0 else (200, 200, 200)
            
            cv2.putText(frame, f"{name}: {conf:.1f}%", (20, y_off + 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
            bar_w = int(conf * 1.5)
            cv2.rectangle(frame, (20, y_off + 30), (20 + bar_w, y_off + 35), color, -1)
            y_off += 35
            
        cv2.putText(frame, f"FPS: {fps:.1f}", (width - 120, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        return frame
    
    def calculate_fps(self):
        curr = time.time()
        fps = 1.0 / (curr - self.last_time)
        self.last_time = curr
        self.fps_buffer.append(fps)
        return np.mean(self.fps_buffer)
    
    def run(self, camera_id=0, mirror=True):
        print("\n" + "=" * 60)
        print("Real-Time Hand Gesture Recognition (Tasks API)")
        print("=" * 60)
        print(f"Camera ID: {camera_id}")
        print("\nPress 'q' to quit")
        print("=" * 60 + "\n")
        
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print("❌ Error: Could not open camera")
            return
            
        try:
            while True:
                ret, frame = cap.read()
                if not ret: break
                if mirror: frame = cv2.flip(frame, 1)
                
                # Detect hands using Tasks API
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                detection_result = self.landmarker.detect(mp_image)
                
                bbox = self.get_hand_bbox(frame, detection_result)
                
                # Predict gesture
                processed = self.preprocess_frame(frame)
                raw_preds = self.model.predict(processed, verbose=0)
                preds = self.get_smoothed_prediction(raw_preds)
                
                fps = self.calculate_fps()
                display_frame = self.draw_ui(frame, preds, bbox, fps)
                
                cv2.imshow('Hand Gesture Recognition', display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("✅ Camera released")

def main():
    parser = argparse.ArgumentParser(description='Real-time hand gesture recognition')
    parser.add_argument('--model', type=str, default='baseline', help='Model type to use')
    parser.add_argument('--checkpoint', type=str, default='best', help='Which checkpoint to use')
    parser.add_argument('--camera', type=int, default=0, help='Camera device ID')
    parser.add_argument('--no-mirror', action='store_true', help='Disable mirroring')
    parser.add_argument('--smoothing', type=int, default=5, help='Smoothing frames')
    
    args = parser.parse_args()
    
    model_name = f'{args.model}_model_{args.checkpoint}.keras'
    model_path = Path('models') / model_name
    
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        return
    
    recognizer = RealTimeGestureRecognizer(
        model_path=model_path,
        smoothing_window=args.smoothing
    )
    recognizer.run(camera_id=args.camera, mirror=not args.no_mirror)

if __name__ == "__main__":
    main()


