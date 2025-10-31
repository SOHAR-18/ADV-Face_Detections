import cv2
import numpy as np
from datetime import datetime
import json
import os
from collections import deque
import time

class AdvancedFaceDetectionSystem:
    def __init__(self):
        # Load multiple cascade classifiers for better detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        self.smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
        
        # Initialize tracking variables
        self.face_tracker = {}
        self.next_face_id = 0
        self.detection_history = []
        self.session_stats = {
            'start_time': datetime.now().isoformat(),
            'total_faces_detected': 0,
            'max_faces_at_once': 0,
            'emotion_estimates': {'smiling': 0, 'neutral': 0},
            'attention_time': 0
        }
        
        # Create directories for output
        os.makedirs('detections', exist_ok=True)
        os.makedirs('snapshots', exist_ok=True)
        os.makedirs('logs', exist_ok=True)
        
        # Feature flags
        self.features = {
            'face_tracking': True,
            'emotion_detection': True,
            'attention_monitoring': True,
            'snapshot_capture': True,
            'analytics': True,
            'privacy_blur': False
        }
        
        # FPS calculation
        self.fps_history = deque(maxlen=30)
        self.last_time = time.time()
        
    def detect_faces(self, frame):
        """Enhanced face detection with multiple features"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # Improve contrast
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        return faces, gray
    
    def detect_eyes(self, gray, face_roi):
        """Detect eyes within face region"""
        eyes = self.eye_cascade.detectMultiScale(
            face_roi,
            scaleFactor=1.1,
            minNeighbors=10,
            minSize=(15, 15)
        )
        return eyes
    
    def detect_smile(self, gray, face_roi):
        """Detect smile for emotion estimation"""
        smiles = self.smile_cascade.detectMultiScale(
            face_roi,
            scaleFactor=1.8,
            minNeighbors=20,
            minSize=(25, 25)
        )
        return len(smiles) > 0
    
    def calculate_face_center(self, x, y, w, h):
        """Calculate center point of face"""
        return (x + w // 2, y + h // 2)
    
    def track_face(self, center, face_id=None):
        """Simple face tracking based on proximity"""
        if face_id is None:
            # Find closest tracked face
            min_dist = float('inf')
            closest_id = None
            
            for fid, data in self.face_tracker.items():
                last_center = data['last_center']
                dist = np.sqrt((center[0] - last_center[0])**2 + (center[1] - last_center[1])**2)
                if dist < min_dist and dist < 100:  # Threshold for same face
                    min_dist = dist
                    closest_id = fid
            
            if closest_id is None:
                # New face
                face_id = self.next_face_id
                self.next_face_id += 1
                self.session_stats['total_faces_detected'] += 1
            else:
                face_id = closest_id
        
        # Update tracker
        self.face_tracker[face_id] = {
            'last_center': center,
            'last_seen': datetime.now(),
            'frames_present': self.face_tracker.get(face_id, {}).get('frames_present', 0) + 1
        }
        
        return face_id
    
    def clean_old_tracks(self):
        """Remove faces not seen recently"""
        current_time = datetime.now()
        to_remove = []
        
        for fid, data in self.face_tracker.items():
            time_diff = (current_time - data['last_seen']).total_seconds()
            if time_diff > 2:  # 2 seconds timeout
                to_remove.append(fid)
        
        for fid in to_remove:
            del self.face_tracker[fid]
    
    def draw_face_info(self, frame, x, y, w, h, face_id, has_smile, eyes_count):
        """Draw enhanced face information"""
        # Face rectangle with gradient effect
        color = (0, 255, 0) if has_smile else (255, 165, 0)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        
        # Corner markers for modern look
        corner_length = 20
        thickness = 3
        cv2.line(frame, (x, y), (x + corner_length, y), color, thickness)
        cv2.line(frame, (x, y), (x, y + corner_length), color, thickness)
        cv2.line(frame, (x+w, y), (x+w - corner_length, y), color, thickness)
        cv2.line(frame, (x+w, y), (x+w, y + corner_length), color, thickness)
        cv2.line(frame, (x, y+h), (x + corner_length, y+h), color, thickness)
        cv2.line(frame, (x, y+h), (x, y+h - corner_length), color, thickness)
        cv2.line(frame, (x+w, y+h), (x+w - corner_length, y+h), color, thickness)
        cv2.line(frame, (x+w, y+h), (x+w, y+h - corner_length), color, thickness)
        
        # Info panel
        panel_height = 80
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y - panel_height), (x+w, y), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Text information
        y_offset = y - panel_height + 20
        cv2.putText(frame, f"ID: {face_id}", (x + 5, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        y_offset += 20
        emotion = "Smiling :)" if has_smile else "Neutral"
        cv2.putText(frame, f"State: {emotion}", (x + 5, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        y_offset += 20
        cv2.putText(frame, f"Eyes: {eyes_count}", (x + 5, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Center point
        center = self.calculate_face_center(x, y, w, h)
        cv2.circle(frame, center, 3, (0, 255, 255), -1)
    
    def calculate_fps(self):
        """Calculate current FPS"""
        current_time = time.time()
        fps = 1 / (current_time - self.last_time)
        self.last_time = current_time
        self.fps_history.append(fps)
        return np.mean(self.fps_history)
    
    def draw_dashboard(self, frame, num_faces, fps):
        """Draw information dashboard"""
        h, w = frame.shape[:2]
        
        # Dashboard background
        dashboard_height = 120
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, dashboard_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Title
        cv2.putText(frame, "Advanced Face Detection System", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Stats
        y_pos = 60
        stats = [
            f"Active Faces: {num_faces}",
            f"Total Detected: {self.session_stats['total_faces_detected']}",
            f"FPS: {fps:.1f}",
            f"Time: {datetime.now().strftime('%H:%M:%S')}"
        ]
        
        for stat in stats:
            cv2.putText(frame, stat, (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                       0.4, (255, 255, 255), 1)
            y_pos += 20
        
        # Controls info at bottom
        controls_y = h - 80
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, controls_y), (w - 10, h - 10), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        controls = [
            "Controls: [S]napshot | [R]ecord | [B]lur Privacy | [Q]uit",
            "          [A]nalytics | [T]racking | [E]motion Detection"
        ]
        
        for i, text in enumerate(controls):
            cv2.putText(frame, text, (20, controls_y + 25 + i * 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    def save_snapshot(self, frame, faces_info):
        """Save snapshot with detection data"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"snapshots/snapshot_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        
        # Save metadata
        metadata = {
            'timestamp': timestamp,
            'num_faces': len(faces_info),
            'faces': faces_info
        }
        
        with open(f"snapshots/snapshot_{timestamp}.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Snapshot saved: {filename}")
    
    def save_analytics(self):
        """Save session analytics"""
        self.session_stats['end_time'] = datetime.now().isoformat()
        filename = f"logs/session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(filename, 'w') as f:
            json.dump(self.session_stats, f, indent=2)
        
        print(f"Analytics saved: {filename}")
    
    def run(self):
        """Main detection loop"""
        cap = cv2.VideoCapture(0)
        recording = False
        video_writer = None
        
        print("Starting Advanced Face Detection System...")
        print("Press 'Q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect faces
            faces, gray = self.detect_faces(frame)
            
            # Update stats
            num_faces = len(faces)
            self.session_stats['max_faces_at_once'] = max(
                self.session_stats['max_faces_at_once'], 
                num_faces
            )
            
            faces_info = []
            
            # Process each face
            for (x, y, w, h) in faces:
                # Extract face ROI
                face_gray = gray[y:y+h, x:x+w]
                
                # Detect features
                eyes = self.detect_eyes(face_gray, face_gray)
                has_smile = self.detect_smile(face_gray, face_gray)
                
                # Update emotion stats
                if has_smile:
                    self.session_stats['emotion_estimates']['smiling'] += 1
                else:
                    self.session_stats['emotion_estimates']['neutral'] += 1
                
                # Track face
                center = self.calculate_face_center(x, y, w, h)
                face_id = self.track_face(center)
                
                # Privacy blur mode
                if self.features['privacy_blur']:
                    face_roi = frame[y:y+h, x:x+w]
                    face_roi = cv2.GaussianBlur(face_roi, (99, 99), 30)
                    frame[y:y+h, x:x+w] = face_roi
                else:
                    # Draw face information
                    self.draw_face_info(frame, x, y, w, h, face_id, has_smile, len(eyes))
                
                faces_info.append({
                    'id': face_id,
                    'position': [int(x), int(y), int(w), int(h)],
                    'eyes_detected': len(eyes),
                    'smiling': has_smile
                })
            
            # Clean old tracks
            self.clean_old_tracks()
            
            # Calculate FPS
            fps = self.calculate_fps()
            
            # Draw dashboard
            self.draw_dashboard(frame, num_faces, fps)
            
            # Display frame
            cv2.imshow('Advanced Face Detection System', frame)
            
            # Record if enabled
            if recording and video_writer is not None:
                video_writer.write(frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                self.save_snapshot(frame, faces_info)
            elif key == ord('r'):
                if not recording:
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    filename = f"detections/recording_{timestamp}.avi"
                    fourcc = cv2.VideoWriter_fourcc(*'XVID')
                    video_writer = cv2.VideoWriter(filename, fourcc, 20.0, 
                                                   (frame.shape[1], frame.shape[0]))
                    recording = True
                    print(f"Recording started: {filename}")
                else:
                    recording = False
                    if video_writer:
                        video_writer.release()
                    print("Recording stopped")
            elif key == ord('b'):
                self.features['privacy_blur'] = not self.features['privacy_blur']
                print(f"Privacy blur: {'ON' if self.features['privacy_blur'] else 'OFF'}")
            elif key == ord('a'):
                self.save_analytics()
        
        # Cleanup
        cap.release()
        if video_writer:
            video_writer.release()
        cv2.destroyAllWindows()
        self.save_analytics()
        print("\nSession ended. Analytics saved.")

if __name__ == "__main__":
    system = AdvancedFaceDetectionSystem()
    system.run()