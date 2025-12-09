# webcam_capture.py
import cv2
import numpy as np
import streamlit as st
from PIL import Image
import time

class WebcamCapture:
    def __init__(self):
        self.cap = None
        self.is_capturing = False
    
    def start_capture(self):
        """Start webcam capture"""
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            st.error("❌ Tidak dapat mengakses kamera!")
            return False
        self.is_capturing = True
        return True
    
    def stop_capture(self):
        """Stop webcam capture"""
        if self.cap:
            self.cap.release()
            cv2.destroyAllWindows()
        self.is_capturing = False
    
    def capture_frame(self):
        """Capture single frame"""
        if not self.cap or not self.is_capturing:
            return None
        
        ret, frame = self.cap.read()
        if not ret:
            return None
        
        return frame
    
    def capture_multiple_faces(self, face_cascade, num_samples=20):
        """Capture multiple face samples"""
        if not self.start_capture():
            return []
        
        captured_faces = []
        sample_count = 0
        
        # Setup display
        frame_placeholder = st.empty()
        status_placeholder = st.empty()
        progress_bar = st.progress(0)
        
        st.info("🚀 **Mulai capture wajah...** Silakan hadap kamera.")
        
        last_capture_time = time.time()
        capture_interval = 0.5  # Capture every 0.5 seconds
        
        while sample_count < num_samples and self.is_capturing:
            frame = self.capture_frame()
            if frame is None:
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
            
            display_frame = frame.copy()
            
            current_time = time.time()
            if faces and (current_time - last_capture_time) > capture_interval:
                for (x, y, w, h) in faces:
                    face_roi = gray[y:y+h, x:x+w]
                    face_resized = cv2.resize(face_roi, (200, 200))
                    captured_faces.append(face_resized)
                    sample_count += 1
                    last_capture_time = current_time
                    
                    # Draw captured indicator
                    cv2.putText(display_frame, "✓ CAPTURED", (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    break  # Capture only one face per interval
            
            # Draw rectangles
            for (x, y, w, h) in faces:
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Display info
            cv2.putText(display_frame, f"Samples: {sample_count}/{num_samples}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(display_frame, "Hadap kamera dengan pencahayaan baik", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Display
            display_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(display_rgb, channels="RGB", use_column_width=True)
            
            # Update progress
            progress_bar.progress(sample_count / num_samples)
            status_placeholder.info(f"📸 {sample_count}/{num_samples} sampel")
            
            # Small delay
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.stop_capture()
        
        if captured_faces:
            st.success(f"✅ Berhasil mengambil {len(captured_faces)} sampel wajah!")
        else:
            st.warning("⚠️ Tidak ada wajah yang terdeteksi")
        
        return captured_faces