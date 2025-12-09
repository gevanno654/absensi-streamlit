# face_recognition_system.py - VERSI PERBAIKAN
import cv2
import numpy as np
import pickle
import os
from datetime import datetime
import pandas as pd
from database import DatabaseHandler
import streamlit as st
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

class FaceRecognitionSystem:
    def __init__(self):
        self.db = DatabaseHandler()
        
        # Inisialisasi detektor wajah OpenCV
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Inisialisasi recognizer LBPH
        try:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        except:
            # Fallback jika opencv-contrib tidak ada
            self.recognizer = None
        
        # Parameter
        self.min_face_size = 100
        self.confidence_threshold = 70
        
        # Data training
        self.face_samples = []
        self.labels = []
        self.label_to_id = {}
        self.id_to_info = {}
        
        # Load existing data
        self.load_training_data()
    
    def load_training_data(self):
        """Load training data from database"""
        try:
            # Coba load dari file pickle sebagai fallback
            if os.path.exists("training_data.pkl"):
                with open("training_data.pkl", "rb") as f:
                    data = pickle.load(f)
                    self.face_samples = data.get('samples', [])
                    self.labels = data.get('labels', [])
                    self.label_to_id = data.get('label_to_id', {})
                    self.id_to_info = data.get('id_to_info', {})
                    
                # Train recognizer jika ada data
                if self.face_samples and self.recognizer:
                    self.recognizer.train(self.face_samples, np.array(self.labels))
                    st.success(f"✓ Model loaded with {len(self.face_samples)} samples")
                    return True
        except Exception as e:
            print(f"Error loading training data: {e}")
        
        return False
    
    def save_training_data(self):
        """Save training data to file"""
        try:
            data = {
                'samples': self.face_samples,
                'labels': self.labels,
                'label_to_id': self.label_to_id,
                'id_to_info': self.id_to_info
            }
            with open("training_data.pkl", "wb") as f:
                pickle.dump(data, f)
            return True
        except Exception as e:
            print(f"Error saving training data: {e}")
            return False
    
    def get_student_label(self, student_id):
        """Get or create label for student"""
        if student_id not in self.label_to_id:
            new_label = len(self.label_to_id) + 1
            self.label_to_id[student_id] = new_label
        return self.label_to_id[student_id]
    
    def capture_faces_for_training(self, student_id, student_name, num_samples=20):
        """Capture face samples using webcam - WORKING VERSION"""
        
        # Setup webcam
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("❌ Tidak dapat mengakses kamera!")
            return False
        
        # Setup display
        st.info(f"📸 Mengambil {num_samples} sampel untuk {student_name}")
        st.info("**Petunjuk:** Hadap kamera dengan pencahayaan baik. Tunggu hingga kotak hijau muncul.")
        
        # Placeholder untuk tampilan kamera
        frame_placeholder = st.empty()
        status_placeholder = st.empty()
        progress_bar = st.progress(0)
        
        captured_samples = []
        sample_count = 0
        
        # Get label for student
        label = self.get_student_label(student_id)
        self.id_to_info[label] = {'id': student_id, 'name': student_name}
        
        while sample_count < num_samples:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(self.min_face_size, self.min_face_size)
            )
            
            # Draw rectangles and process faces
            display_frame = frame.copy()
            
            for (x, y, w, h) in faces:
                # Draw rectangle
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                # Extract face ROI
                face_roi = gray[y:y+h, x:x+w]
                
                # Resize for consistency
                face_resized = cv2.resize(face_roi, (200, 200))
                
                # Add to captured samples
                captured_samples.append(face_resized)
                sample_count += 1
                
                # Update progress
                progress = sample_count / num_samples
                progress_bar.progress(progress)
                
                # Display status
                status_placeholder.info(f"📸 Sampel {sample_count}/{num_samples} diambil")
                
                # Draw success indicator
                cv2.putText(display_frame, "✓ Captured", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display count
            cv2.putText(display_frame, f"Samples: {sample_count}/{num_samples}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(display_frame, "Tekan 'q' untuk berhenti", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Convert to RGB for Streamlit
            display_frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(display_frame_rgb, channels="RGB", use_column_width=True)
            
            # Break if enough samples
            if sample_count >= num_samples:
                break
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Release camera
        cap.release()
        cv2.destroyAllWindows()
        
        if captured_samples:
            # Add to training data
            for face in captured_samples:
                self.face_samples.append(face)
                self.labels.append(label)
            
            # Train or update recognizer
            if self.recognizer:
                if len(self.face_samples) > 0:
                    self.recognizer.train(self.face_samples, np.array(self.labels))
            
            # Save training data
            self.save_training_data()
            
            # Save to database
            try:
                # Save face encoding to database
                if len(captured_samples) > 0:
                    self.db.save_face_encoding(student_id, captured_samples[0])
            except Exception as e:
                print(f"Error saving to database: {e}")
            
            st.success(f"✅ Berhasil mengambil {len(captured_samples)} sampel wajah!")
            st.balloons()
            return True
        else:
            st.error("❌ Tidak ada wajah yang terdeteksi!")
            return False
    
    def recognize_from_webcam(self):
        """Real-time face recognition from webcam"""
        if not self.face_samples or not self.recognizer:
            st.error("❌ Model belum dilatih! Silakan training wajah terlebih dahulu.")
            return
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("❌ Tidak dapat mengakses kamera!")
            return
        
        st.info("🔍 Sistem pengenalan wajah aktif. Hadap kamera untuk absensi.")
        
        # Setup display
        frame_placeholder = st.empty()
        status_placeholder = st.empty()
        attendance_list = st.empty()
        
        attended_students = {}
        verification_count = {}
        
        stop_button = st.button("⏹️ Berhenti Absensi")
        
        while not stop_button:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(self.min_face_size, self.min_face_size)
            )
            
            display_frame = frame.copy()
            current_detections = set()
            
            for (x, y, w, h) in faces:
                # Extract and resize face
                face_roi = gray[y:y+h, x:x+w]
                face_resized = cv2.resize(face_roi, (200, 200))
                
                # Predict
                if self.recognizer:
                    label, confidence = self.recognizer.predict(face_resized)
                    
                    # Check if recognized
                    if confidence < self.confidence_threshold and label in self.id_to_info:
                        student_info = self.id_to_info[label]
                        student_id = student_info['id']
                        student_name = student_info['name']
                        
                        # Update verification
                        if student_id not in verification_count:
                            verification_count[student_id] = 0
                        verification_count[student_id] += 1
                        
                        current_detections.add(student_id)
                        
                        if verification_count[student_id] >= 3:  # Verified
                            color = (0, 255, 0)  # Green
                            status_text = "✓ TERVERIFIKASI"
                            
                            if student_id not in attended_students:
                                # Save attendance
                                self.db.add_attendance(
                                    student_id, 
                                    student_name, 
                                    100 - confidence,  # Convert to confidence percentage
                                    np.mean(gray)  # Brightness
                                )
                                attended_students[student_id] = {
                                    'name': student_name,
                                    'time': datetime.now().strftime("%H:%M:%S")
                                }
                                status_placeholder.success(f"✅ {student_name} berhasil absen!")
                        else:
                            color = (0, 255, 255)  # Yellow
                            status_text = f"Verifikasi {verification_count[student_id]}/3"
                        
                        # Draw info
                        cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)
                        cv2.putText(display_frame, student_name, (x, y-60), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                        cv2.putText(display_frame, f"Conf: {100-confidence:.1f}%", 
                                   (x, y-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                        cv2.putText(display_frame, status_text, (x, y+h+20), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    else:
                        # Unknown
                        color = (0, 0, 255)
                        cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)
                        cv2.putText(display_frame, "Tidak Dikenal", (x, y-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Reset verification for undetected faces
            for student_id in list(verification_count.keys()):
                if student_id not in current_detections:
                    verification_count[student_id] = 0
            
            # Display attendance list
            if attended_students:
                attendance_text = "**Sudah Absen:**\n"
                for sid, info in attended_students.items():
                    attendance_text += f"- {info['name']} ({info['time']})\n"
                attendance_list.info(attendance_text)
            
            # Display frame
            display_frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(display_frame_rgb, channels="RGB", use_column_width=True)
        
        cap.release()
        cv2.destroyAllWindows()
        
        if attended_students:
            st.success(f"✅ Absensi selesai! {len(attended_students)} mahasiswa hadir.")
    
    def recognize_from_image(self, image_file):
        """Recognize faces from uploaded image"""
        if not self.face_samples or not self.recognizer:
            return []
        
        # Read image
        file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if image is None:
            return []
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(self.min_face_size, self.min_face_size)
        )
        
        results = []
        
        for (x, y, w, h) in faces:
            # Extract and resize face
            face_roi = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_roi, (200, 200))
            
            # Predict
            label, confidence = self.recognizer.predict(face_resized)
            
            if confidence < self.confidence_threshold and label in self.id_to_info:
                student_info = self.id_to_info[label]
                results.append({
                    'student_id': student_info['id'],
                    'name': student_info['name'],
                    'confidence': 100 - confidence,
                    'brightness': np.mean(gray),
                    'status': 'Recognized'
                })
            else:
                results.append({
                    'student_id': 'Unknown',
                    'name': 'Unknown',
                    'confidence': 0,
                    'brightness': np.mean(gray),
                    'status': 'Not Recognized'
                })
        
        return results
    
    def get_training_status(self):
        """Get current training status"""
        if not self.face_samples:
            return {
                'trained': False,
                'sample_count': 0,
                'student_count': 0,
                'students': []
            }
        
        student_count = len(set(self.labels))
        student_names = []
        
        for label in set(self.labels):
            if label in self.id_to_info:
                student_names.append(self.id_to_info[label]['name'])
        
        return {
            'trained': True,
            'sample_count': len(self.face_samples),
            'student_count': student_count,
            'students': student_names
        }