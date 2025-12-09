import streamlit as st
import cv2
import numpy as np
import pickle
import os
import pandas as pd
from datetime import datetime, date
import time
from PIL import Image

# Konfigurasi halaman
st.set_page_config(
    page_title="Sistem Absensi Wajah",
    page_icon="📸",
    layout="wide"
)

# ==================== FUNGSI UTILITAS ====================
def init_training_data():
    """Initialize training data with all required keys"""
    if 'training_data' not in st.session_state:
        st.session_state.training_data = {
            'faces': [],
            'labels': [],
            'info': {}  # label -> {nim, nama}
        }
    else:
        # Ensure all keys exist and are valid
        if 'faces' not in st.session_state.training_data:
            st.session_state.training_data['faces'] = []
        if 'labels' not in st.session_state.training_data:
            st.session_state.training_data['labels'] = []
        if 'info' not in st.session_state.training_data:
            st.session_state.training_data['info'] = {}
        
        # Ensure faces and labels have same length
        faces_len = len(st.session_state.training_data['faces'])
        labels_len = len(st.session_state.training_data['labels'])
        
        if faces_len != labels_len:
            st.warning(f"⚠️ Data tidak konsisten: {faces_len} wajah vs {labels_len} label")
            # Fix by truncating to minimum length
            min_len = min(faces_len, labels_len)
            st.session_state.training_data['faces'] = st.session_state.training_data['faces'][:min_len]
            st.session_state.training_data['labels'] = st.session_state.training_data['labels'][:min_len]

def validate_training_data():
    """Validate that training data is consistent"""
    init_training_data()
    
    faces = st.session_state.training_data['faces']
    labels = st.session_state.training_data['labels']
    info = st.session_state.training_data['info']
    
    issues = []
    
    # Check 1: Faces and labels should have same length
    if len(faces) != len(labels):
        issues.append(f"Jumlah wajah ({len(faces)}) ≠ label ({len(labels)})")
    
    # Check 2: All labels should be in info
    unique_labels = set(labels)
    missing_labels = [label for label in unique_labels if label not in info]
    if missing_labels:
        issues.append(f"Label tanpa info: {missing_labels}")
    
    # Check 3: Faces should be valid images
    for i, face in enumerate(faces):
        if not isinstance(face, np.ndarray):
            issues.append(f"Wajah {i} bukan numpy array")
        elif face.size == 0:
            issues.append(f"Wajah {i} kosong")
    
    return issues

def fix_training_data():
    """Fix common issues in training data"""
    init_training_data()
    
    faces = st.session_state.training_data['faces']
    labels = st.session_state.training_data['labels']
    info = st.session_state.training_data['info']
    
    # Fix 1: Ensure same length
    if len(faces) != len(labels):
        min_len = min(len(faces), len(labels))
        st.session_state.training_data['faces'] = faces[:min_len]
        st.session_state.training_data['labels'] = labels[:min_len]
        st.info(f"Memperbaiki: Dipotong menjadi {min_len} sampel")
    
    # Fix 2: Remove invalid faces
    valid_faces = []
    valid_labels = []
    
    for i, (face, label) in enumerate(zip(faces, labels)):
        if (isinstance(face, np.ndarray) and face.size > 0 and 
            face.shape == (200, 200) and  # Should be 200x200
            isinstance(label, (int, np.integer))):
            valid_faces.append(face)
            valid_labels.append(label)
        else:
            st.warning(f"Menghapus sampel {i} yang tidak valid")
    
    st.session_state.training_data['faces'] = valid_faces
    st.session_state.training_data['labels'] = valid_labels
    
    # Fix 3: Remove labels from info that don't exist
    existing_labels = set(valid_labels)
    removed_labels = [label for label in info.keys() if label not in existing_labels]
    for label in removed_labels:
        del info[label]
    
    return len(faces) - len(valid_faces)

def save_data():
    """Save all data to files"""
    try:
        # Fix any issues before saving
        fix_training_data()
        
        with open('students.pkl', 'wb') as f:
            pickle.dump(st.session_state.students, f)
        
        with open('training_data.pkl', 'wb') as f:
            pickle.dump(st.session_state.training_data, f)
        
        with open('attendance.pkl', 'wb') as f:
            pickle.dump(st.session_state.attendance, f)
        
        print("✅ Data berhasil disimpan")
    except Exception as e:
        st.error(f"Error saving data: {e}")

def load_data():
    """Load data from files with safe initialization"""
    try:
        if os.path.exists('students.pkl'):
            with open('students.pkl', 'rb') as f:
                st.session_state.students = pickle.load(f)
        
        if os.path.exists('training_data.pkl'):
            with open('training_data.pkl', 'rb') as f:
                loaded_data = pickle.load(f)
                
                # Convert old format to new format if needed
                if isinstance(loaded_data, dict) and 'faces' in loaded_data:
                    st.session_state.training_data = loaded_data
                else:
                    st.session_state.training_data = {
                        'faces': [],
                        'labels': [],
                        'info': {}
                    }
        
        if os.path.exists('attendance.pkl'):
            with open('attendance.pkl', 'rb') as f:
                st.session_state.attendance = pickle.load(f)
                
        # Fix any issues after loading
        fix_training_data()
        
        print("✅ Data berhasil dimuat")
    except Exception as e:
        print(f"Error loading data: {e}")
        # Initialize fresh data if loading fails
        st.session_state.students = {}
        init_training_data()
        st.session_state.attendance = []

# ==================== INISIALISASI SESSION STATE ====================
if 'page' not in st.session_state:
    st.session_state.page = "dashboard"
if 'students' not in st.session_state:
    st.session_state.students = {}
if 'training_data' not in st.session_state:
    init_training_data()
if 'attendance' not in st.session_state:
    st.session_state.attendance = []
if 'capture_active' not in st.session_state:
    st.session_state.capture_active = False
if 'attendance_active' not in st.session_state:
    st.session_state.attendance_active = False

# Load data saat startup
load_data()

# ==================== SIDEBAR NAVIGATION ====================
with st.sidebar:
    st.title("📸 Absensi Wajah")
    st.divider()
    
    # Navigation buttons
    if st.button("🏠 Dashboard", key="btn_dashboard"):
        st.session_state.page = "dashboard"
        st.session_state.capture_active = False
        st.session_state.attendance_active = False
    
    if st.button("👤 Daftar Mahasiswa", key="btn_register"):
        st.session_state.page = "register"
        st.session_state.capture_active = False
        st.session_state.attendance_active = False
    
    if st.button("📸 Training Wajah", key="btn_training"):
        st.session_state.page = "training"
        st.session_state.capture_active = False
        st.session_state.attendance_active = False
    
    if st.button("✅ Absensi", key="btn_attendance"):
        st.session_state.page = "attendance"
        st.session_state.capture_active = False
        st.session_state.attendance_active = False
    
    if st.button("📊 Data Absensi", key="btn_data"):
        st.session_state.page = "data"
        st.session_state.capture_active = False
        st.session_state.attendance_active = False
    
    st.divider()
    
    # System info
    st.caption("**Status Sistem**")
    st.caption(f"Mahasiswa: {len(st.session_state.students)}")
    
    # Training data info
    init_training_data()
    faces_count = len(st.session_state.training_data['faces'])
    labels_count = len(st.session_state.training_data['labels'])
    unique_labels = len(set(st.session_state.training_data['labels']))
    
    st.caption(f"Sampel Wajah: {faces_count}")
    st.caption(f"Wajah Terlatih: {unique_labels}")
    
    if faces_count != labels_count:
        st.error(f"⚠️ Data tidak konsisten!")
    
    # Today's attendance
    today = date.today().strftime("%Y-%m-%d")
    today_count = len([a for a in st.session_state.attendance 
                      if isinstance(a, dict) and a.get('date', '').startswith(today)])
    st.caption(f"Absensi Hari Ini: {today_count}")
    
    st.divider()
    
    # Maintenance buttons
    if st.button("🔧 Perbaiki Data Training", key="btn_fix_data"):
        fixed_count = fix_training_data()
        if fixed_count > 0:
            st.success(f"✅ Memperbaiki {fixed_count} data tidak valid")
            save_data()
        else:
            st.info("✅ Data sudah valid")
    
    if st.button("🗑️ Reset Semua Data", key="btn_reset_all"):
        st.session_state.students = {}
        init_training_data()
        st.session_state.attendance = []
        
        # Delete data files
        for file in ['students.pkl', 'training_data.pkl', 'attendance.pkl']:
            if os.path.exists(file):
                os.remove(file)
        
        st.success("✅ Semua data telah direset!")

# ==================== DASHBOARD PAGE ====================
if st.session_state.page == "dashboard":
    st.title("🏠 Dashboard Sistem Absensi Wajah")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Mahasiswa", len(st.session_state.students))
    
    with col2:
        init_training_data()
        trained_count = len(set(st.session_state.training_data.get('labels', [])))
        st.metric("Wajah Terlatih", trained_count)
    
    with col3:
        today = date.today().strftime("%Y-%m-%d")
        today_attendance = [a for a in st.session_state.attendance 
                          if isinstance(a, dict) and a.get('date', '').startswith(today)]
        st.metric("Hadir Hari Ini", len(today_attendance))
    
    st.divider()
    
    # Data validation
    issues = validate_training_data()
    if issues:
        st.warning("⚠️ **Masalah Data Training:**")
        for issue in issues:
            st.write(f"- {issue}")
        
        if st.button("🔄 Perbaiki Otomatis", key="fix_auto"):
            fixed_count = fix_training_data()
            save_data()
            st.success(f"✅ {fixed_count} masalah diperbaiki")
            st.rerun()
    
    # Quick actions
    st.subheader("Aksi Cepat")
    col4, col5, col6 = st.columns(3)
    
    with col4:
        if st.button("📝 Daftarkan Mahasiswa", key="quick_register"):
            st.session_state.page = "register"
    
    with col5:
        if st.button("🎬 Training Wajah", key="quick_training"):
            st.session_state.page = "training"
    
    with col6:
        if st.button("✅ Mulai Absensi", key="quick_attendance"):
            st.session_state.page = "attendance"
    
    st.divider()
    
    # Recent attendance
    st.subheader("Absensi Terakhir")
    if st.session_state.attendance:
        recent_df = pd.DataFrame(st.session_state.attendance[-10:])
        st.dataframe(recent_df)
    else:
        st.info("Belum ada data absensi")

# ==================== REGISTER PAGE ====================
elif st.session_state.page == "register":
    st.title("👤 Pendaftaran Mahasiswa")
    
    with st.form("register_form"):
        nim = st.text_input("NIM", placeholder="Contoh: 20210001")
        nama = st.text_input("Nama Lengkap", placeholder="Contoh: John Doe")
        
        submitted = st.form_submit_button("💾 Simpan Data", type="primary")
    
    if submitted:
        if nim and nama:
            if nim in st.session_state.students:
                st.error(f"❌ NIM {nim} sudah terdaftar!")
            else:
                st.session_state.students[nim] = {
                    'nama': nama,
                    'tanggal_daftar': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                save_data()
                st.success(f"✅ {nama} berhasil didaftarkan!")
                st.info(f"Silakan lanjut ke menu **Training Wajah** untuk merekam wajah {nama}")
        else:
            st.warning("⚠️ Harap isi semua field!")
    
    st.divider()
    
    # List students
    if st.session_state.students:
        st.subheader("📋 Daftar Mahasiswa")
        df = pd.DataFrame.from_dict(st.session_state.students, orient='index')
        df.index.name = 'NIM'
        st.dataframe(df)

# ==================== TRAINING PAGE ====================
elif st.session_state.page == "training":
    st.title("📸 Training Wajah Mahasiswa")
    
    # Ensure training data is initialized
    init_training_data()
    
    if not st.session_state.students:
        st.warning("⚠️ Belum ada mahasiswa yang terdaftar!")
        st.info("Silakan daftarkan mahasiswa terlebih dahulu di menu **Daftar Mahasiswa**")
    else:
        # Select student
        student_list = [f"{nim} - {info['nama']}" for nim, info in st.session_state.students.items()]
        selected = st.selectbox("Pilih mahasiswa:", student_list, key="select_student")
        
        if selected:
            selected_nim = selected.split(" - ")[0]
            student_name = st.session_state.students[selected_nim]['nama']
            
            st.info(f"🎯 **Mahasiswa yang dipilih:** {student_name} ({selected_nim})")
            
            # Start capture button
            if st.button("🎬 Mulai Capture Wajah", type="primary", key="start_capture"):
                st.session_state.capture_active = True
                st.session_state.current_student = {'nim': selected_nim, 'nama': student_name}
            
            # Capture section
            if st.session_state.capture_active:
                st.divider()
                st.subheader("📸 Proses Capture Wajah")
                
                # Initialize webcam
                cap = cv2.VideoCapture(0)
                
                if not cap.isOpened():
                    st.error("❌ Tidak dapat mengakses kamera!")
                    st.session_state.capture_active = False
                else:
                    face_cascade = cv2.CascadeClassifier(
                        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                    )
                    
                    captured_faces = []
                    sample_count = 0
                    target_samples = 15
                    
                    # Create placeholders
                    frame_placeholder = st.empty()
                    status_placeholder = st.empty()
                    progress_placeholder = st.empty()
                    
                    # Stop button
                    if st.button("⏹️ Berhenti Capture", key="stop_capture"):
                        st.session_state.capture_active = False
                    
                    while st.session_state.capture_active and sample_count < target_samples:
                        ret, frame = cap.read()
                        if not ret:
                            st.warning("Gagal membaca frame dari kamera")
                            break
                        
                        # Convert to grayscale
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        
                        # Detect faces
                        faces = face_cascade.detectMultiScale(
                            gray, 
                            scaleFactor=1.1, 
                            minNeighbors=5, 
                            minSize=(100, 100)
                        )
                        
                        display_frame = frame.copy()
                        
                        for (x, y, w, h) in faces:
                            # Draw rectangle
                            cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                            
                            # Capture face
                            if sample_count < target_samples:
                                try:
                                    face_roi = gray[y:y+h, x:x+w]
                                    if face_roi.size > 0:
                                        face_resized = cv2.resize(face_roi, (200, 200))
                                        
                                        # Validate face size
                                        if face_resized.shape == (200, 200):
                                            captured_faces.append(face_resized)
                                            sample_count += 1
                                            
                                            # Draw captured indicator
                                            cv2.putText(display_frame, "✓ CAPTURED", (x, y-10), 
                                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                                        else:
                                            st.warning("Ukuran wajah tidak valid, melewati...")
                                except Exception as e:
                                    st.warning(f"Error processing face: {e}")
                        
                        # Display info
                        cv2.putText(display_frame, f"Samples: {sample_count}/{target_samples}", 
                                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        cv2.putText(display_frame, "Hadap kamera dengan pencahayaan baik", 
                                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        
                        # Display frame
                        try:
                            display_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                            frame_placeholder.image(display_rgb, channels="RGB")
                        except Exception as e:
                            st.warning(f"Error displaying frame: {e}")
                        
                        # Update status
                        status_placeholder.info(f"📸 {sample_count}/{target_samples} sampel")
                        progress_placeholder.progress(sample_count / target_samples)
                        
                        # Small delay
                        time.sleep(0.1)
                    
                    # Release camera
                    cap.release()
                    cv2.destroyAllWindows()
                    
                    # Process captured faces
                    if captured_faces:
                        try:
                            # Assign label (find next available label)
                            existing_labels = set(st.session_state.training_data.get('labels', []))
                            new_label = 1
                            while new_label in existing_labels:
                                new_label += 1
                            
                            # Add faces and labels
                            for face in captured_faces:
                                st.session_state.training_data['faces'].append(face)
                                st.session_state.training_data['labels'].append(new_label)
                            
                            # Store student info
                            st.session_state.training_data['info'][new_label] = {
                                'nim': selected_nim,
                                'nama': student_name
                            }
                            
                            # Fix any inconsistencies
                            fix_training_data()
                            
                            # Save data
                            save_data()
                            
                            st.success(f"✅ Berhasil mengambil {len(captured_faces)} sampel wajah untuk {student_name}!")
                            st.success(f"✅ Label: {new_label}")
                            
                            # Show training status
                            trained_count = len(set(st.session_state.training_data.get('labels', [])))
                            st.info(f"**Status Training:** {trained_count} mahasiswa telah dilatih")
                            
                        except Exception as e:
                            st.error(f"Error saving training data: {e}")
                    else:
                        st.warning("Tidak ada wajah yang berhasil di-capture")
                    
                    # Reset capture state
                    st.session_state.capture_active = False

# ==================== ATTENDANCE PAGE ====================
elif st.session_state.page == "attendance":
    st.title("✅ Sistem Absensi Wajah")
    
    # Ensure training data is initialized and fixed
    init_training_data()
    fix_training_data()
    
    # Check if model is trained
    if len(st.session_state.training_data['faces']) == 0:
        st.warning("⚠️ Model belum dilatih!")
        st.info("Silakan training wajah mahasiswa terlebih dahulu di menu **Training Wajah**")
    else:
        # Validate training data
        faces = st.session_state.training_data['faces']
        labels = st.session_state.training_data['labels']
        
        if len(faces) != len(labels):
            st.error(f"⚠️ Data training tidak konsisten: {len(faces)} wajah vs {len(labels)} label")
            st.info("Klik tombol 'Perbaiki Data Training' di sidebar")
        else:
            st.info(f"✅ Model siap: {len(faces)} sampel dari {len(set(labels))} mahasiswa")
        
        st.info("""
        **Petunjuk:**
        1. Klik **Mulai Absensi** untuk membuka kamera
        2. Hadap kamera dengan wajah jelas
        3. Sistem akan otomatis mengenali dan mencatat absensi
        4. Klik **Berhenti** untuk mengakhiri absensi
        """)
        
        # Start attendance button
        if st.button("🎬 Mulai Absensi", type="primary", key="start_attendance"):
            st.session_state.attendance_active = True
        
        # Attendance section
        if st.session_state.attendance_active:
            st.divider()
            st.subheader("📹 Absensi Live")
            
            try:
                # Check data consistency
                faces = st.session_state.training_data['faces']
                labels = st.session_state.training_data['labels']
                
                if len(faces) == 0 or len(labels) == 0:
                    st.error("Tidak ada data training yang valid!")
                    st.session_state.attendance_active = False
                    st.stop()
                
                if len(faces) != len(labels):
                    st.error(f"Data tidak konsisten: {len(faces)} wajah vs {len(labels)} label")
                    st.session_state.attendance_active = False
                    st.stop()
                
                # Convert to numpy arrays
                faces_array = np.array(faces, dtype=np.uint8)
                labels_array = np.array(labels, dtype=np.int32)
                
                # Create and train recognizer
                recognizer = cv2.face.LBPHFaceRecognizer_create()
                recognizer.train(faces_array, labels_array)
                
                st.success("✅ Recognizer berhasil dilatih!")
                
            except Exception as e:
                st.error(f"❌ Error training recognizer: {e}")
                st.info("Coba perbaiki data training atau reset data")
                st.session_state.attendance_active = False
                st.stop()
            
            # Initialize webcam
            cap = cv2.VideoCapture(0)
            
            if not cap.isOpened():
                st.error("❌ Tidak dapat mengakses kamera!")
                st.session_state.attendance_active = False
            else:
                face_cascade = cv2.CascadeClassifier(
                    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                )
                
                attended_today = []
                frame_placeholder = st.empty()
                status_placeholder = st.empty()
                
                # Stop button
                if st.button("⏹️ Berhenti Absensi", key="stop_attendance"):
                    st.session_state.attendance_active = False
                
                while st.session_state.attendance_active:
                    ret, frame = cap.read()
                    if not ret:
                        st.warning("Gagal membaca frame dari kamera")
                        break
                    
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
                    
                    display_frame = frame.copy()
                    
                    for (x, y, w, h) in faces:
                        try:
                            face_roi = gray[y:y+h, x:x+w]
                            if face_roi.size > 0:
                                face_resized = cv2.resize(face_roi, (200, 200))
                                
                                # Predict
                                label, confidence = recognizer.predict(face_resized)
                                
                                if confidence < 70 and label in st.session_state.training_data['info']:
                                    student_info = st.session_state.training_data['info'][label]
                                    student_nim = student_info['nim']
                                    student_name = student_info['nama']
                                    
                                    # Check if already attended today
                                    today = date.today().strftime("%Y-%m-%d")
                                    already_attended = any(
                                        isinstance(a, dict) and 
                                        a.get('nim') == student_nim and 
                                        a.get('date', '').startswith(today)
                                        for a in st.session_state.attendance
                                    )
                                    
                                    if not already_attended:
                                        # Record attendance
                                        attendance_record = {
                                            'nim': student_nim,
                                            'nama': student_name,
                                            'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                            'confidence': 100 - confidence
                                        }
                                        st.session_state.attendance.append(attendance_record)
                                        attended_today.append(student_name)
                                        
                                        # Save data
                                        save_data()
                                        
                                        status_placeholder.success(f"✅ {student_name} - Absen tercatat!")
                                    
                                    # Draw box
                                    color = (0, 255, 0) if not already_attended else (255, 165, 0)
                                    status = "✓ DIKENALI" if not already_attended else "✓ SUDAH ABSEN"
                                    
                                    cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)
                                    cv2.putText(display_frame, student_name, (x, y-60), 
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                                    cv2.putText(display_frame, f"Conf: {100-confidence:.1f}%", 
                                               (x, y-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                                    cv2.putText(display_frame, status, (x, y+h+20), 
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                                else:
                                    # Unknown face
                                    cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                                    cv2.putText(display_frame, "Tidak Dikenal", (x, y-10), 
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        except Exception as e:
                            pass  # Skip errors during face processing
                    
                    # Display attendance info
                    cv2.putText(display_frame, f"Hadir hari ini: {len(attended_today)}", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    
                    # Display frame
                    try:
                        display_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                        frame_placeholder.image(display_rgb, channels="RGB")
                    except Exception as e:
                        pass
                    
                    # Small delay
                    time.sleep(0.05)
                
                # Release camera
                cap.release()
                cv2.destroyAllWindows()
                
                # Show summary
                if attended_today:
                    st.success(f"🎉 Absensi selesai! {len(attended_today)} mahasiswa hadir.")
                    for name in attended_today:
                        st.write(f"✓ {name}")
                
                # Reset state
                st.session_state.attendance_active = False

# ==================== DATA PAGE ====================
elif st.session_state.page == "data":
    st.title("📊 Data Absensi")
    
    if not st.session_state.attendance:
        st.info("📭 Belum ada data absensi")
    else:
        # Filter out non-dict items
        valid_attendance = [a for a in st.session_state.attendance if isinstance(a, dict)]
        
        if not valid_attendance:
            st.info("Tidak ada data absensi yang valid")
        else:
            # Convert to DataFrame
            df = pd.DataFrame(valid_attendance)
            
            # Filter by date
            date_filter = st.date_input("Filter Tanggal", value=date.today())
            
            # Filter data
            filtered_df = df[df['date'].str.startswith(str(date_filter))]
            
            st.subheader(f"Absensi Tanggal {date_filter}")
            
            # Display data
            st.dataframe(filtered_df)
            
            # Statistics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Hadir", len(filtered_df))
            with col2:
                unique_students = filtered_df['nim'].nunique() if 'nim' in filtered_df.columns else 0
                st.metric("Mahasiswa Unik", unique_students)
            with col3:
                if 'confidence' in filtered_df.columns and not filtered_df.empty:
                    avg_conf = filtered_df['confidence'].mean()
                    st.metric("Rata Confidence", f"{avg_conf:.1f}%")
                else:
                    st.metric("Rata Confidence", "N/A")
            
            # Export button
            if not filtered_df.empty:
                csv = filtered_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download CSV",
                    data=csv,
                    file_name=f"absensi_{date_filter}.csv",
                    mime="text/csv"
                )

# ==================== FOOTER ====================
st.divider()
st.caption("© 2024 Sistem Absensi Wajah - Dibangun dengan Streamlit & OpenCV")