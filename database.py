# database.py
import mysql.connector
from mysql.connector import Error
import pandas as pd
import pickle
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class DatabaseHandler:
    def __init__(self):
        self.host = "localhost"
        self.user = "root"
        self.password = ""  # Default XAMPP/Laragon kosong
        self.database = "face_attendance_db_streamlit"
        self.connection = None
        self.connect()
        self.create_tables()
    
    def connect(self):
        try:
            self.connection = mysql.connector.connect(
                host=self.host,
                user=self.user,
                password=self.password,
                database=self.database
            )
            if self.connection.is_connected():
                print("Berhasil terhubung ke MySQL database")
                return True
        except Error as e:
            print(f"Error connecting to database: {e}")
            try:
                # Try to create database
                connection = mysql.connector.connect(
                    host=self.host,
                    user=self.user,
                    password=self.password
                )
                cursor = connection.cursor()
                cursor.execute(f"CREATE DATABASE IF NOT EXISTS {self.database}")
                connection.commit()
                cursor.close()
                connection.close()
                
                # Connect again
                self.connection = mysql.connector.connect(
                    host=self.host,
                    user=self.user,
                    password=self.password,
                    database=self.database
                )
                print(f"Database {self.database} created successfully")
                return True
            except Error as e2:
                print(f"Failed to create database: {e2}")
                return False
        return False
    
    def create_tables(self):
        if not self.connection:
            return
        
        cursor = self.connection.cursor()
        
        # Create students table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INT AUTO_INCREMENT PRIMARY KEY,
                student_id VARCHAR(20) UNIQUE NOT NULL,
                name VARCHAR(100) NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Create attendance table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INT AUTO_INCREMENT PRIMARY KEY,
                student_id VARCHAR(20) NOT NULL,
                name VARCHAR(100) NOT NULL,
                attendance_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                confidence FLOAT,
                brightness FLOAT,
                status VARCHAR(20),
                FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
            )
        """)
        
        # Create face encodings table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS face_encodings (
                id INT AUTO_INCREMENT PRIMARY KEY,
                student_id VARCHAR(20) NOT NULL,
                encoding_data LONGBLOB NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
            )
        """)
        
        self.connection.commit()
        cursor.close()
    
    # CRUD Operations
    def add_student(self, student_id, name):
        try:
            cursor = self.connection.cursor()
            cursor.execute(
                "INSERT INTO students (student_id, name) VALUES (%s, %s)",
                (student_id, name)
            )
            self.connection.commit()
            cursor.close()
            return True
        except Error as e:
            print(f"Error adding student: {e}")
            return False
    
    def get_student(self, student_id):
        cursor = self.connection.cursor(dictionary=True)
        cursor.execute(
            "SELECT * FROM students WHERE student_id = %s",
            (student_id,)
        )
        result = cursor.fetchone()
        cursor.close()
        return result
    
    def get_all_students(self):
        cursor = self.connection.cursor(dictionary=True)
        cursor.execute("SELECT * FROM students ORDER BY name")
        results = cursor.fetchall()
        cursor.close()
        return results
    
    def add_attendance(self, student_id, name, confidence, brightness, status="Hadir"):
        try:
            cursor = self.connection.cursor()
            cursor.execute(
                """INSERT INTO attendance 
                (student_id, name, confidence, brightness, status) 
                VALUES (%s, %s, %s, %s, %s)""",
                (student_id, name, confidence, brightness, status)
            )
            self.connection.commit()
            cursor.close()
            return True
        except Error as e:
            print(f"Error adding attendance: {e}")
            return False
    
    def get_today_attendance(self):
        cursor = self.connection.cursor(dictionary=True)
        cursor.execute("""
            SELECT * FROM attendance 
            WHERE DATE(attendance_time) = CURDATE()
            ORDER BY attendance_time DESC
        """)
        results = cursor.fetchall()
        cursor.close()
        return results
    
    def get_attendance_by_date(self, date):
        cursor = self.connection.cursor(dictionary=True)
        cursor.execute("""
            SELECT * FROM attendance 
            WHERE DATE(attendance_time) = %s
            ORDER BY attendance_time DESC
        """, (date,))
        results = cursor.fetchall()
        cursor.close()
        return results
    
    def get_all_attendance(self):
        cursor = self.connection.cursor(dictionary=True)
        cursor.execute("SELECT * FROM attendance ORDER BY attendance_time DESC")
        results = cursor.fetchall()
        cursor.close()
        return results
    
    def save_face_encoding(self, student_id, encoding_data):
        try:
            # Serialize encoding data
            encoding_blob = pickle.dumps(encoding_data)
            
            cursor = self.connection.cursor()
            # Delete existing encoding
            cursor.execute(
                "DELETE FROM face_encodings WHERE student_id = %s",
                (student_id,)
            )
            # Insert new encoding
            cursor.execute(
                "INSERT INTO face_encodings (student_id, encoding_data) VALUES (%s, %s)",
                (student_id, encoding_blob)
            )
            self.connection.commit()
            cursor.close()
            return True
        except Error as e:
            print(f"Error saving face encoding: {e}")
            return False
    
    def get_all_face_encodings(self):
        cursor = self.connection.cursor(dictionary=True)
        cursor.execute("""
            SELECT s.student_id, s.name, fe.encoding_data 
            FROM face_encodings fe
            JOIN students s ON fe.student_id = s.student_id
        """)
        results = cursor.fetchall()
        
        encodings = []
        labels = []
        names = []
        
        for row in results:
            try:
                encoding = pickle.loads(row['encoding_data'])
                encodings.append(encoding)
                labels.append(row['student_id'])
                names.append(row['name'])
            except Exception as e:
                print(f"Error loading encoding: {e}")
                continue
        
        cursor.close()
        return encodings, labels, names
    
    def get_attendance_stats(self):
        cursor = self.connection.cursor(dictionary=True)
        
        # Total students
        cursor.execute("SELECT COUNT(*) as total FROM students")
        total_students_result = cursor.fetchone()
        total_students = total_students_result['total'] if total_students_result else 0
        
        # Today's attendance
        cursor.execute("""
            SELECT COUNT(DISTINCT student_id) as today_total 
            FROM attendance 
            WHERE DATE(attendance_time) = CURDATE()
        """)
        today_attendance_result = cursor.fetchone()
        today_attendance = today_attendance_result['today_total'] if today_attendance_result else 0
        
        # Attendance by hour today
        cursor.execute("""
            SELECT HOUR(attendance_time) as hour, 
                   COUNT(*) as count
            FROM attendance 
            WHERE DATE(attendance_time) = CURDATE()
            GROUP BY HOUR(attendance_time)
            ORDER BY hour
        """)
        hourly_data = cursor.fetchall()
        
        # Average confidence and brightness
        cursor.execute("""
            SELECT AVG(confidence) as avg_conf,
                   AVG(brightness) as avg_bright
            FROM attendance 
            WHERE DATE(attendance_time) = CURDATE()
        """)
        avg_stats = cursor.fetchone()
        
        cursor.close()
        
        return {
            'total_students': total_students,
            'today_attendance': today_attendance,
            'hourly_data': hourly_data,
            'avg_confidence': avg_stats['avg_conf'] if avg_stats['avg_conf'] else 0,
            'avg_brightness': avg_stats['avg_bright'] if avg_stats['avg_bright'] else 0
        }
    
    def delete_student(self, student_id):
        try:
            cursor = self.connection.cursor()
            cursor.execute("DELETE FROM students WHERE student_id = %s", (student_id,))
            self.connection.commit()
            cursor.close()
            return True
        except Error as e:
            print(f"Error deleting student: {e}")
            return False
    
    def close(self):
        if self.connection and self.connection.is_connected():
            self.connection.close()