# app.py
import os
import sqlite3
import base64
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, jsonify
import face_recognition
from PIL import Image
from io import BytesIO
import cv2  # For image processing

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'  # Folder to store uploaded images temporarily
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Database setup (SQLite)
def get_db_connection():
    conn = sqlite3.connect('students.db')
    conn.row_factory = sqlite3.Row  # Allows accessing columns by name
    return conn

def init_db():
    conn = get_db_connection()
    conn.execute('''
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            student_id TEXT NOT NULL UNIQUE,
            face_encoding BLOB NOT NULL  # Store face encoding as a serialized array
        )
    ''')
    conn.commit()
    conn.close()

init_db()  # Initialize the database

# Helper function to encode a face from an image file
def encode_face(image_path):
    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)
    if encodings:  # If a face is detected
        return encodings[0].tobytes()  # Serialize the encoding as bytes
    return None

# Helper function to compare faces
def recognize_faces(unknown_image_data):
    # Load the unknown image from base64 data
    image_data = base64.b64decode(unknown_image_data.split(',')[1])  # Extract base64 data
    image = Image.open(BytesIO(image_data))
    image = np.array(image)
    
    unknown_encodings = face_recognition.face_encodings(image)
    
    if not unknown_encodings:
        return []  # No faces detected
    
    conn = get_db_connection()
    cursor = conn.execute('SELECT * FROM students')
    known_students = cursor.fetchall()
    conn.close()
    
    recognized_students = []
    
    for unknown_encoding in unknown_encodings:
        for student in known_students:
            known_encoding_array = np.frombuffer(student['face_encoding'], dtype=np.float64)
            distance = face_recognition.face_distance([known_encoding_array], unknown_encoding)[0]
            if distance < 0.6:  # Threshold for matching (lower is stricter)
                recognized_students.append({
                    'name': student['name'],
                    'student_id': student['student_id']
                })
                break  # Match found, move to next face
    
    return recognized_students  # Return list of recognized students

# Routes

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/add_student', methods=['GET', 'POST'])
def add_student():
    if request.method == 'POST':
        name = request.form['name']
        student_id = request.form['student_id']
        photo = request.files['photo']
        
        if photo:
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], photo.filename)
            photo.save(file_path)
            
            face_encoding = encode_face(file_path)  # Encode the face
            
            if face_encoding:  # If face was detected
                conn = get_db_connection()
                conn.execute('INSERT INTO students (name, student_id, face_encoding) VALUES (?, ?, ?)',
                             (name, student_id, face_encoding))
                conn.commit()
                conn.close()
                os.remove(file_path)  # Clean up temporary file
                return redirect(url_for('home'))  # Redirect to home
            else:
                return "No face detected in the uploaded photo. Please try again."
        
        return "Photo upload failed."
    
    return render_template('add_student.html')

@app.route('/take_attendance')
def take_attendance_page():
    return render_template('attendance.html')

@app.route('/process_attendance', methods=['POST'])
def process_attendance():
    image_data = request.form['image']  # Expect base64 image from frontend
    recognized_students = recognize_faces(image_data)
    
    # Log attendance (simple: just print for now, but you can save to DB)
    for student in recognized_students:
        print(f"Attendance marked for: {student['name']} (ID: {student['student_id']})")
        # In a real app, add to an attendance table: conn.execute('INSERT INTO attendance ...')
    
    return jsonify({'recognized_students': recognized_students})

if __name__ == '__main__':
    app.run(debug=True)
