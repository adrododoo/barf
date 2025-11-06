import time
import cv2
import serial
import RPi.GPIO as GPIO
from firebase_admin import db, credentials, initialize_app
from yolov5 import YOLOv5
from datetime import datetime
from flask import Flask, Response
from threading import Thread, Lock
import numpy as np
from queue import Queue
import struct

# Debugging flag
DEBUG = True

def debug_print(message):
    if DEBUG:
        print(f"[DEBUG] {message}")

# Initialize Flask app for video streaming
app = Flask(__name__)

# ===== HARDWARE CONFIGURATION =====
# Motor control pins (2-wheel drive)
MOTOR_LEFT_FWD = 17    # GPIO17
MOTOR_LEFT_BWD = 27    # GPIO27
MOTOR_RIGHT_FWD = 22   # GPIO22
MOTOR_RIGHT_BWD = 4    # GPIO4

# Ultrasonic sensor pins for sealant level
ULTRASONIC_TRIG = 23   # GPIO23
ULTRASONIC_ECHO = 24   # GPIO24
SEALANT_TANK_HEIGHT_CM = 20  # Height of sealant tank in cm

# MTF-02 LiDAR configuration
MTF02_SERIAL_PORT = "/dev/ttyUSB0"  # Adjust based on your connection
MTF02_BAUDRATE = 115200

try:
    # Initialize GPIO
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(MOTOR_LEFT_FWD, GPIO.OUT)
    GPIO.setup(MOTOR_LEFT_BWD, GPIO.OUT)
    GPIO.setup(MOTOR_RIGHT_FWD, GPIO.OUT)
    GPIO.setup(MOTOR_RIGHT_BWD, GPIO.OUT)
    GPIO.setup(ULTRASONIC_TRIG, GPIO.OUT)
    GPIO.setup(ULTRASONIC_ECHO, GPIO.IN)
    debug_print("GPIO initialized successfully")
except Exception as e:
    debug_print(f"GPIO initialization failed: {str(e)}")

try:
    # Initialize camera with optimized settings
    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_FPS, 15)
    debug_print("Camera initialized successfully")
except Exception as e:
    debug_print(f"Camera initialization failed: {str(e)}")

try:
    # Initialize Arduino connections
    motor_arduino = serial.Serial("/dev/ttyACM1", 9600, timeout=1)
    sealant_arduino = serial.Serial("/dev/ttyACM0", 9600, timeout=1)
    debug_print("Arduino connections initialized successfully")
except Exception as e:
    debug_print(f"Arduino initialization failed: {str(e)}")

try:
    # Initialize MTF-02 LiDAR
    mtf02_lidar = serial.Serial(MTF02_SERIAL_PORT, MTF02_BAUDRATE, timeout=1)
    # Configure MTF-02 for continuous measurement mode
    mtf02_lidar.write(b'\x5A\x05\x07\x01\x00\x63')  # Start continuous measurement
    debug_print("MTF-02 LiDAR initialized successfully")
except Exception as e:
    debug_print(f"MTF-02 LiDAR initialization failed: {str(e)}")
    mtf02_lidar = None

try:
    # Initialize Firebase
    cred = credentials.Certificate("/home/admin/water-level-monitoring-12caa-firebase-adminsdk-fbsvc-c68ba799cb.json")
    initialize_app(cred, {
        "databaseURL": "https://water-level-monitoring-12caa-default-rtdb.asia-southeast1.firebasedatabase.app"
    })
    debug_print("Firebase initialized successfully")
except Exception as e:
    debug_print(f"Firebase initialization failed: {str(e)}")


commands_ref = db.reference("commands")
status_ref = db.reference("status")
detections_ref = db.reference("detections")
scans_ref = db.reference("scans")
sealant_ref = db.reference("sealant_status")
settings_ref = db.reference("sealant_settings")
lidar_ref = db.reference("lidar_data")


critical_cracks_count = 0
scan_start_time = None
current_speed = 50
is_dispensing = False
last_detection_time = time.time()
current_lidar_distance = 0  
current_optical_flow = (0, 0)  


frame_buffer = None
frame_lock = Lock()
detection_queue = Queue(maxsize=1)  
current_frame_time = time.time()


def parse_mtf02_data(data):
    """
    Parse MTF-02 LiDAR data packet
    Packet structure: 0x5A, 0x5A, Dist_L, Dist_H, Strength_L, Strength_H, Mode, CheckSum
    Returns: distance_mm, signal_strength
    """
    try:
        if len(data) >= 8 and data[0] == 0x5A and data[1] == 0x5A:
            distance_mm = (data[3] << 8) + data[2]  
            signal_strength = (data[5] << 8) + data[4] 
            
            # Validate data
            if distance_mm > 0 and distance_mm < 12000:  
                return distance_mm, signal_strength
        return None, None
    except Exception as e:
        debug_print(f"MTF-02 data parsing error: {str(e)}")
        return None, None

def read_mtf02_distance():
    
    global current_lidar_distance
    
    if mtf02_lidar is None:
        return None
    
    try:
        
        if mtf02_lidar.in_waiting >= 8:
            data = mtf02_lidar.read(8)
            distance_mm, strength = parse_mtf02_data(data)
            
            if distance_mm is not None and strength is not None:
                if strength > 100: 
                    current_lidar_distance = distance_mm
                    debug_print(f"MTF-02 Distance: {distance_mm}mm, Strength: {strength}")
                    return distance_mm
                else:
                    debug_print(f"MTF-02 signal too weak: {strength}")
        
        return None
        
    except Exception as e:
        debug_print(f"MTF-02 reading error: {str(e)}")
        return None

def calculate_optical_flow(prev_frame, current_frame, lidar_distance):
  
    try:
        if prev_frame is None or current_frame is None:
            return (0, 0)
        
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_RGB2GRAY)
        current_gray = cv2.cvtColor(current_frame, cv2.COLOR_RGB2GRAY)
        
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, current_gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        
        flow_x = np.mean(flow[..., 0])
        flow_y = np.mean(flow[..., 1])
        
        
        if lidar_distance > 0:
           
            focal_length_px = 800
            mm_per_pixel = (3.68 * lidar_distance) / (focal_length_px * 640)
            flow_x_mm = flow_x * mm_per_pixel
            flow_y_mm = flow_y * mm_per_pixel
            debug_print(f"Optical Flow - X: {flow_x_mm:.2f}mm, Y: {flow_y_mm:.2f}mm")
        
        return (flow_x, flow_y)
        
    except Exception as e:
        debug_print(f"Optical flow calculation error: {str(e)}")
        return (0, 0)

def calculate_crack_dimensions(crack_bbox, lidar_distance, optical_flow):
   
    try:
        x1, y1, x2, y2 = crack_bbox
        
        
        focal_length_px = 800 
        sensor_width_mm = 3.68 
        image_width_px = 640    
        
        if lidar_distance > 0:
           
            mm_per_pixel = (sensor_width_mm * lidar_distance) / (focal_length_px * image_width_px)
        else:
           
            mm_per_pixel = 0.1  
        
        
        pixel_width = x2 - x1
        pixel_height = y2 - y1
        
      
        motion_compensation_x = abs(optical_flow[0]) * 0.1 
        motion_compensation_y = abs(optical_flow[1]) * 0.1
        
        width_mm = (pixel_width - motion_compensation_x) * mm_per_pixel
        depth_mm = (pixel_height - motion_compensation_y) * mm_per_pixel
        
        
        width_mm = max(0, width_mm)
        depth_mm = max(0, depth_mm)
        area_mm2 = width_mm * depth_mm
        
        debug_print(f"Crack dimensions - Width: {width_mm:.2f}mm, Depth: {depth_mm:.2f}mm, Area: {area_mm2:.2f}mm²")
        debug_print(f"Motion compensation - X: {motion_compensation_x:.2f}, Y: {motion_compensation_y:.2f}")
        
        return width_mm, depth_mm, area_mm2
        
    except Exception as e:
        debug_print(f"Crack dimension calculation error: {str(e)}")
        return 0, 0, 0

def lidar_worker():
    """Background thread for continuous MTF-02 LiDAR reading"""
    global current_lidar_distance
    
    debug_print("MTF-02 LiDAR worker started")
    
    while True:
        try:
            distance = read_mtf02_distance()
            if distance is not None:
               
                lidar_ref.update({
                    'distance_mm': distance,
                    'timestamp': datetime.now().isoformat(),
                    'sensor_type': 'MTF-02'
                })
            
            time.sleep(0.05)  
            
        except Exception as e:
            debug_print(f"MTF-02 LiDAR worker error: {str(e)}")
            time.sleep(1)


lidar_thread = Thread(target=lidar_worker)
lidar_thread.daemon = True
if mtf02_lidar:
    lidar_thread.start()


def detection_worker():
    global frame_buffer, current_frame_time, current_optical_flow
    
    try:
      
        model = YOLOv5("/home/admin/best.pt", device='cpu')
        model.conf = 0.5
        model.iou = 0.45
        
        debug_print("Detection worker with optical flow started")
        
        prev_frame = None
        
        while True:
            start_time = time.time()
            
            
            with frame_lock:
                if frame_buffer is None:
                    time.sleep(0.01)
                    continue
                
                frame = frame_buffer.copy()
                frame_time = current_frame_time
            
            
            if prev_frame is not None:
                current_optical_flow = calculate_optical_flow(prev_frame, frame, current_lidar_distance)
            
            prev_frame = frame.copy()
            
            
            lidar_distance = current_lidar_distance
            
           
            results = model.predict(frame)
            detections = results.pandas().xyxy[0]
            
           
            threshold = settings_ref.child('threshold').get() or 5
            critical_cracks = []
            
            for _, detection in detections.iterrows():
                if detection['name'] == 'Crack' and detection['confidence'] > 0.5:
                    x1, y1, x2, y2 = map(int, detection[['xmin','ymin','xmax','ymax']])
                    
                    
                    width_mm, depth_mm, area_mm2 = calculate_crack_dimensions(
                        (x1, y1, x2, y2), lidar_distance, current_optical_flow
                    )
                    
                    if depth_mm >= threshold:
                        critical_cracks.append({
                            'coords': (x1, y1, x2, y2),
                            'depth': depth_mm,
                            'width': width_mm,
                            'area': area_mm2,
                            'distance': lidar_distance,
                            'optical_flow': current_optical_flow,
                            'confidence': detection['confidence']
                        })
            
            # Put results in queue (replace if queue full)
            if not detection_queue.empty():
                try:
                    detection_queue.get_nowait()
                except:
                    pass
            
            detection_queue.put({
                'critical_cracks': critical_cracks,
                'frame_time': frame_time,
                'processing_time': time.time() - start_time,
                'lidar_distance': lidar_distance,
                'optical_flow': current_optical_flow
            })
            
    except Exception as e:
        debug_print(f"Detection worker error: {str(e)}")


detection_thread = Thread(target=detection_worker)
detection_thread.daemon = True
detection_thread.start()


def generate_frames():
    global frame_buffer, current_frame_time, critical_cracks_count, is_dispensing, last_detection_time
    
    stop_until = 0
    last_frame_time = time.time()
    
    while True:
        try:
            current_time = time.time()
            
            
            if current_time < stop_until:
                if not status_ref.get().get('stopped', False):
                    status_ref.update({'stopped': True})
                    stop_motors()
                    is_dispensing = True
                time.sleep(0.01)
                continue
            elif status_ref.get().get('stopped', False):
                status_ref.update({'stopped': False})
                is_dispensing = False
                if status_ref.get().get('scanning', False):
                    move_forward(current_speed)
            
          
            ret, frame = camera.read()
            if not ret:
                debug_print("Failed to capture frame from camera")
                break
            
            current_frame_time = time.time()
            frame_interval = current_frame_time - last_frame_time
            last_frame_time = current_frame_time
            
           
            with frame_lock:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_buffer = rgb_frame
            
            
            detections = None
            if not detection_queue.empty():
                detections = detection_queue.get_nowait()
                last_detection_time = time.time()
                debug_print(f"Detection latency: {time.time() - detections['frame_time']:.3f}s")
                debug_print(f"Processing time: {detections['processing_time']:.3f}s")
                debug_print(f"MTF-02 Distance: {detections.get('lidar_distance', 0)}mm")
                debug_print(f"Optical Flow: {detections.get('optical_flow', (0, 0))}")
            
           
            if status_ref.get().get('scanning', False) and detections:
                frame_critical = 0
                
                for crack in detections['critical_cracks']:
                    x1, y1, x2, y2 = crack['coords']
                    depth = crack['depth']
                    width = crack['width']
                    area = crack['area']
                    
                    frame_critical += 1
                    color = (0, 0, 255)  # Red
                    
                 
                    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                    cv2.putText(frame, f"{depth:.1f}mm", (x1, y1-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    cv2.putText(frame, f"{width:.1f}mmW", (x1, y1-30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                  
                    if current_time >= stop_until:
                        stop_until = current_time + 2
                        stop_motors()
                        is_dispensing = True
                        
                       
                        amount = min(20, max(3, int(area / 8))) 
                        if dispense_sealant(amount):
                            update_sealant_status()
                            db.reference('sealant_events').push({
                                'type': 'auto_dispense',
                                'amount': amount,
                                'crack_width': width,
                                'crack_depth': depth,
                                'crack_area': area,
                                'lidar_distance': crack['distance'],
                                'optical_flow': crack['optical_flow'],
                                'timestamp': datetime.now().isoformat(),
                                'sensor': 'MTF-02_with_optical_flow'
                            })
                
                # Update critical count
                critical_cracks_count += frame_critical
                detections_ref.update({
                    'critical_count': critical_cracks_count,
                    'timestamp': datetime.now().isoformat(),
                    'last_lidar_distance': detections.get('lidar_distance', 0),
                    'optical_flow': detections.get('optical_flow', (0, 0))
                })
            
            # Add visual indicators
            if status_ref.get().get('scanning', False):
                cv2.putText(frame, "AUTO-SCAN MODE", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"SPEED: {current_speed}%", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, f"FPS: {1/frame_interval:.1f}", (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(frame, f"DETECT: {time.time()-last_detection_time:.2f}s", (10, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(frame, f"MTF-02: {current_lidar_distance}mm", (10, 150),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
                cv2.putText(frame, f"FLOW: {current_optical_flow[0]:.1f},{current_optical_flow[1]:.1f}", (10, 180),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 255, 0), 2)
                
                if is_dispensing:
                    cv2.putText(frame, "DISPENSING SEALANT", (frame.shape[1]//2 - 150, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), 10)
            
            # Encode and yield the frame
            ret, buffer = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            
        except Exception as e:
            debug_print(f"Video streaming error: {str(e)}")
            break

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

# ===== CORE FUNCTIONS =====
def set_motors(left_fwd, left_bwd, right_fwd, right_bwd, left_pwm=None, right_pwm=None):
    try:
        GPIO.output(MOTOR_LEFT_FWD, left_fwd)
        GPIO.output(MOTOR_LEFT_BWD, left_bwd)
        GPIO.output(MOTOR_RIGHT_FWD, right_fwd)
        GPIO.output(MOTOR_RIGHT_BWD, right_bwd)
        
        if left_pwm is not None and right_pwm is not None:
            try:
                motor_arduino.write(f"PWM:{left_pwm},{right_pwm}\n".encode())
            except Exception as e:
                debug_print(f"Motor PWM Arduino communication error: {str(e)}")
                
        debug_print(f"Motors set to LF:{left_fwd}, LB:{left_bwd}, RF:{right_fwd}, RB:{right_bwd}")
    except Exception as e:
        debug_print(f"Motor control error: {str(e)}")

def move_forward(speed=None):
    global current_speed
    if speed is not None:
        current_speed = max(0, min(100, speed))
    
    debug_print(f"Moving forward at {current_speed}% speed")
    pwm_value = int(current_speed * 2.55)
    set_motors(GPIO.HIGH, GPIO.LOW, GPIO.HIGH, GPIO.LOW, pwm_value, pwm_value)
    
    try:
        motor_arduino.write(f"F:{pwm_value}\n".encode())
    except Exception as e:
        debug_print(f"Motor Arduino communication error: {str(e)}")

def move_backward(speed=None):
    global current_speed
    if speed is not None:
        current_speed = max(0, min(100, speed))
    
    debug_print(f"Moving backward at {current_speed}% speed")
    pwm_value = int(current_speed * 2.55)
    set_motors(GPIO.LOW, GPIO.HIGH, GPIO.LOW, GPIO.HIGH, pwm_value, pwm_value)
    
    try:
        motor_arduino.write(f"B:{pwm_value}\n".encode())
    except Exception as e:
        debug_print(f"Motor Arduino communication error: {str(e)}")

def turn_left(speed=None):
    global current_speed
    if speed is not None:
        current_speed = max(0, min(100, speed))
    
    debug_print(f"Turning left at {current_speed}% speed")
    pwm_value = int(current_speed * 2.55)
    set_motors(GPIO.LOW, GPIO.HIGH, GPIO.HIGH, GPIO.LOW, pwm_value, pwm_value)
    
    try:
        motor_arduino.write(f"L:{pwm_value}\n".encode())
    except Exception as e:
        debug_print(f"Motor Arduino communication error: {str(e)}")

def turn_right(speed=None):
    global current_speed
    if speed is not None:
        current_speed = max(0, min(100, speed))
    
    debug_print(f"Turning right at {current_speed}% speed")
    pwm_value = int(current_speed * 2.55)
    set_motors(GPIO.HIGH, GPIO.LOW, GPIO.LOW, GPIO.HIGH, pwm_value, pwm_value)
    
    try:
        motor_arduino.write(f"R:{pwm_value}\n".encode())
    except Exception as e:
        debug_print(f"Motor Arduino communication error: {str(e)}")

def stop_motors():
    debug_print("Stopping motors")
    set_motors(GPIO.LOW, GPIO.LOW, GPIO.LOW, GPIO.LOW, 0, 0)
    try:
        motor_arduino.write(b'S')
    except Exception as e:
        debug_print(f"Motor Arduino communication error: {str(e)}")

def measure_distance():
    """Measure distance using ultrasonic sensor (returns cm)"""
    try:
        GPIO.output(ULTRASONIC_TRIG, False)
        time.sleep(0.1)
        
        GPIO.output(ULTRASONIC_TRIG, True)
        time.sleep(0.00001)
        GPIO.output(ULTRASONIC_TRIG, False)
        
        pulse_start = time.time()
        pulse_end = time.time()
        
        timeout = time.time() + 0.1
        while GPIO.input(ULTRASONIC_ECHO) == 0 and time.time() < timeout:
            pulse_start = time.time()
        
        timeout = time.time() + 0.1
        while GPIO.input(ULTRASONIC_ECHO) == 1 and time.time() < timeout:
            pulse_end = time.time()
        
        pulse_duration = pulse_end - pulse_start
        distance = pulse_duration * 17150
        distance = round(distance, 2)
        
        if distance < 2 or distance > SEALANT_TANK_HEIGHT_CM:
            debug_print(f"Invalid distance reading: {distance}cm, using max height")
            distance = SEALANT_TANK_HEIGHT_CM
        
        debug_print(f"Ultrasonic distance measured: {distance}cm")
        return distance
    except Exception as e:
        debug_print(f"Ultrasonic measurement error: {str(e)}")
        return SEALANT_TANK_HEIGHT_CM

def get_sealant_level(distance):
    """Calculate sealant level percentage based on ultrasonic reading"""
    try:
        level = max(0, min(100, 100 - (distance / SEALANT_TANK_HEIGHT_CM * 100)))
        level = round(level, 1)
        debug_print(f"Sealant level calculated: {level}% (from {distance}cm)")
        return level
    except Exception as e:
        debug_print(f"Sealant level calculation error: {str(e)}")
        return 0

def dispense_sealant(amount_ml):
    """Send command to Arduino to dispense sealant"""
    try:
        debug_print(f"Dispensing {amount_ml}ml of sealant")
        sealant_arduino.write(f"SEAL:{amount_ml}\n".encode())
        time.sleep(0.5)
        if sealant_arduino.in_waiting:
            response = sealant_arduino.readline().decode().strip()
            debug_print(f"Sealant dispenser response: {response}")
            if response == "DONE":
                return True
        debug_print("No valid response from sealant dispenser")
        return False
    except Exception as e:
        debug_print(f"Sealant dispense error: {str(e)}")
        return False

def update_sealant_status():
    """Update sealant level and status in Firebase"""
    try:
        distance = measure_distance()
        level = get_sealant_level(distance)
        
        debug_print(f"Updating sealant status - Distance: {distance}cm, Level: {level}%")
        
        db.reference('sensor/sealant_level').set(distance)
        
        sealant_ref.update({
            'level': level,
            'last_updated': datetime.now().isoformat(),
            'status': 'ACTIVE' if level > 10 else 'INACTIVE'
        })
        debug_print("Sealant status updated in Firebase")
        return level
    except Exception as e:
        debug_print(f"Sealant status update error: {str(e)}")
        return 0

def handle_command(event):
    """Process incoming Firebase commands"""
    global critical_cracks_count, scan_start_time, current_speed
    
    try:
        cmd = event.data
        if not cmd:
            debug_print("Received empty command")
            return
        
        command = cmd.get('command')
        debug_print(f"Processing command: {command}")
        
        if command == 'forward':
            move_forward(cmd.get('speed', current_speed))
        elif command == 'backward':
            move_backward(cmd.get('speed', current_speed))
        elif command == 'left':
            turn_left(cmd.get('speed', current_speed))
        elif command == 'right':
            turn_right(cmd.get('speed', current_speed))
        elif command == 'stop':
            stop_motors()
        elif command == 'start_scan':
            start_scanning()
        elif command == 'stop_scan':
            stop_scanning()
        elif command == 'set_speed':
            new_speed = cmd.get('speed', current_speed)
            current_speed = max(0, min(100, new_speed))
            debug_print(f"Speed set to {current_speed}%")
            if status_ref.get().get('scanning', False):
                move_forward(current_speed)
        elif command == 'dispense_sealant':
            mode = cmd.get('mode', 'auto')
            debug_print(f"Dispense sealant in {mode} mode")
            if mode == 'manual':
                if dispense_sealant(5):
                    update_sealant_status()
                    db.reference('sealant_events').push({
                        'type': 'manual_dispense',
                        'amount': 5,
                        'timestamp': datetime.now().isoformat()
                    })
            elif mode == 'auto':
                crack_width = cmd.get('crack_width', 0)
                crack_depth = cmd.get('crack_depth', 0)
                amount = min(20, max(3, int((crack_width * crack_depth) / 8)))
                debug_print(f"Auto-dispensing {amount}ml for crack {crack_width}mm x {crack_depth}mm")
                if dispense_sealant(amount):
                    update_sealant_status()
                    db.reference('sealant_events').push({
                        'type': 'auto_dispense',
                        'amount': amount,
                        'crack_width': crack_width,
                        'crack_depth': crack_depth,
                        'timestamp': datetime.now().isoformat()
                    })
        debug_print(f"Command {command} processed successfully")
    except Exception as e:
        debug_print(f"Command handling error: {str(e)}")

def start_scanning():
    """Begin automated scanning process"""
    global critical_cracks_count, scan_start_time
    
    try:
        debug_print("Starting scanning process")
        critical_cracks_count = 0
        scan_start_time = datetime.now()
        
        status_ref.update({
            'mode': 'Auto-Scan',
            'scanning': True,
            'stopped': False,
            'last_update': datetime.now().isoformat()
        })
        
        move_forward(current_speed)
        
        threshold = settings_ref.child('threshold').get() or 5
        debug_print(f"Scanning with threshold: {threshold}mm")
        
        detections_ref.update({
            'critical_count': 0,
            'timestamp': datetime.now().isoformat()
        })
        
        debug_print("Scanning started with fresh crack count")
    except Exception as e:
        debug_print(f"Scanning error: {str(e)}")
        status_ref.update({
            'mode': 'Manual',
            'scanning': False,
            'stopped': False,
            'last_update': datetime.now().isoformat()
        })

def stop_scanning():
    """End scanning session and save results"""
    global critical_cracks_count, scan_start_time
    
    try:
        debug_print("Stopping scanning process")
        stop_motors()
        
        current_level = update_sealant_status()
        sealant_used = 100 - current_level
        
        scan_duration = (datetime.now() - scan_start_time).total_seconds() if scan_start_time else 0
        scan_start_time = None
        
        debug_print(f"Final scan results - Critical Cracks: {critical_cracks_count}, Sealant Used: {sealant_used}%")
        
        if critical_cracks_count >= 5:
            result = 'CRITICAL'
            recommendation = 'Immediate repair needed'
        elif critical_cracks_count >= 1:
            result = 'WARNING'
            recommendation = 'Schedule maintenance'
        else:
            result = 'OK'
            recommendation = 'No action needed'
        
        debug_print(f"Scan result: {result}")
        
        scan_data = {
            'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'result': result,
            'message': f"Found {critical_cracks_count} critical cracks exceeding threshold",
            'critical_cracks': critical_cracks_count,
            'severity': 'Critical' if result == 'CRITICAL' else 'Warning' if result == 'WARNING' else 'None',
            'recommendation': recommendation,
            'sealant_used': sealant_used,
            'duration_seconds': scan_duration,
            'timestamp': datetime.now().isoformat(),
            'status': 'complete',
            'sensor_used': 'MTF-02_LiDAR_with_optical_flow'
        }
        
        scan_ref = scans_ref.push(scan_data)
        time.sleep(1)
        
        status_ref.update({
            'mode': 'Manual',
            'scanning': False,
            'stopped': False,
            'last_update': datetime.now().isoformat(),
            'last_scan_id': scan_ref.key
        })
        
        critical_cracks_count = 0
        detections_ref.update({
            'critical_count': 0,
            'timestamp': datetime.now().isoformat()
        })
        
        debug_print("Scanning stopped and results saved")
    except Exception as e:
        debug_print(f"Error stopping scan: {str(e)}")
        status_ref.update({
            'mode': 'Manual',
            'scanning': False,
            'stopped': False,
            'last_update': datetime.now().isoformat()
        })

# ===== MAIN PROGRAM =====
if __name__ == "__main__":
    try:
        debug_print("Starting main program")
        
        # Start Flask server in a separate thread
        flask_thread = Thread(target=lambda: app.run(host='0.0.0.0', port=5000, threaded=True))
        flask_thread.daemon = True
        flask_thread.start()
        debug_print("Flask server started on port 5000")
        
        # Initialize system status
        status_ref.update({
            'connected': True,
            'mode': 'Manual',
            'scanning': False,
            'stopped': False,
            'last_update': datetime.now().isoformat(),
            'current_speed': current_speed
        })
        
        # Initialize sealant settings
        settings_ref.update({
            'threshold': 5,
            'auto_mode': True
        })
        
        # Initial sealant status update
        update_sealant_status()
        
        # Set up Firebase command listener
        commands_listener = commands_ref.listen(handle_command)
        debug_print("Firebase command listener started")
        
        try:
            print("Robot control system ready. Listening for commands...")
            print(f"Video stream available at: http://[YOUR_RPI_IP]:5000/video_feed")
            print(f"MTF-02 LiDAR integration: {'ACTIVE' if mtf02_lidar else 'INACTIVE'}")
            while True:
                # Maintain connection heartbeat
                status_ref.update({
                    'last_update': datetime.now().isoformat(),
                    'current_speed': current_speed
                })
                time.sleep(1)
                
        except KeyboardInterrupt:
            debug_print("Keyboard interrupt received")
            commands_listener.close()
            GPIO.cleanup()
            camera.release()
            if mtf02_lidar:
                mtf02_lidar.write(b'\x5A\x05\x07\x00\x00\x62')  # Stop continuous measurement
                mtf02_lidar.close()
            status_ref.update({'connected': False})
            debug_print("System shutdown complete")
            
    except Exception as e:
        debug_print(f"Main program error: {str(e)}")
        try:
            commands_listener.close()
        except:
            pass
        GPIO.cleanup()
        camera.release()
        if mtf02_lidar:
            mtf02_lidar.close()
        status_ref.update({'connected': False})