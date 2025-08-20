import cv2
import numpy as np
import os
import json
import pandas as pd
import threading
import time
from datetime import datetime
import math
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.animation import FuncAnimation
import queue
from collections import deque, Counter

class MaizeDiseaseDetector:
    def __init__(self):
        self.cap = None
        self.class_names = [
            'Healthy',
            'Common Rust',
            'Gray Leaf Spot',
            'Blight',
            'Unknown Disease'
        ]
        
        # Disease information with detailed descriptions
        self.disease_info = {
            'Healthy': {
                'description': 'Plant shows vibrant green color, no visible spots',
                'treatment': 'Continue regular care and monitoring',
                'severity': 'None',
                'color': (0, 255, 0),  # Green
                'symptoms': ['Vibrant green leaves', 'No discoloration', 'Uniform texture'],
                'prevention': 'Maintain proper spacing and watering',
                'economic_impact': 'No yield loss expected'
            },
            'Common Rust': {
                'description': 'Rust-colored pustules on leaf surface',
                'treatment': 'Apply fungicide (Propiconazole), improve air circulation',
                'severity': 'Medium',
                'color': (0, 165, 255),  # Orange
                'symptoms': ['Orange/rust spots', 'Raised pustules', 'Scattered pattern'],
                'prevention': 'Use resistant varieties, proper field sanitation',
                'economic_impact': '10-25% yield loss if untreated'
            },
            'Gray Leaf Spot': {
                'description': 'Gray rectangular spots with dark borders',
                'treatment': 'Use resistant varieties, crop rotation, fungicide application',
                'severity': 'High',
                'color': (128, 128, 128),  # Gray
                'symptoms': ['Gray rectangular spots', 'Dark borders', 'Leaf yellowing'],
                'prevention': 'Crop rotation, residue management, resistant hybrids',
                'economic_impact': '15-40% yield loss possible'
            },
            'Blight': {
                'description': 'Brown/yellow patches, leaf wilting',
                'treatment': 'Remove affected parts, apply fungicide (Mancozeb)',
                'severity': 'High',
                'color': (0, 255, 255),  # Yellow
                'symptoms': ['Yellow/brown patches', 'Leaf curling', 'Rapid spread'],
                'prevention': 'Proper drainage, avoid overhead irrigation',
                'economic_impact': '20-50% yield loss if severe'
            },
            'Unknown Disease': {
                'description': 'Symptoms not matching known diseases',
                'treatment': 'Consult agricultural specialist for diagnosis',
                'severity': 'Unknown',
                'color': (128, 128, 128),  # Gray
                'symptoms': ['Unclear symptoms', 'Mixed indicators', 'Needs expert evaluation'],
                'prevention': 'Regular monitoring and professional consultation',
                'economic_impact': 'Variable, requires assessment'
            }
        }
        
        # Detection history and analytics
        self.detection_history = []
        self.history_size = 10
        self.session_detections = deque(maxlen=1000)
        self.hourly_stats = {}
        
        # Dashboard data queues
        self.frame_queue = queue.Queue(maxsize=5)
        self.detection_queue = queue.Queue()
        
        # Session statistics
        self.session_start = datetime.now()
        self.total_scans = 0
        self.disease_counts = Counter()
        
    def init_camera(self, camera_index=0):
        """Initialize camera with multiple fallback options"""
        camera_backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        
        for backend in camera_backends:
            try:
                print(f"Trying camera with backend {backend}...")
                self.cap = cv2.VideoCapture(camera_index, backend)
                
                if not self.cap.isOpened():
                    continue
                    
                # Test if we can read frames
                ret, frame = self.cap.read()
                if not ret:
                    self.cap.release()
                    continue
                    
                # Set optimal camera properties
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.cap.set(cv2.CAP_PROP_FPS, 30)
                
                print(f"Camera initialized successfully with backend {backend}")
                return True
                
            except Exception as e:
                print(f"Backend {backend} failed: {e}")
                continue
        
        # Try different camera indices
        print("Trying different camera indices...")
        for i in range(0, 5):
            try:
                self.cap = cv2.VideoCapture(i)
                if self.cap.isOpened():
                    ret, frame = self.cap.read()
                    if ret:
                        print(f"Found working camera at index {i}")
                        return True
                    self.cap.release()
            except:
                continue
        
        print("ERROR: No working camera found!")
        return False
    
    def analyze_color_distribution(self, image):
        """Analyze color distribution in the image"""
        try:
            # Convert to different color spaces for analysis
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            
            # Define more precise color ranges for maize diseases
            color_ranges = {
                'healthy_green': {
                    'hsv_lower': np.array([35, 40, 40]),
                    'hsv_upper': np.array([80, 255, 255]),
                    'weight': 1.0
                },
                'rust_orange': {
                    'hsv_lower': np.array([8, 100, 100]),
                    'hsv_upper': np.array([25, 255, 255]),
                    'weight': 1.2
                },
                'gray_spots': {
                    'hsv_lower': np.array([0, 0, 80]),
                    'hsv_upper': np.array([180, 50, 180]),
                    'weight': 1.1
                },
                'blight_yellow': {
                    'hsv_lower': np.array([20, 100, 100]),
                    'hsv_upper': np.array([35, 255, 255]),
                    'weight': 1.0
                },
                'brown_damage': {
                    'hsv_lower': np.array([5, 50, 20]),
                    'hsv_upper': np.array([15, 255, 150]),
                    'weight': 0.9
                }
            }
            
            # Calculate color ratios
            total_pixels = image.shape[0] * image.shape[1]
            color_stats = {}
            
            for color_name, range_info in color_ranges.items():
                mask = cv2.inRange(hsv, range_info['hsv_lower'], range_info['hsv_upper'])
                pixel_count = np.sum(mask > 0)
                ratio = (pixel_count / total_pixels) * range_info['weight']
                color_stats[color_name] = ratio
            
            # Additional texture analysis
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Calculate texture features
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()  # Edge density
            
            # Calculate brightness and contrast
            brightness = np.mean(gray)
            contrast = np.std(gray)
            
            return {
                'colors': color_stats,
                'texture_variance': laplacian_var,
                'brightness': brightness,
                'contrast': contrast,
                'hsv_mean': np.mean(hsv, axis=(0,1))
            }
            
        except Exception as e:
            print(f"Error in color analysis: {e}")
            return None
    
    def advanced_disease_detection(self, features):
        """Advanced rule-based disease detection"""
        try:
            if features is None:
                return 'Unknown Disease', 0.0
            
            colors = features['colors']
            texture_var = features['texture_variance']
            brightness = features['brightness']
            contrast = features['contrast']
            
            # Decision logic with multiple criteria
            confidence_scores = {}
            
            # Healthy detection
            if (colors['healthy_green'] > 0.4 and 
                colors['rust_orange'] < 0.1 and 
                colors['gray_spots'] < 0.15 and
                texture_var > 100):  # Good texture indicates healthy leaf
                confidence_scores['Healthy'] = min(colors['healthy_green'] * 1.5, 1.0)
            
            # Common Rust detection
            rust_score = 0
            if colors['rust_orange'] > 0.12:
                rust_score += colors['rust_orange'] * 2
            if colors['brown_damage'] > 0.1:
                rust_score += colors['brown_damage'] * 1.5
            if texture_var > 200:  # Pustules create texture
                rust_score += 0.2
            confidence_scores['Common Rust'] = min(rust_score, 1.0)
            
            # Gray Leaf Spot detection
            gray_score = 0
            if colors['gray_spots'] > 0.2:
                gray_score += colors['gray_spots'] * 2
            if contrast > 50:  # High contrast from spots
                gray_score += 0.3
            if brightness < 120:  # Darker overall appearance
                gray_score += 0.2
            confidence_scores['Gray Leaf Spot'] = min(gray_score, 1.0)
            
            # Blight detection
            blight_score = 0
            if colors['blight_yellow'] > 0.2:
                blight_score += colors['blight_yellow'] * 2
            if colors['brown_damage'] > 0.15:
                blight_score += colors['brown_damage'] * 1.5
            if brightness > 140:  # Often brighter due to yellowing
                blight_score += 0.2
            confidence_scores['Blight'] = min(blight_score, 1.0)
            
            # Find the disease with highest confidence
            if confidence_scores:
                best_disease = max(confidence_scores.keys(), key=lambda x: confidence_scores[x])
                best_confidence = confidence_scores[best_disease]
                
                # Only return if confidence is above threshold
                if best_confidence > 0.3:
                    return best_disease, best_confidence
            
            return 'Unknown Disease', 0.5
            
        except Exception as e:
            print(f"Error in disease detection: {e}")
            return 'Unknown Disease', 0.0
    
    def update_detection_history(self, disease, confidence):
        """Update detection history for smoothing"""
        self.detection_history.append((disease, confidence))
        if len(self.detection_history) > self.history_size:
            self.detection_history.pop(0)
            
        # Update session statistics
        self.total_scans += 1
        self.disease_counts[disease] += 1
        
        # Store detection with timestamp
        detection_record = {
            'timestamp': datetime.now(),
            'disease': disease,
            'confidence': confidence,
            'hour': datetime.now().hour
        }
        self.session_detections.append(detection_record)
        
        # Update hourly stats
        hour = datetime.now().hour
        if hour not in self.hourly_stats:
            self.hourly_stats[hour] = Counter()
        self.hourly_stats[hour][disease] += 1
    
    def get_smooth_prediction(self):
        """Get smoothed prediction from history"""
        if not self.detection_history:
            return 'Unknown Disease', 0.0
        
        # Count occurrences of each disease
        disease_votes = {}
        total_confidence = {}
        
        for disease, confidence in self.detection_history:
            if disease not in disease_votes:
                disease_votes[disease] = 0
                total_confidence[disease] = 0
            disease_votes[disease] += 1
            total_confidence[disease] += confidence
        
        # Find most frequent disease
        most_frequent = max(disease_votes.keys(), key=lambda x: disease_votes[x])
        avg_confidence = total_confidence[most_frequent] / disease_votes[most_frequent]
        
        return most_frequent, avg_confidence
    
    def draw_enhanced_ui(self, frame, disease, confidence, features):
        """Draw enhanced user interface"""
        try:
            info = self.disease_info.get(disease, self.disease_info['Unknown Disease'])
            h, w = frame.shape[:2]
            
            # Create semi-transparent overlay for info panel
            overlay = frame.copy()
            cv2.rectangle(overlay, (10, 10), (w-10, 200), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
            
            # Title
            cv2.putText(frame, "Happy's Maize Disease Detection System", (20, 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Disease name with colored background
            disease_color = info['color']
            cv2.rectangle(frame, (18, 45), (350, 75), disease_color, -1)
            cv2.putText(frame, f"Disease: {disease}", (25, 65), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            
            # Confidence bar
            bar_width = int(300 * confidence)
            cv2.rectangle(frame, (360, 45), (660, 75), (50, 50, 50), -1)
            cv2.rectangle(frame, (360, 45), (360 + bar_width, 75), disease_color, -1)
            cv2.putText(frame, f"{confidence:.1%}", (665, 65), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Severity indicator
            severity_color = (0, 255, 0) if info['severity'] == 'None' else \
                           (0, 165, 255) if info['severity'] == 'Medium' else \
                           (0, 0, 255) if info['severity'] == 'High' else (128, 128, 128)
            cv2.putText(frame, f"Severity: {info['severity']}", (20, 95), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, severity_color, 2)
            
            # Symptoms
            cv2.putText(frame, "Symptoms:", (20, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            for i, symptom in enumerate(info['symptoms'][:2]):  # Show first 2 symptoms
                cv2.putText(frame, f"• {symptom}", (30, 140 + i*15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
            
            # Treatment
            cv2.putText(frame, f"Treatment: {info['treatment'][:50]}", (20, 175), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 255, 150), 1)
            
            # Session stats
            session_time = (datetime.now() - self.session_start).total_seconds() / 60
            cv2.putText(frame, f"Session: {session_time:.1f}min | Scans: {self.total_scans}", 
                       (w-250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            # Timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, timestamp, (w-200, h-40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
            
            # Instructions
            cv2.putText(frame, "Controls: 's'=Save | 'q'=Quit | 'd'=Dashboard | 'r'=Report", 
                       (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
        except Exception as e:
            print(f"Error drawing UI: {e}")
    
    def save_detection(self, frame, disease, confidence, features=None):
        """Save detection with enhanced metadata"""
        try:
            os.makedirs('detection_results', exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"detection_results/detection_{timestamp}.jpg"
            
            # Save image
            cv2.imwrite(filename, frame)
            
            # Save detailed metadata
            info_file = f"detection_results/detection_{timestamp}.json"
            detection_data = {
                'timestamp': timestamp,
                'disease': disease,
                'confidence': float(confidence),
                'severity': self.disease_info[disease]['severity'],
                'treatment': self.disease_info[disease]['treatment'],
                'symptoms': self.disease_info[disease]['symptoms'],
                'prevention': self.disease_info[disease]['prevention'],
                'economic_impact': self.disease_info[disease]['economic_impact'],
                'image_file': filename,
                'color_analysis': features['colors'] if features and 'colors' in features else None,
                'brightness': float(features['brightness']) if features else None,
                'contrast': float(features['contrast']) if features else None
            }
            
            with open(info_file, 'w') as f:
                json.dump(detection_data, f, indent=2)
            
            return filename
            
        except Exception as e:
            print(f"Error saving detection: {e}")
            return None
    
    def generate_excel_report(self):
        """Generate comprehensive Excel report for farmers"""
        try:
            os.makedirs('reports', exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"reports/happy_maize_report_{timestamp}.xlsx"
            
            # Create Excel writer
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                
                # Session Summary Sheet
                session_data = {
                    'Metric': [
                        'Session Start Time',
                        'Session Duration (minutes)',
                        'Total Scans',
                        'Healthy Plants',
                        'Common Rust Cases',
                        'Gray Leaf Spot Cases',
                        'Blight Cases',
                        'Unknown Disease Cases',
                        'Most Common Disease',
                        'Health Rate (%)'
                    ],
                    'Value': [
                        self.session_start.strftime("%Y-%m-%d %H:%M:%S"),
                        f"{(datetime.now() - self.session_start).total_seconds() / 60:.1f}",
                        self.total_scans,
                        self.disease_counts.get('Healthy', 0),
                        self.disease_counts.get('Common Rust', 0),
                        self.disease_counts.get('Gray Leaf Spot', 0),
                        self.disease_counts.get('Blight', 0),
                        self.disease_counts.get('Unknown Disease', 0),
                        self.disease_counts.most_common(1)[0][0] if self.disease_counts else 'None',
                        f"{(self.disease_counts.get('Healthy', 0) / max(self.total_scans, 1) * 100):.1f}"
                    ]
                }
                
                session_df = pd.DataFrame(session_data)
                session_df.to_excel(writer, sheet_name='Session Summary', index=False)
                
                # Detailed Detections Sheet
                if self.session_detections:
                    detections_data = []
                    for detection in self.session_detections:
                        detections_data.append({
                            'Timestamp': detection['timestamp'].strftime("%Y-%m-%d %H:%M:%S"),
                            'Disease': detection['disease'],
                            'Confidence': f"{detection['confidence']:.2%}",
                            'Severity': self.disease_info[detection['disease']]['severity'],
                            'Treatment': self.disease_info[detection['disease']]['treatment'],
                            'Economic Impact': self.disease_info[detection['disease']]['economic_impact']
                        })
                    
                    detections_df = pd.DataFrame(detections_data)
                    detections_df.to_excel(writer, sheet_name='Detailed Detections', index=False)
                
                # Hourly Analysis Sheet
                if self.hourly_stats:
                    hourly_data = []
                    for hour, diseases in self.hourly_stats.items():
                        for disease, count in diseases.items():
                            hourly_data.append({
                                'Hour': f"{hour:02d}:00",
                                'Disease': disease,
                                'Count': count,
                                'Severity': self.disease_info[disease]['severity']
                            })
                    
                    hourly_df = pd.DataFrame(hourly_data)
                    hourly_df.to_excel(writer, sheet_name='Hourly Analysis', index=False)
                
                # Treatment Recommendations Sheet
                treatment_data = []
                for disease, count in self.disease_counts.items():
                    if count > 0 and disease != 'Healthy':
                        info = self.disease_info[disease]
                        treatment_data.append({
                            'Disease': disease,
                            'Cases Found': count,
                            'Severity Level': info['severity'],
                            'Immediate Treatment': info['treatment'],
                            'Prevention Measures': info['prevention'],
                            'Economic Impact': info['economic_impact'],
                            'Priority': 'High' if info['severity'] == 'High' else 'Medium' if info['severity'] == 'Medium' else 'Low'
                        })
                
                if treatment_data:
                    treatment_df = pd.DataFrame(treatment_data)
                    treatment_df = treatment_df.sort_values('Cases Found', ascending=False)
                    treatment_df.to_excel(writer, sheet_name='Treatment Plan', index=False)
            
            print(f"📊 Comprehensive report generated: {filename}")
            return filename
            
        except Exception as e:
            print(f"Error generating Excel report: {e}")
            return None
    
    def camera_thread(self):
        """Camera capture thread"""
        while hasattr(self, 'running') and self.running:
            try:
                ret, frame = self.cap.read()
                if ret:
                    # Put frame in queue (non-blocking)
                    try:
                        self.frame_queue.put_nowait(frame.copy())
                    except queue.Full:
                        # Remove oldest frame if queue is full
                        try:
                            self.frame_queue.get_nowait()
                            self.frame_queue.put_nowait(frame.copy())
                        except queue.Empty:
                            pass
                time.sleep(0.03)  # ~30 FPS
            except Exception as e:
                print(f"Error in camera thread: {e}")
                break
    
    def run_detection(self):
        """Main detection loop with enhanced features"""
        if not self.init_camera():
            messagebox.showerror("Camera Error", "Failed to initialize camera. Please check connection.")
            return
        
        print("=" * 80)
        print("🌽 Happy's Maize Disease Detection System - Real-Time Analysis 🌽")
        print("=" * 80)
        print("Controls:")
        print("  's' - Save current detection")
        print("  'q' - Quit application")
        print("  'c' - Clear detection history")
        print("  'i' - Show detailed info")
        print("  'd' - Open dashboard")
        print("  'r' - Generate Excel report")
        print("=" * 80)
        
        detection_count = 0
        self.running = True
        
        # Start camera thread
        camera_thread = threading.Thread(target=self.camera_thread)
        camera_thread.daemon = True
        camera_thread.start()
        
        try:
            while self.running:
                # Get latest frame
                try:
                    frame = self.frame_queue.get(timeout=1.0)
                except queue.Empty:
                    continue
                
                # Define analysis region (center crop)
                h, w = frame.shape[:2]
                crop_size = min(h, w) // 3
                center_x, center_y = w // 2, h // 2
                x1 = center_x - crop_size // 2
                x2 = center_x + crop_size // 2
                y1 = center_y - crop_size // 2
                y2 = center_y + crop_size // 2
                
                # Extract and analyze the crop region
                crop = frame[y1:y2, x1:x2]
                features = self.analyze_color_distribution(crop)
                disease, confidence = self.advanced_disease_detection(features)
                
                # Update history and get smoothed prediction
                self.update_detection_history(disease, confidence)
                smooth_disease, smooth_confidence = self.get_smooth_prediction()
                
                # Send detection to dashboard queue
                detection_data = {
                    'disease': smooth_disease,
                    'confidence': smooth_confidence,
                    'timestamp': datetime.now(),
                    'features': features
                }
                
                try:
                    self.detection_queue.put_nowait(detection_data)
                except queue.Full:
                    # Remove oldest detection if queue is full
                    try:
                        self.detection_queue.get_nowait()
                        self.detection_queue.put_nowait(detection_data)
                    except queue.Empty:
                        pass
                
                # Draw analysis region
                color = self.disease_info[smooth_disease]['color']
                cv2.rectangle(frame, (x1-2, y1-2), (x2+2, y2+2), color, 3)
                cv2.putText(frame, "Analysis Region", (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Draw enhanced UI
                self.draw_enhanced_ui(frame, smooth_disease, smooth_confidence, features)
                
                # Display frame
                cv2.imshow('Happy\'s Maize Disease Detection System', frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    filename = self.save_detection(frame, smooth_disease, smooth_confidence, features)
                    if filename:
                        detection_count += 1
                        print(f"🔍 Detection #{detection_count} saved: {smooth_disease} ({smooth_confidence:.1%})")
                elif key == ord('c'):
                    self.detection_history.clear()
                    print("🗑️ Detection history cleared")
                elif key == ord('i'):
                    info = self.disease_info[smooth_disease]
                    print(f"\n📋 Current Detection: {smooth_disease}")
                    print(f"   Confidence: {smooth_confidence:.1%}")
                    print(f"   Severity: {info['severity']}")
                    print(f"   Description: {info['description']}")
                    print(f"   Treatment: {info['treatment']}")
                    print(f"   Prevention: {info['prevention']}")
                    print(f"   Economic Impact: {info['economic_impact']}")
                    print(f"   Symptoms: {', '.join(info['symptoms'])}\n")
                elif key == ord('d'):
                    print("🖥️ Opening dashboard...")
                    dashboard_thread = threading.Thread(target=self.launch_dashboard)
                    dashboard_thread.daemon = True
                    dashboard_thread.start()
                elif key == ord('r'):
                    print("📊 Generating Excel report...")
                    report_file = self.generate_excel_report()
                    if report_file:
                        print(f"✅ Report saved: {report_file}")
                
        except KeyboardInterrupt:
            print("\n⚠️ Detection stopped by user")
        except Exception as e:
            print(f"❌ Error in detection loop: {e}")
        finally:
            self.running = False
            print(f"\n📈 Session Summary:")
            print(f"   Total detections saved: {detection_count}")
            print(f"   Total scans: {self.total_scans}")
            print(f"   Session duration: {(datetime.now() - self.session_start).total_seconds() / 60:.1f} minutes")
            print(f"   Disease distribution: {dict(self.disease_counts)}")
            self.cleanup()
    
    def launch_dashboard(self):
        """Launch real-time dashboard"""
        try:
            dashboard = DashboardWindow(self)
            dashboard.run()
        except Exception as e:
            print(f"Error launching dashboard: {e}")
    
    def cleanup(self):
        """Clean up resources"""
        try:
            self.running = False
            if self.cap:
                self.cap.release()
            cv2.destroyAllWindows()
            print("🧹 Resources cleaned up successfully")
        except Exception as e:
            print(f"❌ Error during cleanup: {e}")


class DashboardWindow:
    def __init__(self, detector):
        self.detector = detector
        self.root = tk.Tk()
        self.root.title("Happy's Maize Disease Detection - Real-Time Dashboard")
        self.root.geometry("1200x800")
        self.root.configure(bg='#2c3e50')
        
        # Dashboard data
        self.current_disease = "No Detection"
        self.current_confidence = 0.0
        self.disease_history = deque(maxlen=50)
        self.confidence_history = deque(maxlen=50)
        
        self.setup_dashboard()
        
        # Start data update timer
        self.update_dashboard()
        
    def setup_dashboard(self):
        """Setup dashboard UI components"""
        # Main title
        title_frame = tk.Frame(self.root, bg='#2c3e50')
        title_frame.pack(fill='x', padx=10, pady=5)
        
        title_label = tk.Label(title_frame, text="🌽 Happy's Maize Disease Detection Dashboard", 
                              font=('Arial', 24, 'bold'), fg='#ecf0f1', bg='#2c3e50')
        title_label.pack()
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Real-time monitoring tab
        self.create_realtime_tab()
        
        # Statistics tab
        self.create_statistics_tab()
        
        # Treatment recommendations tab
        self.create_treatment_tab()
        
        # Reports tab
        self.create_reports_tab()
        
    def create_realtime_tab(self):
        """Create real-time monitoring tab"""
        realtime_frame = ttk.Frame(self.notebook)
        self.notebook.add(realtime_frame, text="Real-Time Monitoring")
        
        # Current detection frame
        current_frame = tk.LabelFrame(realtime_frame, text="Current Detection", 
                                     font=('Arial', 12, 'bold'), fg='#2c3e50')
        current_frame.pack(fill='x', padx=10, pady=5)
        
        # Disease status
        self.disease_var = tk.StringVar(value="No Detection")
        self.confidence_var = tk.StringVar(value="0%")
        
        disease_label = tk.Label(current_frame, text="Disease:", font=('Arial', 12, 'bold'))
        disease_label.grid(row=0, column=0, padx=10, pady=5, sticky='w')
        
        self.disease_status = tk.Label(current_frame, textvariable=self.disease_var, 
                                      font=('Arial', 12), fg='#27ae60')
        self.disease_status.grid(row=0, column=1, padx=10, pady=5, sticky='w')
        
        confidence_label = tk.Label(current_frame, text="Confidence:", font=('Arial', 12, 'bold'))
        confidence_label.grid(row=1, column=0, padx=10, pady=5, sticky='w')
        
        self.confidence_status = tk.Label(current_frame, textvariable=self.confidence_var, 
                                         font=('Arial', 12), fg='#3498db')
        self.confidence_status.grid(row=1, column=1, padx=10, pady=5, sticky='w')
        
        # Progress bar for confidence
        self.confidence_progress = ttk.Progressbar(current_frame, length=300, mode='determinate')
        self.confidence_progress.grid(row=2, column=0, columnspan=2, padx=10, pady=5, sticky='ew')
        
        # Real-time charts frame
        charts_frame = tk.Frame(realtime_frame)
        charts_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Create matplotlib figures
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(12, 8))
        self.fig.patch.set_facecolor('#ecf0f1')
        
        # Setup confidence chart
        self.ax1.set_title('Real-Time Confidence Level', fontsize=14, fontweight='bold')
        self.ax1.set_ylabel('Confidence (%)')
        self.ax1.grid(True, alpha=0.3)
        self.confidence_line, = self.ax1.plot([], [], 'b-', linewidth=2)
        
        # Setup disease distribution chart
        self.ax2.set_title('Disease Detection History', fontsize=14, fontweight='bold')
        self.ax2.set_ylabel('Count')
        
        # Embed matplotlib in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, charts_frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        
    def create_statistics_tab(self):
        """Create statistics tab"""
        stats_frame = ttk.Frame(self.notebook)
        self.notebook.add(stats_frame, text="Session Statistics")
        
        # Session info frame
        session_frame = tk.LabelFrame(stats_frame, text="Session Information", 
                                     font=('Arial', 12, 'bold'))
        session_frame.pack(fill='x', padx=10, pady=5)
        
        # Session statistics
        self.session_start_var = tk.StringVar(value=self.detector.session_start.strftime("%Y-%m-%d %H:%M:%S"))
        self.total_scans_var = tk.StringVar(value="0")
        self.session_duration_var = tk.StringVar(value="0.0 minutes")
        
        tk.Label(session_frame, text="Session Started:", font=('Arial', 10, 'bold')).grid(row=0, column=0, padx=10, pady=2, sticky='w')
        tk.Label(session_frame, textvariable=self.session_start_var).grid(row=0, column=1, padx=10, pady=2, sticky='w')
        
        tk.Label(session_frame, text="Total Scans:", font=('Arial', 10, 'bold')).grid(row=1, column=0, padx=10, pady=2, sticky='w')
        tk.Label(session_frame, textvariable=self.total_scans_var).grid(row=1, column=1, padx=10, pady=2, sticky='w')
        
        tk.Label(session_frame, text="Session Duration:", font=('Arial', 10, 'bold')).grid(row=2, column=0, padx=10, pady=2, sticky='w')
        tk.Label(session_frame, textvariable=self.session_duration_var).grid(row=2, column=1, padx=10, pady=2, sticky='w')
        
        # Disease statistics frame
        disease_stats_frame = tk.LabelFrame(stats_frame, text="Disease Distribution", 
                                           font=('Arial', 12, 'bold'))
        disease_stats_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Treeview for disease statistics
        columns = ('Disease', 'Count', 'Percentage', 'Severity', 'Last Detected')
        self.stats_tree = ttk.Treeview(disease_stats_frame, columns=columns, show='headings', height=10)
        
        for col in columns:
            self.stats_tree.heading(col, text=col)
            self.stats_tree.column(col, width=120)
        
        # Scrollbar for treeview
        stats_scrollbar = ttk.Scrollbar(disease_stats_frame, orient='vertical', command=self.stats_tree.yview)
        self.stats_tree.configure(yscrollcommand=stats_scrollbar.set)
        
        self.stats_tree.pack(side='left', fill='both', expand=True)
        stats_scrollbar.pack(side='right', fill='y')
        
    def create_treatment_tab(self):
        """Create treatment recommendations tab"""
        treatment_frame = ttk.Frame(self.notebook)
        self.notebook.add(treatment_frame, text="Treatment Recommendations")
        
        # Treatment recommendations text widget
        self.treatment_text = tk.Text(treatment_frame, wrap=tk.WORD, font=('Arial', 11), 
                                     bg='#ffffff', fg='#2c3e50')
        
        treatment_scrollbar = ttk.Scrollbar(treatment_frame, orient='vertical', command=self.treatment_text.yview)
        self.treatment_text.configure(yscrollcommand=treatment_scrollbar.set)
        
        self.treatment_text.pack(side='left', fill='both', expand=True, padx=10, pady=5)
        treatment_scrollbar.pack(side='right', fill='y', pady=5)
        
    def create_reports_tab(self):
        """Create reports tab"""
        reports_frame = ttk.Frame(self.notebook)
        self.notebook.add(reports_frame, text="Reports & Export")
        
        # Report generation frame
        report_gen_frame = tk.LabelFrame(reports_frame, text="Generate Reports", 
                                        font=('Arial', 12, 'bold'))
        report_gen_frame.pack(fill='x', padx=10, pady=5)
        
        # Export buttons
        excel_btn = tk.Button(report_gen_frame, text="📊 Generate Excel Report", 
                             font=('Arial', 12, 'bold'), bg='#27ae60', fg='white',
                             command=self.generate_excel_report)
        excel_btn.pack(side='left', padx=10, pady=10)
        
        pdf_btn = tk.Button(report_gen_frame, text="📄 Generate PDF Summary", 
                           font=('Arial', 12, 'bold'), bg='#3498db', fg='white',
                           command=self.generate_pdf_report)
        pdf_btn.pack(side='left', padx=10, pady=10)
        
        # Recent reports frame
        recent_frame = tk.LabelFrame(reports_frame, text="Recent Reports", 
                                    font=('Arial', 12, 'bold'))
        recent_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Listbox for recent reports
        self.reports_listbox = tk.Listbox(recent_frame, font=('Arial', 10))
        reports_scrollbar = ttk.Scrollbar(recent_frame, orient='vertical', command=self.reports_listbox.yview)
        self.reports_listbox.configure(yscrollcommand=reports_scrollbar.set)
        
        self.reports_listbox.pack(side='left', fill='both', expand=True, padx=5, pady=5)
        reports_scrollbar.pack(side='right', fill='y', pady=5)
        
        # Update recent reports list
        self.update_reports_list()
        
    def update_dashboard(self):
        """Update dashboard with latest data"""
        try:
            # Get latest detection data
            while True:
                try:
                    detection_data = self.detector.detection_queue.get_nowait()
                    self.current_disease = detection_data['disease']
                    self.current_confidence = detection_data['confidence']
                    
                    # Update history
                    self.disease_history.append(self.current_disease)
                    self.confidence_history.append(self.current_confidence * 100)
                    
                except queue.Empty:
                    break
            
            # Update current detection display
            self.disease_var.set(self.current_disease)
            self.confidence_var.set(f"{self.current_confidence:.1%}")
            self.confidence_progress['value'] = self.current_confidence * 100
            
            # Update disease status color
            if self.current_disease == 'Healthy':
                self.disease_status.configure(fg='#27ae60')
            elif self.current_disease in ['Gray Leaf Spot', 'Blight']:
                self.disease_status.configure(fg='#e74c3c')
            elif self.current_disease == 'Common Rust':
                self.disease_status.configure(fg='#f39c12')
            else:
                self.disease_status.configure(fg='#7f8c8d')
            
            # Update charts
            self.update_charts()
            
            # Update statistics
            self.update_statistics()
            
            # Update treatment recommendations
            self.update_treatment_recommendations()
            
        except Exception as e:
            print(f"Error updating dashboard: {e}")
        
        # Schedule next update
        self.root.after(1000, self.update_dashboard)  # Update every second
        
    def update_charts(self):
        """Update real-time charts"""
        try:
            if len(self.confidence_history) > 0:
                # Update confidence chart
                x_data = list(range(len(self.confidence_history)))
                self.confidence_line.set_data(x_data, list(self.confidence_history))
                self.ax1.set_xlim(0, max(len(self.confidence_history), 50))
                self.ax1.set_ylim(0, 100)
                
                # Update disease distribution chart
                if len(self.disease_history) > 0:
                    disease_counts = Counter(self.disease_history)
                    diseases = list(disease_counts.keys())
                    counts = list(disease_counts.values())
                    
                    self.ax2.clear()
                    bars = self.ax2.bar(diseases, counts, color=['#27ae60' if d == 'Healthy' else '#e74c3c' if d in ['Gray Leaf Spot', 'Blight'] else '#f39c12' if d == 'Common Rust' else '#7f8c8d' for d in diseases])
                    
                    self.ax2.set_title('Disease Detection History', fontsize=14, fontweight='bold')
                    self.ax2.set_ylabel('Count')
                    
                    # Add value labels on bars
                    for bar, count in zip(bars, counts):
                        height = bar.get_height()
                        self.ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                                     f'{count}', ha='center', va='bottom', fontweight='bold')
                
                self.canvas.draw()
                
        except Exception as e:
            print(f"Error updating charts: {e}")
    
    def update_statistics(self):
        """Update session statistics"""
        try:
            # Update session info
            duration = (datetime.now() - self.detector.session_start).total_seconds() / 60
            self.total_scans_var.set(str(self.detector.total_scans))
            self.session_duration_var.set(f"{duration:.1f} minutes")
            
            # Update disease statistics table
            for item in self.stats_tree.get_children():
                self.stats_tree.delete(item)
            
            total_detections = sum(self.detector.disease_counts.values())
            
            for disease, count in self.detector.disease_counts.most_common():
                percentage = (count / max(total_detections, 1)) * 100
                severity = self.detector.disease_info[disease]['severity']
                
                # Find last detection time
                last_detected = "Never"
                for detection in reversed(self.detector.session_detections):
                    if detection['disease'] == disease:
                        last_detected = detection['timestamp'].strftime("%H:%M:%S")
                        break
                
                self.stats_tree.insert('', 'end', values=(
                    disease, count, f"{percentage:.1f}%", severity, last_detected
                ))
                
        except Exception as e:
            print(f"Error updating statistics: {e}")
    
    def update_treatment_recommendations(self):
        """Update treatment recommendations"""
        try:
            self.treatment_text.delete(1.0, tk.END)
            
            # Generate treatment recommendations based on current detections
            self.treatment_text.insert(tk.END, "🌽 HAPPY'S MAIZE DISEASE TREATMENT RECOMMENDATIONS\n\n", 'title')
            
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.treatment_text.insert(tk.END, f"Report Generated: {timestamp}\n\n")
            
            # Current status
            self.treatment_text.insert(tk.END, "CURRENT FIELD STATUS:\n", 'heading')
            self.treatment_text.insert(tk.END, f"• Current Detection: {self.current_disease}\n")
            self.treatment_text.insert(tk.END, f"• Confidence Level: {self.current_confidence:.1%}\n")
            
            total_scans = max(self.detector.total_scans, 1)
            healthy_rate = (self.detector.disease_counts.get('Healthy', 0) / total_scans) * 100
            self.treatment_text.insert(tk.END, f"• Overall Health Rate: {healthy_rate:.1f}%\n\n")
            
            # Priority treatments
            self.treatment_text.insert(tk.END, "PRIORITY TREATMENTS NEEDED:\n", 'heading')
            
            priority_diseases = []
            for disease, count in self.detector.disease_counts.items():
                if count > 0 and disease != 'Healthy':
                    severity = self.detector.disease_info[disease]['severity']
                    if severity == 'High':
                        priority_diseases.append((disease, count, 1))
                    elif severity == 'Medium':
                        priority_diseases.append((disease, count, 2))
                    else:
                        priority_diseases.append((disease, count, 3))
            
            # Sort by priority and count
            priority_diseases.sort(key=lambda x: (x[2], -x[1]))
            
            if not priority_diseases:
                self.treatment_text.insert(tk.END, "✅ No immediate treatments needed. Continue monitoring.\n\n")
            else:
                for i, (disease, count, priority) in enumerate(priority_diseases, 1):
                    info = self.detector.disease_info[disease]
                    priority_text = "🔴 HIGH" if priority == 1 else "🟡 MEDIUM" if priority == 2 else "🟢 LOW"
                    
                    self.treatment_text.insert(tk.END, f"{i}. {disease} ({count} cases detected)\n")
                    self.treatment_text.insert(tk.END, f"   Priority: {priority_text}\n")
                    self.treatment_text.insert(tk.END, f"   Treatment: {info['treatment']}\n")
                    self.treatment_text.insert(tk.END, f"   Prevention: {info['prevention']}\n")
                    self.treatment_text.insert(tk.END, f"   Economic Impact: {info['economic_impact']}\n\n")
            
            # General recommendations
            self.treatment_text.insert(tk.END, "GENERAL RECOMMENDATIONS:\n", 'heading')
            self.treatment_text.insert(tk.END, "• Monitor field conditions regularly\n")
            self.treatment_text.insert(tk.END, "• Maintain proper plant spacing for air circulation\n")
            self.treatment_text.insert(tk.END, "• Ensure adequate drainage\n")
            self.treatment_text.insert(tk.END, "• Keep detailed records of treatments applied\n")
            self.treatment_text.insert(tk.END, "• Consult with agricultural extension services for severe cases\n\n")
            
            # Configure text tags for styling
            self.treatment_text.tag_configure('title', font=('Arial', 14, 'bold'), foreground='#2c3e50')
            self.treatment_text.tag_configure('heading', font=('Arial', 12, 'bold'), foreground='#3498db')
            
        except Exception as e:
            print(f"Error updating treatment recommendations: {e}")
    
    def update_reports_list(self):
        """Update list of recent reports"""
        try:
            self.reports_listbox.delete(0, tk.END)
            
            # Check for existing reports
            if os.path.exists('reports'):
                reports = []
                for filename in os.listdir('reports'):
                    if filename.endswith('.xlsx') or filename.endswith('.pdf'):
                        filepath = os.path.join('reports', filename)
                        mtime = os.path.getmtime(filepath)
                        reports.append((filename, mtime))
                
                # Sort by modification time (newest first)
                reports.sort(key=lambda x: x[1], reverse=True)
                
                for filename, mtime in reports[:10]:  # Show last 10 reports
                    timestamp = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")
                    self.reports_listbox.insert(tk.END, f"{timestamp} - {filename}")
                    
        except Exception as e:
            print(f"Error updating reports list: {e}")
    
    def generate_excel_report(self):
        """Generate Excel report from dashboard"""
        try:
            report_file = self.detector.generate_excel_report()
            if report_file:
                messagebox.showinfo("Report Generated", f"Excel report saved successfully:\n{report_file}")
                self.update_reports_list()
            else:
                messagebox.showerror("Error", "Failed to generate Excel report.")
        except Exception as e:
            messagebox.showerror("Error", f"Error generating report: {e}")
    
    def generate_pdf_report(self):
        """Generate PDF summary report"""
        try:
            # This would require additional libraries like reportlab
            # For now, show a placeholder message
            messagebox.showinfo("PDF Report", "PDF report generation will be implemented in the next update.")
        except Exception as e:
            messagebox.showerror("Error", f"Error generating PDF: {e}")
    
    def run(self):
        """Run the dashboard"""
        try:
            self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
            self.root.mainloop()
        except Exception as e:
            print(f"Error running dashboard: {e}")
    
    def on_closing(self):
        """Handle dashboard closing"""
        self.root.destroy()


def test_system():
    """Test system components"""
    print("🔍 Testing system components...")
    
    # Test OpenCV
    try:
        import cv2
        print(f"✅ OpenCV version: {cv2.__version__}")
    except ImportError:
        print("❌ OpenCV not installed")
        return False
    
    # Test NumPy
    try:
        import numpy as np
        print(f"✅ NumPy version: {np.__version__}")
    except ImportError:
        print("❌ NumPy not installed")
        return False
    
    # Test pandas
    try:
        import pandas as pd
        print(f"✅ Pandas version: {pd.__version__}")
    except ImportError:
        print("❌ Pandas not installed")
        return False
    
    # Test matplotlib
    try:
        import matplotlib
        print(f"✅ Matplotlib version: {matplotlib.__version__}")
    except ImportError:
        print("❌ Matplotlib not installed")
        return False
    
    # Test camera
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print("✅ Camera working properly")
            cap.release()
            return True
        else:
            print("⚠️ Camera found but cannot read frames")
    else:
        print("❌ No camera detected")
    
    cap.release()
    return False


def install_requirements():
    """Install required packages"""
    requirements = [
        'opencv-python',
        'numpy',
        'pandas',
        'matplotlib',
        'openpyxl'
    ]
    
    print("📦 Installing required packages...")
    for package in requirements:
        try:
            import subprocess
            subprocess.check_call(['pip', 'install', package])
            print(f"✅ {package} installed successfully")
        except Exception as e:
            print(f"❌ Failed to install {package}: {e}")


def main():
    """Main function"""
    print("🌽" * 30)
    print("🌽 HAPPY'S MAIZE DISEASE DETECTION SYSTEM 🌽")
    print("🌽" * 30)
    print("🚀 Advanced AI-Powered Plant Health Monitoring")
    print("📊 Real-time Dashboard & Comprehensive Reporting")
    print("=" * 80)
    
    # Check if user wants to install requirements
    install_deps = input("Do you want to install/update required packages? (y/n): ").lower().strip()
    if install_deps == 'y':
        install_requirements()
    
    print("\n🔍 Testing system...")
    if not test_system():
        print("❌ System test failed. Please install missing components.")
        print("\nRequired packages:")
        print("  - opencv-python")
        print("  - numpy") 
        print("  - pandas")
        print("  - matplotlib")
        print("  - openpyxl")
        print("\nInstall with: pip install opencv-python numpy pandas matplotlib openpyxl")
        input("Press Enter to exit...")
        return
    
    print("✅ System test passed!")
    print("\n🎯 Starting Happy's Maize Disease Detection System...")
    
    try:
        detector = MaizeDiseaseDetector()
        
        # Option to start with dashboard
        start_option = input("\nStart options:\n1. Camera view only\n2. Camera + Dashboard\nChoose (1/2): ").strip()
        
        if start_option == '2':
            # Start dashboard in separate thread
            dashboard_thread = threading.Thread(target=detector.launch_dashboard)
            dashboard_thread.daemon = True
            dashboard_thread.start()
            time.sleep(2)  # Give dashboard time to initialize
        
        # Start main detection
        detector.run_detection()
        
    except KeyboardInterrupt:
        print("\n⚠️ Application interrupted by user")
    except Exception as e:
        print(f"❌ Application error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        input("Press Enter to exit...")


if __name__ == "__main__":
    main()