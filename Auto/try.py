import os
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "quiet"

import cv2
import numpy as np
import threading
import time
import requests
from urllib.parse import urlparse
import subprocess

CAM_LEFT_URL = "http://10.10.10.174:7050/video"
CAM_RIGHT_URL = "http://10.10.10.177:7050/video"

SAVE_DIR = "./captures/"
FOCUS_THRESHOLD = 150  
SAVE_INTERVAL = 5      

def test_camera_endpoints():
    """Test various common camera endpoint formats"""
    base_urls = [
        "http://10.10.10.174:7050",
        "http://10.10.10.177:7050"
    ]
    
    common_paths = [
        "",  # root
        "/video",
        "/stream",
        "/mjpeg",
        "/axis-cgi/mjpg/video.cgi",
        "/videostream.cgi",
        "/video.mjpg",
        "/cam.mjpg",
        "/camera",
        "/live"
    ]
    
    print("Testing camera endpoints...")
    working_urls = []
    
    for base_url in base_urls:
        print(f"\nTesting {base_url}:")
        for path in common_paths:
            test_url = base_url + path
            try:
                response = requests.head(test_url, timeout=3)
                content_type = response.headers.get('content-type', '').lower()
                print(f"  {test_url}: {response.status_code} - {content_type}")
                
                if response.status_code < 400 and ('image' in content_type or 'video' in content_type):
                    working_urls.append(test_url)
                    
            except requests.RequestException as e:
                print(f"  {test_url}: Connection failed - {e}")
    
    return working_urls

def test_opencv_backends():
    """Test which OpenCV backends are available"""
    print("\nTesting OpenCV backends:")
    backends = [
        (cv2.CAP_V4L2, "V4L2"),
        (cv2.CAP_FFMPEG, "FFMPEG"),
        (cv2.CAP_GSTREAMER, "GSTREAMER"),
        (cv2.CAP_ANY, "ANY")
    ]
    
    available_backends = []
    test_url = "http://10.10.10.174:7050"
    
    for backend_id, backend_name in backends:
        try:
            cap = cv2.VideoCapture(test_url, backend_id)
            if cap.isOpened():
                ret, frame = cap.read()
                cap.release()
                if ret:
                    print(f"  {backend_name}: Working")
                    available_backends.append((backend_id, backend_name))
                else:
                    print(f"  {backend_name}: Opens but can't read")
            else:
                print(f"  {backend_name}: Cannot open")
        except Exception as e:
            print(f"  {backend_name}: Error - {e}")
    
    return available_backends

class CameraThread(threading.Thread):
    def __init__(self, src, name="Camera"):
        super().__init__()
        self.src = src
        self.name = name
        self.cap = None
        self.ret = False
        self.frame = None
        self.running = True
        self.lock = threading.Lock()
        self.reconnect_delay = 1.0
        self.max_reconnect_delay = 10.0
        self.connection_attempts = 0
        self.max_attempts = 5

    def _create_capture_with_gstreamer(self):
        """Try creating capture with GStreamer pipeline"""
        gst_pipeline = f"souphttpsrc location={self.src} ! jpegdec ! videoconvert ! appsink"
        try:
            cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
            if cap.isOpened():
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    self.cap = cap
                    return True
            cap.release()
        except Exception as e:
            print(f"GStreamer pipeline failed for {self.name}: {e}")
        return False

    def _create_capture_with_ffmpeg(self):
        """Try creating capture with FFMPEG"""
        try:
            cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
            if cap.isOpened():
                # Set timeouts
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    self.cap = cap
                    return True
            cap.release()
        except Exception as e:
            print(f"FFMPEG failed for {self.name}: {e}")
        return False

    def _create_capture_with_requests(self):
        """Alternative: Use requests to stream MJPEG manually"""
        try:
            response = requests.get(self.src, stream=True, timeout=5)
            if response.status_code == 200:
                print(f"HTTP stream available for {self.name}, but manual parsing needed")
                return False  # We'll implement this if needed
        except Exception as e:
            print(f"HTTP request failed for {self.name}: {e}")
        return False

    def _create_capture(self):
        """Create a new VideoCapture object with different methods"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        print(f"Attempting connection #{self.connection_attempts + 1} for {self.name}")
        
        # Try GStreamer first (best for network streams)
        if self._create_capture_with_gstreamer():
            print(f"Connected to {self.name} using GStreamer")
            return True
        
        # Try FFMPEG
        if self._create_capture_with_ffmpeg():
            print(f"Connected to {self.name} using FFMPEG")
            return True
        
        # Check if HTTP stream exists
        self._create_capture_with_requests()
        
        return False

    def run(self):
        consecutive_failures = 0
        
        while self.running and self.connection_attempts < self.max_attempts:
            try:
                # Create capture if not exists or not opened
                if self.cap is None or not self.cap.isOpened():
                    if not self._create_capture():
                        self.connection_attempts += 1
                        time.sleep(self.reconnect_delay)
                        self.reconnect_delay = min(self.reconnect_delay * 1.5, self.max_reconnect_delay)
                        continue
                    
                    self.reconnect_delay = 1.0  # Reset delay on successful connection
                    consecutive_failures = 0

                # Try to read frame
                ret, frame = self.cap.read()
                
                if not ret or frame is None:
                    consecutive_failures += 1
                    print(f"Failed to read frame from {self.name} (failure #{consecutive_failures})")
                    
                    if consecutive_failures >= 3:  # Force reconnect after 3 failures
                        print(f"Too many consecutive failures for {self.name}, forcing reconnect...")
                        if self.cap:
                            self.cap.release()
                            self.cap = None
                        consecutive_failures = 0
                        continue
                    
                    time.sleep(0.1)
                    continue

                # Successfully read frame
                consecutive_failures = 0
                with self.lock:
                    self.ret = ret
                    self.frame = frame
                    
            except Exception as e:
                print(f"Exception in camera thread for {self.name}: {e}")
                if self.cap:
                    self.cap.release()
                    self.cap = None
                time.sleep(self.reconnect_delay)
        
        print(f"Camera thread for {self.name} stopped after {self.connection_attempts} attempts")

    def read(self):
        with self.lock:
            if self.frame is not None:
                return self.ret, self.frame.copy()
            else:
                return False, None

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()

def check_display_capability():
    """Check if we can create GUI windows"""
    try:
        # Test if we can create a simple window
        test_img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.imshow("test", test_img)
        cv2.waitKey(1)
        cv2.destroyWindow("test")
        return True
    except Exception as e:
        print(f"GUI not available: {e}")
        return False

def save_frame_info(frame, filename, additional_info=""):
    """Save frame with metadata"""
    if frame is not None:
        cv2.imwrite(filename, frame)
        print(f"Saved: {filename} {additional_info}")
        return True
    return False

def headless_main():
    """Run without GUI - save images periodically"""
    print("Running in headless mode (no display)")
    
    # Test camera endpoints first
    working_urls = test_camera_endpoints()
    if not working_urls:
        print("No working camera endpoints found!")
        return
    
    print(f"Found {len(working_urls)} working endpoints")
    
    # Create captures directory
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # Use first two working URLs or fallback to original
    cam_left_url = working_urls[0] if len(working_urls) > 0 else CAM_LEFT_URL
    cam_right_url = working_urls[1] if len(working_urls) > 1 else CAM_RIGHT_URL
    
    # Initialize camera threads
    cam_left = CameraThread(cam_left_url, "Left")
    cam_right = CameraThread(cam_right_url, "Right")
    
    cam_left.start()
    cam_right.start()
    
    last_save = time.time()
    frame_count = 0
    
    print("Starting headless capture... Press Ctrl+C to stop")
    
    try:
        while True:
            ret_l, frame_l = cam_left.read()
            ret_r, frame_r = cam_right.read()
            
            if ret_l and frame_l is not None:
                frame_count += 1
                
                # Save every 30 frames or based on time interval
                if frame_count % 30 == 0 or (time.time() - last_save > SAVE_INTERVAL):
                    timestamp = int(time.time())
                    filename = f"{SAVE_DIR}left_{timestamp}_{frame_count}.png"
                    save_frame_info(frame_l, filename, f"Frame: {frame_count}")
                    
                    if ret_r and frame_r is not None:
                        filename_r = f"{SAVE_DIR}right_{timestamp}_{frame_count}.png"
                        save_frame_info(frame_r, filename_r, f"Frame: {frame_count}")
                    
                    last_save = time.time()
            
            time.sleep(0.1)  # Small delay to prevent excessive CPU usage
            
    except KeyboardInterrupt:
        print("\nStopping capture...")
    
    cam_left.stop()
    cam_right.stop()
    cam_left.join()
    cam_right.join()
    print("Capture stopped.")

def gui_main():
    """Run with GUI"""
    print("Running with GUI")
    
    # Test camera endpoints first
    working_urls = test_camera_endpoints()
    if not working_urls:
        print("No working camera endpoints found!")
        return
    
    # Create captures directory
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # Use working URLs or fallback
    cam_left_url = working_urls[0] if len(working_urls) > 0 else CAM_LEFT_URL
    cam_right_url = working_urls[1] if len(working_urls) > 1 else CAM_RIGHT_URL
    
    # Initialize camera threads
    cam_left = CameraThread(cam_left_url, "Left")
    cam_right = CameraThread(cam_right_url, "Right")
    
    cam_left.start()
    cam_right.start()

    width, height = 320, 240
    last_save = time.time()
    frame_count = 0

    print("Press 'q' to quit, 's' to save current frame")

    while True:
        ret_l, frame_l = cam_left.read()
        ret_r, frame_r = cam_right.read()
        
        if not ret_l or not ret_r or frame_l is None or frame_r is None:
            # Show placeholder frame
            placeholder = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.putText(placeholder, "Waiting for streams...", (10, height//2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow("Camera Streams", placeholder)
            
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break
            continue
        
        frame_count += 1
        
        try:
            frame_l_resized = cv2.resize(frame_l, (width, height))
            frame_r_resized = cv2.resize(frame_r, (width, height))
            
            # Create side-by-side display
            combined = np.hstack([frame_l_resized, frame_r_resized])
            
            # Add frame info
            status_text = f"Frame: {frame_count}"
            cv2.putText(combined, status_text, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            cv2.putText(combined, "Left", (5, height-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            cv2.putText(combined, "Right", (width+5, height-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            
            cv2.imshow("Camera Streams", combined)

        except Exception as e:
            print(f"Processing error: {e}")
            continue

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Manual save
            timestamp = int(time.time())
            save_frame_info(frame_l, f"{SAVE_DIR}manual_left_{timestamp}.png", "Manual save")
            save_frame_info(frame_r, f"{SAVE_DIR}manual_right_{timestamp}.png", "Manual save")

    cam_left.stop()
    cam_right.stop()
    cam_left.join()
    cam_right.join()
    cv2.destroyAllWindows()

def main():
    print("Camera Stream Diagnostic Tool")
    print("=" * 40)
    
    # Test OpenCV backends
    available_backends = test_opencv_backends()
    
    # Check display capability
    has_display = check_display_capability()
    
    if has_display:
        gui_main()
    else:
        headless_main()

if __name__ == "__main__":
    main()