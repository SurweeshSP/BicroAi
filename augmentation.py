import cv2
import threading
import numpy as np

class CameraThread(threading.Thread):
    def __init__(self, src, use_laplacian=True, use_clahe=True):
        super().__init__()
        self.cap = cv2.VideoCapture(src)
        self.ret = False
        self.frame = None
        self.running = True
        self.lock = threading.Lock()
        self.use_laplacian = use_laplacian
        self.use_clahe = use_clahe

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            if self.use_clahe:
                frame = self.apply_clahe(frame)

            if self.use_laplacian:
                frame = self.apply_laplacian(frame)

            with self.lock:
                self.ret = ret
                self.frame = frame

    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.running = False
        self.cap.release()

 
    def apply_clahe(self, frame):
        """Enhance contrast using CLAHE (on L channel of LAB color space)."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l)

        lab_clahe = cv2.merge((l_clahe, a, b))
        return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

    def apply_laplacian(self, frame):
        """Sharpen edges using Laplacian filter."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        lap = cv2.convertScaleAbs(lap)
        # merge back with original for sharper look
        sharp = cv2.addWeighted(frame, 0.8, cv2.cvtColor(lap, cv2.COLOR_GRAY2BGR), 0.2, 0)
        return sharp