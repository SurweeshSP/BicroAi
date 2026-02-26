from flask import Flask, Response
import cv2, requests, numpy as np
import time

app = Flask(__name__)

url_left = "http://10.10.10.174:7050/video"
url_right = "http://10.10.10.177:7050/video"

# -------------------------
# Helper: reconnecting stream
# -------------------------
def get_stream(url):
    while True:
        try:
            return requests.get(url, stream=True, timeout=(3,10))
        except requests.exceptions.RequestException as e:
            print(f"Failed to connect to {url}, retrying in 3s...", e)
            time.sleep(3)

# -------------------------
# Clip bounding box to frame
# -------------------------
def clip_bbox(frame, x, y, w, h):
    H, W = frame.shape[:2]
    x = max(0, min(x, W-1))
    y = max(0, min(y, H-1))
    w = max(1, min(w, W - x))
    h = max(1, min(h, H - y))
    return x, y, w, h

# -------------------------
# Simple object detection (bright regions)
# -------------------------
def detect_objects(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 200]
    return bboxes

# -------------------------
# ORB Feature Matching for objects
# -------------------------
def match_objects_orb(frame_l, frame_r, bboxes_l, bboxes_r):
    orb = cv2.ORB_create(nfeatures=500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    matched, left_unique, right_unique = [], [], []
    used_right = set()

    for i, box_l in enumerate(bboxes_l):
        x_l, y_l, w_l, h_l = box_l
        patch_l = frame_l[y_l:y_l+h_l, x_l:x_l+w_l]
        kp1, des1 = orb.detectAndCompute(patch_l, None)
        if des1 is None:
            left_unique.append(i)
            continue

        best_score = 0
        best_j = -1

        for j, box_r in enumerate(bboxes_r):
            if j in used_right:
                continue
            x_r, y_r, w_r, h_r = box_r
            patch_r = frame_r[y_r:y_r+h_r, x_r:x_r+w_r]
            kp2, des2 = orb.detectAndCompute(patch_r, None)
            if des2 is None:
                continue

            matches = bf.match(des1, des2)
            score = len(matches) / (len(kp1)+1e-6)

            if score > best_score:
                best_score = score
                best_j = j

        if best_score > 0.15:
            matched.append((i, best_j))
            used_right.add(best_j)
        else:
            left_unique.append(i)

    right_unique.extend([j for j in range(len(bboxes_r)) if j not in used_right])
    return matched, left_unique, right_unique

# -------------------------
# Preprocessing: CLAHE, Laplacian, Sharpen
# -------------------------
def preprocess_frame(frame):
    # CLAHE
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Laplacian
    lap = cv2.Laplacian(frame, cv2.CV_64F)
    frame = cv2.convertScaleAbs(lap)

    # Sharpen
    kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])
    frame = cv2.filter2D(frame, -1, kernel)

    return frame

# -------------------------
# Generator for Flask streaming
# -------------------------
def gen_frames():
    stream_left = get_stream(url_left)
    stream_right = get_stream(url_right)
    buf_left, buf_right = b"", b""

    while True:
        # -------------------------
        # Left Camera
        # -------------------------
        try:
            for chunk in stream_left.iter_content(chunk_size=1024):
                buf_left += chunk
                a = buf_left.find(b'\xff\xd8')
                b = buf_left.find(b'\xff\xd9')
                if a != -1 and b != -1:
                    jpg = buf_left[a:b+2]
                    buf_left = buf_left[b+2:]
                    frame_l = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    break
        except requests.exceptions.RequestException:
            stream_left = get_stream(url_left)
            continue

        # -------------------------
        # Right Camera
        # -------------------------
        try:
            for chunk in stream_right.iter_content(chunk_size=1024):
                buf_right += chunk
                a = buf_right.find(b'\xff\xd8')
                b = buf_right.find(b'\xff\xd9')
                if a != -1 and b != -1:
                    jpg = buf_right[a:b+2]
                    buf_right = buf_right[b+2:]
                    frame_r = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    break
        except requests.exceptions.RequestException:
            stream_right = get_stream(url_right)
            continue

        # -------------------------
        # Preprocess frames
        # -------------------------
        frame_l = preprocess_frame(frame_l)
        frame_r = preprocess_frame(frame_r)

        # -------------------------
        # Detect objects
        # -------------------------
        bboxes_l = detect_objects(frame_l)
        bboxes_r = detect_objects(frame_r)

        # -------------------------
        # Match objects ORB
        # -------------------------
        matched, left_unique, right_unique = match_objects_orb(frame_l, frame_r, bboxes_l, bboxes_r)

        # Draw boxes
        for i,j in matched:
            x_l, y_l, w_l, h_l = clip_bbox(frame_l, *bboxes_l[i])
            x_r, y_r, w_r, h_r = clip_bbox(frame_r, *bboxes_r[j])
            cv2.rectangle(frame_l, (x_l, y_l), (x_l+w_l, y_l+h_l), (0,255,0), 2)
            cv2.rectangle(frame_r, (x_r, y_r), (x_r+w_r, y_r+h_r), (0,255,0), 2)

        # Merge side by side
        merged = np.hstack((frame_l, frame_r))

        # Encode for streaming
        ret, buffer = cv2.imencode('.jpg', merged)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

# -------------------------
# Flask route
# -------------------------
@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# -------------------------
# Run Flask
# -------------------------
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
