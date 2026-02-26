from flask import Flask, Response
import cv2, requests, numpy as np

app = Flask(__name__)

url = "http://10.10.10.174:7050/video"
stream = requests.get(url, stream=True)
bytes_buf = b""

def gen_frames():
    global bytes_buf
    for chunk in stream.iter_content(chunk_size=1024):
        bytes_buf += chunk
        a = bytes_buf.find(b'\xff\xd8')
        b = bytes_buf.find(b'\xff\xd9')
        if a != -1 and b != -1:
            jpg = bytes_buf[a:b+2]
            bytes_buf = bytes_buf[b+2:]
            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                ret, buffer = cv2.imencode('.jpg', frame)
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

app.run(host='0.0.0.0', port=5000)
