import os
import io
import sys
import time
import tempfile
import threading
import traceback
from dotenv import load_dotenv
from flask import (
    Flask,
    request,
    jsonify,
    render_template,
    Response,
    redirect,
)
from flask_cors import CORS
from config.db import mongo_conn

app = Flask(__name__)
CORS(app)
load_dotenv()

@app.route('/')
def home():
    pass


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)