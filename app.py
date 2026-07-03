import io
import json
import os
import socket
import time
import threading
from datetime import datetime, timedelta
from functools import wraps
from urllib.parse import urlparse

import cv2
import numpy as np
import requests

from flask import Flask, request, jsonify, send_from_directory, render_template, session, redirect, make_response, send_file
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash

from detect_adapter import MODEL_PATH, detect_crack, detect_crack_frame, encode_jpeg


app = Flask(__name__)
app.json.ensure_ascii = False
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "crack-inspection-system-dev-secret")
CORS(app)

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
VIDEO_FOLDER = os.path.join(BASE_DIR, "videos")
ESP32_CONFIG_FILE = os.path.join(BASE_DIR, "esp32_config.json")

# ================= 实时视频帧缓存配置 =================
# 树莓派会持续把摄像头画面以 JPG 帧的形式 POST 到 /stream_frame。
# latest_frame 保存经过裂纹检测算法标注后的帧，供前端 /video_feed 实时预览。
# 注意：实时帧接口不落盘、不入库，避免 uploads 不断生成无用图片。
latest_frame = None
latest_frame_lock = threading.Lock()
latest_detection = None
latest_detection_lock = threading.Lock()


def normalize_car_base_url(value):
    value = (value or "").strip()
    if not value:
        raise ValueError("小车控制地址不能为空")

    if "://" not in value:
        value = f"http://{value}"

    parsed = urlparse(value)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("小车控制地址格式不正确，例如 http://192.168.137.100")

    return value.rstrip("/")


def load_saved_car_base_url():
    if not os.path.exists(ESP32_CONFIG_FILE):
        return None

    try:
        with open(ESP32_CONFIG_FILE, "r", encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError):
        return None

    base_url = config.get("base_url") or config.get("esp32_url")
    if base_url:
        return base_url

    esp32_ip = (config.get("esp32_ip") or config.get("ip") or "").strip()
    esp32_port = config.get("esp32_port") or config.get("port") or 80
    if not esp32_ip:
        return None

    esp32_ip = esp32_ip.replace("，", ".").replace(",", ".").replace(" ", "")
    return f"http://{esp32_ip}:{esp32_port}"


def save_car_base_url(base_url):
    parsed = urlparse(base_url)
    config = {
        "base_url": base_url,
        "esp32_ip": parsed.hostname or "",
        "esp32_port": parsed.port or (443 if parsed.scheme == "https" else 80)
    }

    try:
        with open(ESP32_CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
    except OSError:
        pass


def get_all_private_subnets():
    subnets = []

    try:
        import subprocess
        result = subprocess.run(
            [
                "powershell",
                "-Command",
                "Get-NetIPAddress -AddressFamily IPv4 | "
                "Where-Object { $_.IPAddress -match '^(192\\.168\\.|10\\.|172\\.(1[6-9]|2[0-9]|3[0-1])\\.)' } | "
                "ForEach-Object { '{0}|{1}' -f $_.IPAddress, $_.InterfaceAlias }"
            ],
            capture_output=True,
            text=True,
            timeout=5
        )

        for line in result.stdout.strip().splitlines():
            parts = line.strip().split("|")
            if not parts:
                continue

            ip = parts[0].strip()
            iface = parts[1].strip() if len(parts) > 1 else ""
            segments = ip.split(".")
            if len(segments) != 4:
                continue

            priority = 10 if ("wlan" in iface.lower() or "wi" in iface.lower() or "无线" in iface) else 0
            subnets.append((f"{segments[0]}.{segments[1]}.{segments[2]}", ip, priority))
    except Exception:
        pass

    if not subnets:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(1)
            sock.connect(("8.8.8.8", 80))
            local_ip = sock.getsockname()[0]
            sock.close()
            parts = local_ip.split(".")
            if len(parts) == 4 and parts[0] in ("192", "10", "172"):
                subnets.append((f"{parts[0]}.{parts[1]}.{parts[2]}", local_ip, 0))
        except Exception:
            pass

    seen = set()
    result = []
    for subnet, ip, _ in sorted(subnets, key=lambda item: -item[2]):
        if subnet not in seen:
            seen.add(subnet)
            result.append((subnet, ip))

    return result


# 小车控制地址填写小车/树莓派控制端接入 WiFi 后的地址。
try:
    saved_car_base_url = load_saved_car_base_url()
    CAR_BASE_URL = normalize_car_base_url(
        os.environ.get("RASPBERRY_CAR_BASE_URL")
        or os.environ.get("CAR_BASE_URL")
        or saved_car_base_url
        or "http://192.168.137.100"
    )
except ValueError:
    CAR_BASE_URL = "http://192.168.137.100"

CAR_REQUEST_TIMEOUT = float(os.environ.get("CAR_REQUEST_TIMEOUT", "5"))
DETECT_INTERVAL = 0
REALTIME_OUTPUT_JPEG_QUALITY = 92

# ================= 树莓派拍照检测控制状态 =================
# 观察员页面点击拍照后，树莓派脚本轮询到拍照命令，并把当前帧作为图片上传检测。
CAPTURE_COMMAND_EXPIRE_SECONDS = 30
capture_lock = threading.Lock()
capture_control = {
    "pending": False,
    "capture_id": None,
    "task_id": None,
    "task_name": None,
    "task_location": None,
    "request_time": None,
    "request_timestamp": None,
    "last_photo": None,
    "last_record_id": None,
    "last_capture_time": None
}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VIDEO_FOLDER, exist_ok=True)

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(BASE_DIR, "database.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)


def parse_datetime(value):
    """
    将前端传来的时间字符串转换成 datetime。
    支持：
    2026-05-13
    2026-05-13 15:30:00
    """
    if not value:
        return None

    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        try:
            return datetime.strptime(value, "%Y-%m-%d")
        except ValueError:
            return None


# 用户表
class User(db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    role = db.Column(db.String(20), default="admin")
    create_time = db.Column(db.DateTime, default=datetime.now)

    def to_dict(self):
        return {
            "id": self.id,
            "username": self.username,
            "role": self.role,
            "create_time": self.create_time.strftime("%Y-%m-%d %H:%M:%S")
        }


# 巡检记录表
class InspectionRecord(db.Model):
    __tablename__ = "inspection_record"

    id = db.Column(db.Integer, primary_key=True)
    image_name = db.Column(db.String(200), nullable=False)
    image_path = db.Column(db.String(300), nullable=False)
    has_crack = db.Column(db.Boolean, nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    level = db.Column(db.String(50), nullable=False)
    suggestion = db.Column(db.String(300))
    create_time = db.Column(db.DateTime, default=datetime.now)

    def to_dict(self):
        return {
            "id": self.id,
            "image_name": self.image_name,
            "image_path": self.image_path,
            "has_crack": self.has_crack,
            "result": "有裂纹" if self.has_crack else "未发现明显裂纹",
            "confidence": self.confidence,
            "level": self.level,
            "suggestion": self.suggestion,
            "create_time": self.create_time.strftime("%Y-%m-%d %H:%M:%S")
        }


# 巡检工单表
class InspectionTask(db.Model):
    __tablename__ = "inspection_tasks"

    id = db.Column(db.Integer, primary_key=True)
    task_name = db.Column(db.String(100), nullable=False)
    location = db.Column(db.String(200), nullable=False)
    description = db.Column(db.String(500))
    status = db.Column(db.String(20), default="未开始")
    priority = db.Column(db.String(20), default="普通")
    manager = db.Column(db.String(50), default="admin")
    plan_start_time = db.Column(db.DateTime)
    plan_end_time = db.Column(db.DateTime)
    create_time = db.Column(db.DateTime, default=datetime.now)
    finish_time = db.Column(db.DateTime)

    def to_dict(self):
        record_count = TaskRecordLink.query.filter_by(task_id=self.id).count()

        return {
            "id": self.id,
            "task_name": self.task_name,
            "location": self.location,
            "description": self.description,
            "status": self.status,
            "priority": self.priority,
            "manager": self.manager,
            "plan_start_time": self.plan_start_time.strftime("%Y-%m-%d %H:%M:%S") if self.plan_start_time else "",
            "plan_end_time": self.plan_end_time.strftime("%Y-%m-%d %H:%M:%S") if self.plan_end_time else "",
            "create_time": self.create_time.strftime("%Y-%m-%d %H:%M:%S"),
            "finish_time": self.finish_time.strftime("%Y-%m-%d %H:%M:%S") if self.finish_time else "",
            "record_count": record_count
        }


# 工单与巡检记录关联表
class TaskRecordLink(db.Model):
    __tablename__ = "task_record_links"

    id = db.Column(db.Integer, primary_key=True)
    task_id = db.Column(db.Integer, nullable=False)
    record_id = db.Column(db.Integer, nullable=False)
    create_time = db.Column(db.DateTime, default=datetime.now)


def login_required(*roles, page=False):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            user_id = session.get("user_id")
            role = session.get("role")

            if not user_id:
                if page:
                    return redirect("/login_page")
                return jsonify({
                    "code": 401,
                    "msg": "请先登录",
                    "redirect": "/login_page"
                }), 401

            if roles and role not in roles:
                if page:
                    return redirect("/login_page")
                return jsonify({
                    "code": 403,
                    "msg": "当前账号无权访问该功能"
                }), 403

            return func(*args, **kwargs)

        return wrapper

    return decorator


@app.route("/")
def home():
    return "建筑表面裂纹智能巡检系统后端运行成功"


@app.route("/login_page")
def login_page():
    return render_template("login.html")


@app.route("/index_page")
@login_required("admin", "operator", page=True)
def index_page():
    return render_template("index.html")


@app.route("/observer_page")
@login_required("observer", page=True)
def observer_page():
    return render_template("observer.html")


# 登录接口：区分观察员通道与操作员通道
@app.route("/login", methods=["POST"])
def login():
    data = request.get_json() or {}

    username = data.get("username")
    password = data.get("password")
    channel = data.get("channel")  # observer 或 operator

    if not username or not password:
        return jsonify({
            "code": 400,
            "msg": "用户名和密码不能为空"
        })

    if channel not in ["observer", "operator"]:
        return jsonify({
            "code": 400,
            "msg": "请选择正确的登录通道"
        })

    user = User.query.filter_by(username=username).first()

    if not user or not check_password_hash(user.password_hash, password):
        return jsonify({
            "code": 401,
            "msg": "用户名或密码错误"
        })

    # 观察员通道：只能进入实时视频观察界面
    if channel == "observer":
        if user.role != "observer":
            return jsonify({
                "code": 403,
                "msg": "该账号不是观察员账号，不能进入观察员通道"
            })

        session.clear()
        session["user_id"] = user.id
        session["username"] = user.username
        session["role"] = user.role
        session["channel"] = channel

        return jsonify({
            "code": 200,
            "msg": "观察员登录成功",
            "data": user.to_dict(),
            "redirect": "/observer_page"
        })

    # 操作员通道：admin 和 operator 可进入完整后台
    if channel == "operator":
        if user.role not in ["admin", "operator"]:
            return jsonify({
                "code": 403,
                "msg": "该账号不是操作员账号，不能进入操作员通道"
            })

        session.clear()
        session["user_id"] = user.id
        session["username"] = user.username
        session["role"] = user.role
        session["channel"] = channel

        return jsonify({
            "code": 200,
            "msg": "操作员登录成功",
            "data": user.to_dict(),
            "redirect": "/index_page"
        })


@app.route("/logout", methods=["POST", "GET"])
def logout():
    session.clear()
    return jsonify({
        "code": 200,
        "msg": "已退出登录"
    })


# 用户列表接口
@app.route("/users", methods=["GET"])
@login_required("admin", "operator")
def get_users():
    users = User.query.order_by(User.create_time.desc()).all()

    return jsonify({
        "code": 200,
        "msg": "查询成功",
        "data": [user.to_dict() for user in users]
    })


# 新增用户接口
@app.route("/users", methods=["POST"])
@login_required("admin", "operator")
def create_user():
    data = request.get_json() or {}

    username = data.get("username")
    password = data.get("password")
    role = data.get("role", "user")

    if not username or not password:
        return jsonify({
            "code": 400,
            "msg": "用户名和密码不能为空"
        })

    exists = User.query.filter_by(username=username).first()

    if exists:
        return jsonify({
            "code": 409,
            "msg": "用户已存在"
        })

    user = User(
        username=username,
        password_hash=generate_password_hash(password),
        role=role
    )

    db.session.add(user)
    db.session.commit()

    return jsonify({
        "code": 200,
        "msg": "用户创建成功",
        "data": user.to_dict()
    })


# 删除用户接口
@app.route("/user/<int:user_id>", methods=["DELETE"])
@login_required("admin", "operator")
def delete_user(user_id):
    user = User.query.get(user_id)

    if user is None:
        return jsonify({
            "code": 404,
            "msg": "未找到该用户"
        })

    if user.username == "admin":
        return jsonify({
            "code": 403,
            "msg": "默认管理员账号不能删除"
        })

    db.session.delete(user)
    db.session.commit()

    return jsonify({
        "code": 200,
        "msg": "用户删除成功"
    })


# 修改用户密码接口
@app.route("/user/<int:user_id>/password", methods=["PUT"])
@login_required("admin", "operator")
def update_user_password(user_id):
    user = User.query.get(user_id)

    if user is None:
        return jsonify({
            "code": 404,
            "msg": "未找到该用户"
        })

    data = request.get_json() or {}
    new_password = data.get("password")

    if not new_password:
        return jsonify({
            "code": 400,
            "msg": "新密码不能为空"
        })

    user.password_hash = generate_password_hash(new_password)
    db.session.commit()

    return jsonify({
        "code": 200,
        "msg": "密码修改成功"
    })


def save_capture_detection_record(frame, capture_id=None, task_id=None):
    global latest_detection

    filename_prefix = capture_id or datetime.now().strftime("%Y%m%d%H%M%S%f")
    filename = f"{secure_filename(filename_prefix)}_capture.jpg"
    save_path = os.path.join(UPLOAD_FOLDER, filename)

    if not cv2.imwrite(save_path, frame):
        raise RuntimeError("拍照图片保存失败")

    detect_result = detect_crack(save_path, output_path=save_path)
    detect_result["update_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    detect_result["source"] = "capture_photo"

    with latest_detection_lock:
        latest_detection = dict(detect_result)

    record = InspectionRecord(
        image_name=filename,
        image_path=f"uploads/{filename}",
        has_crack=detect_result["has_crack"],
        confidence=detect_result["confidence"],
        level=detect_result["level"],
        suggestion=detect_result["suggestion"]
    )

    db.session.add(record)
    db.session.flush()

    if task_id:
        try:
            task = InspectionTask.query.get(int(task_id))
        except (ValueError, TypeError):
            task = None

        if task:
            link = TaskRecordLink(
                task_id=task.id,
                record_id=record.id
            )

            if task.status == "未开始":
                task.status = "进行中"

            db.session.add(link)

    db.session.commit()
    return record, detect_result


def get_capture_status_data():
    with latest_frame_lock:
        has_frame = latest_frame is not None

    with latest_detection_lock:
        detection = dict(latest_detection) if latest_detection else None

    with capture_lock:
        data = dict(capture_control)

    if not data.get("last_photo"):
        latest_capture_record = (
            InspectionRecord.query
            .filter(InspectionRecord.image_name.like("%_capture.jpg"))
            .order_by(InspectionRecord.create_time.desc())
            .first()
        )
        if latest_capture_record:
            data["last_photo"] = f"/uploads/{latest_capture_record.image_name}"
            data["last_record_id"] = latest_capture_record.id
            data["last_capture_time"] = latest_capture_record.create_time.strftime("%Y-%m-%d %H:%M:%S")

    data["has_frame"] = has_frame
    data["latest_detection"] = detection
    data["model_path"] = str(MODEL_PATH)
    data["detect_interval"] = DETECT_INTERVAL
    data["upload_dir"] = UPLOAD_FOLDER
    return data


@app.route("/capture/request", methods=["POST"])
@login_required("observer", "admin", "operator")
def request_capture():
    data = request.get_json(silent=True) or {}
    task_id = str(data.get("task_id") or "").strip()
    task = None

    if task_id:
        try:
            task = InspectionTask.query.get(int(task_id))
        except (ValueError, TypeError):
            task = None

        if task is None:
            return jsonify({
                "code": 404,
                "msg": "未找到要绑定的巡检工单"
            }), 404

    capture_id = datetime.now().strftime("%Y%m%d%H%M%S%f")
    now_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with capture_lock:
        capture_control["pending"] = True
        capture_control["capture_id"] = capture_id
        capture_control["task_id"] = str(task.id) if task else None
        capture_control["task_name"] = task.task_name if task else None
        capture_control["task_location"] = task.location if task else None
        capture_control["request_time"] = now_text
        capture_control["request_timestamp"] = time.time()

    return jsonify({
        "code": 200,
        "msg": "已发送拍照命令，等待树莓派上传图片",
        "data": dict(capture_control)
    })


@app.route("/capture/status", methods=["GET"])
@login_required("observer", "admin", "operator")
def capture_status():
    return jsonify({
        "code": 200,
        "msg": "查询成功",
        "data": get_capture_status_data()
    })


@app.route("/raspberry/capture_command", methods=["GET"])
def raspberry_capture_command():
    with capture_lock:
        if (
            capture_control["pending"]
            and capture_control["request_timestamp"]
            and time.time() - capture_control["request_timestamp"] > CAPTURE_COMMAND_EXPIRE_SECONDS
        ):
            capture_control["pending"] = False

        data = dict(capture_control)

    return jsonify({
        "code": 200,
        "msg": "查询成功",
        "capture": bool(data["pending"]),
        "capture_id": data["capture_id"],
        "task_id": data.get("task_id")
    })


@app.route("/capture/upload", methods=["POST"])
def upload_capture_photo():
    if "image" in request.files:
        file = request.files["image"]
    elif "photo" in request.files:
        file = request.files["photo"]
    elif "frame" in request.files:
        file = request.files["frame"]
    else:
        return jsonify({
            "code": 400,
            "msg": "没有接收到拍照图片"
        })

    capture_id = request.form.get("capture_id") or datetime.now().strftime("%Y%m%d%H%M%S%f")
    task_id = request.form.get("task_id")
    if not task_id:
        with capture_lock:
            if capture_control["capture_id"] == capture_id:
                task_id = capture_control.get("task_id")
    image_bytes = file.read()

    if not image_bytes:
        return jsonify({
            "code": 400,
            "msg": "拍照图片为空"
        })

    frame_array = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({
            "code": 400,
            "msg": "拍照图片解码失败"
        })

    try:
        record, detect_result = save_capture_detection_record(frame, capture_id, task_id)
    except Exception as exc:
        db.session.rollback()
        return jsonify({
            "code": 500,
            "msg": f"拍照图片检测失败: {exc}"
        }), 500

    photo_url = f"/uploads/{record.image_name}"
    now_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with capture_lock:
        if capture_control["capture_id"] == capture_id:
            capture_control["pending"] = False
        capture_control["last_photo"] = photo_url
        capture_control["last_record_id"] = record.id
        capture_control["last_capture_time"] = now_text

    return jsonify({
        "code": 200,
        "msg": "拍照图片上传并检测成功",
        "data": {
            "capture_id": capture_id,
            "task_id": task_id,
            "image_name": record.image_name,
            "image_url": photo_url,
            "record": record.to_dict(),
            "detection": detect_result
        }
    })


# 接收树莓派实时视频帧接口
# 树莓派端上传字段名必须是 frame，上传地址示例：
# http://192.168.1.8:5000/stream_frame
# 后续如果 Flask 程序运行在树莓派同学的电脑上，请把 192.168.1.8 改成那台电脑的 IPv4 地址。
@app.route("/stream_frame", methods=["POST"])
def stream_frame():
    """
    接收树莓派实时上传的画面帧。

    这个接口会对实时帧执行裂纹检测并生成标注画面，但不落盘、不入库。
    /capture/upload 负责拍照图片上传后的检测与历史记录保存。
    """
    global latest_frame, latest_detection

    if "frame" not in request.files:
        return jsonify({
            "code": 400,
            "msg": "没有接收到视频帧"
        })

    file = request.files["frame"]
    frame_bytes = file.read()

    if not frame_bytes:
        return jsonify({
            "code": 400,
            "msg": "视频帧为空"
        })

    frame_array = np.frombuffer(frame_bytes, dtype=np.uint8)
    frame = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({
            "code": 400,
            "msg": "视频帧解码失败"
        })

    detect_result = detect_crack_frame(frame)
    annotated_frame = detect_result.pop("annotated_image", frame)
    detected_frame_bytes = encode_jpeg(annotated_frame, quality=REALTIME_OUTPUT_JPEG_QUALITY)

    detect_result["update_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    detect_result["source"] = "real_time_stream"

    # 保存最新的算法标注帧到内存，供 /video_feed 实时显示。
    with latest_frame_lock:
        latest_frame = detected_frame_bytes

    with latest_detection_lock:
        latest_detection = dict(detect_result)

    return jsonify({
        "code": 200,
        "msg": "实时帧接收并检测成功",
        "detected": True,
        "data": detect_result
    })


# 前端实时视频流接口
# 页面中使用 <img src="/video_feed"> 即可显示树莓派实时上传的视频画面。
@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            with latest_frame_lock:
                frame = latest_frame

            if frame is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )

            time.sleep(0.05)

    return app.response_class(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# 实时视频状态接口，用于测试后端是否已收到树莓派上传的视频帧
@app.route("/stream_status", methods=["GET"])
def stream_status():
    with latest_frame_lock:
        has_frame = latest_frame is not None

    with latest_detection_lock:
        detection = dict(latest_detection) if latest_detection else None

    return jsonify({
        "code": 200,
        "msg": "查询成功",
        "has_frame": has_frame,
        "latest_detection": detection,
        "model_path": str(MODEL_PATH),
        "detect_interval": DETECT_INTERVAL,
        "capture_command_expire_seconds": CAPTURE_COMMAND_EXPIRE_SECONDS
    })


def get_query_limit(default=50, max_limit=200):
    try:
        limit = int(request.args.get("limit", default))
    except (TypeError, ValueError):
        limit = default

    return max(1, min(limit, max_limit))


def parse_end_datetime(value):
    end_time = parse_datetime(value)
    if end_time and value and len(value.strip()) == 10:
        return end_time.replace(hour=23, minute=59, second=59)
    return end_time


def parse_bool_filter(value):
    value = (value or "").strip().lower()
    if value in ("1", "true", "yes", "y", "有", "有裂纹"):
        return True
    if value in ("0", "false", "no", "n", "无", "无裂纹", "未发现"):
        return False
    return None


def get_record_tasks(record_id):
    tasks = (
        db.session.query(InspectionTask)
        .join(TaskRecordLink, TaskRecordLink.task_id == InspectionTask.id)
        .filter(TaskRecordLink.record_id == record_id)
        .all()
    )

    return [
        {
            "id": task.id,
            "task_name": task.task_name,
            "location": task.location,
            "status": task.status,
            "manager": task.manager
        }
        for task in tasks
    ]


def record_to_dict_with_tasks(record):
    data = record.to_dict()
    tasks = get_record_tasks(record.id)
    data["tasks"] = tasks
    data["task_names"] = "、".join(task["task_name"] for task in tasks)
    data["task_locations"] = "、".join(task["location"] for task in tasks)
    return data


def build_report_data(record):
    tasks = get_record_tasks(record.id)

    return {
        "title": "建筑表面裂纹巡检报告",
        "report_no": f"CRACK-{record.id:06d}",
        "record_id": record.id,
        "image_name": record.image_name,
        "image_path": record.image_path,
        "image_url": f"/{record.image_path}",
        "result": "发现裂纹" if record.has_crack else "未发现明显裂纹",
        "confidence": f"{record.confidence * 100:.1f}%",
        "level": record.level,
        "suggestion": record.suggestion,
        "create_time": record.create_time.strftime("%Y-%m-%d %H:%M:%S"),
        "tasks": tasks,
        "task_names": "、".join(task["task_name"] for task in tasks) or "未关联工单",
        "task_locations": "、".join(task["location"] for task in tasks) or "未记录位置",
        "generated_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }


def build_docx_report(report):
    try:
        from docx import Document
        from docx.shared import Inches
    except ImportError as exc:
        raise RuntimeError("缺少 python-docx 依赖，请先执行 pip install -r requirements.txt") from exc

    document = Document()
    document.add_heading(report["title"], level=0)
    document.add_paragraph(f"报告编号：{report['report_no']}")
    document.add_paragraph(f"生成时间：{report['generated_time']}")

    table = document.add_table(rows=0, cols=2)
    table.style = "Table Grid"
    rows = [
        ("巡检记录编号", report["record_id"]),
        ("检测时间", report["create_time"]),
        ("关联工单", report["task_names"]),
        ("巡检位置", report["task_locations"]),
        ("检测图片", report["image_name"]),
        ("检测结果", report["result"]),
        ("裂纹等级", report["level"]),
        ("置信度", report["confidence"]),
    ]

    for label, value in rows:
        row = table.add_row().cells
        row[0].text = str(label)
        row[1].text = str(value)

    image_path = os.path.join(BASE_DIR, report["image_path"])
    if os.path.exists(image_path):
        document.add_heading("检测图像", level=1)
        document.add_picture(image_path, width=Inches(5.8))

    document.add_heading("处理建议", level=1)
    document.add_paragraph(report["suggestion"] or "")

    output = io.BytesIO()
    document.save(output)
    output.seek(0)
    return output


def build_pdf_report(report):
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError as exc:
        raise RuntimeError("缺少 reportlab 依赖，请先执行 pip install -r requirements.txt") from exc

    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))

    output = io.BytesIO()
    doc = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ChineseTitle",
        parent=styles["Title"],
        fontName="STSong-Light",
        fontSize=22,
        leading=28
    )
    heading_style = ParagraphStyle(
        "ChineseHeading",
        parent=styles["Heading2"],
        fontName="STSong-Light",
        fontSize=14,
        leading=18,
        spaceBefore=12,
        spaceAfter=8
    )
    text_style = ParagraphStyle(
        "ChineseText",
        parent=styles["BodyText"],
        fontName="STSong-Light",
        fontSize=10.5,
        leading=16
    )

    story = [
        Paragraph(report["title"], title_style),
        Paragraph(f"报告编号：{report['report_no']}", text_style),
        Paragraph(f"生成时间：{report['generated_time']}", text_style),
        Spacer(1, 12),
        Paragraph("巡检信息", heading_style),
    ]

    rows = [
        ("巡检记录编号", report["record_id"]),
        ("检测时间", report["create_time"]),
        ("关联工单", report["task_names"]),
        ("巡检位置", report["task_locations"]),
        ("检测图片", report["image_name"]),
        ("检测结果", report["result"]),
        ("裂纹等级", report["level"]),
        ("置信度", report["confidence"]),
    ]
    table_data = [
        [Paragraph(str(label), text_style), Paragraph(str(value), text_style)]
        for label, value in rows
    ]
    table = Table(table_data, colWidths=[4 * cm, 11 * cm])
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "STSong-Light"),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#edf4ff")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c8d8eb")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(table)

    image_path = os.path.join(BASE_DIR, report["image_path"])
    if os.path.exists(image_path):
        story.extend([Spacer(1, 12), Paragraph("检测图像", heading_style)])
        image = Image(image_path)
        max_width = 15 * cm
        max_height = 10 * cm
        ratio = min(max_width / image.drawWidth, max_height / image.drawHeight, 1)
        image.drawWidth *= ratio
        image.drawHeight *= ratio
        story.append(image)

    story.extend([
        Spacer(1, 12),
        Paragraph("处理建议", heading_style),
        Paragraph(report["suggestion"] or "", text_style)
    ])

    doc.build(story)
    output.seek(0)
    return output


# 历史记录查询接口
@app.route("/history", methods=["GET"])
@login_required("admin", "operator")
def history():
    limit = get_query_limit()
    query = InspectionRecord.query

    keyword = (request.args.get("keyword") or "").strip()
    has_crack = parse_bool_filter(request.args.get("has_crack"))
    level = (request.args.get("level") or "").strip()
    start_time = parse_datetime(request.args.get("start_time"))
    end_time = parse_end_datetime(request.args.get("end_time"))
    task_id = (request.args.get("task_id") or "").strip()
    location = (request.args.get("location") or "").strip()

    if keyword:
        query = query.filter(
            db.or_(
                InspectionRecord.image_name.contains(keyword),
                InspectionRecord.level.contains(keyword),
                InspectionRecord.suggestion.contains(keyword)
            )
        )

    if has_crack is not None:
        query = query.filter(InspectionRecord.has_crack == has_crack)

    if level:
        query = query.filter(InspectionRecord.level == level)

    if start_time:
        query = query.filter(InspectionRecord.create_time >= start_time)

    if end_time:
        query = query.filter(InspectionRecord.create_time <= end_time)

    if task_id or location:
        link_query = (
            db.session.query(TaskRecordLink.record_id)
            .join(InspectionTask, TaskRecordLink.task_id == InspectionTask.id)
        )

        if task_id:
            try:
                link_query = link_query.filter(TaskRecordLink.task_id == int(task_id))
            except ValueError:
                link_query = link_query.filter(TaskRecordLink.task_id == -1)

        if location:
            link_query = link_query.filter(InspectionTask.location.contains(location))

        query = query.filter(InspectionRecord.id.in_(link_query))

    total = query.count()
    records = query.order_by(InspectionRecord.create_time.desc()).limit(limit).all()

    return jsonify({
        "code": 200,
        "msg": "查询成功",
        "total": total,
        "limit": limit,
        "all_total": InspectionRecord.query.count(),
        "data": [record_to_dict_with_tasks(record) for record in records]
    })


# 单条巡检记录详情接口
@app.route("/record/<int:record_id>", methods=["GET"])
@login_required("admin", "operator")
def record_detail(record_id):
    record = InspectionRecord.query.get(record_id)

    if record is None:
        return jsonify({
            "code": 404,
            "msg": "未找到该巡检记录"
        })

    return jsonify({
        "code": 200,
        "msg": "查询成功",
        "data": record_to_dict_with_tasks(record)
    })


# 删除巡检记录接口
@app.route("/record/<int:record_id>", methods=["DELETE"])
@login_required("admin", "operator")
def delete_record(record_id):
    record = InspectionRecord.query.get(record_id)

    if record is None:
        return jsonify({
            "code": 404,
            "msg": "未找到该巡检记录"
        })

    image_file_path = os.path.join(BASE_DIR, record.image_path)

    if os.path.exists(image_file_path):
        os.remove(image_file_path)

    links = TaskRecordLink.query.filter_by(record_id=record.id).all()

    for link in links:
        db.session.delete(link)

    db.session.delete(record)
    db.session.commit()

    return jsonify({
        "code": 200,
        "msg": "巡检记录删除成功"
    })


# 创建巡检工单
@app.route("/tasks", methods=["POST"])
@login_required("admin", "operator")
def create_task():
    data = request.get_json() or {}

    task_name = data.get("task_name")
    location = data.get("location")
    description = data.get("description", "")
    priority = data.get("priority", "普通")
    manager = data.get("manager", "admin")
    plan_start_time = parse_datetime(data.get("plan_start_time"))
    plan_end_time = parse_datetime(data.get("plan_end_time"))

    if not task_name or not location:
        return jsonify({
            "code": 400,
            "msg": "工单名称和巡检位置不能为空"
        })

    task = InspectionTask(
        task_name=task_name,
        location=location,
        description=description,
        priority=priority,
        manager=manager,
        plan_start_time=plan_start_time,
        plan_end_time=plan_end_time
    )

    db.session.add(task)
    db.session.commit()

    return jsonify({
        "code": 200,
        "msg": "巡检工单创建成功",
        "data": task.to_dict()
    })


# 查询巡检工单列表
@app.route("/tasks", methods=["GET"])
@login_required("admin", "operator", "observer")
def get_tasks():
    status = request.args.get("status")
    keyword = request.args.get("keyword")

    query = InspectionTask.query

    if status:
        query = query.filter(InspectionTask.status == status)

    if keyword:
        query = query.filter(
            db.or_(
                InspectionTask.task_name.contains(keyword),
                InspectionTask.location.contains(keyword),
                InspectionTask.description.contains(keyword)
            )
        )

    tasks = query.order_by(InspectionTask.create_time.desc()).all()

    return jsonify({
        "code": 200,
        "msg": "查询成功",
        "data": [task.to_dict() for task in tasks]
    })


# 查询单个工单详情
@app.route("/task/<int:task_id>", methods=["GET"])
@login_required("admin", "operator")
def get_task_detail(task_id):
    task = InspectionTask.query.get(task_id)

    if task is None:
        return jsonify({
            "code": 404,
            "msg": "未找到该巡检工单"
        })

    return jsonify({
        "code": 200,
        "msg": "查询成功",
        "data": task.to_dict()
    })


# 修改巡检工单
@app.route("/task/<int:task_id>", methods=["PUT"])
@login_required("admin", "operator")
def update_task(task_id):
    task = InspectionTask.query.get(task_id)

    if task is None:
        return jsonify({
            "code": 404,
            "msg": "未找到该巡检工单"
        })

    data = request.get_json() or {}

    task.task_name = data.get("task_name", task.task_name)
    task.location = data.get("location", task.location)
    task.description = data.get("description", task.description)
    task.priority = data.get("priority", task.priority)
    task.manager = data.get("manager", task.manager)

    new_status = data.get("status")
    if new_status:
        task.status = new_status

        if new_status == "已完成":
            task.finish_time = datetime.now()

    plan_start_time = parse_datetime(data.get("plan_start_time"))
    plan_end_time = parse_datetime(data.get("plan_end_time"))

    if plan_start_time:
        task.plan_start_time = plan_start_time

    if plan_end_time:
        task.plan_end_time = plan_end_time

    db.session.commit()

    return jsonify({
        "code": 200,
        "msg": "巡检工单修改成功",
        "data": task.to_dict()
    })


# 删除巡检工单
@app.route("/task/<int:task_id>", methods=["DELETE"])
@login_required("admin", "operator")
def delete_task(task_id):
    task = InspectionTask.query.get(task_id)

    if task is None:
        return jsonify({
            "code": 404,
            "msg": "未找到该巡检工单"
        })

    links = TaskRecordLink.query.filter_by(task_id=task.id).all()

    for link in links:
        db.session.delete(link)

    db.session.delete(task)
    db.session.commit()

    return jsonify({
        "code": 200,
        "msg": "巡检工单删除成功"
    })


# 查询某个工单关联的巡检记录
@app.route("/task/<int:task_id>/records", methods=["GET"])
@login_required("admin", "operator")
def get_task_records(task_id):
    task = InspectionTask.query.get(task_id)

    if task is None:
        return jsonify({
            "code": 404,
            "msg": "未找到该巡检工单"
        })

    limit = get_query_limit()
    links = TaskRecordLink.query.filter_by(task_id=task.id).all()
    record_ids = [link.record_id for link in links]

    if record_ids:
        records = (
            InspectionRecord.query
            .filter(InspectionRecord.id.in_(record_ids))
            .order_by(InspectionRecord.create_time.desc())
            .limit(limit)
            .all()
        )
    else:
        records = []

    return jsonify({
        "code": 200,
        "msg": "查询成功",
        "task": task.to_dict(),
        "total": len(record_ids),
        "limit": limit,
        "data": [record.to_dict() for record in records]
    })


# 巡检报告生成接口
@app.route("/report/<int:record_id>", methods=["GET"])
@login_required("admin", "operator")
def report(record_id):
    record = InspectionRecord.query.get(record_id)

    if record is None:
        return jsonify({
            "code": 404,
            "msg": "未找到该巡检记录"
        })

    return jsonify({
        "code": 200,
        "msg": "报告生成成功",
        "data": build_report_data(record)
    })


@app.route("/report/<int:record_id>/view", methods=["GET"])
@login_required("admin", "operator", page=True)
def report_view(record_id):
    record = InspectionRecord.query.get(record_id)

    if record is None:
        return "未找到该巡检记录", 404

    return render_template("report.html", report=build_report_data(record), download_mode=False)


@app.route("/report/<int:record_id>/download", methods=["GET"])
@login_required("admin", "operator")
def report_download(record_id):
    record = InspectionRecord.query.get(record_id)

    if record is None:
        return jsonify({
            "code": 404,
            "msg": "未找到该巡检记录"
        }), 404

    html = render_template("report.html", report=build_report_data(record), download_mode=True)
    response = make_response(html)
    response.headers["Content-Type"] = "text/html; charset=utf-8"
    response.headers["Content-Disposition"] = f"attachment; filename=crack_report_{record.id}.html"
    return response


@app.route("/report/<int:record_id>/download.docx", methods=["GET"])
@login_required("admin", "operator")
def report_download_docx(record_id):
    record = InspectionRecord.query.get(record_id)

    if record is None:
        return jsonify({
            "code": 404,
            "msg": "未找到该巡检记录"
        }), 404

    try:
        output = build_docx_report(build_report_data(record))
    except RuntimeError as exc:
        return jsonify({
            "code": 500,
            "msg": str(exc)
        }), 500

    return send_file(
        output,
        mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        as_attachment=True,
        download_name=f"crack_report_{record.id}.docx"
    )


@app.route("/report/<int:record_id>/download.pdf", methods=["GET"])
@login_required("admin", "operator")
def report_download_pdf(record_id):
    record = InspectionRecord.query.get(record_id)

    if record is None:
        return jsonify({
            "code": 404,
            "msg": "未找到该巡检记录"
        }), 404

    try:
        output = build_pdf_report(build_report_data(record))
    except RuntimeError as exc:
        return jsonify({
            "code": 500,
            "msg": str(exc)
        }), 500

    return send_file(
        output,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"crack_report_{record.id}.pdf"
    )


# 首页统计数据
@app.route("/stats", methods=["GET"])
@login_required("admin", "operator")
def stats():
    total_records = InspectionRecord.query.count()
    crack_records = InspectionRecord.query.filter_by(has_crack=True).count()
    normal_records = total_records - crack_records

    total_tasks = InspectionTask.query.count()
    not_started_tasks = InspectionTask.query.filter_by(status="未开始").count()
    running_tasks = InspectionTask.query.filter_by(status="进行中").count()
    finished_tasks = InspectionTask.query.filter_by(status="已完成").count()

    level_rows = (
        db.session.query(InspectionRecord.level, db.func.count(InspectionRecord.id))
        .group_by(InspectionRecord.level)
        .all()
    )
    level_stats = [
        {
            "level": level or "未分类",
            "count": count
        }
        for level, count in level_rows
    ]

    task_status_stats = [
        {"status": "未开始", "count": not_started_tasks},
        {"status": "进行中", "count": running_tasks},
        {"status": "已完成", "count": finished_tasks}
    ]

    recent_record_stats = []
    today = datetime.now().date()
    for offset in range(6, -1, -1):
        day = today - timedelta(days=offset)
        start_time = datetime(day.year, day.month, day.day)
        end_time = start_time + timedelta(days=1)
        day_query = InspectionRecord.query.filter(
            InspectionRecord.create_time >= start_time,
            InspectionRecord.create_time < end_time
        )
        recent_record_stats.append({
            "date": day.strftime("%m-%d"),
            "count": day_query.count(),
            "crack_count": day_query.filter(InspectionRecord.has_crack == True).count()
        })

    return jsonify({
        "code": 200,
        "msg": "统计成功",
        "data": {
            "total_records": total_records,
            "crack_records": crack_records,
            "normal_records": normal_records,
            "total_tasks": total_tasks,
            "not_started_tasks": not_started_tasks,
            "running_tasks": running_tasks,
            "finished_tasks": finished_tasks,
            "level_stats": level_stats,
            "task_status_stats": task_status_stats,
            "recent_record_stats": recent_record_stats
        }
    })


# 访问视频文件
@app.route("/videos/<filename>")
def video_file(filename):
    if filename.lower().endswith(".mp4"):
        return send_from_directory(VIDEO_FOLDER, filename, mimetype="video/mp4")
    return send_from_directory(VIDEO_FOLDER, filename)

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


# ================= 小车控制代理接口 =================
# 浏览器 -> Flask -> 小车控制服务。CAR_BASE_URL 填小车/树莓派连接 WiFi 后的地址。
@app.route("/car/config", methods=["GET", "POST"])
@login_required("observer", "admin", "operator")
def car_config():
    global CAR_BASE_URL

    if request.method == "GET":
        parsed = urlparse(CAR_BASE_URL)
        return jsonify({
            "code": 200,
            "msg": "查询成功",
            "data": {
                "base_url": CAR_BASE_URL,
                "esp32_ip": parsed.hostname or "",
                "esp32_port": parsed.port or (443 if parsed.scheme == "https" else 80),
                "esp32_url": CAR_BASE_URL,
                "timeout": CAR_REQUEST_TIMEOUT
            }
        })

    data = request.get_json(silent=True) or {}
    base_url = data.get("base_url") or data.get("esp32_url")
    esp32_ip = data.get("esp32_ip") or data.get("ip")

    if not base_url and esp32_ip:
        esp32_port = data.get("esp32_port") or data.get("port") or 80
        base_url = f"http://{esp32_ip}:{esp32_port}"

    try:
        CAR_BASE_URL = normalize_car_base_url(base_url)
    except ValueError as exc:
        return jsonify({
            "code": 400,
            "msg": str(exc)
        }), 400

    save_car_base_url(CAR_BASE_URL)
    parsed = urlparse(CAR_BASE_URL)

    return jsonify({
        "code": 200,
        "msg": "小车控制地址已更新",
        "data": {
            "base_url": CAR_BASE_URL,
            "esp32_ip": parsed.hostname or "",
            "esp32_port": parsed.port or (443 if parsed.scheme == "https" else 80),
            "esp32_url": CAR_BASE_URL,
            "timeout": CAR_REQUEST_TIMEOUT
        }
    })


@app.route("/car/scan", methods=["POST"])
@login_required("observer", "admin", "operator")
def car_scan():
    detected_subnets = get_all_private_subnets()
    scan_subnets = []
    seen_subnets = set()
    local_ips = []

    for subnet, local_ip in detected_subnets:
        if subnet not in seen_subnets:
            seen_subnets.add(subnet)
            scan_subnets.append((subnet, local_ip))
            local_ips.append(local_ip)

    for subnet in ["192.168.43", "192.168.137", "192.168.116", "192.168.1", "192.168.0"]:
        if subnet not in seen_subnets:
            seen_subnets.add(subnet)
            scan_subnets.append((subnet, ""))

    if not scan_subnets:
        return jsonify({
            "code": 500,
            "msg": "无法获取局域网网段"
        }), 500

    found = []
    threads = []
    results_lock = threading.Lock()

    def probe(ip):
        try:
            response = requests.get(f"http://{ip}:80/sensor", timeout=1.5)
            if response.status_code != 200:
                return

            payload = response.json()
            if payload.get("code") == 200:
                with results_lock:
                    found.append({
                        "ip": ip,
                        "port": 80,
                        "base_url": f"http://{ip}:80",
                        "data": payload
                    })
        except Exception:
            pass

    for subnet_prefix, _ in scan_subnets:
        for suffix in range(1, 255):
            target_ip = f"{subnet_prefix}.{suffix}"
            if target_ip in local_ips:
                continue

            thread = threading.Thread(target=probe, args=(target_ip,), daemon=True)
            thread.start()
            threads.append(thread)

            if len(threads) >= 60:
                for item in threads:
                    item.join(timeout=2)
                threads.clear()

                if found:
                    break

        if found:
            break

    for item in threads:
        item.join(timeout=2)

    if found:
        global CAR_BASE_URL
        CAR_BASE_URL = normalize_car_base_url(found[0]["base_url"])
        save_car_base_url(CAR_BASE_URL)

    return jsonify({
        "code": 200,
        "msg": f"扫描完成，发现 {len(found)} 台 ESP32 小车" if found else "未发现 ESP32 小车，请检查小车是否开机并连接同一 WiFi",
        "data": {
            "found": found,
            "auto_set": found[0]["base_url"] if found else None,
            "scanned_subnets": [subnet for subnet, _ in scan_subnets],
            "local_ips": local_ips
        }
    })


@app.route("/car/control", methods=["POST"])
@login_required("observer", "admin", "operator")
def car_control():
    data = request.get_json(silent=True) or {}
    cmd = (data.get("command") or data.get("cmd") or "").strip().lower()

    allowed_commands = {"forward", "backward", "left", "right", "stop", "speed", "servo", "light"}
    if cmd not in allowed_commands:
        return jsonify({
            "code": 400,
            "msg": "不支持的小车控制指令"
        }), 400

    params = {"cmd": cmd}

    try:
        if cmd == "speed":
            speed = int(data.get("value", 200))
            params["speed"] = max(0, min(255, speed))
        elif cmd == "servo":
            servo_num = int(data.get("num", 1))
            servo_dir = int(data.get("dir", 0))
            params["servo"] = 1 if servo_num == 1 else 2
            params["sdir"] = max(0, min(2, servo_dir))
        elif cmd == "light":
            params["light"] = 1 if int(data.get("value", 0)) else 0
    except (TypeError, ValueError):
        return jsonify({
            "code": 400,
            "msg": "小车控制参数格式不正确"
        }), 400

    try:
        resp = requests.get(
            f"{CAR_BASE_URL}/control",
            params=params,
            timeout=CAR_REQUEST_TIMEOUT
        )
        resp.raise_for_status()
        try:
            payload = resp.json()
        except ValueError:
            payload = {
                "code": 200,
                "msg": "小车已响应",
                "raw": resp.text
            }

        return jsonify(payload)
    except requests.exceptions.ConnectionError:
        return jsonify({
            "code": 503,
            "msg": "无法连接小车控制服务，请检查小车是否开机、是否连接同一 WiFi，以及后端配置的 IP 地址",
            "data": {"base_url": CAR_BASE_URL}
        }), 503
    except requests.exceptions.Timeout:
        return jsonify({
            "code": 504,
            "msg": "连接小车控制服务超时，请检查 WiFi 信号和 IP 地址",
            "data": {"base_url": CAR_BASE_URL}
        }), 504
    except requests.exceptions.RequestException as exc:
        return jsonify({
            "code": 500,
            "msg": f"小车通信异常: {exc}",
            "data": {"base_url": CAR_BASE_URL}
        }), 500


@app.route("/car/sensor", methods=["GET"])
@login_required("observer", "admin", "operator")
def car_sensor():
    try:
        resp = requests.get(
            f"{CAR_BASE_URL}/sensor",
            timeout=CAR_REQUEST_TIMEOUT
        )
        resp.raise_for_status()
        try:
            payload = resp.json()
        except ValueError:
            payload = {
                "code": 200,
                "msg": "小车传感器已响应",
                "raw": resp.text
            }

        return jsonify(payload)
    except requests.exceptions.ConnectionError:
        return jsonify({
            "code": 503,
            "msg": "无法连接小车传感器服务",
            "data": {"base_url": CAR_BASE_URL}
        }), 503
    except requests.exceptions.Timeout:
        return jsonify({
            "code": 504,
            "msg": "获取小车传感器数据超时",
            "data": {"base_url": CAR_BASE_URL}
        }), 504
    except requests.exceptions.RequestException as exc:
        return jsonify({
            "code": 500,
            "msg": f"获取小车传感器数据失败: {exc}",
            "data": {"base_url": CAR_BASE_URL}
        }), 500


# 创建默认账号
def create_default_admin():
    # 默认管理员账号：可进入操作员通道，并管理系统
    admin = User.query.filter_by(username="admin").first()

    if admin is None:
        admin = User(
            username="admin",
            password_hash=generate_password_hash("123456"),
            role="admin"
        )
        db.session.add(admin)
        print("默认管理员账号已创建：admin / 123456")

    # 默认操作员账号：可进入操作员通道，负责工单、检测、历史记录等操作
    operator = User.query.filter_by(username="operator").first()

    if operator is None:
        operator = User(
            username="operator",
            password_hash=generate_password_hash("123456"),
            role="operator"
        )
        db.session.add(operator)
        print("默认操作员账号已创建：operator / 123456")

    # 默认观察员账号：只能进入观察员通道，查看实时视频
    observer = User.query.filter_by(username="observer").first()

    if observer is None:
        observer = User(
            username="observer",
            password_hash=generate_password_hash("123456"),
            role="observer"
        )
        db.session.add(observer)
        print("默认观察员账号已创建：observer / 123456")

    db.session.commit()


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        create_default_admin()

    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True, use_reloader=False)
