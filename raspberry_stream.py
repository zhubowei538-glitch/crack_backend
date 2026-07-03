"""
树莓派实时视频帧上传 + 后端控制拍照脚本。

运行位置：树莓派端，不要写进 Flask 后端 app.py。

功能：
1. 打开树莓派摄像头；
2. 持续把 JPG 帧上传到 Flask 后端 /stream_frame，用于网页实时预览；
3. 定时访问 /raspberry/capture_command 查询后端拍照命令；
4. 后端返回 capture=True 时，把当前帧作为图片上传到 /capture/upload，并由后端直接调用算法检测。

使用前请确认：
1. 树莓派和运行 Flask 后端的电脑在同一个 WiFi / 局域网。
2. Flask 后端使用 app.run(host="0.0.0.0", port=5000, ...) 启动。
3. SERVER_BASE_URL 中的 IP 要改成“运行 Flask 后端那台电脑”的 IPv4 地址。
"""

import cv2
import time
import requests
from datetime import datetime

# =========================================================
# 默认后端地址：
# 这里先用示例 IP：192.168.1.8
#
# 后续如果你的 Flask 程序运行在树莓派那位同学的电脑上，
# 就把 192.168.1.8 改成“那位同学电脑的 IPv4 地址”。
#
# 例如同学电脑 IP 是 192.168.1.23，
# 就改成：
# SERVER_BASE_URL = "http://192.168.1.23:5000"
# =========================================================
SERVER_BASE_URL = "http://192.168.19.220:5000"
FRAME_UPLOAD_URL = f"{SERVER_BASE_URL}/stream_frame"
CAPTURE_COMMAND_URL = f"{SERVER_BASE_URL}/raspberry/capture_command"
PHOTO_UPLOAD_URL = f"{SERVER_BASE_URL}/capture/upload"

# 如果要绑定某个巡检工单，就填写工单 ID，例如 "1"。
# 不绑定工单就写空字符串：TASK_ID = ""
TASK_ID = "1"

# 摄像头编号。普通 USB 摄像头通常为 0；树莓派摄像头也可先尝试 0。
CAMERA_INDEX = 0

# 每秒上传帧数控制：0.1 秒上传一帧，约等于 10 FPS。
UPLOAD_INTERVAL = 0.1

# 每隔多少秒向后端查询一次拍照命令。
COMMAND_CHECK_INTERVAL = 1.0


def fetch_capture_command():
    """向后端查询当前是否需要拍照。"""
    try:
        response = requests.get(CAPTURE_COMMAND_URL, timeout=3)
        data = response.json()
        if data.get("code") == 200:
            return data.get("capture", False), data.get("capture_id")
    except Exception as e:
        print("查询拍照命令失败：", e)

    return None, None


def upload_capture_photo(image_bytes, capture_id):
    """把当前摄像头画面作为拍照图片上传到后端检测。"""
    try:
        upload_id = capture_id or datetime.now().strftime("%Y%m%d%H%M%S%f")
        files = {
            "image": (f"{upload_id}_capture.jpg", image_bytes, "image/jpeg")
        }
        data = {
            "capture_id": upload_id
        }
        if TASK_ID:
            data["task_id"] = TASK_ID

        response = requests.post(PHOTO_UPLOAD_URL, files=files, data=data, timeout=30)
        print("拍照图片上传结果：", response.json())
        return response.ok
    except Exception as e:
        print("拍照图片上传失败：", e)
        return False


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("摄像头打开失败，请检查摄像头连接或 CAMERA_INDEX 设置。")
        return

    print("摄像头启动成功，开始上传实时视频帧...")
    print("实时帧上传地址：", FRAME_UPLOAD_URL)
    print("拍照命令查询地址：", CAPTURE_COMMAND_URL)

    last_command_check_time = 0
    last_uploaded_capture_id = None

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                print("读取摄像头画面失败，1秒后重试。")
                time.sleep(1)
                continue

            # 降低分辨率，减少网络压力；实时预览和拍照上传都使用这个尺寸。
            frame = cv2.resize(frame, (640, 480))

            # 编码成 JPG，并上传给后端实时预览。
            success, encoded_frame = cv2.imencode(".jpg", frame)

            if not success:
                print("视频帧编码失败。")
                continue

            frame_bytes = encoded_frame.tobytes()

            # 定时查询后端是否要求拍照。
            now = time.time()
            if now - last_command_check_time >= COMMAND_CHECK_INTERVAL:
                command_capture, capture_id = fetch_capture_command()
                last_command_check_time = now

                if command_capture is True and capture_id != last_uploaded_capture_id:
                    if upload_capture_photo(frame_bytes, capture_id):
                        last_uploaded_capture_id = capture_id

            files = {
                "frame": ("frame.jpg", frame_bytes, "image/jpeg")
            }

            data = {}
            if TASK_ID:
                data["task_id"] = TASK_ID

            try:
                response = requests.post(
                    FRAME_UPLOAD_URL,
                    files=files,
                    data=data,
                    timeout=5
                )
                print("实时帧上传结果：", response.json())

            except Exception as e:
                print("实时帧上传失败：", e)

            time.sleep(UPLOAD_INTERVAL)

    finally:
        cap.release()


if __name__ == "__main__":
    main()
