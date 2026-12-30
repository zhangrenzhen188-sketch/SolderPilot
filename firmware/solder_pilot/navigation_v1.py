"""SolderPilot 离线导航最小原型。

第一版用于真机验证摄像头、屏幕、触摸和 BOM/CPL 坐标叠加。
坐标映射使用元件坐标包围盒作为临时画面范围，正式标定功能会替换它。
"""
from maix import app, camera, display, image, touchscreen
import json
import numpy as np
from pathlib import Path
import time
try:
    import cv2
except Exception:
    cv2 = None


COMPONENTS = [
    ("C5", "20pF", "C0805", 49.657, -42.926, 0),
    ("C6", "20pF", "C0805", 50.038, -52.451, 180),
    ("C7", "100nF", "C0603", 56.134, -55.499, 180),
    ("C8", "100nF", "C0603", 65.786, -53.724, 270),
    ("C9", "100nF", "C0603", 67.555, -49.202, 90),
    ("C10", "100nF", "C0603", 67.437, -45.339, 90),
    ("C11", "100nF", "C0603", 56.583, -43.686, 90),
    ("C16", "100nF", "C0603", 70.890, -41.459, 90),
    ("C17", "100nF", "C0603", 67.502, -38.165, 180),
    ("C18", "100nF", "C0603", 70.899, -45.162, 90),
    ("H2", "PZ254V-11-04P", "HDR-TH_4P", 60.960, -35.306, 0),
    ("LED1", "NCD0805R1", "LED0805", 48.387, -39.116, 0),
    ("LED2", "NCD0805R1", "LED0805", 61.976, -59.436, 0),
    ("R1", "100kΩ", "R0603", 60.000, -42.177, 180),
    ("R4", "10K", "R0603", 52.585, -38.998, 0),
    ("R6", "1kΩ", "R0603", 66.675, -60.071, 0),
    ("R7", "100kΩ", "R0603", 61.849, -56.134, 0),
    ("R8", "10kΩ", "R0603", 52.768, -55.437, 180),
    ("SW1", "TS-1101-C-W", "SW-SMD", 51.816, -58.928, 0),
    ("U2", "STM32F103C8T6", "LQFP-48", 60.706, -49.022, 270),
    ("U3", "VG6328A", "COMM-SMD", 47.879, -69.596, 270),
    ("U5", "TPLP5907MFX-3.3", "SOT-23-5", 67.564, -41.021, 180),
    ("X1", "8MHz", "OSC-SMD", 50.038, -47.752, 270),
]

X_MIN, X_MAX = 46.0, 73.0
Y_MIN, Y_MAX = -72.0, -33.0
BOARD_LEFT, BOARD_TOP = 18, 54
BOARD_RIGHT, BOARD_BOTTOM = 622, 386
CALIBRATION_FILE = Path("/tmp/solder_pilot_calibration.json")
FONT = "/maixapp/share/font/SourceHanSansCN-Regular.otf"

# 先用 CPL 元件范围外扩的默认板框，后续可以替换为 PCB 外框真实坐标。
PCB_CORNERS_MM = [(X_MIN, Y_MAX), (X_MAX, Y_MAX), (X_MAX, Y_MIN), (X_MIN, Y_MIN)]


def map_point(x_mm, y_mm):
    x = BOARD_LEFT + (x_mm - X_MIN) / (X_MAX - X_MIN) * (BOARD_RIGHT - BOARD_LEFT)
    y = BOARD_TOP + (Y_MAX - y_mm) / (Y_MAX - Y_MIN) * (BOARD_BOTTOM - BOARD_TOP)
    return int(x), int(y)


def homography_from_points(source, target):
    rows = []
    for (x, y), (u, v) in zip(source, target):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vh = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    matrix = vh[-1].reshape((3, 3))
    if abs(matrix[2, 2]) < 1e-12:
        raise ValueError("invalid homography")
    return matrix / matrix[2, 2]


def project(matrix, x_mm, y_mm):
    point = matrix @ np.asarray([x_mm, y_mm, 1.0], dtype=np.float64)
    if abs(point[2]) < 1e-12:
        raise ValueError("invalid projected point")
    return int(point[0] / point[2]), int(point[1] / point[2])


def save_calibration(matrix, image_points):
    data = {"matrix": matrix.tolist(), "image_points": image_points}
    CALIBRATION_FILE.write_text(json.dumps(data), encoding="utf-8")


def load_calibration():
    try:
        data = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
        matrix = np.asarray(data["matrix"], dtype=np.float64)
        if matrix.shape != (3, 3):
            return None
        return matrix
    except Exception:
        return None


def order_corners(points):
    """按左上、右上、右下、左下排序矩形角点。"""
    points = [(int(p[0]), int(p[1])) for p in points]
    if len(points) != 4:
        return None
    sums = [x + y for x, y in points]
    diffs = [x - y for x, y in points]
    ordered = [
        points[sums.index(min(sums))],
        points[diffs.index(max(diffs))],
        points[sums.index(max(sums))],
        points[diffs.index(min(diffs))],
    ]
    if len(set(ordered)) != 4:
        return None
    return ordered


def detect_board_quad(frame):
    """用自适应灰度分割和最大连通区域寻找 PCB 四角。

    先用画面边缘估计背景灰度，再同时寻找比背景更暗和更亮的区域。
    这样可以覆盖深色 PCB、浅色 FPC 和不同阻焊颜色，避免纸张纹理
    或丝印文字成为整块候选区域。
    """
    step = 6
    gray = {}
    for y in range(40, 392, step):
        for x in range(12, 628, step):
            try:
                pixel = frame.get_pixel(x, y)
                gray[(x, y)] = int(0.299 * int(pixel[0]) + 0.587 * int(pixel[1]) + 0.114 * int(pixel[2]))
            except Exception:
                continue
    if len(gray) < 100:
        return None
    border = [value for (x, y), value in gray.items() if x < 72 or x > 570 or y < 76 or y > 350]
    if not border:
        return None
    background = sorted(border)[len(border) // 2]
    grid = set(gray)
    candidates = []
    for direction in (-1, 1):
        mask = {point for point, value in gray.items() if direction * (value - background) >= 32}
        remaining = set(mask)
        while remaining:
            start = remaining.pop()
            component = [start]
            queue = [start]
            while queue:
                x, y = queue.pop()
                for neighbor in ((x + step, y), (x - step, y), (x, y + step), (x, y - step)):
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        component.append(neighbor)
                        queue.append(neighbor)
            if len(component) < 25:
                continue
            left = min(p[0] for p in component)
            right = max(p[0] for p in component)
            top = min(p[1] for p in component)
            bottom = max(p[1] for p in component)
            width, height = right - left, bottom - top
            area = width * height
            fill = len(component) * step * step / max(1, area)
            if width >= 120 and height >= 120 and fill >= 0.08:
                candidates.append((area * min(fill, 1.0), component))
    if not candidates:
        return None
    _, component = max(candidates, key=lambda item: item[0])
    points = component
    corners = order_corners([
        min(points, key=lambda p: p[0] + p[1]),
        max(points, key=lambda p: p[0] - p[1]),
        max(points, key=lambda p: p[0] + p[1]),
        min(points, key=lambda p: p[0] - p[1]),
    ])
    return corners


def detect_board_hsv(frame):
    """优先用 HSV 饱和度分割彩色 PCB，再返回最可信的四角。"""
    if cv2 is None:
        return None
    try:
        bgr = image.image2cv(frame, ensure_bgr=True, copy=False)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        mask = cv2.inRange(saturation, 55, 255)
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        height, width = saturation.shape[:2]
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < width * height * 0.04 or area > width * height * 0.90:
                continue
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            corners = order_corners(box)
            if corners is not None:
                candidates.append((area, corners))
        if not candidates:
            return None
        return max(candidates, key=lambda item: item[0])[1]
    except Exception:
        return None


def draw_text(canvas, x, y, text, color=(255, 255, 255), scale=1):
    canvas.draw_string(x, y, text, image.Color.from_rgb(*color), scale=scale)


def draw_ui(canvas, selected, display_mode):
    canvas.draw_rect(0, 0, 640, 48, image.Color.from_rgb(24, 30, 42), thickness=-1)
    draw_text(canvas, 16, 12, "SolderPilot  离线导航", (255, 255, 255), 1)
    mode_name = ("彩色", "灰度", "二值")[display_mode]
    draw_text(canvas, 390, 12, mode_name, (180, 230, 255), 1)
    draw_text(canvas, 520, 12, "退出", (255, 180, 180), 1)
    canvas.draw_rect(0, 394, 640, 480, image.Color.from_rgb(24, 30, 42), thickness=-1)
    if selected is None:
        draw_text(canvas, 18, 406, "点击底部位号，显示对应位置", (220, 220, 220), 1)
        return
    ref, value, footprint, x_mm, y_mm, rotation = selected
    draw_text(canvas, 18, 406, f"当前 {ref}  {value}  {footprint}", (255, 255, 255), 1)
    draw_text(canvas, 18, 435, "原型模式：坐标为临时映射，尚未四点标定", (255, 210, 120), 1)


def draw_marker(canvas, item, active, matrix=None):
    ref, value, footprint, x_mm, y_mm, rotation = item
    x, y = project(matrix, x_mm, y_mm) if matrix is not None else map_point(x_mm, y_mm)
    color = image.Color.from_rgb(255, 35, 35) if active else image.Color.from_rgb(255, 210, 20)
    size = 28 if active else 12
    canvas.draw_rect(x - size, y - size, size * 2, size * 2, color, thickness=3)
    canvas.draw_line(x - size - 8, y, x + size + 8, y, color, thickness=2)
    canvas.draw_line(x, y - size - 8, x, y + size + 8, color, thickness=2)
    draw_text(canvas, x + size + 4, y - 8, ref, (255, 35, 35) if active else (255, 210, 20), 1)


def main():
    cam = None
    screen = None
    touch = None
    selected_index = 0
    pressed = False
    display_mode = 0
    calibration_points = []
    matrix = load_calibration()
    calibrating = matrix is None
    detect_counter = 0
    try:
        image.load_font("solder_pilot", FONT, size=24)
        image.set_default_font("solder_pilot")
        cam = camera.Camera(640, 480, image.Format.FMT_RGB888)
        screen = display.Display()
        touch = touchscreen.TouchScreen()
        while not app.need_exit():
            frame = cam.read(block=False)
            if frame is None:
                time.sleep(0.03)
                continue
            if display_mode:
                gray_canvas = frame.to_format(image.Format.FMT_GRAYSCALE)
                canvas = gray_canvas.binary([[0, 128]], copy=True) if display_mode == 2 else gray_canvas
            else:
                canvas = frame
            if calibrating:
                detect_counter += 1
                if not calibration_points and detect_counter % 5 == 0:
                    detected = detect_board_hsv(frame) or detect_board_quad(frame)
                    if detected is not None:
                        calibration_points = detected
                canvas.draw_rect(0, 0, 640, 48, image.Color.from_rgb(24, 30, 42), thickness=-1)
                draw_text(canvas, 16, 12, "SolderPilot  四点标定", (255, 255, 255), 1)
                draw_text(canvas, 390, 12, ("彩色", "灰度", "二值")[display_mode], (180, 230, 255), 1)
                draw_text(canvas, 520, 12, "退出", (255, 180, 180), 1)
                canvas.draw_rect(0, 394, 640, 480, image.Color.from_rgb(24, 30, 42), thickness=-1)
                if len(calibration_points) == 4:
                    draw_text(canvas, 18, 406, "已自动识别 PCB 外框", (120, 255, 120), 1)
                    draw_text(canvas, 18, 435, "点击右侧确认标定，左侧重新识别", (255, 210, 120), 1)
                    canvas.draw_rect(320, 400, 302, 66, image.Color.from_rgb(35, 110, 65), thickness=-1)
                    draw_text(canvas, 410, 420, "确认标定", (255, 255, 255), 1)
                    for i, (px, py) in enumerate(calibration_points):
                        nx, ny = calibration_points[(i + 1) % 4]
                        canvas.draw_line(px, py, nx, ny, image.Color.from_rgb(0, 255, 0), thickness=3)
                        canvas.draw_line(px - 10, py, px + 10, py, image.Color.from_rgb(0, 255, 0), thickness=2)
                        canvas.draw_line(px, py - 10, px, py + 10, image.Color.from_rgb(0, 255, 0), thickness=2)
                else:
                    draw_text(canvas, 18, 406, "正在自动识别 PCB 外框…", (255, 255, 255), 1)
                    draw_text(canvas, 18, 435, "请固定 PCB，并保证外框完整可见", (255, 210, 120), 1)
            else:
                item = COMPONENTS[selected_index]
                draw_marker(canvas, item, True, matrix)
                for other in COMPONENTS:
                    if other is not item:
                        draw_marker(canvas, other, False, matrix)
                draw_ui(canvas, item, display_mode)
            x, y, down = touch.read()
            tap = bool(down) and not pressed
            pressed = bool(down)
            if tap:
                if x >= 510 and y < 54:
                    break
                if x >= 360 and x < 500 and y < 54:
                    display_mode = (display_mode + 1) % 3
                    continue
                if calibrating:
                    if len(calibration_points) == 4 and y >= 394:
                        if x >= 320:
                            matrix = homography_from_points(PCB_CORNERS_MM, calibration_points)
                            save_calibration(matrix, calibration_points)
                            calibrating = False
                        else:
                            calibration_points = []
                elif y >= 394:
                    slot = min(len(COMPONENTS) - 1, max(0, int(x / 640 * len(COMPONENTS))))
                    selected_index = slot
            screen.show(canvas)
            time.sleep(0.045)
    finally:
        for resource in (cam, touch, screen):
            if resource is not None:
                try:
                    resource.close()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
