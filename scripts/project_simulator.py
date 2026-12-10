#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""运行 YOLO，并将 LiDAR MarkerArray 中的 3D 框投影到相机图像。"""


##如果要测试Yolo的功能，可以source ~/auto/yolo11/venv/bin/activate激活终端内对应的python环境。
import json
import math
import os
import copy
import threading
from collections import deque
import cv2
import numpy as np
import rospy
import tf.transformations
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import CameraInfo, Image
from visualization_msgs.msg import Marker, MarkerArray
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
import time

class ProjectBboxNode:
    def __init__(self):
        # 本节点只同步相机图像和 LiDAR 三维框，不订阅原始点云。
        rospy.init_node("project_bbox_node")

        # 输入输出话题及标定文件路径均可通过 launch 参数覆盖。
        self.image_topic = rospy.get_param("~image_topic", "/oak/rgb/image_raw")
        self.camera_info_topic = rospy.get_param("~camera_info_topic", "/oak/rgb/camera_info")
        self.bbox_topic = rospy.get_param("~bbox_topic", "/lidar/bboxes")
        self.output_topic = rospy.get_param("~output_image_topic", "/fusion/projected_image")
        self.output_detections_topic = rospy.get_param(
            "~output_detections_topic", "/fusion/detections_2d"
        )


        # Resolve calibration relative to this script, so direct python startup
        # does not require a catkin package or rospkg lookup.
        repo_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.intrinsics_json = rospy.get_param(
            "~intrinsics_json",
            os.path.join(repo_path, "config", "camera_1_intrinsics.json"),
        )


        self.extrinsic_json = rospy.get_param(
            "~extrinsic_json",
            os.path.join(repo_path, "config", "camera_1_extrinsics.json"),
        )

        # 图像与 MarkerArray 按各 Marker 的采集时间配对。
        self.bbox_slop_sec = float(rospy.get_param("~bbox_slop_sec", 0.20))
        self.max_clock_skew_sec = float(rospy.get_param("~max_clock_skew_sec", 2.0))
        self.check_clock_skew = bool(rospy.get_param("~check_clock_skew", True))
        self.min_depth_m = float(rospy.get_param("~min_depth_m", 0.15))
        self.yolo_model_path = os.path.expanduser(
            rospy.get_param("~yolo_model_path", os.environ.get("YOLO_MODEL_PATH", "/home/robot/auto/yolov8n.pt"))
        )
        self.yolo_image_size = int(rospy.get_param("~yolo_image_size", 640))
        self.yolo_confidence = float(rospy.get_param("~yolo_confidence", 0.25))
        self.yolo_iou = float(rospy.get_param("~yolo_iou", 0.45))
        self.yolo_device = str(rospy.get_param("~yolo_device", "0"))
        # 默认沿用相机采集时间，使图像与 Detection2DArray 可用于后续按帧关联。
        self.output_stamp_with_system_time = bool(
            rospy.get_param("~output_stamp_with_system_time", False)
        )
        self.undo_lidar_preprocessing = bool(
            rospy.get_param("~undo_lidar_preprocessing", False)
        )
        # 若 bbox 发布前给坐标加过平移，可在此配置逆补偿。
        self.cloud_frame_translation = np.asarray(
            rospy.get_param("~cloud_frame_translation", [1.53, -0.7, -0.35]),
            dtype=np.float64,
        ).reshape(3)

        # deque 保存尚未配对的图像和近期 bbox；锁保护回调间共享缓存和相机参数。
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.pending_frames = deque(maxlen=8)
        self.bbox_cache = deque(maxlen=24)

        # 先读取 JSON 标定，再建立图像、bbox 和输出话题。
        self._load_calibration()

        if not self.yolo_model_path:
            raise rospy.ROSInitException(
                "未指定 YOLO 模型；通过 _yolo_model_path:=/绝对路径/model.pt 设置，"
                "或设置环境变量 YOLO_MODEL_PATH"
            )
        if not os.path.isfile(self.yolo_model_path):
            raise rospy.ROSInitException(
                "YOLO 模型文件不存在: %s；请设置 ~yolo_model_path" % self.yolo_model_path
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise rospy.ROSInitException(
                "当前 Python 环境未安装 ultralytics；请使用 AD10 的 YOLO venv 启动: %s"
                % exc
            )
        rospy.loginfo("正在加载 YOLO 模型: %s", self.yolo_model_path)
        self.yolo_model = YOLO(self.yolo_model_path)
        rospy.loginfo(
            "YOLO 参数 | imgsz=%d conf=%.2f iou=%.2f device=%s",
            self.yolo_image_size,
            self.yolo_confidence,
            self.yolo_iou,
            self.yolo_device,
        )

        self.image_pub = rospy.Publisher(self.output_topic, Image, queue_size=1)
        self.detections_pub = rospy.Publisher(
            self.output_detections_topic, Detection2DArray, queue_size=1
        )
        self.camera_info_sub = rospy.Subscriber(
            self.camera_info_topic, CameraInfo, self._camera_info_callback, queue_size=1
        )

        self.image_sub = rospy.Subscriber(
            self.image_topic, Image, self._image_callback, queue_size=1
        )
        self.bbox_sub = rospy.Subscriber(
            self.bbox_topic, MarkerArray, self._bbox_callback, queue_size=10
        )

        rospy.loginfo(
            "BBox 投影节点启动 | image=%s CameraInfo=%s bbox=%s "
            "output_image=%s output_detections=%s",
            self.image_topic,
            self.camera_info_topic,
            self.bbox_topic,
            self.output_topic,
            self.output_detections_topic,
        )
        rospy.loginfo(
            "时间参数(秒) | image-bbox同步=%.3f 输入时钟最大偏差=%.3f",
            self.bbox_slop_sec,
            self.max_clock_skew_sec,
        )
        rospy.loginfo(
            "标定已加载 | K=%s | LiDAR->相机平移(m)=%s | JSON图像尺寸=%s",
            np.array2string(self.json_camera_matrix, precision=2),
            np.array2string(self.translation_camera_from_lidar, precision=4),
            self.calibration_image_size,
        )
        rospy.loginfo(
            "BBox坐标平移逆补偿 | enabled=%s | offset(m)=%s",
            self.undo_lidar_preprocessing,
            np.array2string(self.cloud_frame_translation, precision=4),
        )


        print("投影节点初始化完成")
        self.count = time.perf_counter()


    def _load_calibration(self):
        """加载相机内参、畸变参数以及 LiDAR 到相机的外参。"""
        try:
            with open(self.intrinsics_json, "r", encoding="utf-8") as stream:
                intrinsics = json.load(stream)
            with open(self.extrinsic_json, "r", encoding="utf-8") as stream:
                extrinsics = json.load(stream)
        except (OSError, ValueError) as exc:
            raise rospy.ROSInitException("Cannot load calibration JSON: %s" % exc)

        # 保存 JSON 内参作为 CameraInfo 尚未到达时的回退值。
        self.json_camera_matrix = np.asarray(intrinsics["camera_matrix"], dtype=np.float64)
        self.json_distortion = np.asarray(intrinsics.get("distortion", []), dtype=np.float64)
        size = intrinsics.get("image_size_wh", [])
        self.calibration_image_size = tuple(size[:2]) if len(size) >= 2 else None

        # 兼容通用 LiDAR 命名及旧版 Airy 命名，也接受 4x4 齐次矩阵。
        if "rotation_camera_from_lidar" in extrinsics:
            self.rotation_camera_from_lidar = np.asarray(
                extrinsics["rotation_camera_from_lidar"], dtype=np.float64
            )
            self.translation_camera_from_lidar = np.asarray(
                extrinsics["translation_camera_from_lidar_m"], dtype=np.float64
            ).reshape(3)
        elif "rotation_camera_from_airy" in extrinsics:
            self.rotation_camera_from_lidar = np.asarray(
                extrinsics["rotation_camera_from_airy"], dtype=np.float64
            )
            self.translation_camera_from_lidar = np.asarray(
                extrinsics["translation_camera_from_airy_m"], dtype=np.float64
            ).reshape(3)
        elif "T_camera_from_lidar" in extrinsics:
            transform = np.asarray(extrinsics["T_camera_from_lidar"], dtype=np.float64)
            self.rotation_camera_from_lidar = transform[:3, :3]
            self.translation_camera_from_lidar = transform[:3, 3]
        elif "T_camera_from_airy" in extrinsics:
            transform = np.asarray(extrinsics["T_camera_from_airy"], dtype=np.float64)
            self.rotation_camera_from_lidar = transform[:3, :3]
            self.translation_camera_from_lidar = transform[:3, 3]
        else:
            raise rospy.ROSInitException(
                "Extrinsic JSON needs camera_from_lidar rotation/translation "
                "or a T_camera_from_lidar matrix"
            )

        if self.json_camera_matrix.shape != (3, 3):
            raise rospy.ROSInitException("camera_matrix must be a 3x3 matrix")
        if self.rotation_camera_from_lidar.shape != (3, 3):
            raise rospy.ROSInitException("LiDAR-to-camera rotation must be 3x3")
        if not np.isfinite(self.rotation_camera_from_lidar).all() or not np.isfinite(
            self.translation_camera_from_lidar
        ).all():
            raise rospy.ROSInitException("Extrinsic calibration contains non-finite values")

        self.camera_matrix = self.json_camera_matrix.copy()
        self.distortion = self.json_distortion.copy()
        self.camera_info_received = False

    def _camera_info_callback(self, msg):
        """接收相机驱动发布的实时内参；有效时优先于 JSON 内参。"""
        matrix = np.asarray(msg.K, dtype=np.float64).reshape(3, 3)
        if msg.width <= 0 or msg.height <= 0 or matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
            rospy.logwarn_throttle(5.0, "CameraInfo 无效，继续使用 intrinsics JSON")
            return
        with self.lock:
            self.camera_matrix = matrix
            self.distortion = np.asarray(msg.D, dtype=np.float64)
            self.camera_info_size = (int(msg.width), int(msg.height))
            self.camera_info_received = True
        camera_info_stamp = self._stamp_sec(msg)
        if camera_info_stamp is None:
            rospy.logwarn_throttle(30.0, "CameraInfo 时间戳为零；按静态标定参数使用")
        else:
            age = rospy.Time.now().to_sec() - camera_info_stamp
            if abs(age) > self.max_clock_skew_sec:
                rospy.logwarn_throttle(
                    10.0,
                    "CameraInfo 时间戳与 AD10 系统时钟偏差 %.3f s；请核对相机驱动时钟",
                    age,
                )

    @staticmethod
    def _stamp_sec(msg):
        """取 ROS 消息 Header 时间戳；缺失或为零时返回 None。"""
        stamp = getattr(getattr(msg, "header", None), "stamp", None)
        if stamp is None:
            return None
        value = stamp.to_sec()
        return value if value > 0.0 else None

    @staticmethod
    def _marker_array_stamp(msg, receive_time):
        """MarkerArray 本身没有 Header，使用其中 marker 时间戳的中位数。"""
        stamps = [
            marker.header.stamp.to_sec()
            for marker in msg.markers
            if marker.header.stamp.to_sec() > 0.0
        ]
        # MarkerArray 顶层没有 Header；空数组时使用本机接收时间作为时间戳。
        return float(np.median(stamps)) if stamps else receive_time

    def _image_callback(self, image_msg):
        """缓存相机帧，并尝试与最近的 LiDAR MarkerArray 配对。"""
        image_stamp = self._stamp_sec(image_msg)
        if image_stamp is None:
            rospy.logwarn_throttle(3.0, "图像 Header.stamp 为零，跳过该帧")
            return
        frame = {
            "image": image_msg,
            "image_stamp": image_stamp,
            "pair_stamp": image_stamp,
        }
        with self.lock:
            self.pending_frames.append(frame)
        self._match_pending_frames()

    def _bbox_callback(self, msg):
        """缓存 MarkerArray，并与等待中的图像按采集时间配对。"""
        receive_time = rospy.Time.now().to_sec()
        stamp = self._marker_array_stamp(msg, receive_time)
        with self.lock:
            self.bbox_cache.append((stamp, msg, receive_time))
        self._match_pending_frames()

    def _match_pending_frames(self):
        """匹配最近的图像和 bbox；超出容差的旧消息会被丢弃。"""
        matches = []
        with self.lock:
            while self.pending_frames and self.bbox_cache:
                frame = self.pending_frames[0]
                best_index = min(
                    range(len(self.bbox_cache)),
                    key=lambda index: abs(self.bbox_cache[index][0] - frame["pair_stamp"]),
                )
                bbox_stamp, bbox_msg, _ = self.bbox_cache[best_index]
                delta = abs(bbox_stamp - frame["pair_stamp"])
                if delta > self.bbox_slop_sec:
                    if bbox_stamp < frame["pair_stamp"] - self.bbox_slop_sec:
                        del self.bbox_cache[best_index]
                        continue
                    self.pending_frames.popleft()
                    rospy.logwarn_throttle(
                        3.0,
                        "未找到时间匹配的 bbox MarkerArray，丢弃一帧图像",
                    )
                    continue
                self.pending_frames.popleft()
                del self.bbox_cache[best_index]
                matches.append((frame, bbox_msg, bbox_stamp))

        for frame, bbox_msg, bbox_stamp in matches:
            self._process_frame(frame, bbox_msg, bbox_stamp)

    def _validate_timestamps(self, frame, bbox_stamp=None):
        """校验图像与 bbox 的采集时间差及输入时钟偏差。"""
        now = rospy.Time.now().to_sec()
        stamps = {"image": frame["image_stamp"]}
        if bbox_stamp is not None:
            stamps["bbox"] = bbox_stamp

        if bbox_stamp is not None:
            delta = abs(frame["image_stamp"] - bbox_stamp)
            if delta > self.bbox_slop_sec + 1e-3:
                rospy.logwarn_throttle(
                    3.0,
                    "图像/bbox 时间差 %.3f s 超过阈值 %.3f s，丢弃帧",
                    delta,
                    self.bbox_slop_sec,
                )
                return False

        if self.check_clock_skew:
            bad = [(name, stamp, now - stamp) for name, stamp in stamps.items()
                   if abs(now - stamp) > self.max_clock_skew_sec]
            if bad:
                name, stamp, skew = bad[0]
                rospy.logwarn_throttle(
                    3.0,
                    "%s 时间戳与 ROS 当前时钟偏差 %.3f s，丢弃帧；"
                    "如使用合成时间戳，请设置 ~check_clock_skew:=false",
                    name,
                    skew,
                )
                return False
        return True

    def _camera_model_for_image(self, width, height):
        """取得当前相机模型，并按实际图像分辨率缩放相机矩阵的焦距和主点。"""
        with self.lock:
            matrix = self.camera_matrix.copy()
            distortion = self.distortion.copy()
            from_topic = self.camera_info_received
            camera_info_size = getattr(self, "camera_info_size", None)

        reference_size = camera_info_size if from_topic else self.calibration_image_size
        if reference_size:
            calib_width, calib_height = reference_size
            if calib_width > 0 and calib_height > 0:
                matrix[0, :] *= float(width) / calib_width
                matrix[1, :] *= float(height) / calib_height
        return matrix, distortion, from_topic

    def _lidar_to_camera(self, points_lidar):
        """可选撤销 bbox 前处理平移，再应用 LiDAR 到相机外参。"""
        points_calibration_frame = points_lidar
        if self.undo_lidar_preprocessing:
            # 当前 lidar_process.py 的 debug_flag=1：不旋转，只执行
            # p_cloud = p_lidar + lidar_offset，所以逆操作是减去同一个 offset。
            points_calibration_frame = points_lidar - self.cloud_frame_translation
        return (
            points_calibration_frame @ self.rotation_camera_from_lidar.T
            + self.translation_camera_from_lidar
        )

    @staticmethod
    def _project_camera_points(points_camera, camera_matrix, distortion):
        """用 OpenCV 相机模型将相机坐标 (米) 投影到图像像素坐标。"""
        projected, _ = cv2.projectPoints(
            points_camera.reshape(-1, 1, 3),
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            camera_matrix,
            distortion,
        )
        return projected.reshape(-1, 2)

    @staticmethod
    def _make_2d_detection(header, source, object_id, class_id, class_name, score, xyxy):
        """创建统一的 2D 检测消息；detection.id 标明来源和目标编号。"""
        detection = Detection2D()
        detection.header = copy.deepcopy(header)
        x1, y1, x2, y2 = [float(value) for value in xyxy]
        detection.bbox.center.x = 0.5 * (x1 + x2)
        detection.bbox.center.y = 0.5 * (y1 + y2)
        if hasattr(detection.bbox.center, "theta"):
            detection.bbox.center.theta = 0.0
        detection.bbox.size_x = max(0.0, x2 - x1)
        detection.bbox.size_y = max(0.0, y2 - y1)
        if hasattr(detection, "id"):
            detection.id = "%s:%s" % (source, object_id)

        result = ObjectHypothesisWithPose()
        hypothesis = getattr(result, "hypothesis", result)
        if hasattr(hypothesis, "class_id"):
            hypothesis.class_id = str(class_name)
        elif hasattr(hypothesis, "id"):
            id_type = hypothesis._slot_types[hypothesis.__slots__.index("id")]
            hypothesis.id = str(class_name) if id_type == "string" else int(class_id)
        if hasattr(hypothesis, "score"):
            hypothesis.score = float(score)
        detection.results.append(result)
        return detection

    def _run_yolo(self, image):
        """在原始相机图像上运行 YOLO，返回带 YOLO 框的图像和框坐标。"""





        

        results = self.yolo_model.predict(
            source=image,
            imgsz=self.yolo_image_size,
            conf=self.yolo_confidence,
            iou=self.yolo_iou,
            device=self.yolo_device,
            verbose=False,
        )
        if not results:
            return image, []
        

        result = results[0]
        boxes = result.boxes
        detections = []
        if boxes is not None:
            class_ids = boxes.cls.detach().cpu().numpy().astype(np.int32)
            scores = boxes.conf.detach().cpu().numpy()
            coordinates = boxes.xyxy.detach().cpu().numpy()
            names = result.names
            for class_id, score, xyxy in zip(class_ids, scores, coordinates):
                class_name = (
                    str(names.get(int(class_id), class_id))
                    if isinstance(names, dict)
                    else str(names[int(class_id)])
                )
                detections.append((int(class_id), class_name, float(score), xyxy))
                
        rospy.loginfo("YOLO接受到推理detect完成总时间:%s", (time.perf_counter() - self.count)*1000)

        self.count = time.perf_counter() 

        return result.plot(), detections

    @staticmethod
    def _marker_corners_lidar(marker):
        """根据 CUBE Marker 的尺寸、姿态和中心位置，计算 LiDAR 坐标系下的八个角点。"""
        sx, sy, sz = marker.scale.x, marker.scale.y, marker.scale.z
        if min(sx, sy, sz) <= 0.0:
            return np.empty((0, 3), dtype=np.float64)
        half = np.asarray([sx, sy, sz], dtype=np.float64) * 0.5
        corners = np.asarray(
            [
                [-half[0], -half[1], -half[2]],
                [ half[0], -half[1], -half[2]],
                [ half[0],  half[1], -half[2]],
                [-half[0],  half[1], -half[2]],
                [-half[0], -half[1],  half[2]],
                [ half[0], -half[1],  half[2]],
                [ half[0],  half[1],  half[2]],
                [-half[0],  half[1],  half[2]],
            ],
            dtype=np.float64,
        )
        q = marker.pose.orientation
        quat = np.asarray([q.x, q.y, q.z, q.w], dtype=np.float64)
        if np.linalg.norm(quat) < 1e-9:
            quat = np.asarray([0.0, 0.0, 0.0, 1.0])
        rotation = tf.transformations.quaternion_matrix(quat)[:3, :3]
        center = np.asarray(
            [marker.pose.position.x, marker.pose.position.y, marker.pose.position.z],
            dtype=np.float64,
        )
        return corners @ rotation.T + center

    def _draw_bboxes(self, image, marker_array, camera_matrix, distortion):
        """将 MarkerArray 中的立方体框投影为绿色线框，并标出聚类 ID。"""
        height, width = image.shape[:2]
        edges = (
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        )
        projected_boxes = []
        for marker in marker_array.markers:
            if marker.action not in (Marker.ADD, Marker.MODIFY) or marker.type != Marker.CUBE:
                continue
            corners_lidar = self._marker_corners_lidar(marker)
            if corners_lidar.shape != (8, 3):
                continue
            corners_camera = self._lidar_to_camera(corners_lidar)
            pixels = self._project_camera_points(corners_camera, camera_matrix, distortion)

            visible = (
                (corners_camera[:, 2] > self.min_depth_m)
                & np.isfinite(pixels).all(axis=1)
            )
            visible_pixels = pixels[visible]
            if visible_pixels.size:
                x_min = float(np.min(visible_pixels[:, 0]))
                y_min = float(np.min(visible_pixels[:, 1]))
                x_max = float(np.max(visible_pixels[:, 0]))
                y_max = float(np.max(visible_pixels[:, 1]))
                if x_max >= 0 and y_max >= 0 and x_min < width and y_min < height:
                    x1 = int(np.clip(math.floor(x_min), 0, width - 1))
                    y1 = int(np.clip(math.floor(y_min), 0, height - 1))
                    x2 = int(np.clip(math.ceil(x_max), 0, width - 1))
                    y2 = int(np.clip(math.ceil(y_max), 0, height - 1))
                    if x2 > x1 and y2 > y1:
                        projected_boxes.append((int(marker.id), (x1, y1, x2, y2)))

            for start, end in edges:
                p0 = corners_camera[start]
                p1 = corners_camera[end]
                if p0[2] <= self.min_depth_m or p1[2] <= self.min_depth_m:
                    continue
                u0, v0 = pixels[start]
                u1, v1 = pixels[end]
                if not np.isfinite([u0, v0, u1, v1]).all():
                    continue
                cv2.line(
                    image,
                    (int(round(u0)), int(round(v0))),
                    (int(round(u1)), int(round(v1))),
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            if np.any(visible):
                center_px = np.mean(pixels[visible], axis=0)
                if np.isfinite(center_px).all():
                    u = int(np.clip(round(center_px[0]), 0, width - 1))
                    v = int(np.clip(round(center_px[1]), 0, height - 1))
                    cv2.putText(
                        image,
                        "cluster %d" % marker.id,
                        (u, v),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
        return projected_boxes

    def _process_frame(self, frame, bbox_msg, bbox_stamp):
        """运行 YOLO，投影三维框，并发布叠加图像和 2D 检测数组。"""
        started = time.perf_counter()
        if not self._validate_timestamps(frame, bbox_stamp):
            return

        try:
            image = self.bridge.imgmsg_to_cv2(frame["image"], desired_encoding="bgr8")
        except CvBridgeError as exc:
            rospy.logerr_throttle(3.0, "图像转换失败: %s", exc)
            return

        height, width = image.shape[:2]
        camera_matrix, distortion, from_topic = self._camera_model_for_image(width, height)
        if not from_topic:
            rospy.logwarn_throttle(
                10.0,
                "尚未收到有效 CameraInfo，使用 intrinsics JSON 中的相机参数",
            )

        try:
            image, yolo_boxes = self._run_yolo(image)
        except Exception as exc:
            rospy.logerr_throttle(5.0, "YOLO 推理失败，本帧仍投影 LiDAR 框: %s", exc)
            yolo_boxes = []

        output_header = copy.deepcopy(frame["image"].header)
        if self.output_stamp_with_system_time:
            output_header.stamp = rospy.Time.now()
        detection_array = Detection2DArray()
        detection_array.header = copy.deepcopy(output_header)
        for index, (class_id, class_name, score, xyxy) in enumerate(yolo_boxes):
            detection_array.detections.append(
                self._make_2d_detection(
                    output_header, "yolo", index, class_id, class_name, score, xyxy
                )
            )

        projected_boxes = self._draw_bboxes(
            image, bbox_msg, camera_matrix, distortion
        ) if bbox_msg is not None else []
        for marker_id, xyxy in projected_boxes:
            detection_array.detections.append(
                self._make_2d_detection(
                    output_header,
                    "lidar_bbox",
                    marker_id,
                    -1,
                    "lidar_bbox",
                    1.0,
                    xyxy,
                )
            )

        output = self.bridge.cv2_to_imgmsg(image, encoding="bgr8")
        output.header = copy.deepcopy(output_header)
        self.image_pub.publish(output)
        self.detections_pub.publish(detection_array)
        rospy.loginfo_throttle(
            2.0,
            "BBox 投影完成 | boxes=%d yolo=%d image-bbox_dt=%.3f s elapsed=%.1f ms",
            len(projected_boxes),
            len(yolo_boxes),
            abs(frame["image_stamp"] - bbox_stamp) if bbox_stamp is not None else 0.0,
            (time.perf_counter() - started) * 1000.0,
        )


if __name__ == "__main__":
    # 独立运行节点并保持 ROS 回调循环；收到 ROS 中断后正常退出。
    try:
        ProjectBboxNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
