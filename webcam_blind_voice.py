# -*- coding: utf-8 -*-

import os
import cv2
import time
import numpy as np
import tensorflow as tf
import pyttsx3

# -----------------------------
# CONFIGURATION
# -----------------------------
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

engine = pyttsx3.init()
engine.setProperty('rate', 150)

# Prevent repeated voice spam
last_spoken = {}
SPEAK_DELAY = 3  # seconds between announcements per object

# -----------------------------
# FULL COCO LABEL MAP (90)
# -----------------------------
COCO_LABELS = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
    6: "bus", 7: "train", 8: "truck", 9: "boat", 10: "traffic light",
    11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench",
    16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep",
    21: "cow", 22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe",
    27: "backpack", 28: "umbrella", 31: "handbag", 32: "tie", 33: "suitcase",
    34: "frisbee", 35: "skis", 36: "snowboard", 37: "sports ball",
    38: "kite", 39: "baseball bat", 40: "baseball glove",
    41: "skateboard", 42: "surfboard", 43: "tennis racket",
    44: "bottle", 46: "wine glass", 47: "cup", 48: "fork",
    49: "knife", 50: "spoon", 51: "bowl", 52: "banana",
    53: "apple", 54: "sandwich", 55: "orange", 56: "broccoli",
    57: "carrot", 58: "hot dog", 59: "pizza", 60: "donut",
    61: "cake", 62: "chair", 63: "couch", 64: "potted plant",
    65: "bed", 67: "dining table", 70: "toilet", 72: "tv",
    73: "laptop", 74: "mouse", 75: "remote", 76: "keyboard",
    77: "cell phone", 78: "microwave", 79: "oven", 80: "toaster",
    81: "sink", 82: "refrigerator", 84: "book", 85: "clock",
    86: "vase", 87: "scissors", 88: "teddy bear",
    89: "hair drier", 90: "toothbrush"
}

# -----------------------------
# REAL HEIGHTS (mm) – SAFE & APPROX
# Distance only announced for these
# -----------------------------
REAL_HEIGHTS = {
    "person": 1650,
    "car": 1550,
    "bus": 3500,
    "truck": 3500,
    "bicycle": 1200,
    "motorcycle": 1200,
    "chair": 900,
    "couch": 900,
    "bed": 500,
    "dining table": 750,
    "tv": 600,
    "laptop": 250,
    "cell phone": 150,
    "bottle": 250,
    "book": 230,
    "keyboard": 180,
    "mouse": 50
}

# Camera parameters (approx webcam values)
FOCAL_MM = 4.17
SENSOR_MM = 6.4

# -----------------------------
# MODEL PATH
# -----------------------------
MODEL_NAME = "ssd_inception_v2_coco_2018_01_28"
PATH_TO_CKPT = os.path.join(MODEL_NAME, "frozen_inference_graph.pb")

# -----------------------------
# LOAD MODEL
# -----------------------------
print("[INFO] Loading TensorFlow model...")

detection_graph = tf.Graph()
with detection_graph.as_default():
    graph_def = tf.compat.v1.GraphDef()
    with tf.io.gfile.GFile(PATH_TO_CKPT, "rb") as f:
        graph_def.ParseFromString(f.read())
        tf.import_graph_def(graph_def, name="")



        

# -----------------------------
# WEBCAM
# -----------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("❌ Cannot open webcam")

# -----------------------------
# RUN DETECTION
# -----------------------------
with detection_graph.as_default():
    with tf.compat.v1.Session(graph=detection_graph) as sess:

        image_tensor = detection_graph.get_tensor_by_name("image_tensor:0")
        boxes = detection_graph.get_tensor_by_name("detection_boxes:0")
        scores = detection_graph.get_tensor_by_name("detection_scores:0")
        classes = detection_graph.get_tensor_by_name("detection_classes:0")

        print("[INFO] System started | Press x to exit")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w, _ = frame.shape
            inp = np.expand_dims(frame, axis=0)

            b, s, c = sess.run([boxes, scores, classes],
                               feed_dict={image_tensor: inp})

            for i in range(len(s[0])):
                if s[0][i] < 0.5:
                    continue

                class_id = int(c[0][i])
                label = COCO_LABELS.get(class_id, "object")

                ymin, xmin, ymax, xmax = b[0][i]
                x1, y1 = int(xmin * w), int(ymin * h)
                x2, y2 = int(xmax * w), int(ymax * h)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                speak_text = label

                # Distance estimation only if real height known
                if label in REAL_HEIGHTS:
                    box_h = (ymax - ymin) * h
                    dist_mm = (FOCAL_MM * REAL_HEIGHTS[label] * h) / (box_h * SENSOR_MM)
                    dist_m = round(dist_mm / 1000, 2)
                    speak_text = f"{label} at {dist_m} meters"

                    cv2.putText(frame, f"{label} {dist_m} m",
                                (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (0, 255, 255), 2)
                else:
                    cv2.putText(frame, label,
                                (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (0, 255, 0), 2)

                # Controlled voice output
                now = time.time()
                if now - last_spoken.get(label, 0) > SPEAK_DELAY:
                    engine.say(speak_text)
                    engine.startLoop(False)
                    engine.iterate()
                    engine.endLoop()
                    last_spoken[label] = now

            cv2.imshow("Blind Assistance System", frame)

            if cv2.waitKey(1) & 0xFF == ord("x"):
                break

cap.release()
cv2.destroyAllWindows()
print("[INFO] Program terminated")
