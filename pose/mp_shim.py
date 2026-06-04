import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class PoseLandmark:
    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32

class Landmark:
    def __init__(self, x, y, z, visibility=1.0):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility

class PoseLandmarks:
    def __init__(self, landmark_list):
        self.landmark = landmark_list

class PoseResults:
    def __init__(self, pose_landmarks=None):
        self.pose_landmarks = pose_landmarks

class Pose:
    def __init__(self, static_image_mode=False, model_complexity=1, smooth_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        dir_path = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(dir_path, 'pose_landmarker_full.task')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at: {model_path}")
            
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            output_segmentation_masks=False,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

    def process(self, image):
        if not image.flags['C_CONTIGUOUS']:
            image = image.copy()
        
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        result = self.landmarker.detect(mp_image)
        
        if result and result.pose_landmarks:
            raw_landmarks = result.pose_landmarks[0]
            landmark_list = [
                Landmark(lm.x, lm.y, lm.z, getattr(lm, 'visibility', 1.0))
                for lm in raw_landmarks
            ]
            while len(landmark_list) < 33:
                landmark_list.append(Landmark(0.0, 0.0, 0.0, 0.0))
            return PoseResults(pose_landmarks=PoseLandmarks(landmark_list))
        else:
            return PoseResults(pose_landmarks=None)

    def close(self):
        if hasattr(self, 'landmarker') and self.landmarker:
            try:
                self.landmarker.close()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
