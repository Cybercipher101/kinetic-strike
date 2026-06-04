import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import pose.mp_shim as mp_pose_shim
import numpy as np
from pynput.keyboard import Controller
import time

from core.input import simulate_key_press, simulate_key_release

from pose.utils import (
    capture_frame,
    draw_landmarks,
    load_pose_configuration,
    configuration_exists,
    calculate_distance,
    draw_skeleton_info,
)
from pose.setup import initialize_pose_configuration
from core.settings import KEY_MAPPINGS


class PoseGestureController:
    def __init__(self):
        self.keyboard = Controller()
        self.mp_pose = mp_pose_shim
        self.pose = mp_pose_shim.Pose(
            min_detection_confidence=0.5, min_tracking_confidence=0.5
        )
        self.cap = None

        # Load or initialize configuration
        if not configuration_exists():
            print("No pose configuration found. Running setup...")
            self.trigger_zone, self.cooldown = initialize_pose_configuration()
        else:
            self.trigger_zone, self.cooldown = load_pose_configuration()

        self.last_action_time = 0
        self.face_position = (0.5, 0.5)  # Default to center if no face detected

        # Action cooldown timers
        self.action_cooldowns = {
            "punch": 0,
            "kick": 0,
            "power_move": 0,
        }

        # Movement control parameters
        self.previous_shoulders_position = None
        self.reference_shoulders_position = None
        self.horizontal_key = None
        self.horizontal_movement_threshold = 0.02  # Normalized coordinates
        self.horizontal_sensitivity = 0.05  # Normalized coordinates

        # Vertical movement control parameters
        self.previous_nose_position = None
        self.reference_nose_position = None
        self.vertical_key = None
        self.vertical_movement_threshold = 0.03  # Normalized coordinates
        self.vertical_sensitivity = 0.06  # Normalized coordinates

        # Time tracking for movement updates
        self.last_movement_update = time.time()
        self.movement_update_interval = 0.1  # seconds

        # Skeleton Calibration
        self.calibrated = False
        self.calibration_frames = 0
        self.calibration_limit = 40  # frames to calibrate
        self.calibration_store = {"arm": [], "leg": [], "shoulder": [], "shoulders_x": [], "nose_y": []}
        self.arm_length = 0
        self.leg_length = 0
        self.shoulder_width = 0
        self.neutral_shoulder_x = 0.5
        self.neutral_nose_y = 0.5

        # Action states (to prevent repeating until action is released)
        self.active_actions = {
            "punch": False,
            "kick": False,
            "block": False,
        }

    def calibrate(self, landmarks):
        """Measure base limb lengths for relative distance checks"""
        l_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
        r_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
        l_elbow = landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW]
        l_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
        l_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP]
        l_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE]

        # Calculate segments
        arm = calculate_distance(l_shoulder, l_elbow) + calculate_distance(l_elbow, l_wrist)
        leg = calculate_distance(l_hip, l_knee)
        shoulder = calculate_distance(l_shoulder, r_shoulder)
        shoulders_x = (l_shoulder.x + r_shoulder.x) / 2
        nose_y = landmarks[self.mp_pose.PoseLandmark.NOSE].y

        self.calibration_store["arm"].append(arm)
        self.calibration_store["leg"].append(leg)
        self.calibration_store["shoulder"].append(shoulder)
        self.calibration_store["shoulders_x"].append(shoulders_x)
        self.calibration_store["nose_y"].append(nose_y)
        self.calibration_frames += 1

        if self.calibration_frames >= self.calibration_limit:
            self.arm_length = np.mean(self.calibration_store["arm"])
            self.leg_length = np.mean(self.calibration_store["leg"])
            self.shoulder_width = np.mean(self.calibration_store["shoulder"])
            self.neutral_shoulder_x = np.mean(self.calibration_store["shoulders_x"])
            self.neutral_nose_y = np.mean(self.calibration_store["neutral_nose_y"]) if "neutral_nose_y" in self.calibration_store else np.mean(self.calibration_store["nose_y"])
            # Let's fix the variable neutral_nose_y mapping from the list properly:
            self.neutral_nose_y = np.mean(self.calibration_store["nose_y"])
            self.calibrated = True
            print(f"Calibration Complete: Arm={self.arm_length:.2f}, Leg={self.leg_length:.2f}, Neutral Shoulder X={self.neutral_shoulder_x:.2f}, Neutral Nose Y={self.neutral_nose_y:.2f}")

    def detect_gestures(self, landmarks):
        """Detect natural limb movements for game actions"""
        # Current positions
        l_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
        r_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
        l_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
        r_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST]
        l_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE]
        r_knee = landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE]
        nose = landmarks[self.mp_pose.PoseLandmark.NOSE]

        # 1. Punch Detection (Arm Extension)
        # Distance from shoulder to wrist compared to base arm length
        curr_l_arm = calculate_distance(l_shoulder, l_wrist)
        curr_r_arm = calculate_distance(r_shoulder, r_wrist)

        # Using 90% of full arm length as "extended" threshold
        punch_threshold = self.arm_length * 0.9

        # Trigger actions
        now = time.time()
        if now - self.last_action_time < self.cooldown:
            return

        # Left Punch
        if curr_l_arm > punch_threshold:
            if not self.active_actions["punch"]:
                self.trigger_action("punch")
                self.active_actions["punch"] = True
        else:
            self.active_actions["punch"] = False

        # 2. Kick Detection (Knee Elevation)
        # Check if either knee is raised significantly relative to hips/shoulders
        hip_y = (landmarks[self.mp_pose.PoseLandmark.LEFT_HIP].y + landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP].y) / 2
        knee_threshold = hip_y - (self.leg_length * 0.3)

        if l_knee.y < knee_threshold:
            if not self.active_actions["kick"]:
                self.trigger_action("kick")
                self.active_actions["kick"] = True
        elif r_knee.y < knee_threshold:
            if not self.active_actions["kick"]:
                self.trigger_action("kick2") # Alternative kick
                self.active_actions["kick"] = True
        else:
            self.active_actions["kick"] = False

        # 3. Block Detection (Hands near face)
        dist_hands_to_face = (calculate_distance(l_wrist, nose) + calculate_distance(r_wrist, nose)) / 2
        if dist_hands_to_face < self.shoulder_width * 0.5:
             if not self.active_actions["block"]:
                self.trigger_action("block")
                self.active_actions["block"] = True
        else:
            self.active_actions["block"] = False

    def trigger_action(self, action_type="punch"):
        """Trigger an action based on key mappings

        Args:
            action_type: Type of action to trigger (punch, kick, etc.)
        """
        key = KEY_MAPPINGS.get(
            action_type, KEY_MAPPINGS["punch"]
        )  # Default to punch if action not found
        simulate_key_press(key)
        time.sleep(0.07)  # Hold key for 70ms to ensure browser registration
        simulate_key_release(key)
        print(f"{action_type.capitalize()} triggered")
        self.last_action_time = time.time()

    def process_movement(self, landmarks):
        """Process user movement based on shoulder positions

        Args:
            landmarks: MediaPipe pose landmarks
        """
        now = time.time()
        if now - self.last_movement_update < self.movement_update_interval:
            return

        self.last_movement_update = now

        # Get shoulder landmarks for horizontal movement
        left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]

        # Calculate center point between shoulders
        shoulders_x = (left_shoulder.x + right_shoulder.x) / 2

        # Check horizontal movement based on calibration center
        # Leaning left
        if shoulders_x < self.neutral_shoulder_x - self.horizontal_movement_threshold:
            new_key = KEY_MAPPINGS["left"]
            direction = "left"
        # Leaning right
        elif shoulders_x > self.neutral_shoulder_x + self.horizontal_movement_threshold:
            new_key = KEY_MAPPINGS["right"]
            direction = "right"
        else:
            new_key = None
            direction = "stop"

        # Update horizontal movement key
        if self.horizontal_key != new_key:
            if self.horizontal_key is not None:
                simulate_key_release(self.horizontal_key)
            self.horizontal_key = new_key
            if self.horizontal_key is not None:
                simulate_key_press(self.horizontal_key)
                print(f"Moving {direction}")
            else:
                print("Movement stopped")

        # Process vertical movement using nose landmark
        nose = landmarks[self.mp_pose.PoseLandmark.NOSE]
        current_y_position = nose.y

        # Jump (y decreases)
        if current_y_position < self.neutral_nose_y - self.vertical_movement_threshold:
            new_v_key = KEY_MAPPINGS["up"]
            v_direction = "jump"
        # Crouch (y increases)
        elif current_y_position > self.neutral_nose_y + self.vertical_movement_threshold:
            new_v_key = KEY_MAPPINGS["down"]
            v_direction = "crouch"
        else:
            new_v_key = None
            v_direction = "stop"

        # Update vertical movement key
        if self.vertical_key != new_v_key:
            if self.vertical_key is not None:
                simulate_key_release(self.vertical_key)
            self.vertical_key = new_v_key
            if self.vertical_key is not None:
                simulate_key_press(self.vertical_key)
                print(f"{v_direction.capitalize()} action activated")
            else:
                print("Vertical movement stopped")

    def handle_horizontal_movement(self, current_position, delta_x):
        """Handle horizontal movement based on shoulder position

        Args:
            current_position: Current horizontal position of shoulders
            delta_x: Change in position since last frame
        """
        # If we're close to the reference position, reset
        if (
            abs(current_position - self.reference_shoulders_position)
            < self.horizontal_movement_threshold
        ):
            self.reference_shoulders_position = current_position

            if self.horizontal_key is not None:
                simulate_key_release(self.horizontal_key)
                self.horizontal_key = None
                print("Movement stopped")
            return

        # Check if movement exceeds sensitivity threshold
        if (
            abs(current_position - self.reference_shoulders_position)
            < self.horizontal_sensitivity
        ):
            return

        # Determine direction (left/right)
        new_key = None
        if current_position < self.reference_shoulders_position:
            new_key = KEY_MAPPINGS["left"]
            direction = "left"
        else:
            new_key = KEY_MAPPINGS["right"]
            direction = "right"

        # If direction changed, release old key
        if self.horizontal_key is not None and new_key != self.horizontal_key:
            simulate_key_release(self.horizontal_key)

        # Press the new key
        if self.horizontal_key != new_key:
            self.horizontal_key = new_key
            simulate_key_press(self.horizontal_key)
            print(f"Moving {direction}")

    def handle_vertical_movement(self, current_y_position):
        """Handle vertical movement based on nose position for jump and crouch

        Args:
            current_y_position: Current vertical position of nose landmark
        """
        # Initialize reference position if needed
        if self.reference_nose_position is None or self.previous_nose_position is None:
            self.reference_nose_position = current_y_position
            self.previous_nose_position = current_y_position
            return

        # Calculate movement delta
        delta_y = current_y_position - self.previous_nose_position

        # Store current position for next frame
        self.previous_nose_position = current_y_position

        # If we're close to the reference position, reset
        if (
            abs(current_y_position - self.reference_nose_position)
            < self.vertical_movement_threshold
        ):
            self.reference_nose_position = current_y_position

            if self.vertical_key is not None:
                simulate_key_release(self.vertical_key)
                self.vertical_key = None
                print("Vertical movement stopped")
            return

        # Check if movement exceeds sensitivity threshold
        if (
            abs(current_y_position - self.reference_nose_position)
            < self.vertical_sensitivity
        ):
            return

        # Determine direction (up/down)
        new_key = None
        if current_y_position < self.reference_nose_position:
            # When y decreases, user has moved up (jump)
            new_key = KEY_MAPPINGS["up"]
            direction = "jump"
        else:
            # When y increases, user has moved down (crouch)
            new_key = KEY_MAPPINGS["down"]
            direction = "crouch"

        # If direction changed, release old key
        if self.vertical_key is not None and new_key != self.vertical_key:
            simulate_key_release(self.vertical_key)

        # Press the new key
        if self.vertical_key != new_key:
            self.vertical_key = new_key
            simulate_key_press(self.vertical_key)
            print(f"{direction.capitalize()} action activated")

    def start(self):
        """Start the pose-based gesture control"""
        print("Starting pose gesture control...")
        from imutils.video import VideoStream
        import imutils

        # Initialize camera using threaded VideoStream to eliminate buffer delay
        self.cap = VideoStream(src=0).start()
        time.sleep(1.0)  # Camera warm up

        print("Pose tracking activated. Press ESC to exit.")
        print("Movement controls: Lean left/right to move your character")

        while True:
            raw_frame = self.cap.read()
            if raw_frame is None:
                break
            
            # Preprocess frame (flip and resize)
            frame = cv2.flip(raw_frame, 1)
            frame = imutils.resize(frame, width=600, height=600)
            if frame is None:
                break

            # Process the frame with MediaPipe Pose
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(frame_rgb)

            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark

                # Get right wrist position
                left_hand = landmarks[self.mp_pose.PoseLandmark.RIGHT_INDEX]
                right_hand = landmarks[self.mp_pose.PoseLandmark.LEFT_INDEX]

                # Get knee position
                left_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE]
                right_knee = landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE]

                # Update face position from nose landmark
                nose = landmarks[self.mp_pose.PoseLandmark.NOSE]
                self.face_position = (nose.x, nose.y)

                # Draw landmarks for visualization
                draw_landmarks(frame, landmarks, self.mp_pose)

                if not self.calibrated:
                    self.calibrate(landmarks)
                    progress = self.calibration_frames / self.calibration_limit
                    draw_skeleton_info(frame, "CALIBRATING... STAND STILL", progress)
                else:
                    draw_skeleton_info(frame, "TRACKING ACTIVE: Punch, Kick, Block enabled")
                    # Process walking movement (Lean)
                    self.process_movement(landmarks)
                    # Detect actions (Skeleton Gestures)
                    self.detect_gestures(landmarks)

            cv2.imshow("Pose Gesture Control", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
                break

        # Clean up
        if self.horizontal_key is not None:
            simulate_key_release(self.horizontal_key)
        if self.vertical_key is not None:
            simulate_key_release(self.vertical_key)

        self.cap.stop()
        cv2.destroyAllWindows()
        print("Pose gesture control terminated.")

    def stop(self):
        """Stop the gesture control and release resources"""
        if self.horizontal_key is not None:
            simulate_key_release(self.horizontal_key)

        if self.vertical_key is not None:
            simulate_key_release(self.vertical_key)

        if self.cap:
            try:
                self.cap.stop()
            except AttributeError:
                pass
            cv2.destroyAllWindows()


def start_pose_gaming():
    """Main function to start pose-based game control"""
    controller = PoseGestureController()
    try:
        controller.start()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        controller.stop()


if __name__ == "__main__":
    start_pose_gaming()
