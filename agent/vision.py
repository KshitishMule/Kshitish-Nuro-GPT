# =========================================================================
#  NURO Vision Module
#  Face Recognition + Object Detection via PiCamera
#  ENHANCED: Auto face enrollment when face is not recognized
#
#  Requires:
#    pip install face_recognition ultralytics picamera2 opencv-python requests
# =========================================================================

import os
import cv2
import json
import time
import datetime
import threading
import subprocess
import numpy as np
import requests
from typing import Optional, List, Tuple

BACKEND_URL = "http://localhost:8000"
CAPTURE_DIR = "captures"
ENROLL_DIR  = "enrolled_faces"
os.makedirs(CAPTURE_DIR, exist_ok=True)
os.makedirs(ENROLL_DIR, exist_ok=True)

# =========================================================================
# PICAMERA CAPTURE
# =========================================================================

def capture_with_picamera(output_path: str, width: int = 640, height: int = 480, rotation: int = 0) -> bool:
    """Capture image using rpicam-still (Pi Camera)."""
    try:
        subprocess.run(
            ["rpicam-still", "-t", "500", "-n",
             "--width", str(width), "--height", str(height),
             "-o", output_path],
            check=True, capture_output=True
        )
        if rotation != 0:
            from PIL import Image
            img = Image.open(output_path)
            img = img.rotate(rotation, expand=True)
            img.save(output_path)
        return True
    except Exception as e:
        print(f"[CAMERA] rpicam-still failed: {e}", flush=True)
        return False

def capture_with_opencv(output_path: str, camera_index: int = 0, rotation: int = 0) -> bool:
    """Fallback capture using OpenCV (USB camera or Pi Cam v3)."""
    try:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print("[CAMERA] OpenCV: Camera not opened.", flush=True)
            return False
        # Warm up the camera (first few frames can be dark)
        for _ in range(5):
            cap.read()
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return False
        if rotation == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rotation == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif rotation == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        cv2.imwrite(output_path, frame)
        return True
    except Exception as e:
        print(f"[CAMERA] OpenCV capture failed: {e}", flush=True)
        return False

def smart_capture(output_path: str, rotation: int = 0) -> bool:
    """Try rpicam-still first, fallback to OpenCV."""
    if capture_with_picamera(output_path, rotation=rotation):
        return True
    print("[CAMERA] Falling back to OpenCV capture...", flush=True)
    return capture_with_opencv(output_path, rotation=rotation)

# =========================================================================
# FACE ENROLLMENT (NEW)
# =========================================================================

class FaceEnroller:
    """
    Handles the 'add your face' flow when no face is recognized.
    Captures multiple frames, averages encodings, and registers via backend.
    """

    NUM_SAMPLES    = 5    # number of frames to capture for enrollment
    SAMPLE_DELAY   = 0.4  # seconds between captures

    def __init__(self, camera_rotation: int = 0, speak_fn=None):
        """
        speak_fn: optional callable(str) so the enroller can speak progress.
        """
        self.rotation = camera_rotation
        self._speak  = speak_fn or (lambda txt: print(f"[ENROLL] {txt}", flush=True))

    # ------------------------------------------------------------------
    def enroll(self, name: str) -> bool:
        """
        Capture NUM_SAMPLES photos of the person and register an averaged
        face encoding under `name` via the backend.

        Returns True on success, False on failure.
        """
        try:
            import face_recognition
        except ImportError:
            print("[ENROLL] face_recognition library not installed.", flush=True)
            return False

        self._speak(f"Okay {name}, look at the camera. I will take {self.NUM_SAMPLES} photos.")
        time.sleep(1.0)

        encodings_collected: List[np.ndarray] = []

        for i in range(self.NUM_SAMPLES):
            self._speak(f"Photo {i + 1}.")
            time.sleep(0.3)

            path = os.path.join(ENROLL_DIR, f"enroll_{name}_{i}.jpg")
            ok   = smart_capture(path, rotation=self.rotation)

            if not ok:
                print(f"[ENROLL] Camera failed on sample {i + 1}.", flush=True)
                continue

            img  = face_recognition.load_image_file(path)
            encs = face_recognition.face_encodings(img)

            if encs:
                encodings_collected.append(encs[0])
                print(f"[ENROLL] Sample {i + 1}/{self.NUM_SAMPLES} ✓", flush=True)
            else:
                print(f"[ENROLL] No face found in sample {i + 1}.", flush=True)
                self._speak("I didn't see a face. Please look directly at the camera.")

            time.sleep(self.SAMPLE_DELAY)

        if not encodings_collected:
            self._speak("I could not capture your face. Please try again.")
            return False

        # Average the collected encodings for robustness
        avg_encoding = np.mean(encodings_collected, axis=0).tolist()

        try:
            resp = requests.post(
                f"{BACKEND_URL}/faces/register",
                json={"name": name, "encoding": avg_encoding},
                timeout=5
            )
            if resp.status_code == 200:
                print(f"[ENROLL] '{name}' registered successfully.", flush=True)
                self._speak(f"Got it! I have saved your face, {name}.")
                return True
            else:
                print(f"[ENROLL] Backend rejected registration: {resp.text}", flush=True)
                self._speak("There was a problem saving your face. Please try again.")
                return False
        except Exception as e:
            print(f"[ENROLL] Backend error: {e}", flush=True)
            self._speak("I could not connect to the database. Please try again.")
            return False

    # ------------------------------------------------------------------
    def has_any_known_faces(self) -> bool:
        """Check whether the backend has at least one registered face."""
        try:
            resp = requests.get(f"{BACKEND_URL}/faces/known", timeout=5)
            if resp.status_code == 200:
                return len(resp.json().get("known_faces", [])) > 0
        except Exception as e:
            print(f"[ENROLL] Could not query known faces: {e}", flush=True)
        return False


# =========================================================================
# FACE RECOGNITION
# =========================================================================

class FaceRecognizer:
    def __init__(self):
        self._encodings: List[np.ndarray] = []
        self._names:     List[str]         = []
        self._lock = threading.Lock()
        self._load_known_faces()

    def _load_known_faces(self):
        """Load known face encodings from backend."""
        try:
            resp = requests.get(f"{BACKEND_URL}/faces/known/encodings", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                with self._lock:
                    self._encodings = []
                    self._names     = []
                    for face in data["known_faces"]:
                        self._encodings.append(np.array(face["encoding"]))
                        self._names.append(face["name"])
                print(f"[FACE] Loaded {len(self._names)} known faces from backend.", flush=True)
        except Exception as e:
            print(f"[FACE] Could not load known faces: {e}", flush=True)

    def reload(self):
        self._load_known_faces()

    def has_known_faces(self) -> bool:
        with self._lock:
            return len(self._encodings) > 0

    def register_face_from_image(self, image_path: str, name: str) -> bool:
        """Register a new face from an image file."""
        try:
            import face_recognition
            img      = face_recognition.load_image_file(image_path)
            encodings = face_recognition.face_encodings(img)
            if not encodings:
                print("[FACE] No face found in registration image.", flush=True)
                return False
            encoding = encodings[0].tolist()
            resp = requests.post(
                f"{BACKEND_URL}/faces/register",
                json={"name": name, "encoding": encoding},
                timeout=5
            )
            if resp.status_code == 200:
                self._load_known_faces()
                print(f"[FACE] Registered '{name}' successfully.", flush=True)
                return True
        except ImportError:
            print("[FACE] face_recognition library not installed.", flush=True)
        except Exception as e:
            print(f"[FACE] Registration error: {e}", flush=True)
        return False

    def recognize(self, image_path: str) -> Tuple[str, float]:
        """
        Recognize face in image.
        Returns (name, confidence):
          - 'no_face_detected'              → camera sees no face at all
          - 'no_known_faces'                → DB is empty, nobody enrolled yet
          - 'Unknown'                       → face detected but not in DB
          - '<name>'                        → matched a known person
          - 'face_recognition_unavailable'  → library missing
          - 'error'                         → unexpected exception
        """
        try:
            import face_recognition
            img            = face_recognition.load_image_file(image_path)
            face_locations = face_recognition.face_locations(img)

            if not face_locations:
                return ("no_face_detected", 0.0)

            face_encs = face_recognition.face_encodings(img, face_locations)
            if not face_encs:
                return ("no_face_detected", 0.0)

            with self._lock:
                known_encs  = list(self._encodings)
                known_names = list(self._names)

            if not known_encs:
                return ("no_known_faces", 0.0)

            face_enc  = face_encs[0]
            distances = face_recognition.face_distance(known_encs, face_enc)
            best_idx  = int(np.argmin(distances))
            best_dist = float(distances[best_idx])
            confidence = max(0.0, 1.0 - best_dist)

            name = known_names[best_idx] if best_dist < 0.6 else "Unknown"

            self._log_face_event(name, confidence, image_path)
            return (name, confidence)

        except ImportError:
            print("[FACE] face_recognition library not installed.", flush=True)
            return ("face_recognition_unavailable", 0.0)
        except Exception as e:
            print(f"[FACE] Recognition error: {e}", flush=True)
            return ("error", 0.0)

    def _log_face_event(self, name: str, confidence: float, image_path: str):
        try:
            requests.post(
                f"{BACKEND_URL}/faces/event",
                json={"name": name, "confidence": confidence, "image_path": image_path},
                timeout=3
            )
        except Exception as e:
            print(f"[FACE] Could not log face event: {e}", flush=True)


# =========================================================================
# OBJECT DETECTION
# =========================================================================

class ObjectDetector:
    def __init__(self):
        self._model = None
        self._load_model()

    def _load_model(self):
        try:
            from ultralytics import YOLO
            self._model = YOLO("yolov8n.pt")
            print("[OBJECT] YOLOv8n model loaded.", flush=True)
        except ImportError:
            print("[OBJECT] ultralytics not installed — object detection unavailable.", flush=True)
        except Exception as e:
            print(f"[OBJECT] Model load error: {e}", flush=True)

    def detect(self, image_path: str, confidence_threshold: float = 0.4) -> List[str]:
        """
        Detect objects in image.
        Returns list of detected object class names.
        """
        if self._model is None:
            return []
        try:
            results  = self._model(image_path, verbose=False)
            detected = []
            for result in results:
                for box in result.boxes:
                    conf = float(box.conf[0])
                    if conf >= confidence_threshold:
                        class_id   = int(box.cls[0])
                        class_name = result.names[class_id]
                        detected.append(class_name)

            seen, unique = set(), []
            for item in detected:
                if item not in seen:
                    seen.add(item)
                    unique.append(item)

            if unique:
                self._log_object_event(unique, image_path)
            return unique
        except Exception as e:
            print(f"[OBJECT] Detection error: {e}", flush=True)
            return []

    def _log_object_event(self, objects: List[str], image_path: str):
        try:
            requests.post(
                f"{BACKEND_URL}/objects/event",
                json={"detected_objects": objects, "image_path": image_path},
                timeout=3
            )
        except Exception as e:
            print(f"[OBJECT] Could not log object event: {e}", flush=True)


# =========================================================================
# COMBINED VISION PIPELINE
# =========================================================================

class VisionPipeline:
    """
    Unified pipeline that runs face recognition + object detection
    on a single captured image.
    """

    def __init__(self, camera_rotation: int = 0, speak_fn=None):
        self.rotation         = camera_rotation
        self.face_recognizer  = FaceRecognizer()
        self.object_detector  = ObjectDetector()
        self.face_enroller    = FaceEnroller(camera_rotation=camera_rotation, speak_fn=speak_fn)

    def set_speak_fn(self, fn):
        """Inject TTS callback after construction."""
        self.face_enroller._speak = fn

    def analyze_scene(self, image_path: Optional[str] = None) -> dict:
        """
        Capture (if no path given) and analyze scene.
        Returns dict with face and object results.
        """
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        if image_path is None:
            image_path = os.path.join(CAPTURE_DIR, f"capture_{timestamp}.jpg")
            success = smart_capture(image_path, rotation=self.rotation)
            if not success:
                return {"error": "Camera capture failed", "face": None, "objects": []}

        face_name, face_confidence = self.face_recognizer.recognize(image_path)
        detected_objects           = self.object_detector.detect(image_path)

        result = {
            "image_path": image_path,
            "timestamp":  timestamp,
            "face": {
                "name":       face_name,
                "confidence": round(face_confidence, 3)
            },
            "objects": detected_objects
        }

        print(f"[VISION] Face: {face_name} ({face_confidence:.2f}) | Objects: {detected_objects}", flush=True)
        return result

    def build_description(self, analysis: dict) -> str:
        """Build a human-readable description from analysis results."""
        parts = []

        face = analysis.get("face")
        if face:
            name = face.get("name", "no_face_detected")
            conf = face.get("confidence", 0)
            if name == "no_face_detected":
                parts.append("I don't see any faces in front of me.")
            elif name in ("Unknown", "no_known_faces"):
                parts.append("I see an unrecognized person in front of me.")
            elif name == "face_recognition_unavailable":
                parts.append("Face recognition is not available right now.")
            else:
                parts.append(f"I can see {name} (confidence: {int(conf * 100)}%).")

        objects = analysis.get("objects", [])
        if objects:
            parts.append(f"I can also see: {', '.join(objects)}.")
        else:
            parts.append("I don't detect any specific objects.")

        return " ".join(parts) if parts else "I cannot analyze the scene right now."

    # ------------------------------------------------------------------
    # ENROLLMENT FLOW (NEW)
    # ------------------------------------------------------------------

    def check_and_maybe_enroll(self, speak_fn, listen_fn, image_path: Optional[str] = None) -> Optional[str]:
        """
        Called during startup. Captures an image and checks who is there.
        If no face is recognised or no faces are registered, guides the user
        through enrollment.

        speak_fn  : callable(str) → speaks the string aloud
        listen_fn : callable()    → records audio and returns transcription str

        Returns the recognised/enrolled name, or None if enrollment was skipped.
        """
        # ---- 1. Capture startup frame ----
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        if image_path is None:
            image_path = os.path.join(CAPTURE_DIR, f"startup_{timestamp}.jpg")
        ok = smart_capture(image_path, rotation=self.rotation)
        if not ok:
            print("[ENROLL-CHECK] Could not capture image for startup face check.", flush=True)
            return None

        # ---- 2. Attempt recognition ----
        face_name, confidence = self.face_recognizer.recognize(image_path)
        print(f"[ENROLL-CHECK] Startup face check → '{face_name}' ({confidence:.2f})", flush=True)

        # ---- 3. Already known ----
        if face_name not in ("Unknown", "no_face_detected", "no_known_faces", "error",
                              "face_recognition_unavailable"):
            speak_fn(f"Welcome back, {face_name}!")
            return face_name

        # ---- 4. No face visible — ask to stand in front ----
        if face_name == "no_face_detected":
            speak_fn("I don't see anyone. Please stand in front of me so I can see your face.")
            time.sleep(3)
            # Try once more
            ok2 = smart_capture(image_path, rotation=self.rotation)
            if ok2:
                face_name, confidence = self.face_recognizer.recognize(image_path)
            if face_name not in ("Unknown", "no_known_faces"):
                if face_name not in ("no_face_detected", "error", "face_recognition_unavailable"):
                    speak_fn(f"Welcome back, {face_name}!")
                    return face_name

        # ---- 5. Face seen but not recognised / no DB entries ----
        if face_name in ("Unknown", "no_known_faces", "no_face_detected"):
            speak_fn(
                "I don't recognise you yet. "
                "Would you like to add your face so I remember you? "
                "Say yes to register, or no to continue as a guest."
            )
            time.sleep(0.5)
            answer = listen_fn()
            print(f"[ENROLL-CHECK] User replied: '{answer}'", flush=True)

            if answer and any(w in answer.lower() for w in ("yes", "yeah", "sure", "okay", "ok", "yep", "add")):
                speak_fn("What is your name?")
                time.sleep(0.5)
                name_raw = listen_fn()
                name     = name_raw.strip().title() if name_raw else ""

                if not name:
                    speak_fn("I didn't catch your name. Let's try again next time.")
                    return None

                # Inject speak_fn so enroller can talk
                self.face_enroller._speak = speak_fn
                success = self.face_enroller.enroll(name)

                if success:
                    # Reload recogniser with the new face
                    self.face_recognizer.reload()
                    speak_fn(f"Great! Starting up now, {name}.")
                    return name
                else:
                    speak_fn("Enrollment failed. Continuing as a guest.")
                    return None
            else:
                speak_fn("No problem. Continuing as a guest.")
                return None

        return None


# =========================================================================
# MODULE-LEVEL SINGLETON
# =========================================================================

_vision_pipeline: Optional[VisionPipeline] = None

def get_vision_pipeline(camera_rotation: int = 0, speak_fn=None) -> VisionPipeline:
    global _vision_pipeline
    if _vision_pipeline is None:
        _vision_pipeline = VisionPipeline(camera_rotation=camera_rotation, speak_fn=speak_fn)
    return _vision_pipeline
