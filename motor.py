import RPi.GPIO as GPIO
import threading
import time
from typing import Optional

IN1 = 27
IN2 = 22
IN3 = 23
IN4 = 24

FRAME_WIDTH      = 640
CENTRE_TOLERANCE = 0.18
MOVE_PULSE       = 0.08
SEARCH_PULSE     = 0.12
NO_FACE_TIMEOUT  = 1.5

GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)
for pin in [IN1, IN2, IN3, IN4]:
    GPIO.setup(pin, GPIO.OUT)

def stop():
    GPIO.output(IN1, GPIO.LOW);  GPIO.output(IN2, GPIO.LOW)
    GPIO.output(IN3, GPIO.LOW);  GPIO.output(IN4, GPIO.LOW)

def turn_left():
    GPIO.output(IN1, GPIO.LOW);  GPIO.output(IN2, GPIO.HIGH)
    GPIO.output(IN3, GPIO.HIGH); GPIO.output(IN4, GPIO.LOW)

def turn_right():
    GPIO.output(IN1, GPIO.HIGH); GPIO.output(IN2, GPIO.LOW)
    GPIO.output(IN3, GPIO.LOW);  GPIO.output(IN4, GPIO.HIGH)

def forward():
    GPIO.output(IN1, GPIO.LOW);  GPIO.output(IN2, GPIO.HIGH)
    GPIO.output(IN3, GPIO.LOW);  GPIO.output(IN4, GPIO.HIGH)

def backward():
    GPIO.output(IN1, GPIO.HIGH); GPIO.output(IN2, GPIO.LOW)
    GPIO.output(IN3, GPIO.HIGH); GPIO.output(IN4, GPIO.LOW)

def cleanup():
    stop()
    GPIO.cleanup()

class FaceTracker:
    def __init__(self):
        self._face_cx:     Optional[int] = None
        self._last_update: float         = 0.0
        self._lock         = threading.Lock()
        self._paused       = False
        self._running      = False
        self._thread       = None

    def update_face(self, face_cx: Optional[int]):
        with self._lock:
            self._face_cx     = face_cx
            self._last_update = time.time()

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print("[MOTOR] Face tracker started.", flush=True)

    def stop(self):
        self._running = False
        stop()
        print("[MOTOR] Face tracker stopped.", flush=True)

    def pause(self):
        with self._lock:
            self._paused = True
        stop()

    def resume(self):
        with self._lock:
            self._paused = False

    def _loop(self):
        frame_cx  = FRAME_WIDTH // 2
        tolerance = int(frame_cx * CENTRE_TOLERANCE)
        while self._running:
            time.sleep(0.05)
            with self._lock:
                paused   = self._paused
                face_cx  = self._face_cx
                last_upd = self._last_update
            if paused:
                stop()
                continue
            age = time.time() - last_upd
            if face_cx is None or age > NO_FACE_TIMEOUT:
                turn_right()
                time.sleep(SEARCH_PULSE)
                stop()
                continue
            offset = face_cx - frame_cx
            if offset < -tolerance:
                print(f"[MOTOR] Face left ({offset}px) → turn left", flush=True)
                turn_left()
                time.sleep(MOVE_PULSE)
                stop()
            elif offset > tolerance:
                print(f"[MOTOR] Face right (+{offset}px) → turn right", flush=True)
                turn_right()
                time.sleep(MOVE_PULSE)
                stop()
            else:
                stop()

_tracker: Optional[FaceTracker] = None

def get_tracker() -> FaceTracker:
    global _tracker
    if _tracker is None:
        _tracker = FaceTracker()
    return _tracker

if __name__ == "__main__":
    import atexit
    atexit.register(cleanup)
    print("Self-test: left 1s → right 1s → stop")
    turn_left();  time.sleep(1); stop()
    turn_right(); time.sleep(1); stop()
    print("Done.")
