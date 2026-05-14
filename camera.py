# =========================================================================
#  NURO Shared Camera — picamera2 version (IMX219 / CSI)
# =========================================================================

import threading
import time
import numpy as np
from typing import Optional
from picamera2 import Picamera2

FRAME_WIDTH  = 640
FRAME_HEIGHT = 480


class SharedCamera:
    def __init__(self, camera_index: int = 0, rotation: int = 0):
        self._rotation = rotation
        self._frame    = None
        self._lock     = threading.Lock()
        self._running  = False
        self._thread   = None
        self._ready    = threading.Event()
        self._cam      = Picamera2()

    def start(self):
        if self._running:
            return
        config = self._cam.create_preview_configuration(
            main={"size": (FRAME_WIDTH, FRAME_HEIGHT), "format": "BGR888"}
        )
        self._cam.configure(config)
        self._cam.start()
        time.sleep(1)
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)
        print("[CAMERA] Shared camera started (picamera2)", flush=True)

    def _loop(self):
        while self._running:
            frame = self._cam.capture_array()
            if frame is not None:
                if self._rotation == 90:
                    frame = np.rot90(frame, k=3)
                elif self._rotation == 180:
                    frame = np.rot90(frame, k=2)
                elif self._rotation == 270:
                    frame = np.rot90(frame, k=1)
                with self._lock:
                    self._frame = frame.copy()
                self._ready.set()
            time.sleep(0.03)

    def get_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def save_frame(self, path: str) -> bool:
        import cv2
        frame = self.get_frame()
        if frame is None:
            return False
        return cv2.imwrite(path, frame)

    def stop(self):
        self._running = False
        self._cam.stop()
        print("[CAMERA] Shared camera stopped.", flush=True)


# ── Singleton ──────────────────────────────────────────────────────────────
_camera: Optional[SharedCamera] = None

def get_camera(camera_index: int = 0, rotation: int = 0) -> SharedCamera:
    global _camera
    if _camera is None:
        _camera = SharedCamera(camera_index=camera_index, rotation=rotation)
        _camera.start()
    return _camera
