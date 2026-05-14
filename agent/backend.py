# =========================================================================
#  NURO Backend Server
#  FastAPI backend for conversation history, face recognition, object detection
#  ENHANCED: /faces/enroll  (multi-image base64 enrollment)
#            /faces/check   (quick recognition from base64 image)
#            /faces/delete  (remove a face by name)
# =========================================================================

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import sqlite3
import json
import datetime
import os
import io
import base64
import uvicorn
import numpy as np

app = FastAPI(title="NURO Backend", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_FILE = "nuro_data.db"

# =========================================================================
# DATABASE SETUP
# =========================================================================

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            role TEXT,
            content TEXT,
            timestamp TEXT
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS face_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            confidence REAL,
            image_path TEXT,
            timestamp TEXT
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS object_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            detected_objects TEXT,
            image_path TEXT,
            timestamp TEXT
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS known_faces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE,
            encoding BLOB,
            num_samples INTEGER DEFAULT 1,
            registered_at TEXT,
            last_seen TEXT
        )
    """)

    # Migration: add columns if they don't exist (safe for existing DBs)
    for col, coltype in [("num_samples", "INTEGER DEFAULT 1"),
                         ("last_seen", "TEXT")]:
        try:
            c.execute(f"ALTER TABLE known_faces ADD COLUMN {col} {coltype}")
        except sqlite3.OperationalError:
            pass  # Column already exists

    conn.commit()
    conn.close()

init_db()

# =========================================================================
# MODELS
# =========================================================================

class ConversationEntry(BaseModel):
    session_id: str
    role: str
    content: str

class ConversationBatch(BaseModel):
    session_id: str
    messages: List[dict]

class FaceEvent(BaseModel):
    name: str
    confidence: float
    image_path: Optional[str] = None

class ObjectEvent(BaseModel):
    detected_objects: List[str]
    image_path: Optional[str] = None

class RegisterFace(BaseModel):
    name: str
    encoding: List[float]
    num_samples: Optional[int] = 1

class EnrollFaceFromImages(BaseModel):
    """
    Enroll a face by sending one or more base64-encoded JPEG/PNG images.
    The server computes face encodings server-side and averages them.
    """
    name: str
    images_b64: List[str]  # list of base64-encoded image data

class RecogniseFromImage(BaseModel):
    """Check who is in a base64 image against the known-faces DB."""
    image_b64: str
    threshold: Optional[float] = 0.6

# =========================================================================
# CONVERSATION ENDPOINTS
# =========================================================================

@app.post("/conversations/add")
def add_conversation_entry(entry: ConversationEntry):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    timestamp = datetime.datetime.now().isoformat()
    c.execute(
        "INSERT INTO conversations (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
        (entry.session_id, entry.role, entry.content, timestamp)
    )
    conn.commit()
    conn.close()
    return {"status": "ok", "timestamp": timestamp}

@app.post("/conversations/batch")
def add_conversation_batch(batch: ConversationBatch):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    timestamp = datetime.datetime.now().isoformat()
    for msg in batch.messages:
        c.execute(
            "INSERT INTO conversations (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (batch.session_id, msg.get("role"), msg.get("content"), timestamp)
        )
    conn.commit()
    conn.close()
    return {"status": "ok", "count": len(batch.messages)}

@app.get("/conversations/{session_id}")
def get_conversations(session_id: str, limit: int = 50):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        "SELECT role, content, timestamp FROM conversations WHERE session_id=? ORDER BY id DESC LIMIT ?",
        (session_id, limit)
    )
    rows = c.fetchall()
    conn.close()
    return {
        "session_id": session_id,
        "messages": [{"role": r[0], "content": r[1], "timestamp": r[2]} for r in reversed(rows)]
    }

@app.get("/conversations")
def list_all_conversations(limit: int = 100):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT DISTINCT session_id FROM conversations ORDER BY id DESC LIMIT ?", (limit,))
    sessions = [row[0] for row in c.fetchall()]
    conn.close()
    return {"sessions": sessions}

@app.delete("/conversations/{session_id}")
def delete_conversation(session_id: str):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("DELETE FROM conversations WHERE session_id=?", (session_id,))
    conn.commit()
    conn.close()
    return {"status": "deleted", "session_id": session_id}

# =========================================================================
# FACE RECOGNITION ENDPOINTS
# =========================================================================

@app.post("/faces/event")
def log_face_event(event: FaceEvent):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    timestamp = datetime.datetime.now().isoformat()
    c.execute(
        "INSERT INTO face_events (name, confidence, image_path, timestamp) VALUES (?, ?, ?, ?)",
        (event.name, event.confidence, event.image_path, timestamp)
    )
    # Update last_seen for known faces
    c.execute(
        "UPDATE known_faces SET last_seen=? WHERE name=?",
        (timestamp, event.name)
    )
    conn.commit()
    conn.close()
    return {"status": "ok", "timestamp": timestamp}

@app.get("/faces/events")
def get_face_events(limit: int = 50):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        "SELECT name, confidence, image_path, timestamp FROM face_events ORDER BY id DESC LIMIT ?",
        (limit,)
    )
    rows = c.fetchall()
    conn.close()
    return {"events": [{"name": r[0], "confidence": r[1], "image_path": r[2], "timestamp": r[3]} for r in rows]}

@app.post("/faces/register")
def register_face(face: RegisterFace):
    """Register a face with a pre-computed encoding (used by vision.py)."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    timestamp = datetime.datetime.now().isoformat()
    encoding_blob = json.dumps(face.encoding).encode()
    try:
        c.execute(
            """INSERT OR REPLACE INTO known_faces (name, encoding, num_samples, registered_at, last_seen)
               VALUES (?, ?, ?, ?, ?)""",
            (face.name, encoding_blob, face.num_samples or 1, timestamp, timestamp)
        )
        conn.commit()
        conn.close()
        return {"status": "registered", "name": face.name}
    except Exception as e:
        conn.close()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/faces/enroll")
def enroll_face_from_images(payload: EnrollFaceFromImages):
    """
    Accept a list of base64-encoded images, compute face encodings server-side,
    average them, and store in the DB.  Useful for web / API clients that
    can't run face_recognition locally.
    """
    try:
        import face_recognition
    except ImportError:
        raise HTTPException(status_code=500, detail="face_recognition library not installed on server.")

    if not payload.images_b64:
        raise HTTPException(status_code=400, detail="No images provided.")

    encodings_collected = []

    for idx, b64_str in enumerate(payload.images_b64):
        try:
            raw   = base64.b64decode(b64_str)
            arr   = np.frombuffer(raw, dtype=np.uint8)
            import cv2
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                print(f"[ENROLL] Image {idx} could not be decoded.", flush=True)
                continue
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            encs  = face_recognition.face_encodings(rgb)
            if encs:
                encodings_collected.append(encs[0])
            else:
                print(f"[ENROLL] No face found in image {idx}.", flush=True)
        except Exception as e:
            print(f"[ENROLL] Error processing image {idx}: {e}", flush=True)

    if not encodings_collected:
        raise HTTPException(status_code=422, detail="No faces could be detected in any of the provided images.")

    avg_encoding  = np.mean(encodings_collected, axis=0).tolist()
    timestamp     = datetime.datetime.now().isoformat()
    encoding_blob = json.dumps(avg_encoding).encode()

    conn = sqlite3.connect(DB_FILE)
    c    = conn.cursor()
    try:
        c.execute(
            """INSERT OR REPLACE INTO known_faces (name, encoding, num_samples, registered_at, last_seen)
               VALUES (?, ?, ?, ?, ?)""",
            (payload.name, encoding_blob, len(encodings_collected), timestamp, timestamp)
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "status":   "enrolled",
        "name":     payload.name,
        "samples":  len(encodings_collected),
        "timestamp": timestamp
    }


@app.post("/faces/check")
def check_face_from_image(payload: RecogniseFromImage):
    """
    Recognise a face from a base64 image against the known-faces DB.
    Returns the best-matching name, confidence, and whether enrollment is needed.
    """
    try:
        import face_recognition
    except ImportError:
        raise HTTPException(status_code=500, detail="face_recognition library not installed on server.")

    try:
        raw   = base64.b64decode(payload.image_b64)
        arr   = np.frombuffer(raw, dtype=np.uint8)
        import cv2
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=422, detail="Could not decode image.")
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image decode error: {e}")

    face_locations = face_recognition.face_locations(rgb)
    if not face_locations:
        return {"status": "no_face_detected", "name": None, "confidence": 0.0, "needs_enrollment": False}

    face_encs = face_recognition.face_encodings(rgb, face_locations)
    if not face_encs:
        return {"status": "no_face_detected", "name": None, "confidence": 0.0, "needs_enrollment": False}

    # Load known faces from DB
    conn = sqlite3.connect(DB_FILE)
    c    = conn.cursor()
    c.execute("SELECT name, encoding FROM known_faces")
    rows = c.fetchall()
    conn.close()

    if not rows:
        return {
            "status":           "no_known_faces",
            "name":             None,
            "confidence":       0.0,
            "needs_enrollment": True
        }

    known_encs  = [np.array(json.loads(r[1].decode())) for r in rows]
    known_names = [r[0] for r in rows]

    distances  = face_recognition.face_distance(known_encs, face_encs[0])
    best_idx   = int(np.argmin(distances))
    best_dist  = float(distances[best_idx])
    confidence = max(0.0, 1.0 - best_dist)

    threshold = payload.threshold or 0.6
    if best_dist < threshold:
        return {
            "status":           "recognized",
            "name":             known_names[best_idx],
            "confidence":       round(confidence, 3),
            "needs_enrollment": False
        }
    else:
        return {
            "status":           "unknown",
            "name":             None,
            "confidence":       round(confidence, 3),
            "needs_enrollment": True
        }


@app.get("/faces/known")
def get_known_faces():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT name, num_samples, registered_at, last_seen FROM known_faces")
    rows = c.fetchall()
    conn.close()
    return {
        "known_faces": [
            {"name": r[0], "num_samples": r[1], "registered_at": r[2], "last_seen": r[3]}
            for r in rows
        ]
    }

@app.get("/faces/known/encodings")
def get_known_face_encodings():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT name, encoding FROM known_faces")
    rows = c.fetchall()
    conn.close()
    result = []
    for r in rows:
        encoding = json.loads(r[1].decode())
        result.append({"name": r[0], "encoding": encoding})
    return {"known_faces": result}

@app.delete("/faces/known/{name}")
def delete_known_face(name: str):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("DELETE FROM known_faces WHERE name=?", (name,))
    conn.commit()
    conn.close()
    return {"status": "deleted", "name": name}

# =========================================================================
# OBJECT DETECTION ENDPOINTS
# =========================================================================

@app.post("/objects/event")
def log_object_event(event: ObjectEvent):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    timestamp = datetime.datetime.now().isoformat()
    objects_str = json.dumps(event.detected_objects)
    c.execute(
        "INSERT INTO object_events (detected_objects, image_path, timestamp) VALUES (?, ?, ?)",
        (objects_str, event.image_path, timestamp)
    )
    conn.commit()
    conn.close()
    return {"status": "ok", "timestamp": timestamp}

@app.get("/objects/events")
def get_object_events(limit: int = 50):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        "SELECT detected_objects, image_path, timestamp FROM object_events ORDER BY id DESC LIMIT ?",
        (limit,)
    )
    rows = c.fetchall()
    conn.close()
    return {
        "events": [{"detected_objects": json.loads(r[0]), "image_path": r[1], "timestamp": r[2]} for r in rows]
    }

# =========================================================================
# HEALTH / STATS
# =========================================================================

@app.get("/health")
def health():
    return {"status": "online", "timestamp": datetime.datetime.now().isoformat()}

@app.get("/stats")
def stats():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM conversations");  conv_count  = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM face_events");    face_count  = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM object_events");  obj_count   = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM known_faces");    known_count = c.fetchone()[0]
    conn.close()
    return {
        "conversations":  conv_count,
        "face_events":    face_count,
        "object_events":  obj_count,
        "known_faces":    known_count
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
