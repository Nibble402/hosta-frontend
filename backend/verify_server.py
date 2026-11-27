import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from insightface.app import FaceAnalysis

THRESHOLD = 0.40

app = FastAPI(title="Hosta Face Verification API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://hosta-web-app.web.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

face_app = FaceAnalysis(name="buffalo_s", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=0, det_size=(320, 320))


def read_image(file_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid or unreadable image file.")
    return img


def get_single_embedding(img: np.ndarray) -> np.ndarray:
    faces = face_app.get(img)
    if not faces:
        raise ValueError("No face detected in image.")
    if len(faces) > 1:
        raise ValueError("Multiple faces detected. Please provide an image with one clear face.")
    emb = faces[0].normed_embedding
    return emb / np.linalg.norm(emb)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/verify")
async def verify(
    reference_image: UploadFile = File(...),
    live_image: UploadFile = File(...),
):
    try:
        ref_img = read_image(await reference_image.read())
        live_img = read_image(await live_image.read())

        ref_emb = get_single_embedding(ref_img)
        live_emb = get_single_embedding(live_img)

        similarity = float(np.dot(ref_emb, live_emb))
        return {
            "matched": similarity >= THRESHOLD,
            "similarity": round(similarity, 4),
            "threshold": THRESHOLD,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Server error: {exc}")