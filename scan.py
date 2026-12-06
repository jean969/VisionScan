import time
import cv2
from ultralytics import YOLO

# ---------- Réglages ----------
CAMERA_INDEX = 0
LARGEUR, HAUTEUR = 1280, 720   # plus de détails que 640x480
FOCUS_AUTO = False             # mettre False pour tester une mise au point manuelle
FOCUS_MANUEL = 30              # utilisé seulement si FOCUS_AUTO = False

model = YOLO("yolov8n.pt")  # téléchargé automatiquement au premier lancement

# ---------- Caméra ----------
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit("Caméra introuvable : essayez CAMERA_INDEX = 1")

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, LARGEUR)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HAUTEUR)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if FOCUS_AUTO:
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
else:
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_FOCUS, FOCUS_MANUEL)

# Laisse à la caméra le temps de régler focus et exposition
for _ in range(15):
    cap.read()

# ---------- Boucle de détection ----------
prev = time.time()
while True:
    ok, img = cap.read()
    if not ok:
        break

    r = model.predict(img, verbose=False)[0]
    frame = r.plot()

    # Calcul des FPS
    now = time.time()
    fps = 1 / max(now - prev, 1e-6)
    prev = now
    cv2.putText(frame, f"{fps:.1f} FPS", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("VisionScan", frame)
    if cv2.waitKey(1) == ord("q"):
        break

# Ferme la caméra principale avant de rechercher les autres index.
cap.release()
cv2.destroyAllWindows()

for i in range(5):
    test_cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if test_cap.isOpened():
        ok = False
        for _ in range(10):      # laisse la caméra se stabiliser
            ok, img = test_cap.read()
        if ok:
            cv2.putText(img, f"Index {i}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            cv2.imshow("Test camera", img)
            cv2.waitKey(2000)
        test_cap.release()

cv2.destroyAllWindows()