import os
os.environ["OPENCV_VIDEOIO_MSMF_HW_TRANSFORMS"] = "0"  # avant l'import de cv2

import queue
import sys
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")
import threading
import time
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont, QImage, QPixmap
import json
from pathlib import Path
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QHBoxLayout, QHeaderView, QLabel,
    QMainWindow, QPushButton, QSizePolicy, QSlider, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from donnees import NOMS_FR

# ---------- Réglages ----------
LARGEUR, HAUTEUR = 640, 480
DELAI_AUCUN_OBJET = 30      # secondes sans objet avant la note vocale
DELAI_ENTRE_ANNONCES = 6    # secondes minimum entre deux annonces
POLICE = "C:/Windows/Fonts/arial.ttf"
NB_CAMERAS = 4
FICHIER_REGLAGES = Path.home() / ".visionscan" / "reglages.json"
REGLAGES_DEFAUT = {"seuil": 50, "voix": True, "camera": 0}


def lire_reglages():
    r = dict(REGLAGES_DEFAUT)
    try:
        with open(FICHIER_REGLAGES, encoding="utf-8") as f:
            r.update(json.load(f))
        r["seuil"] = min(max(int(r["seuil"]), 10), 90)
        r["camera"] = min(max(int(r["camera"]), 0), NB_CAMERAS - 1)
        r["voix"] = bool(r["voix"])
    except (OSError, ValueError, TypeError):
        return dict(REGLAGES_DEFAUT)
    return r


def ecrire_reglages(reglages):
    try:
        FICHIER_REGLAGES.parent.mkdir(parents=True, exist_ok=True)
        with open(FICHIER_REGLAGES, "w", encoding="utf-8") as f:
            json.dump(reglages, f, indent=2)
    except OSError:
        pass

try:
    police = ImageFont.truetype(POLICE, 18)
except OSError:
    police = ImageFont.load_default()

# ---------- Modèle chargé en arrière-plan dès le lancement ----------
def chemin_ressource(nom):
    """Chemin d'un fichier fourni avec le programme (script ou .exe)."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, nom)
etat = {"modele": None, "erreur": None}


def charger_modele():
    try:
        from ultralytics import YOLO
        m = YOLO(chemin_ressource("yolov8n.pt"))
        m.predict(np.zeros((HAUTEUR, LARGEUR, 3), np.uint8), verbose=False)  # échauffement
        etat["modele"] = m
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()   # détail complet dans le terminal
        etat["erreur"] = str(e)


# ---------- Voix (thread séparé) ----------
class Voix:
    def __init__(self):
        self.file = queue.Queue(maxsize=1)
        self.occupe = False
        threading.Thread(target=self._boucle, daemon=True).start()

    def _boucle(self):
        import pyttsx3
        moteur = pyttsx3.init()
        for v in moteur.getProperty("voices"):
            infos = (v.id + " " + v.name).lower()
            if any(k in infos for k in ("fr-fr", "fr_fr", "frfr", "french", "français")):
                moteur.setProperty("voice", v.id)
                break
        moteur.setProperty("rate", 170)
        while True:
            texte = self.file.get()
            self.occupe = True
            moteur.say(texte)
            moteur.runAndWait()
            self.occupe = False

    def dire(self, texte):
        if self.occupe:
            return False
        try:
            self.file.put_nowait(texte)
            return True
        except queue.Full:
            return False


def construire_phrase(detections):
    groupes = Counter(d[4] for d in detections)
    morceaux = []
    for nom, n in list(groupes.items())[:4]:
        morceaux.append(nom + (f", {n} fois" if n > 1 else ""))
    return f"{len(detections)} objets détectés. " + ". ".join(morceaux)


def dessiner(frame_bgr, detections):
    """Dessine cadres et libellés accentués ; renvoie une image RGB."""
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    for x1, y1, x2, y2, nom, conf in detections:
        d.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
        d.text((x1 + 3, max(y1 - 24, 0)), f"{nom} {conf:.0%}", font=police,
               fill=(0, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
    return np.array(img)


# ---------- Thread de capture + détection ----------
class Detection(QThread):
    image = Signal(QImage)
    stats = Signal(list, float)   # [(nom, nombre)], fps
    statut = Signal(str)
    erreur = Signal(str)

    def __init__(self, voix, camera):
        super().__init__()
        self.voix = voix
        self.camera = camera
        self.seuil = 0.5
        self.voix_active = True
        self._actif = True

    def arreter(self):
        self._actif = False

    def run(self):
        cap = cv2.VideoCapture(self.camera, cv2.CAP_DSHOW)
        if not cap.isOpened():
            self.erreur.emit(f"Caméra {self.camera} introuvable. Choisissez une autre caméra.")
            return
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, LARGEUR)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HAUTEUR)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        derniere_detection = time.time()
        derniere_annonce = 0.0
        derniere_signature = None
        dernier_statut = ""
        fps_lisse = 0.0
        prev = time.time()

        try:
            while self._actif:
                ok, frame = cap.read()
                if not ok:
                    self.erreur.emit("Lecture de la caméra impossible.")
                    break

                maintenant = time.time()
                fps = 1 / max(maintenant - prev, 1e-6)
                prev = maintenant
                fps_lisse = fps if fps_lisse == 0 else 0.9 * fps_lisse + 0.1 * fps

                if etat["erreur"]:
                    self.erreur.emit("Erreur de chargement du modèle : " + etat["erreur"])
                    break

                modele = etat["modele"]
                detections = []

                if modele is None:
                    statut = "Chargement du modèle IA…"
                    derniere_detection = maintenant  # le minuteur des 30 s démarre après
                else:
                    statut = "Détection en cours"
                    r = modele.predict(frame, conf=self.seuil, verbose=False)[0]
                    for b in r.boxes:
                        x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
                        x1, y1 = max(x1, 0), max(y1, 0)
                        nom_en = r.names[int(b.cls[0])]
                        nom = NOMS_FR.get(nom_en, nom_en)
                        detections.append((x1, y1, x2, y2, nom, float(b.conf[0])))

                    if detections:
                        derniere_detection = maintenant
                        signature = frozenset(d[4] for d in detections)
                        if (self.voix_active and signature != derniere_signature
                                and maintenant - derniere_annonce > DELAI_ENTRE_ANNONCES):
                            if self.voix.dire(construire_phrase(detections)):
                                derniere_signature = signature
                                derniere_annonce = maintenant
                    elif maintenant - derniere_detection > DELAI_AUCUN_OBJET:
                        if self.voix_active and self.voix.dire("Aucun objet détecté"):
                            derniere_detection = maintenant  # répétition toutes les 30 s
                            derniere_signature = None

                if statut != dernier_statut:
                    self.statut.emit(statut)
                    dernier_statut = statut

                # Regroupement par type d'objet pour le tableau
                compte = Counter(d[4] for d in detections)
                lignes = sorted(compte.items())
                self.stats.emit(lignes, fps_lisse)

                rgb = dessiner(frame, detections)
                h, w, _ = rgb.shape
                self.image.emit(QImage(rgb.data, w, h, 3 * w,
                                       QImage.Format.Format_RGB888).copy())
        finally:
            cap.release()


# ---------- Fenêtre principale ----------
class Fenetre(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VisionScan")
        self.voix = Voix()
        self.worker = None
        self.erreur_affichee = ""
        reglages = lire_reglages()

        # Zone vidéo
        self.video = QLabel("Cliquez sur « Démarrer »")
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setMinimumSize(640, 480)
        self.video.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.video.setWordWrap(True)
        self.video.setStyleSheet("background:#111; color:#aaa; font-size:18px;")

        # Contrôles
        self.btn_start = QPushButton("Démarrer")
        self.btn_stop = QPushButton("Arrêter")
        self.btn_stop.setEnabled(False)

        self.combo_camera = QComboBox()
        self.combo_camera.addItems([f"Caméra {i}" for i in range(NB_CAMERAS)])
        self.combo_camera.setCurrentIndex(reglages["camera"])

        self.lbl_seuil = QLabel(f"Seuil de confiance : {reglages['seuil']} %")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(10, 90)
        self.slider.setValue(reglages["seuil"])

        self.chk_voix = QCheckBox("Annonces vocales")
        self.chk_voix.setChecked(reglages["voix"])

        self.lbl_total = QLabel("Objets détectés : 0")
        self.lbl_total.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        self.lbl_fps = QLabel("FPS : –")
        self.lbl_statut = QLabel("Prêt")

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Objet", "Nombre"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        # Mise en page
        cote = QVBoxLayout()
        cote.addWidget(self.btn_start)
        cote.addWidget(self.btn_stop)
        cote.addWidget(QLabel("Caméra :"))
        cote.addWidget(self.combo_camera)
        cote.addWidget(self.lbl_seuil)
        cote.addWidget(self.slider)
        cote.addWidget(self.chk_voix)
        cote.addWidget(self.lbl_total)
        cote.addWidget(self.lbl_fps)
        cote.addWidget(self.lbl_statut)
        cote.addWidget(self.table, 1)

        principal = QHBoxLayout()
        principal.addWidget(self.video, 3)
        principal.addLayout(cote, 1)
        centre = QWidget()
        centre.setLayout(principal)
        self.setCentralWidget(centre)
        self.resize(1100, 560)

        # Connexions
        self.btn_start.clicked.connect(self.demarrer)
        self.btn_stop.clicked.connect(self.arreter)
        self.slider.valueChanged.connect(self.changer_seuil)
        self.chk_voix.toggled.connect(self.changer_voix)

    # --- réglages ---
    def sauvegarder(self):
        ecrire_reglages({
            "seuil": self.slider.value(),
            "voix": self.chk_voix.isChecked(),
            "camera": self.combo_camera.currentIndex(),
        })

    # --- actions ---
    def demarrer(self):
        self.sauvegarder()
        self.erreur_affichee = ""
        self.worker = Detection(self.voix, self.combo_camera.currentIndex())
        self.worker.seuil = self.slider.value() / 100
        self.worker.voix_active = self.chk_voix.isChecked()
        self.worker.image.connect(self.maj_image)
        self.worker.stats.connect(self.maj_stats)
        self.worker.statut.connect(self.lbl_statut.setText)
        self.worker.erreur.connect(self.afficher_erreur)
        self.worker.finished.connect(self.fin_detection)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.combo_camera.setEnabled(False)
        self.lbl_statut.setText("Ouverture de la caméra…")
        self.worker.start()

    def arreter(self):
        if self.worker:
            self.worker.arreter()
            self.btn_stop.setEnabled(False)

    def fin_detection(self):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.combo_camera.setEnabled(True)
        self.video.clear()
        self.video.setText(self.erreur_affichee or "Cliquez sur « Démarrer »")
        self.table.setRowCount(0)
        self.lbl_total.setText("Objets détectés : 0")
        self.lbl_fps.setText("FPS : –")
        if not self.erreur_affichee:
            self.lbl_statut.setText("Arrêté")

    def changer_seuil(self, valeur):
        self.lbl_seuil.setText(f"Seuil de confiance : {valeur} %")
        if self.worker:
            self.worker.seuil = valeur / 100

    def changer_voix(self, actif):
        if self.worker:
            self.worker.voix_active = actif

    def afficher_erreur(self, message):
        self.erreur_affichee = message
        self.lbl_statut.setText("Erreur")
        self.video.setText(message)

    # --- mises à jour d'affichage ---
    def maj_image(self, qimg):
        pix = QPixmap.fromImage(qimg).scaled(
            self.video.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        self.video.setPixmap(pix)

    def maj_stats(self, lignes, fps):
        self.lbl_total.setText(f"Objets détectés : {sum(n for _, n in lignes)}")
        self.lbl_fps.setText(f"FPS : {fps:.1f}")
        self.table.setRowCount(len(lignes))
        for i, (nom, n) in enumerate(lignes):
            self.table.setItem(i, 0, QTableWidgetItem(nom))
            self.table.setItem(i, 1, QTableWidgetItem(str(n)))

    def closeEvent(self, event):
        self.sauvegarder()
        if self.worker and self.worker.isRunning():
            self.worker.arreter()
            self.worker.wait(3000)
        event.accept()

if __name__ == "__main__":
    threading.Thread(target=charger_modele, daemon=True).start()
    app = QApplication(sys.argv)
    fenetre = Fenetre()
    fenetre.show()
    sys.exit(app.exec())