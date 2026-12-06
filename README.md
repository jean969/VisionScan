# VisionScan

VisionScan est une application Windows qui utilise la vision par ordinateur pour détecter des objets à partir d'une webcam. L'interface affiche les objets détectés en temps réel, leur nombre, les FPS et annonce les résultats en français à l'aide de la synthèse vocale.

Le projet repose sur le modèle YOLOv8 Nano (`yolov8n.pt`) et l'interface graphique PySide6.

## Fonctionnalités

- Détection d'objets en temps réel depuis une webcam
- Affichage des cadres et des libellés avec leur niveau de confiance
- Comptage des objets détectés par catégorie
- Traduction des principales classes YOLO en français
- Annonces vocales configurables
- Sélection de la caméra
- Ajustement du seuil de confiance
- Sauvegarde des réglages dans `%USERPROFILE%\.visionscan\reglages.json`
- Génération d'un exécutable Windows avec PyInstaller

## Prérequis

- Windows
- Python 3.10 ou 3.11
- Une webcam compatible avec OpenCV
- Une synthèse vocale française disponible sous Windows pour les annonces vocales

## Installation

Depuis le dossier du projet :

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install ultralytics opencv-python numpy Pillow PySide6 pyttsx3
```

Le modèle `yolov8n.pt` doit se trouver à la racine du projet. Si nécessaire, Ultralytics peut le télécharger automatiquement.

## Utilisation

L'application principale se lance avec :

```powershell
python visionscan.py
```

Dans l'interface :

1. Sélectionnez une caméra.
2. Cliquez sur **Démarrer**.
3. Ajustez le seuil de confiance avec le curseur.
4. Activez ou désactivez les **Annonces vocales**.
5. Cliquez sur **Arrêter** pour fermer la détection.

Les réglages sont enregistrés automatiquement à la fermeture de l'application.

## Script de test en ligne de commande

Le fichier `scan.py` propose une détection OpenCV simple avec un affichage OpenCV et permet de tester rapidement la webcam :

```powershell
python scan.py
```

Appuyez sur `q` pour quitter.

## Compilation Windows

Le projet contient déjà un fichier [VisionScan.spec](VisionScan.spec) pour PyInstaller :

```powershell
pip install pyinstaller
pyinstaller VisionScan.spec
```

L'exécutable et ses fichiers associés sont générés dans le dossier `dist\VisionScan`.

## Structure du projet

- `visionscan.py` : application PySide6 principale
- `scan.py` : script de détection OpenCV autonome
- `donnees.py` : correspondances des classes YOLO vers le français
- `yolov8n.pt` : modèle YOLOv8 Nano
- `VisionScan.spec` : configuration PyInstaller
- `build\` : fichiers temporaires de compilation
- `dist\` : programme compilé

## Configuration

Les réglages sont enregistrés dans :

```text
%USERPROFILE%\.visionscan\reglages.json
```

Avec `%USERPROFILE%` correspondant habituellement à `C:\Users\<nom_utilisateur>`.
