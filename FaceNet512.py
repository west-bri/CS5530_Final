import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
from sklearn.cluster import DBSCAN
from collections import defaultdict

os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
from deepface import DeepFace

#get all image paths
imagesFolder = "images"
allFiles = []

model = "Facenet512"

faceRecords = []
imagePaths = {}  # display name -> full path (for report hyperlinks)

for root, dirs, files in os.walk(imagesFolder):
    for file in files:
        allFiles.append(os.path.join(root, file))

for file in allFiles:
   print(file)
   try:
      results = DeepFace.represent(img_path=file, model_name=model, detector_backend="retinaface", enforce_detection=True)
      # Estimate age for every detected face (same detector, so order matches represent())
      try:
         analyses = DeepFace.analyze(img_path=file, actions=["age"], detector_backend="retinaface", enforce_detection=True, silent=True)
         if isinstance(analyses, dict):
            analyses = [analyses]
      except ValueError:
         analyses = []
      for faceIndex, faceData in enumerate(results):
         age = analyses[faceIndex]["age"] if faceIndex < len(analyses) else None
         imagePaths[os.path.basename(file)] = file
         faceRecords.append({
            "image": os.path.basename(file),
            "face_index": faceIndex,
            "facial_area": faceData["facial_area"],
            "embedding": np.array(faceData["embedding"]),
            "age": age,
         })
   except ValueError as e:
      print(f"No faces detected in {os.path.basename(file)} ({e})")

if faceRecords:
  embeddings = np.array([r["embedding"] for r in faceRecords])

  clustering = DBSCAN(eps=0.3, min_samples=2, metric="cosine").fit(embeddings)

  # 4. Organize results by Person ID
  person_appearances = defaultdict(set)
  person_ages = defaultdict(list)       # all age estimates per person
  image_ages = defaultdict(dict)        # person -> image -> list of ages
  for record, cluster_id in zip(faceRecords, clustering.labels_):
    if cluster_id != -1:  # -1 means the face only appeared once (noise/unmatched)
      person = f"Person_{cluster_id}"
      person_appearances[person].add(record["image"])
      if record["age"] is not None:
        person_ages[person].append(record["age"])
        image_ages[person].setdefault(record["image"], []).append(record["age"])

  for person, images in person_appearances.items():
    print(f"{person} appears in: {sorted(list(images))}")

  # ---- BEGIN AI-GENERATED CODE (written by Claude) ----
  # ---- Save each detected face into a folder per person ----
  facesFolder = "reports/FullDataSet/" + model + "/faces"
  import shutil
  if os.path.isdir(facesFolder):  # clear crops left over from previous runs
    shutil.rmtree(facesFolder)
  os.makedirs(facesFolder)
  loadedImages = {}
  for record, cluster_id in zip(faceRecords, clustering.labels_):
    if cluster_id == -1:
      continue
    path = imagePaths[record["image"]]
    if path not in loadedImages:
      loadedImages[path] = cv2.imread(path)
    img = loadedImages[path]
    if img is None:
      continue
    area = record["facial_area"]
    x, y, w, h = area["x"], area["y"], area["w"], area["h"]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, img.shape[1]), min(y + h, img.shape[0])
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
      continue
    personDir = os.path.join(facesFolder, f"Person_{cluster_id}")
    os.makedirs(personDir, exist_ok=True)
    stem = os.path.splitext(record["image"])[0]
    cv2.imwrite(os.path.join(personDir, f"{stem}_face{record['face_index']}.jpg"), crop)
  print(f"Face crops saved under {facesFolder}/")
  # ---- END AI-GENERATED CODE ----

  # ---- Report: file names + estimated age per person ----
  import csv
  from pathlib import Path
  from urllib.parse import quote
  def relPath(image):  # path relative to the report's folder, so the report stays portable
    return Path(os.path.relpath(imagePaths.get(image, image), os.path.dirname(os.path.abspath("report.md")))).as_posix()
  def link(image):
    return '=HYPERLINK("{}","{}")'.format(relPath(image).replace('"', '""'), str(image).replace('"', '""'))
  with open(model + "_report.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["person", "image", "estimated_age"])
    for person in sorted(person_appearances):
      for image in sorted(person_appearances[person]):
        ages = image_ages[person].get(image, [])
        writer.writerow([person, link(image), round(float(np.mean(ages))) if ages else "N/A"])

  with open("report.md", "w") as f:
    f.write("# Face Identification Report\n\n")
    for person in sorted(person_appearances):
      ages = person_ages[person]
      avg = f"{np.mean(ages):.1f}" if ages else "N/A"
      f.write(f"## {person} (average estimated age: {avg})\n\n")
      f.write("| Image | Estimated Age |\n|---|---|\n")
      for image in sorted(person_appearances[person]):
        a = image_ages[person].get(image, [])
        f.write(f"| [{image}]({quote(relPath(image))}) | {round(float(np.mean(a))) if a else 'N/A'} |\n")
      f.write("\n")
  print("Report written to report.md and report.csv")