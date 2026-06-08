import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

data = []
labels = []


folder = r"dogs-vs-cats\train\train"

print("Folder exists:", os.path.exists(folder))
print("Files found:", len(os.listdir(folder)))

count = 0

files = os.listdir(folder)
import random
random.shuffle(files)

for file in files:

    if count >= 500:
        break

    path = os.path.join(folder, file)

    img = cv2.imread(path)

    if img is None:
        continue

    img = cv2.resize(img, (64, 64))
    img = img.flatten()

    data.append(img)

    if file.startswith("cat"):
        labels.append(0)
    else:
        labels.append(1)

    count += 1

X = np.array(data)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = SVC(kernel="linear")

print("Training Model...")
model.fit(X_train, y_train)

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)

print("Accuracy:", accuracy)