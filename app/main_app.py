import cv2
import time
import os
from fer import FER

emotion_detector = FER(mtcnn=True)
cap = cv2.VideoCapture(0)

cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
face_cascade = cv2.CascadeClassifier(cascade_path)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame = cv2.flip(frame, 1)
    small = cv2.resize(frame, (0,0), fx=0.6, fy=0.6)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))

    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda rect: rect[2]*rect[3])

        emotion = "unknown"
        emotion_prob = {}

        h_img, w_img = small.shape[:2]

        x = max(0, int(x))
        y = max(0, int(y))
        w = int(w)
        h = int(h)

        w = max(0, min(w, w_img-x))
        h = max(0, min(h, h_img-y))

        crop = small[y:y+h, x:x+w]

        MIN_FACE_FOR_FER = 48

        if crop is not None and crop.size > 0 and crop.shape[0] >= MIN_FACE_FOR_FER and crop.shape[1] >= MIN_FACE_FOR_FER:
            try:
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                result = emotion_detector.detect_emotions(rgb)

                if result and len(result) > 0:
                    emotions = result[0].get("emotions", {}) or {}

                    if emotions:
                        emotion = max(emotions, key=emotions.get)
                        emotion_prob = emotions

            except Exception as e:
                print("FER/mtcnn error(ignored):", e)

        cv2.rectangle(small, (x,y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(small, emotion, (x,y-10), cv2.FONT_HERSHEY_COMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow("MindMirror - Face Preview", small)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()