import cv2
import time 
import os

cap = cv2.VideoCapture(0)

cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
face_cascade = cv2.CascadeClassifier(cascade_path)

while True:
	ret, frame = cap.read()
	if not ret:
		print("Failed to grab frame")
		break
	frame = cv2.flip(frame, 1)
	small = cv2.resize(frame, (0,0), fx = 0.6, fy = 0.6)
	gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
	faces = face_cascade.detectMultiScale(gray, scaleFactor = 1.1, minNeighbors = 5, minSize = (60,60))

	if len(faces) > 0:
		x, y, w, h = max(faces, key = lambda rect : rect[2]*rect[3])
		cv2.rectangle(small, (x,y), (x+w, y+h), (0, 255, 0), 2)
	cv2.imshow("MindMirror - Face Preview", small);
	if cv2.waitKey(1) & 0xFF == 27:
		break

cap.release()
cv2.destroyAllWindows()