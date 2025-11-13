import cv2 #conda activate imagesTest
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model('best_fer_model.keras')

# Define emotion labels
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Load your image
image_path = r'D:\University\third year\second semester\neural\best\tolga-hocam.jpg'  # Replace with your image file path
image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found.")
    exit()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

for (x, y, w, h) in faces:
    face = gray[y:y+h, x:x+w]
    face = cv2.resize(face, (48, 48))
    face = face / 255.0
    face = np.expand_dims(face, axis=(0, -1))

    
    prediction = model.predict(face)
    predicted_emotion = emotions[np.argmax(prediction)]

    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.putText(image, predicted_emotion, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

# Display the image
cv2.imshow('Facial Expression Recognition', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
