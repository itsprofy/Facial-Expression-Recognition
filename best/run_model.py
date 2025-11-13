import tensorflow as tf #conda activate facialexp 
import cv2
import numpy as np

model = tf.keras.models.load_model('best_fer_model.keras')

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

face_net = cv2.dnn.readNetFromCaffe(
    "deploy.prototxt",  
    "res10_300x300_ssd_iter_140000.caffemodel"  
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    (h, w) = frame.shape[:2]
    
    blob = cv2.dnn.blobFromImage(
        frame, 
        1.0,  # Scale factor
        (300, 300),  # Input size for DNN
        (104.0, 177.0, 123.0)  # Mean subtraction (RGB)
    )
    face_net.setInput(blob)
    detections = face_net.forward()

    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")
            
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            
            face_roi = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(face_roi, (48, 48)) / 255.0
            input_img = np.expand_dims(resized, axis=[0, -1])  # Shape: (1, 48, 48, 1)
            
            predictions = model.predict(input_img)
            emotion = emotion_labels[np.argmax(predictions)]
            emotion_confidence = np.max(predictions)
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame, 
                f"{emotion} ({emotion_confidence:.2f})", 
                (x1, y1 - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.9, 
                (0, 255, 0), 
                2
            )
    
    # Display output
    cv2.imshow('Real-Time Emotion Detection (DNN Face)', frame)
    
    # Exit on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()