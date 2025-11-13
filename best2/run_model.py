import tensorflow as tf
import cv2
import numpy as np

# Load the pre-trained Keras model
model = tf.keras.models.load_model('best_fer_model.keras')

# Define emotion labels (adjust if your model uses different classes)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Initialize DNN-based face detection (more accurate than Haar Cascade)
face_net = cv2.dnn.readNetFromCaffe(
    "deploy.prototxt",  # Download from: https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector
    "res10_300x300_ssd_iter_140000.caffemodel"  # Download from same location
)

# Initialize webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Get frame dimensions
    (h, w) = frame.shape[:2]
    
    # Create a blob from the frame (DNN preprocessing)
    blob = cv2.dnn.blobFromImage(
        frame, 
        1.0,  # Scale factor
        (300, 300),  # Input size for DNN
        (104.0, 177.0, 123.0)  # Mean subtraction (RGB)
    )
    face_net.setInput(blob)
    detections = face_net.forward()

    # Loop over detected faces
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        
        # Filter weak detections (confidence > 0.5)
        if confidence > 0.5:
            # Compute face bounding box
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")
            
            # Ensure bounding box stays within frame
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            
            # Extract face ROI and preprocess for emotion model
            face_roi = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(face_roi, (48, 48)) / 255.0
            input_img = np.expand_dims(resized, axis=[0, -1])  # Shape: (1, 48, 48, 1)
            
            # Predict emotion
            predictions = model.predict(input_img)
            emotion = emotion_labels[np.argmax(predictions)]
            emotion_confidence = np.max(predictions)
            
            # Draw bounding box and emotion label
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