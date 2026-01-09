import os
import cv2
import pickle
import numpy as np
import mediapipe as mp

# Load model
with open('model.p', 'rb') as f:
    model_dict = pickle.load(f)
model = model_dict['model']

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

def predict_image(img_path):
    """Try to predict the sign from an image."""
    img = cv2.imread(img_path)
    if img is None:
        return None, "Could not read image"
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    
    if not results.multi_hand_landmarks:
        return None, "No hand detected"
    
    hand_landmarks = results.multi_hand_landmarks[0]
    
    # Extract features
    x_vals = []
    y_vals = []
    for lm in hand_landmarks.landmark:
        x_vals.append(lm.x)
        y_vals.append(lm.y)
    
    min_x = min(x_vals)
    min_y = min(y_vals)
    
    features = []
    for lm in hand_landmarks.landmark:
        features.append(lm.x - min_x)
        features.append(lm.y - min_y)
    
    if len(features) != 42:
        return None, f"Invalid feature count: {len(features)}"
    
    prediction = model.predict([np.asarray(features, dtype=np.float32)])
    pred_id = int(prediction[0])
    
    # Convert class ID to label
    if pred_id <= 25:
        pred_label = chr(ord('A') + pred_id)
    else:
        pred_label = str(pred_id - 26)
    
    return pred_label, "Success"

# Test classes 5 and 6
print("=" * 70)
print("TESTING REAL IMAGES FROM FOLDERS 5 AND 6")
print("=" * 70)
print()

for folder_name, expected_label in [('5', '5'), ('6', '6')]:
    folder_path = f'./data/{folder_name}'
    print(f"Testing Folder: {folder_name} (Expected: {expected_label})")
    print("-" * 70)
    
    # Get list of images
    images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    # Test first 20 images
    test_count = min(20, len(images))
    correct = 0
    no_hand = 0
    wrong_predictions = {}
    
    for i in range(test_count):
        img_path = os.path.join(folder_path, images[i])
        pred_label, status = predict_image(img_path)
        
        if status != "Success":
            no_hand += 1
            print(f"  {i+1:2d}. {images[i]:30s} -> {status}")
        elif pred_label == expected_label:
            correct += 1
        else:
            if pred_label not in wrong_predictions:
                wrong_predictions[pred_label] = 0
            wrong_predictions[pred_label] += 1
            print(f"  {i+1:2d}. {images[i]:30s} -> Predicted: {pred_label} (Expected: {expected_label})")
    
    print()
    print(f"Results for class {expected_label}:")
    print(f"  Total tested: {test_count}")
    print(f"  Correct: {correct} ({correct/test_count*100:.1f}%)")
    print(f"  No hand detected: {no_hand}")
    if wrong_predictions:
        print(f"  Wrong predictions:")
        for pred, count in wrong_predictions.items():
            print(f"    Predicted as {pred}: {count}")
    print()
    print()
