import os
import pickle

import mediapipe as mp
import cv2


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Use Hands in static image mode for dataset creation
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)


def calculate_angle(p1, p2, p3):
    """Calculate angle at p2 formed by points p1-p2-p3 using vectors."""
    import math
    
    # Create vectors
    v1 = [p1.x - p2.x, p1.y - p2.y, p1.z - p2.z]
    v2 = [p3.x - p2.x, p3.y - p2.y, p3.z - p2.z]
    
    # Dot product and magnitudes
    dot_product = sum(a * b for a, b in zip(v1, v2))
    magnitude_v1 = math.sqrt(sum(a * a for a in v1))
    magnitude_v2 = math.sqrt(sum(a * a for a in v2))
    
    # Avoid division by zero
    if magnitude_v1 == 0 or magnitude_v2 == 0:
        return 0.0
    
    # Calculate angle in radians, then convert to degrees
    cos_angle = dot_product / (magnitude_v1 * magnitude_v2)
    cos_angle = max(-1.0, min(1.0, cos_angle))  # Clamp to valid range
    angle = math.acos(cos_angle)
    return math.degrees(angle)


def calculate_finger_angles(hand_landmarks):
    """Calculate angles at key finger joints (MCP and PIP for each finger)."""
    angles = []
    
    # Finger landmark indices: [MCP, PIP, DIP, TIP]
    # Thumb: 1, 2, 3, 4
    # Index: 5, 6, 7, 8
    # Middle: 9, 10, 11, 12
    # Ring: 13, 14, 15, 16
    # Pinky: 17, 18, 19, 20
    
    finger_indices = [
        [1, 2, 3, 4],    # Thumb
        [5, 6, 7, 8],    # Index
        [9, 10, 11, 12], # Middle
        [13, 14, 15, 16],# Ring
        [17, 18, 19, 20] # Pinky
    ]
    
    landmarks = hand_landmarks.landmark
    
    for finger in finger_indices:
        # Angle at MCP joint (first joint)
        angle_mcp = calculate_angle(
            landmarks[0],  # Wrist as reference
            landmarks[finger[0]],
            landmarks[finger[1]]
        )
        angles.append(angle_mcp)
        
        # Angle at PIP joint (second joint)
        angle_pip = calculate_angle(
            landmarks[finger[0]],
            landmarks[finger[1]],
            landmarks[finger[2]]
        )
        angles.append(angle_pip)
    
    return angles  # 10 angles total (2 per finger)


def calculate_key_distances(hand_landmarks):
    """Calculate Euclidean distances between fingertips and palm center."""
    import math
    
    distances = []
    landmarks = hand_landmarks.landmark
    
    # Palm center (approximate using wrist landmark 0)
    palm = landmarks[0]
    
    # Fingertip indices: thumb=4, index=8, middle=12, ring=16, pinky=20
    fingertips = [4, 8, 12, 16, 20]
    
    for tip_idx in fingertips:
        tip = landmarks[tip_idx]
        dist = math.sqrt(
            (tip.x - palm.x) ** 2 +
            (tip.y - palm.y) ** 2 +
            (tip.z - palm.z) ** 2
        )
        distances.append(dist)
    
    # Additional distances between adjacent fingertips
    for i in range(len(fingertips) - 1):
        tip1 = landmarks[fingertips[i]]
        tip2 = landmarks[fingertips[i + 1]]
        dist = math.sqrt(
            (tip2.x - tip1.x) ** 2 +
            (tip2.y - tip1.y) ** 2 +
            (tip2.z - tip1.z) ** 2
        )
        distances.append(dist)
    
    return distances  # 5 + 4 = 9 distances

DATA_DIR = './data'

data = []
labels = []

# Map letters A-Z to indices 0-25, digits 0-9 to indices 26-35
def get_class_id(folder_name):
    """Convert folder name to class ID. Supports both letters (A-Z) and numbers (0-9).
    
    Letters A-Z -> Class IDs 0-25
    Digits 0-9  -> Class IDs 26-35
    """
    folder_name = folder_name.strip().upper()
    if len(folder_name) == 1 and folder_name.isalpha():
        return ord(folder_name) - ord('A')  # A=0, B=1, ..., Z=25
    try:
        digit = int(folder_name)
        if 0 <= digit <= 9:
            return 26 + digit  # 0=26, 1=27, ..., 9=35
        return None
    except ValueError:
        return None

# Expect structure: data/<class_name>/*.jpg (images directly in class folder)
for class_name in sorted(os.listdir(DATA_DIR)):
    class_path = os.path.join(DATA_DIR, class_name)
    if not os.path.isdir(class_path):
        continue
    
    class_id = get_class_id(class_name)
    if class_id is None:
        print(f"Skipping folder '{class_name}' - not a valid class name")
        continue

    print(f"Processing class '{class_name}' (ID: {class_id})...")

    for img_file in os.listdir(class_path):
        img_path = os.path.join(class_path, img_file)
        if not os.path.isfile(img_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        data_aux = []
        x_ = []
        y_ = []
        z_ = []

        results = hands.process(img_rgb)
        if not results.multi_hand_landmarks:
            # Skip images where no hand is detected
            continue

        # Use the first detected hand
        hand_landmarks = results.multi_hand_landmarks[0]

        # Collect x, y, z coordinates
        for i in range(len(hand_landmarks.landmark)):
            x = hand_landmarks.landmark[i].x
            y = hand_landmarks.landmark[i].y
            z = hand_landmarks.landmark[i].z
            x_.append(x)
            y_.append(y)
            z_.append(z)

        # Normalize x and y coordinates relative to bounding box
        min_x = min(x_)
        min_y = min(y_)
        for i in range(len(hand_landmarks.landmark)):
            x = hand_landmarks.landmark[i].x
            y = hand_landmarks.landmark[i].y
            data_aux.append(x - min_x)
            data_aux.append(y - min_y)

        # Add normalized z-coordinates (21 features)
        min_z = min(z_)
        for i in range(len(hand_landmarks.landmark)):
            z = hand_landmarks.landmark[i].z
            data_aux.append(z - min_z)
        
        # Add finger angles (10 features)
        angles = calculate_finger_angles(hand_landmarks)
        data_aux.extend(angles)
        
        # Add key distances (9 features)
        distances = calculate_key_distances(hand_landmarks)
        data_aux.extend(distances)
        
        # Normalize all features to [0, 1] range
        if len(data_aux) > 0:
            min_val = min(data_aux)
            max_val = max(data_aux)
            if max_val - min_val > 0:
                data_aux = [(x - min_val) / (max_val - min_val) for x in data_aux]
        
        # Expected: 42 (x,y) + 21 (z) + 10 (angles) + 9 (distances) = 82 features
        if len(data_aux) == 82:
            data.append(data_aux)
            labels.append(class_id)
        else:
            print(f"  Warning: Skipping image with {len(data_aux)} features (expected 82)")

with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print(f"\n=== Dataset created successfully! ===")
print(f"  Total samples: {len(data)}")
print(f"  Features per sample: {len(data[0]) if data else 0}")
print(f"  Saved to: data.pickle")