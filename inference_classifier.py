import argparse
import os
import pickle
import math

import cv2
try:
    import mediapipe as mp
except Exception as exc:
    raise SystemExit(
        "Failed to import mediapipe. This is commonly due to an incompatible protobuf version.\n"
        "Fix: pip install --upgrade --force-reinstall \"protobuf>=4.25.3,<5.0\"\n"
        "Alternatively, reinstall all deps: pip install -r requirements.txt"
    ) from exc
import numpy as np
try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:
    tf = None
    keras = None


def try_load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Train first: python train_classifier.py")
    if keras is None:
        raise ImportError("TensorFlow not installed. Run: pip install tensorflow>=2.15.0")
    try:
        model = keras.models.load_model(model_path)
        return model
    except Exception as exc:
        raise RuntimeError(
            "Failed to load model.h5. Ensure TensorFlow is installed: pip install tensorflow>=2.15.0"
        ) from exc


def calculate_angle(p1, p2, p3):
    """Calculate angle at p2 formed by points p1-p2-p3 using vectors."""
    v1 = [p1.x - p2.x, p1.y - p2.y, p1.z - p2.z]
    v2 = [p3.x - p2.x, p3.y - p2.y, p3.z - p2.z]
    dot_product = sum(a * b for a, b in zip(v1, v2))
    magnitude_v1 = math.sqrt(sum(a * a for a in v1))
    magnitude_v2 = math.sqrt(sum(a * a for a in v2))
    if magnitude_v1 == 0 or magnitude_v2 == 0:
        return 0.0
    cos_angle = dot_product / (magnitude_v1 * magnitude_v2)
    cos_angle = max(-1.0, min(1.0, cos_angle))
    angle = math.acos(cos_angle)
    return math.degrees(angle)


def calculate_finger_angles(hand_landmarks):
    """Calculate angles at key finger joints."""
    angles = []
    finger_indices = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
    landmarks = hand_landmarks.landmark
    for finger in finger_indices:
        angle_mcp = calculate_angle(landmarks[0], landmarks[finger[0]], landmarks[finger[1]])
        angles.append(angle_mcp)
        angle_pip = calculate_angle(landmarks[finger[0]], landmarks[finger[1]], landmarks[finger[2]])
        angles.append(angle_pip)
    return angles


def calculate_key_distances(hand_landmarks):
    """Calculate distances between fingertips and palm center."""
    distances = []
    landmarks = hand_landmarks.landmark
    palm = landmarks[0]
    fingertips = [4, 8, 12, 16, 20]
    for tip_idx in fingertips:
        tip = landmarks[tip_idx]
        dist = math.sqrt((tip.x - palm.x) ** 2 + (tip.y - palm.y) ** 2 + (tip.z - palm.z) ** 2)
        distances.append(dist)
    for i in range(len(fingertips) - 1):
        tip1 = landmarks[fingertips[i]]
        tip2 = landmarks[fingertips[i + 1]]
        dist = math.sqrt((tip2.x - tip1.x) ** 2 + (tip2.y - tip1.y) ** 2 + (tip2.z - tip1.z) ** 2)
        distances.append(dist)
    return distances


def extract_features_from_landmarks(hand_landmarks) -> list:
    x_vals = []
    y_vals = []
    z_vals = []
    for lm in hand_landmarks.landmark:
        x_vals.append(lm.x)
        y_vals.append(lm.y)
        z_vals.append(lm.z)
    
    # X, Y features
    min_x = min(x_vals)
    min_y = min(y_vals)
    features = []
    for lm in hand_landmarks.landmark:
        features.append(lm.x - min_x)
        features.append(lm.y - min_y)
    
    # Z features
    min_z = min(z_vals)
    for lm in hand_landmarks.landmark:
        features.append(lm.z - min_z)
    
    # Angles and distances
    angles = calculate_finger_angles(hand_landmarks)
    features.extend(angles)
    distances = calculate_key_distances(hand_landmarks)
    features.extend(distances)
    
    # Normalize
    if len(features) > 0:
        min_val = min(features)
        max_val = max(features)
        if max_val - min_val > 0:
            features = [(x - min_val) / (max_val - min_val) for x in features]
    
    return features, x_vals, y_vals, min_x, min_y


def predict_on_image(model, image_bgr: np.ndarray) -> tuple:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_hands = mp.solutions.hands
    with mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3) as hands:
        results = hands.process(image_rgb)
    if not results.multi_hand_landmarks:
        return image_bgr, None
    hand_landmarks = results.multi_hand_landmarks[0]
    features, x_vals, y_vals, min_x, min_y = extract_features_from_landmarks(hand_landmarks)
    if len(features) != 82:
        return image_bgr, None
    
    # Reshape for CNN
    features_array = np.asarray(features, dtype=np.float32).reshape(1, 82, 1)
    pred_probs = model.predict(features_array, verbose=0)
    pred_label = int(np.argmax(pred_probs[0]))

    h, w = image_bgr.shape[:2]
    x1 = max(int(min_x * w) - 10, 0)
    y1 = max(int(min_y * h) - 10, 0)
    x2 = min(int(max(x_vals) * w) + 10, w - 1)
    y2 = min(int(max(y_vals) * h) + 10, h - 1)
    annotated = image_bgr.copy()
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    mp_drawing.draw_landmarks(
        annotated,
        hand_landmarks,
        mp_hands.HAND_CONNECTIONS,
        mp_drawing_styles.get_default_hand_landmarks_style(),
        mp_drawing_styles.get_default_hand_connections_style(),
    )
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 0), 2)
    return annotated, pred_label


def main():
    parser = argparse.ArgumentParser(description='Inference for hand sign classifier')
    parser.add_argument('--model', default='./model.h5', help='Path to model file')
    parser.add_argument('--sanity', action='store_true', help='Load model and run a dummy prediction, then exit')
    parser.add_argument('--image', help='Path to a single image to run prediction on')
    parser.add_argument('--output', help='Path to save annotated output image when using --image')
    parser.add_argument('--camera', type=int, default=0, help='Camera index for webcam mode')
    parser.add_argument('--no-gui', action='store_true', help='Run without opening GUI windows (useful for headless test)')
    args = parser.parse_args()

    labels_dict = {i: chr(ord('A') + i) for i in range(26)}
    labels_dict.update({26 + i: str(i) for i in range(10)})
    model = try_load_model(args.model)

    if args.sanity:
        dummy = np.zeros((1, 82, 1), dtype=np.float32)
        _ = model.predict(dummy, verbose=0)
        print('Sanity OK: model loaded and predicted on dummy input')
        return

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise FileNotFoundError(f'Could not read image: {args.image}')
        annotated, pred_label = predict_on_image(model, img)
        if pred_label is None:
            print('No hand detected or invalid landmarks')
        else:
            print(f'Predicted: {labels_dict.get(pred_label, str(pred_label))}')
        if args.output and annotated is not None:
            cv2.imwrite(args.output, annotated)
        if not args.no_gui and annotated is not None:
            cv2.imshow('result', annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f'Could not open camera index {args.camera}')

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.3, min_tracking_confidence=0.3)  # Lowered to match dataset creation

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        H, W, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )
            hand_landmarks = results.multi_hand_landmarks[0]
            x_ = []
            y_ = []
            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y
                z = hand_landmarks.landmark[i].z
                x_.append(x)
                y_.append(y)
                z_.append(z)
            min_x = min(x_)
            min_y = min(y_)
            min_z = min(z_)
            data_aux = []
            # X, Y
            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y
                data_aux.append(x - min_x)
                data_aux.append(y - min_y)
            # Z
            for i in range(len(hand_landmarks.landmark)):
                z = hand_landmarks.landmark[i].z
                data_aux.append(z - min_z)
            # Angles and distances
            angles = calculate_finger_angles(hand_landmarks)
            data_aux.extend(angles)
            distances = calculate_key_distances(hand_landmarks)
            data_aux.extend(distances)
            # Normalize
            if len(data_aux) > 0:
                min_val = min(data_aux)
                max_val = max(data_aux)
                if max_val - min_val > 0:
                    data_aux = [(x - min_val) / (max_val - min_val) for x in data_aux]
            
            if len(data_aux) == 82:
                features_array = np.asarray(data_aux, dtype=np.float32).reshape(1, 82, 1)
                pred_probs = model.predict(features_array, verbose=0)
                pred_label = int(np.argmax(pred_probs[0]))
                predicted_character = labels_dict.get(pred_label, str(pred_label))
                x1 = max(int(min_x * W) - 10, 0)
                y1 = max(int(min_y * H) - 10, 0)
                x2 = min(int(max(x_) * W) + 10, W - 1)
                y2 = min(int(max(y_) * H) + 10, H - 1)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 2)
                cv2.putText(
                    frame,
                    predicted_character,
                    (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 0),
                    2,
                    cv2.LINE_AA,
                )
        if not args.no_gui:
            cv2.imshow('frame', frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    if not args.no_gui:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()