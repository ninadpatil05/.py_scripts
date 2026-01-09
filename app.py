import os
import pickle
import subprocess
import sys
import math
from typing import Optional, Tuple

import cv2
import gradio as gr
try:
    import mediapipe as mp
except Exception as exc:
    raise SystemExit(
        "Failed to import mediapipe. This is commonly due to an incompatible protobuf version.\n"
        "Fix: pip install --upgrade --force-reinstall \"protobuf>=4.25.3,<5.0\"\n"
        "Alternatively, reinstall all deps: pip install -r requirements.txt"
    ) from exc
import numpy as np


MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.p')


def load_model() -> tuple:
    """Load model and scaler from pickle file."""
    if not os.path.exists(MODEL_PATH):
        return None, None
    try:
        with open(MODEL_PATH, 'rb') as f:
            model_dict = pickle.load(f)
        return model_dict.get('model'), model_dict.get('scaler')
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None


model, scaler = load_model()
# Map class indices to labels:
# - Letters A-Z -> Class IDs 0-25
# - Digits 0-9  -> Class IDs 26-35
labels_dict = {i: chr(ord('A') + i) for i in range(26)}  # A-Z
labels_dict.update({26 + i: str(i) for i in range(10)})  # 0-9

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.3,  # Lowered to match dataset creation settings
    min_tracking_confidence=0.3,   # Lowered for better detection consistency
)


def calculate_angle(p1, p2, p3):
    """Calculate angle at p2 formed by points p1-p2-p3 using vectors."""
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
    
    finger_indices = [
        [1, 2, 3, 4],    # Thumb
        [5, 6, 7, 8],    # Index
        [9, 10, 11, 12], # Middle
        [13, 14, 15, 16],# Ring
        [17, 18, 19, 20] # Pinky
    ]
    
    landmarks = hand_landmarks.landmark
    
    for finger in finger_indices:
        # Angle at MCP joint
        angle_mcp = calculate_angle(
            landmarks[0],
            landmarks[finger[0]],
            landmarks[finger[1]]
        )
        angles.append(angle_mcp)
        
        # Angle at PIP joint
        angle_pip = calculate_angle(
            landmarks[finger[0]],
            landmarks[finger[1]],
            landmarks[finger[2]]
        )
        angles.append(angle_pip)
    
    return angles  # 10 angles total


def calculate_key_distances(hand_landmarks):
    """Calculate Euclidean distances between fingertips and palm center."""
    distances = []
    landmarks = hand_landmarks.landmark
    
    # Palm center (wrist)
    palm = landmarks[0]
    
    # Fingertip indices
    fingertips = [4, 8, 12, 16, 20]
    
    for tip_idx in fingertips:
        tip = landmarks[tip_idx]
        dist = math.sqrt(
            (tip.x - palm.x) ** 2 +
            (tip.y - palm.y) ** 2 +
            (tip.z - palm.z) ** 2
        )
        distances.append(dist)
    
    # Distances between adjacent fingertips
    for i in range(len(fingertips) - 1):
        tip1 = landmarks[fingertips[i]]
        tip2 = landmarks[fingertips[i + 1]]
        dist = math.sqrt(
            (tip2.x - tip1.x) ** 2 +
            (tip2.y - tip1.y) ** 2 +
            (tip2.z - tip1.z) ** 2
        )
        distances.append(dist)
    
    return distances  # 9 distances


def infer_on_image(image: np.ndarray) -> Tuple[np.ndarray, str]:
    if image is None:
        return image, "No image"

    if model is None or scaler is None:
        return image, "Model not loaded. Train first: python train_classifier.py"

    # Ensure RGB input for MediaPipe
    if image.ndim == 2:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        # Gradio provides RGB; guard if not
        image_rgb = image[:, :, :3]

    h, w = image_rgb.shape[:2]

    results = hands.process(image_rgb)


    if not results.multi_hand_landmarks:
        return image_rgb, "No hand detected"

    # Use first detected hand for prediction and drawing
    hand_landmarks = results.multi_hand_landmarks[0]

    x_vals: list[float] = []
    y_vals: list[float] = []
    z_vals: list[float] = []
    for lm in hand_landmarks.landmark:
        x_vals.append(lm.x)
        y_vals.append(lm.y)
        z_vals.append(lm.z)

    # Extract x, y features (normalized)
    min_x = min(x_vals)
    min_y = min(y_vals)
    features: list[float] = []
    for lm in hand_landmarks.landmark:
        features.append(lm.x - min_x)
        features.append(lm.y - min_y)

    # Add z-coordinates (normalized)
    min_z = min(z_vals)
    for lm in hand_landmarks.landmark:
        features.append(lm.z - min_z)
    
    # Add finger angles
    angles = calculate_finger_angles(hand_landmarks)
    features.extend(angles)
    
    # Add key distances
    distances = calculate_key_distances(hand_landmarks)
    features.extend(distances)
    
    # Normalize all features to [0, 1]
    if len(features) > 0:
        min_val = min(features)
        max_val = max(features)
        if max_val - min_val > 0:
            features = [(x - min_val) / (max_val - min_val) for x in features]
    
    # Expected 82 features
    if len(features) != 82:
        return image_rgb, f"Invalid feature count: {len(features)} (expected 82)"

    # Scale features using saved scaler
    features_array = np.asarray([features], dtype=np.float32)
    features_scaled = scaler.transform(features_array)
    
    # Predict with MLP
    pred = model.predict(features_scaled)
    pred_label = int(pred[0])
    predicted_character = labels_dict.get(pred_label, str(pred_label))

    # Draw landmarks and bbox for feedback
    annotated = image_rgb.copy()
    mp_drawing.draw_landmarks(
        annotated,
        hand_landmarks,
        mp_hands.HAND_CONNECTIONS,
        mp_drawing_styles.get_default_hand_landmarks_style(),
        mp_drawing_styles.get_default_hand_connections_style(),
    )

    x1 = max(int(min_x * w) - 10, 0)
    y1 = max(int(min_y * h) - 10, 0)
    x2 = min(int(max(x_vals) * w) + 10, w - 1)
    y2 = min(int(max(y_vals) * h) + 10, h - 1)
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 0), 2)
    cv2.putText(
        annotated,
        predicted_character,
        (x1, max(y1 - 10, 0)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )

    return annotated, predicted_character


def run_script(script: str) -> str:
    """Run a local python script with current interpreter and return combined output."""
    try:
        completed = subprocess.run(
            [sys.executable, script],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=os.path.dirname(__file__),
            check=False,
        )
        global model, scaler
        if script == 'train_classifier.py':
            model, scaler = load_model()
        return completed.stdout or "Done."
    except Exception as exc:
        return f"Error running {script}: {exc}"


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Sign Language Converter") as demo:
        gr.Markdown("""
        **Sign Language Converter (Alphabets A-Z)**

        - Use your webcam or upload an image of a single hand sign.
        - If you haven't trained a model yet, click the buttons below.
        """)

        with gr.Row():
            with gr.Column(scale=3):
                out_img = gr.Image(label="Annotated")
                out_lbl = gr.Text(label="Predicted Label")
            with gr.Column(scale=1):
                inp = gr.Image(sources=["webcam"], label="Webcam (Reference)", streaming=True)

        inp.stream(fn=infer_on_image, inputs=inp, outputs=[out_img, out_lbl], time_limit=10, stream_every=0.1)

        with gr.Row():
            create_btn = gr.Button("Create Dataset (from data/)")
            train_btn = gr.Button("Train Model")
        log = gr.Textbox(label="Logs", lines=12)

        create_btn.click(lambda: run_script('create_dataset.py'), outputs=log)
        train_btn.click(lambda: run_script('train_classifier.py'), outputs=log)
    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch(share=False)


