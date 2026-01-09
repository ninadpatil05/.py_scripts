import sys
print("Starting imports...")
try:
    import cv2
    print(f"cv2 imported: {cv2.__version__}")
except Exception as e:
    print(f"cv2 failed: {e}")

try:
    import mediapipe as mp
    print(f"mediapipe imported: {mp.__version__}")
except Exception as e:
    print(f"mediapipe failed: {e}")

try:
    import gradio as gr
    print(f"gradio imported: {gr.__version__}")
except Exception as e:
    print(f"gradio failed: {e}")
print("Done.")
