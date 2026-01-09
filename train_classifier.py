import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report


# Load the dataset
with open('./data.pickle', 'rb') as f:
    data_dict = pickle.load(f)

data = np.asarray(data_dict['data'], dtype=np.float32)
labels = np.asarray(data_dict['labels'], dtype=np.int32)

print("=" * 60)
print("DATASET INFO")
print("=" * 60)
print(f"Samples: {len(data)}")
print(f"Features per sample: {data.shape[1]}")
print(f"Number of classes: {len(np.unique(labels))}")
print("")

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    shuffle=True,
    stratify=labels,
    random_state=42,
)

print(f"Training samples: {len(x_train)}")
print(f"Test samples: {len(x_test)}")
print("")

# Standardize features (important for neural networks)
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# Build Multi-Layer Perceptron (Neural Network)
print("=" * 60)
print("TRAINING NEURAL NETWORK MODEL")
print("=" * 60)
print("Architecture: 82 -> 256 -> 128 -> 64 -> num_classes")
print("Activation: ReLU")
print("Solver: Adam")
print("")

model = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),
    activation='relu',
    solver='adam',
    learning_rate_init=0.001,
    max_iter=500,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=42,
    verbose=True
)

print("Training started...")
model.fit(x_train_scaled, y_train)

print("")
print("=" * 60)
print("EVALUATION")
print("=" * 60)

# Evaluate on test set
y_pred = model.predict(x_test_scaled)
score = accuracy_score(y_test, y_pred)

print(f'Test Accuracy: {score * 100:.2f}%')
print("")
print('Classification Report:')
print(classification_report(y_test, y_pred))

# Save model and scaler
with open('model.p', 'wb') as f:
    pickle.dump({'model': model, 'scaler': scaler}, f)

print("=" * 60)
print(f"Model saved as 'model.p'")
print(f"Scaler saved with model (required for inference)")
print("=" * 60)