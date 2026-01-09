import pickle
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Load dataset
with open('./data.pickle', 'rb') as f:
    data_dict = pickle.load(f)

data = np.asarray(data_dict['data'], dtype=np.float32)
labels = np.asarray(data_dict['labels'], dtype=np.int32)

# Load model
with open('model.p', 'rb') as f:
    model_dict = pickle.load(f)
model = model_dict['model']

# Split data the same way as training
x_train, x_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    shuffle=True,
    stratify=labels,
    random_state=42,
)

# Make predictions
y_pred = model.predict(x_test)

# Map class IDs to readable labels
def class_id_to_label(class_id):
    if class_id <= 25:
        return chr(ord('A') + class_id)
    else:
        return str(class_id - 26)

# Get unique class IDs in test set
unique_classes = sorted(set(y_test))
class_labels = [class_id_to_label(cid) for cid in unique_classes]

print("=" * 70)
print("MODEL EVALUATION REPORT")
print("=" * 70)
print()

# Overall classification report
print("CLASSIFICATION REPORT (All Classes):")
print("-" * 70)
report = classification_report(y_test, y_pred, labels=unique_classes, target_names=class_labels)
print(report)
print()

# Specific focus on classes 5 and 6
print("=" * 70)
print("DETAILED ANALYSIS FOR CLASSES 5 AND 6")
print("=" * 70)
print()

for target_class in [31, 32]:  # Class IDs for 5 and 6
    class_label = class_id_to_label(target_class)
    if target_class in y_test:
        # Find indices where true label is target_class
        indices = np.where(y_test == target_class)[0]
        predictions = y_pred[indices]
        
        # Calculate accuracy
        correct = sum(predictions == target_class)
        total = len(indices)
        accuracy = correct / total * 100 if total > 0 else 0
        
        print(f"Class {class_label} (ID={target_class}):")
        print(f"  Test samples: {total}")
        print(f"  Correct predictions: {correct}")
        print(f"  Accuracy: {accuracy:.2f}%")
        
        # Show what it's being confused with
        unique_preds, counts = np.unique(predictions, return_counts=True)
        print(f"  Predictions breakdown:")
        for pred_id, count in sorted(zip(unique_preds, counts), key=lambda x: -x[1]):
            pred_label = class_id_to_label(pred_id)
            percentage = count / total * 100
            marker = "[OK]" if pred_id == target_class else "[X]"
            print(f"    {marker} Predicted as {pred_label}: {count:3d} ({percentage:5.1f}%)")
        print()

# Create confusion matrix
print("=" * 70)
print("GENERATING CONFUSION MATRIX...")
print("=" * 70)

cm = confusion_matrix(y_test, y_pred, labels=unique_classes)

# Save confusion matrix as image
plt.figure(figsize=(14, 12))
plt.imshow(cm, interpolation='nearest', cmap='Blues')
plt.title('Confusion Matrix - Sign Language Classifier', fontsize=16, pad=20)
plt.colorbar(label='Count')
tick_marks = np.arange(len(class_labels))
plt.xticks(tick_marks, class_labels, rotation=45)
plt.yticks(tick_marks, class_labels)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
# Add text annotations
for i in range(len(class_labels)):
    for j in range(len(class_labels)):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2. else "black")
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
print("Confusion matrix saved to: confusion_matrix.png")
print()

# Analyze most confused pairs
print("=" * 70)
print("MOST COMMON MISCLASSIFICATIONS (Top 10)")
print("=" * 70)

misclassifications = []
for i, true_class in enumerate(unique_classes):
    for j, pred_class in enumerate(unique_classes):
        if i != j and cm[i][j] > 0:
            misclassifications.append((
                cm[i][j], 
                class_id_to_label(true_class), 
                class_id_to_label(pred_class),
                true_class,
                pred_class
            ))

misclassifications.sort(reverse=True)
for count, true_label, pred_label, true_id, pred_id in misclassifications[:10]:
    print(f"  {count:3d} times: {true_label} (ID {true_id}) misclassified as {pred_label} (ID {pred_id})")
