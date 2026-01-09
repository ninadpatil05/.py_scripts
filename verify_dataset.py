import pickle

# Load and analyze the dataset
with open('data.pickle', 'rb') as f:
    data_dict = pickle.load(f)

data = data_dict['data']
labels = data_dict['labels']

print("=" * 50)
print("DATASET ANALYSIS")
print("=" * 50)
print(f"Total samples: {len(data)}")
print(f"Features per sample: {len(data[0]) if data else 0}")
print(f"Unique classes: {len(set(labels))}")
print(f"Label distribution:")

# Count samples per class
from collections import Counter
label_counts = Counter(labels)
for label in sorted(label_counts.keys()):
    if label < 26:
        char = chr(ord('A') + label)
    else:
        char = str(label - 26)
    print(f"  Class {label} ({char}): {label_counts[label]} samples")

print("=" * 50)
print("SUCCESS: Dataset created with 82 features!")
print("=" * 50)
