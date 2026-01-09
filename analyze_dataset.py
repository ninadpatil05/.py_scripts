import pickle
import numpy as np

# Load the dataset
with open('data.pickle', 'rb') as f:
    d = pickle.load(f)

labels = np.array(d['labels'])
print(f"Total samples: {len(d['data'])}")
print()

# Count samples per class
print("Sample count per class:")
for cid in sorted(set(labels)):
    count = sum(labels == cid)
    print(f"  Class ID {cid}: {count:4d} samples")

print()
print("Specific classes of interest:")
print(f"  Class 5 (ID=31): {sum(labels==31)} samples")
print(f"  Class 6 (ID=32): {sum(labels==32)} samples")
