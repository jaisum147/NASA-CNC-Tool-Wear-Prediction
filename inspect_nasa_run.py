
import scipy.io
import numpy as np

# Load the NASA dataset
data = scipy.io.loadmat("NASA_Milling_Data/mill.mat")

# Select the first experimental run
run = data["mill"][0, 0]

print("========== FIRST MILLING RUN ==========")

for field in data["mill"].dtype.names:

    value = run[field]
    arr = np.asarray(value)

    # Unwrap single-element object arrays
    if arr.dtype == object and arr.size == 1:
        arr = np.asarray(arr.item())

    print(f"\nField: {field}")
    print("Shape:", arr.shape)
    print("Data type:", arr.dtype)

    if arr.size <= 10:
        print("Values:", arr)
    else:
        print("First 5 values:", arr.flatten()[:5])

print("\n========== INSPECTION COMPLETE ==========")
