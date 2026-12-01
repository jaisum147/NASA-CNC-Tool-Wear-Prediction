
import scipy.io
import os

# Dataset path
file_path = os.path.join(
    "NASA_Milling_Data",
    "mill.mat"
)

print("Loading NASA Milling Dataset...")

# Load MATLAB file
data = scipy.io.loadmat(file_path)

print("\nDataset loaded successfully!")

print("\n========== DATASET STRUCTURE ==========")

for key, value in data.items():

    if not key.startswith("__"):

        print("\nVariable:", key)
        print("Data type:", type(value))
        print("Shape:", getattr(value, "shape", "Not available"))
        print("Data type details:", getattr(value, "dtype", "Not available"))

print("\n=======================================")
