import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("ai4i2020.csv")

# Tool wear distribution
plt.figure(figsize=(8, 5))
plt.hist(data["Tool wear [min]"], bins=30)
plt.xlabel("Tool Wear (minutes)")
plt.ylabel("Frequency")
plt.title("Distribution of Tool Wear")
plt.show()

# Rotational speed distribution
plt.figure(figsize=(8, 5))
plt.hist(data["Rotational speed [rpm]"], bins=30)
plt.xlabel("Rotational Speed (RPM)")
plt.ylabel("Frequency")
plt.title("Rotational Speed Distribution")
plt.show()

# Torque versus tool wear
plt.figure(figsize=(8, 5))
plt.scatter(
    data["Tool wear [min]"],
    data["Torque [Nm]"],
    alpha=0.4
)
plt.xlabel("Tool Wear (minutes)")
plt.ylabel("Torque (Nm)")
plt.title("Torque vs Tool Wear")
plt.show()