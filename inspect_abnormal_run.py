
import scipy.io
import numpy as np

data = scipy.io.loadmat("NASA_Milling_Data/mill.mat")
mill = data["mill"]

sensors = [
    "smcAC", "smcDC", "vib_table", "vib_spindle"
]

for i in range(mill.shape[1]):

    run_data = mill[0, i]

    case = int(np.asarray(run_data["case"]).item())
    run = int(np.asarray(run_data["run"]).item())

    if case == 12 and run == 1:

        print("========== CASE 12, RUN 1 ==========")

        for sensor in sensors:

            signal = np.asarray(
                run_data[sensor]
            ).flatten()

            indices = np.where(
                np.abs(signal) > 1000
            )[0]

            for idx in indices:

                print(f"\nSensor: {sensor}")
                print(f"Abnormal index: {idx}")
                print("Neighbouring readings:")

                start = max(0, idx - 5)
                end = min(len(signal), idx + 6)

                for j in range(start, end):
                    marker = " <-- ANOMALY" if j == idx else ""
                    print(f"Index {j}: {signal[j]:.6f}{marker}")

        break


