
import scipy.io
import numpy as np
import pandas as pd

data = scipy.io.loadmat("NASA_Milling_Data/mill.mat")
mill = data["mill"]

records = []

for i in range(mill.shape[1]):

    r = mill[0, i]

    case = int(np.asarray(r["case"]).item())

    if case != 13:
        continue

    records.append({
        "case": case,
        "run": int(np.asarray(r["run"]).item()),
        "VB": float(np.asarray(r["VB"]).item()),
        "DOC": float(np.asarray(r["DOC"]).item()),
        "feed": float(np.asarray(r["feed"]).item()),
        "material": int(np.asarray(r["material"]).item())
    })

df = pd.DataFrame(records)

print("========== CASE 13 INVESTIGATION ==========")
print(df.to_string(index=False))

print("\nMachining parameter summary:")
print(df[["VB", "DOC", "feed", "material"]].describe())

print("\n========== COMPLETE ==========")
