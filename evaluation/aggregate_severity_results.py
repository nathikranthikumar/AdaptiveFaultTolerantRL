import os
import pandas as pd

INPUT_DIR = "results"
OUTPUT_DIR = "results/final"

os.makedirs("results/final", exist_ok=True)

frames = []

for seed in range(5):
    csv_path = f"{INPUT_DIR}/seed_{seed}/severity.csv"

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df["Seed"] = seed
        frames.append(df)

if len(frames) == 0:
    raise RuntimeError("No severity.csv files found.")

data = pd.concat(frames, ignore_index=True)

summary = (
    data
    .groupby(["Method", "Scenario"])
    .agg({
        "Reward": ["mean", "std"],
        "Distance": ["mean", "std"],
        "Velocity": ["mean", "std"],
        "FallRate": ["mean", "std"],
        "SuccessRate": ["mean", "std"],
        "EpisodeLength": ["mean", "std"],
        "VelocityTrackingError": ["mean", "std"],
        "ContactConsistency": ["mean", "std"],
    })
)

summary.columns = [
    "_".join(col).strip()
    for col in summary.columns.values
]

summary.reset_index(inplace=True)

output_file = os.path.join(
    OUTPUT_DIR,
    "severity_mean_std.csv"
)

summary.to_csv(
    output_file,
    index=False,
)

print("\nSaved:")
print(output_file)
