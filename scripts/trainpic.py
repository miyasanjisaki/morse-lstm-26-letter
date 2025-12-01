import pandas as pd
import matplotlib.pyplot as plt

log_path = r"E:\Python\train_log.csv"
df = pd.read_csv(log_path)
print(df.head())
plt.figure(figsize=(10,6))
plt.plot(df["epoch"], df["loss"], label="Loss", linewidth=2, color="red")
plt.plot(df["epoch"], df["acc"], label="Accuracy", linewidth=2, color="blue")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.title("Training Curve (Loss & Accuracy)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.savefig("training_curve.png", dpi=600, bbox_inches="tight")
plt.show()
