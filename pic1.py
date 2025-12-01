import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

letters = list("ADEKMUZ")
df = pd.read_csv("E:\Python\letters.csv", usecols=letters)
stats = {col: {l: 0 for l in letters} for col in letters}
for letter in letters:
    preds = [c for c in str(df.loc[0, letter]) if c.isalpha() and c in letters]
    total = len(preds)
    for p in preds:
        stats[letter][p] += 1
    if total > 0:
        for p in stats[letter]:
            stats[letter][p] /= total
heatmap_df = pd.DataFrame(stats).fillna(0)
heatmap_df = heatmap_df.reindex(index=letters, columns=letters, fill_value=0)
cmap = sns.light_palette("#7DAEE0", as_cmap=True)
plt.figure(figsize=(7, 6))
sns.heatmap(
    heatmap_df,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    vmin=0, vmax=1,
    cbar_kws={'label': 'Prediction Probability'}
)
plt.title("Letter Prediction Heatmap (A, D, E, K, M, U, Z)")
plt.xlabel("True Label")
plt.ylabel("Predicted Label")
plt.tight_layout()
plt.savefig("heatmap_ADILPVZ.png", dpi=600)
plt.show()
