import pandas as pd
import os

input_file = r"E:/我的文档/raw_csv/26ac.csv"
output_file = r"E:/我的文档/processed_csv/26zm1.csv"
df = pd.read_csv(input_file, header=None)
for col in df.columns:
    df.iloc[1:, col] = pd.to_numeric(df.iloc[1:, col], errors='coerce').abs()
    df.iloc[1:, col] = (df.iloc[1:, col] > 0.05).astype(int)
os.makedirs(os.path.dirname(output_file), exist_ok=True)
df.to_csv(output_file, index=False, header=False)
print("处理完成！文件已保存到", output_file)