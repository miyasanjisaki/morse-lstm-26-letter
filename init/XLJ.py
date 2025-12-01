import pandas as pd
import argparse
import os

def generate_labels(input_csv, output_csv):
    df = pd.read_csv(input_csv, header=None)
    col1_signal = df.iloc[:, 0]
    col1_label = ['.' if x == 1 else '' for x in col1_signal]  # 只有1标点
    col2_signal = df.iloc[:, 1]
    col2_label = ['-' if x == 1 else '' for x in col2_signal]  # 只有1标杠
    result_df = pd.DataFrame({
        'col1_signal': col1_signal,
        'col1_label': col1_label,
        'col2_signal': col2_signal,
        'col2_label': col2_label
    })

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    result_df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"生成完成，保存到: {output_csv}")
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help="原始 CSV 文件路径")
    parser.add_argument('--output', required=True, help="生成 CSV 保存路径")
    args = parser.parse_args()
    generate_labels(args.input, args.output)