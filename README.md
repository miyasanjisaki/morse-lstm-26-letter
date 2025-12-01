# Morse LSTM 26 Letters

This repository collects several experiments around end-to-end Morse code decoding with LSTM models. The scripts cover preprocessing raw amplitude traces, training dot/dash and 26-letter classifiers, post-processing predicted symbol streams, and producing visualizations of results.

## Repository map
- **Data & checkpoints**
  - `*.csv`: Collected Morse sequences, labels, and intermediate outputs (e.g., `morse_labeled.csv`, `letters_26.csv`).
  - `dotdash_pretrained.pth`, `letters_finetuned.pth`: Example model weights produced by the training scripts.
  - `train_log.csv`, `training_curve.png`, `heatmap_*.png`: Logged metrics and figures.

- **Preprocessing and feature extraction**
  - `BL.py`: Binarizes signal columns, merges short gaps, fits GMM/quantile thresholds to distinguish dits/dahs, and outputs symbolic sequences per column.
  - `JG.py`: Measures consecutive zero-length gaps per column in a CSV to estimate spacing statistics.
  - `点划分割识别.py`: Segments binary streams into dot/dash runs with start/end indices and writes a labeled CSV for training.
  - `电流均值.py`: Computes mean absolute current over segmented spikes in Excel sheets; useful for inspecting sensor characteristics.

- **Sequence labeling and decoding pipeline**
  - `morse_merged.py`: End-to-end pipeline—train an LSTM for per-sample dot/dash tagging, predict labels for test CSVs, compress runs with adaptive spacing thresholds, and translate Morse strings to letters.
  - `morse_1.py`: Similar per-run labeling workflow that trains an LSTM on dot/dash spans and predicts symbol labels for each detected run.
  - `fanyi26.py`: Post-processes predicted dot/dash columns by collapsing repeated symbols and auto-pruning spaces via K-Means before saving compressed Morse strings.

- **Model training experiments**
  - `DT.py`: Trains a bidirectional LSTM binary classifier (dot vs dash) with normalization, outlier removal, and simple augmentation.
  - `BiLSTM.py`: Two-stage training—pretrain a bidirectional LSTM on dot/dash data, then fine-tune for 26-letter classification with attention pooling.
  - `morse_auto_split.py`: Similar two-stage training with heavier augmentation and automatic dataset splitting.
  - `morse_lstm_full.py`, `morse_lstm_end_to_end.py`: Pretrain on dot/dash signals and fine-tune on 26-letter data using packed LSTM encoders.
  - `morse_26.py`: Fine-tunes a letter classifier by loading pretrained dot/dash weights and retraining the classification head.

- **Visualization and analysis**
  - `pic.py`, `pic1.py`: Build heatmaps of per-letter prediction accuracy from CSV outputs.
  - `trainpic.py`: Plot training loss/accuracy curves from logged CSV metrics.

## Typical workflow
1. **Prepare labeled runs**: Convert raw signal traces to binary and export run-level labels with `BL.py`, `JG.py`, or `点划分割识别.py`.
2. **Train classifiers**: Choose a two-stage setup (`BiLSTM.py`, `morse_auto_split.py`, `morse_lstm_full.py`, `morse_lstm_end_to_end.py`, or `morse_26.py`) or a binary-only model (`DT.py`) depending on whether you need letter outputs.
3. **Predict and decode**: Use `morse_merged.py` or `morse_1.py` to tag new recordings, compress predictions with built-in spacing heuristics or `fanyi26.py`, and translate Morse strings to A–Z text.
4. **Inspect results**: Plot confusion-style heatmaps with `pic.py`/`pic1.py` and visualize training progress via `trainpic.py`; review saved checkpoints and logs in the repository root.

## Environment
See `requirements.txt` for Python dependencies. Most scripts assume PyTorch, pandas, numpy, and scikit-learn are available.
