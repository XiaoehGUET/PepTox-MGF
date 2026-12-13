import os
import pickle
import numpy as np
import pandas as pd
from Bio import SeqIO
from iFeature import iFeature
from tqdm import tqdm
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

# ================== 配置 ==================
MAX_LEN = 50
FEATURE_DIR = "./features/handcrafted_features"
os.makedirs(FEATURE_DIR, exist_ok=True)

# ================== 逐条提取特征 ==================
def extract_all_features(seq: str):
    feats = {}
    feats.update(iFeature.GetAAC(seq))
    feats.update(iFeature.GetDPC(seq))
    feats.update(iFeature.GetCKSAAP(seq, gap=2))
    feats.update(iFeature.GetCTD(seq))
    feats.update(iFeature.GetPAAC(seq, lamda=5))
    feats.update(iFeature.GetQSO(seq))
    return feats

def process_fasta_to_features(fasta_path, save_pkl_path):
    """处理一个FASTA文件，提取所有特征，保存为DataFrame pickle"""
    sequences, labels, all_ids = [], [], []
    for record in SeqIO.parse(fasta_path, "fasta"):
        seq = str(record.seq)
        if len(seq) > MAX_LEN:
            seq = seq[:MAX_LEN]
        sequences.append(seq)
        labels.append(int(record.id.split("|")[-1]))
        all_ids.append(record.id)

    feat_dicts = []
    for seq in tqdm(sequences, desc=f"Extracting features from {os.path.basename(fasta_path)}"):
        try:
            fd = extract_all_features(seq)
            feat_dicts.append(fd)
        except Exception as e:
            print(f"Error on sequence: {seq[:20]}... {e}")
            feat_dicts.append({})

    df = pd.DataFrames(feat_dicts)
    df['label'] = labels
    df['original_id'] = all_ids
    df['sequence'] = sequences
    with open(save_pkl_path, 'wb') as f:
        pickle.dump(df, f)
    print(f"Saved {df.shape[0]} samples, {df.shape[1] - 3} features to {save_pkl_path}")
    return df

# 处理训练集和测试集
train_fasta = "/Datasets/train_data.fasta"
test1_fasta = "/Datasets/test1.fasta"
test2_fasta = "/Datasets/test2.fasta"
train_df = process_fasta_to_features(train_fasta, os.path.join(FEATURE_DIR, "train_handcrafted_full.pkl"))
test1_df = process_fasta_to_features(test1_fasta, os.path.join(FEATURE_DIR, "test1_handcrafted_full.pkl"))
test2_df = process_fasta_to_features(test2_fasta, os.path.join(FEATURE_DIR, "test2_handcrafted_full.pkl"))

# ================== 特征筛选与标准化 ==================

# 划分训练/验证子集
print("Splitting training data into train/val split (random_state=42, 80/20)...")
train_idx, val_idx = train_test_split(
    range(len(train_df)), test_size=0.2, random_state=42
)

# XGBoost 特征筛选——仅在训练子集上 fit
print("Starting feature selection on training split...")
X_train_split = train_df.drop(['label', 'original_id', 'sequence'], axis=1).values
y_train_split = train_df['label'].values

model = xgb.XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=0,
    use_label_encoder=False,
    eval_metric="logloss"
)

model.fit(X_train_split[train_idx], y_train_split[train_idx])
importance = model.feature_importances_

# 筛选所有重要性>0的特征
non_zero_mask = importance > 0
non_zero_idx = np.where(non_zero_mask)[0]
non_zero_importance = importance[non_zero_idx]
sorted_idx = np.argsort(non_zero_importance)[::-1]
top_idx = non_zero_idx[sorted_idx]
top_importance = non_zero_importance[sorted_idx]

feature_names = train_df.drop(['label', 'original_id', 'sequence'], axis=1).columns.tolist()
selected_feature_names = [feature_names[i] for i in top_idx]
np.save(os.path.join(FEATURE_DIR, "hand_feature_idx.npy"), top_idx)
with open(os.path.join(FEATURE_DIR, "hand_feature_names.txt"), "w") as f:
    for name, imp in zip(selected_feature_names, top_importance):
        f.write(f"{name}\t{imp:.4f}\n")

print(f"Selected importance > 0: {len(top_idx)} features, saved index and names.")

# 对训练子集、Test1、Test2 应用筛选
def apply_selection(df, idx):
    X = df.drop(['label', 'original_id', 'sequence'], axis=1).values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X[:, idx]


X_train_sel = apply_selection(train_df, top_idx)
X_test1_sel = apply_selection(test1_df, top_idx)
X_test2_sel = apply_selection(test2_df, top_idx)

# StandardScaler——仅在训练子集上 fit，再 transform 全部
print("Fitting StandardScaler on training split only...")
scaler = StandardScaler()
scaler.fit(X_train_sel[train_idx])   # 仅 fit，不转换
X_train_sel = scaler.transform(X_train_sel)   # 再 transform 全部训练集
X_test1_sel = scaler.transform(X_test1_sel)   # 测试集仅 transform
X_test2_sel = scaler.transform(X_test2_sel)

joblib.dump(scaler, os.path.join(FEATURE_DIR, "hand_scaler.pkl"))

# 保存筛选和标准化后的特征和标签
np.save(os.path.join(FEATURE_DIR, "train_hand_selected.npy"), X_train_sel)
np.save(os.path.join(FEATURE_DIR, "train_labels.npy"), train_df['label'].values)
np.save(os.path.join(FEATURE_DIR, "test1_hand_selected.npy"), X_test1_sel)
np.save(os.path.join(FEATURE_DIR, "test1_labels.npy"), test1_df['label'].values)
np.save(os.path.join(FEATURE_DIR, "test2_hand_selected.npy"), X_test2_sel)
np.save(os.path.join(FEATURE_DIR, "test2_labels.npy"), test2_df['label'].values)

print("All done. Handcrafted features extracted and selected.")