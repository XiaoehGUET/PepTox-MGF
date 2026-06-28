import os
import pickle
import torch
import numpy as np
from tqdm import tqdm
from torch_geometric.data import Data



# ======================== 配置 ========================
class Config:
    feature_dir = "./features/graph_features"  # 存放 pkl 文件的目录
    processed_dir = "./graph_data"  # 保存图数据的目录


    distance_threshold = 8.0  # Å，边构建阈值
    rbf_centers = 16  # RBF 编码的中心数
    device = "cuda"  # 特征处理用 cpu 即可


cfg = Config()
os.makedirs(cfg.processed_dir, exist_ok=True)


# ======================== RBF 编码函数 ========================
def rbf_kernel(distances, centers, sigma=1.0):
    """将距离转换为 RBF 编码
    distances: (E,) 或 (E,1)
    centers: (C,) 中心点
    返回 (E, C)
    """
    distances = distances.reshape(-1, 1)
    centers = centers.reshape(1, -1)
    return np.exp(-((distances - centers) ** 2) / (2 * sigma ** 2))

def get_sinusoidal_pos_enc(L, d_model=8):
    """返回 (L, d_model) 的位置编码"""
    position = torch.arange(L, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
    pe = torch.zeros(L, d_model)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe

# ======================== 构建单个图 ========================
def build_graph_from_sample(sample):
    """
    根据样本特征构建 PyG Data 对象。
    sample: 字典，必须包含 'esm2_embedding' (L,1280), 'ca_coords' (L,3), 'label'
            可选: 'sequence', 'unique_id'
    返回: Data 对象，若 L==0 或无任何边则返回 None
    """
    emb = sample['esm2_embedding']          # (L, 1280) numpy array
    coords = sample['ca_coords']            # (L, 3) numpy array
    L = emb.shape[0]
    if L == 0:
        return None

    # 1. 节点特征：ESM2 嵌入 + 正弦位置编码
    pos_enc = get_sinusoidal_pos_enc(L, d_model=8)  # 返回 (L, 8) numpy array
    node_feat = np.concatenate([emb, pos_enc], axis=1)  # (L, 1288)
    node_feat = torch.tensor(node_feat, dtype=torch.float)

    # 2. 构建边：基于 Cα 距离 < 阈值（无向图）
    edge_list = []
    dist_list = []
    for i in range(L):
        for j in range(i + 1, L):
            dist = np.linalg.norm(coords[i] - coords[j])
            if dist < cfg.distance_threshold:
                edge_list.append([i, j])
                edge_list.append([j, i])       # 双向边
                dist_list.append(dist)
                dist_list.append(dist)

    if len(edge_list) == 0:
        return None            # 没有边，放弃该样本

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()  # (2, E)
    edge_dist = np.array(dist_list)

    # 3. 边特征：RBF 编码
    centers = np.linspace(0, cfg.distance_threshold, cfg.rbf_centers)
    edge_attr = rbf_kernel(edge_dist, centers,
                           sigma=cfg.distance_threshold / cfg.rbf_centers)
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    # 4. 标签、坐标等
    y = torch.tensor([sample['label']], dtype=torch.long)
    pos = torch.tensor(coords, dtype=torch.float)  # (L, 3)

    data = Data(x=node_feat, edge_index=edge_index, edge_attr=edge_attr,
                y=y, pos=pos)
    data.num_nodes = L
    data.sequence = sample.get('sequence', '')
    data.unique_id = sample.get('unique_id', '')
    return data


# ======================== 批量处理 ========================
def process_split(split_name):
    """
    split_name: 'train', 'test1', 'test2'
    读取对应的 pkl，构建图，保存为 pt 文件列表
    """
    pkl_path = os.path.join(cfg.feature_dir, f"{split_name}_data.pkl")
    if not os.path.exists(pkl_path):
        print(f"警告：{pkl_path} 不存在，跳过")
        return []
    with open(pkl_path, 'rb') as f:
        samples = pickle.load(f)

    print(f"处理 {split_name}，共 {len(samples)} 条序列")
    data_list = []
    for idx, sample in enumerate(tqdm(samples)):
        data = build_graph_from_sample(sample)
        if data is not None:
            data_list.append(data)
    # 保存为单个 pt 文件（可以每个样本一个文件，但这里合并成一个列表保存）
    save_path = os.path.join(cfg.processed_dir, f"{split_name}_graphs.pt")
    torch.save(data_list, save_path)
    print(f"保存 {len(data_list)} 个图到 {save_path}")
    return data_list


# ======================== 主程序 ========================
if __name__ == "__main__":
    # 处理三个数据集
    process_split("train")
    process_split("test1")
    process_split("test2")

    print("所有图构建完成！")