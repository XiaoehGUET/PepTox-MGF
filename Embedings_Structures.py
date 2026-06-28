import os
import pickle
import torch
from Bio import SeqIO
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, EsmForProteinFolding


class Config:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir = "./features/graph_features"
    esm2_path = "./esm2_t33_650M_UR50D"
    esmfold_path = "./models--facebook--esmfold_v1"
    train_fasta = "/Datasets/train_data.fasta"
    test1_fasta = "/Datasets/test1.fasta"
    test2_fasta = "/Datasets/test2.fasta"

    force_reprocess = True


cfg = Config()
os.makedirs(cfg.save_dir, exist_ok=True)


def load_models():
    print("Loading ESM2 ...")
    tokenizer_esm2 = AutoTokenizer.from_pretrained(cfg.esm2_path)
    esm2_model = AutoModel.from_pretrained(cfg.esm2_path).to(cfg.device).eval()

    print("Loading ESMFold ...")
    fold_model = EsmForProteinFolding.from_pretrained(cfg.esmfold_path)
    fold_model = fold_model.to(cfg.device).eval()

    # 加载 ESMFold 自带的 tokenizer（与 ESM2 的 tokenizer 分开，避免词汇表冲突）
    tokenizer_fold = AutoTokenizer.from_pretrained(cfg.esmfold_path)
    return esm2_model, tokenizer_esm2, tokenizer_fold, fold_model


esm2_model, tokenizer, tokenizer_fold, fold_model = load_models()


def extract_esm2_embedding(seq: str):
    """
    提取完整序列的 ESM2 嵌入。
    返回形状 (L, 1280) 的 numpy 数组。
    """
    inputs = tokenizer(
        seq,
        return_tensors="pt",
        truncation=False,
        padding=False,
    )
    inputs = {k: v.to(cfg.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = esm2_model(**inputs, output_hidden_states=True)
    # last_hidden_state: (1, 1+L+1, 1280)
    reps = outputs.last_hidden_state[0]   # (L+2, 1280)
    reps = reps[1:-1, :]                 # (L, 1280)  去掉 <cls> 和 <eos>
    return reps.cpu().numpy()


def get_unique_id(seq: str, idx: int) -> str:
    prefix = seq[:10] if len(seq) >= 10 else seq
    return f"{prefix}_{idx}_{len(seq)}"


def predict_structure_esmfold(seq: str):
    valid_aas = set("ACDEFGHIKLMNPQRSTVWY")
    seq_clean = "".join([aa if aa.upper() in valid_aas else "X" for aa in seq]).upper()

    inputs = tokenizer_fold(
        seq_clean,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=False,
        padding=False,
    )
    inputs = {k: v.to(cfg.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = fold_model(**inputs)

    # ========== 处理 positions ==========
    positions = outputs.positions
    # transformers 版返回所有 recycle 结果: [num_recycles, batch, L, 14, 3]
    # 取最后一次 recycle 的结果
    if positions.dim() == 5:
        positions = positions[-1]  # [1, L, 14, 3]

    # 去掉 batch 维度，取 CA 原子（atom14 中索引 1）
    ca = positions.squeeze(0)[:, 1, :]  # [L, 3]

    # ========== 处理 plddt ==========
    plddt = outputs.plddt

    # plddt 形状 [1, L, 37]，其中 37 是 atom37 的原子槽位数
    # CA 在 atom37 中的索引是 1
    if plddt.dim() == 3:
        plddt = plddt[0, :, 1]  # [L,]
    else:
        plddt = plddt.squeeze(0)  # [L,]

    return ca.cpu().numpy(), plddt.cpu().numpy()


def process_fasta(fasta_path: str, save_name: str):
    save_file = os.path.join(cfg.save_dir, f"{save_name}_data.pkl")
    if os.path.exists(save_file) and not cfg.force_reprocess:
        print(f"{save_file} 已存在，跳过。设置 force_reprocess=True 重新生成。")
        return

    sequences, labels = [], []
    for record in SeqIO.parse(fasta_path, "fasta"):
        seq = str(record.seq)
        # 注意：因为所有序列长度都 ≤ 50，所以这里也不做任何截断，
        # 直接使用完整序列。如果后续需要处理超长序列，请自行添加截断逻辑。
        label = int(record.id.split("|")[-1])
        sequences.append(seq)
        labels.append(label)

    print(f"处理 {save_name}：共 {len(sequences)} 条序列")
    data_list = []
    for idx, (seq, label) in enumerate(tqdm(zip(sequences, labels), total=len(sequences))):
        uid = get_unique_id(seq, idx)
        emb = extract_esm2_embedding(seq)
        ca, plddt = predict_structure_esmfold(seq)

        # print(emb.shape, ca.shape, plddt.shape)

        # 严格检查：嵌入长度、结构长度、plddt 长度必须与序列长度完全一致
        if emb.shape[0] != len(seq) or ca.shape[0] != len(seq) or plddt.shape[0] != len(seq):
            raise RuntimeError(
                f"长度不一致！ID: {uid}\n"
                f"序列长度: {len(seq)}\n"
                f"emb 长度: {emb.shape[0]}\n"
                f"ca 长度: {ca.shape[0]}\n"
                f"plddt 长度: {plddt.shape[0]}"
            )

        data_list.append({
            "unique_id": uid,
            "sequence": seq,
            "label": label,
            "esm2_embedding": emb,      # (L, 1280)
            "ca_coords": ca,            # (L, 3)
            "plddt": plddt              # (L,)
        })

    with open(save_file, "wb") as f:
        pickle.dump(data_list, f)
    print(f"保存至 {save_file}")


if __name__ == "__main__":
    process_fasta(cfg.test2_fasta, "test2")
    process_fasta(cfg.test1_fasta, "test1")
    process_fasta(cfg.train_fasta, "train")

    print("全部完成！")