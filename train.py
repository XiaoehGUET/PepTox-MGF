import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             roc_auc_score, recall_score, matthews_corrcoef)
from torch_geometric.loader import DataLoader
import numpy as np
from model import DuoToxNet  # 模型定义

import time

# ====================== Focal Loss ======================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        if self.alpha is not None:
            if isinstance(self.alpha, (list, tuple)):
                alpha = torch.tensor(self.alpha, device=inputs.device)
            elif isinstance(self.alpha, torch.Tensor):
                alpha = self.alpha.to(inputs.device)
            else:
                alpha = self.alpha
            alpha_t = alpha[targets]
            focal_loss = alpha_t * focal_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# ====================== 评估函数 ======================
def compute_metrics(y_true, y_pred, y_prob):
    """返回指标字典"""
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    sn = recall_score(y_true, y_pred, pos_label=1)
    sp = recall_score(y_true, y_pred, pos_label=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    return {'acc': acc, 'bacc': bacc, 'auc': auc, 'sensitivity': sn, 'specificity': sp, 'mcc': mcc}


def evaluate(loader, model, device):
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)  # (batch, 2)
            prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            pred = logits.argmax(dim=1).cpu().numpy()
            y_true.extend(batch.y.cpu().numpy())
            y_pred.extend(pred)
            y_prob.extend(prob)
    return compute_metrics(y_true, y_pred, y_prob)


def print_metrics(metrics, name=""):
    print(f"=== {name} ===")
    print(f"ACC: {metrics['acc']:.4f}  BACC: {metrics['bacc']:.4f}  AUC: {metrics['auc']:.4f}  "
          f"SN: {metrics['sensitivity']:.4f}  SP: {metrics['specificity']:.4f}  MCC: {metrics['mcc']:.4f}")


# ====================== 主程序 ======================
if __name__ == "__main__":
    # ---------- 1. 加载数据 ----------
    train_graphs = torch.load("./graph_data/train_graphs.pt", weights_only=False)
    test1_graphs = torch.load("./graph_data/test1_graphs.pt", weights_only=False)
    test2_graphs = torch.load("./graph_data/test2_graphs.pt", weights_only=False)

    train_hand = np.load("./features/handcrafted_features/train_hand_selected.npy")
    test1_hand = np.load("./features/handcrafted_features/test1_hand_selected.npy")
    test2_hand = np.load("./features/handcrafted_features/test2_hand_selected.npy")

    for i, data in enumerate(train_graphs):
        data.hand_feat = torch.tensor(train_hand[i], dtype=torch.float32)
    for i, data in enumerate(test1_graphs):
        data.hand_feat = torch.tensor(test1_hand[i], dtype=torch.float32)
    for i, data in enumerate(test2_graphs):
        data.hand_feat = torch.tensor(test2_hand[i], dtype=torch.float32)

    # ---------- 2. 划分验证集 ----------
    train_idx, val_idx = train_test_split(
        range(len(train_graphs)),
        test_size=0.2,
        random_state=42,
        stratify=[g.y.item() for g in train_graphs]
    )
    train_data = [train_graphs[i] for i in train_idx]
    val_data = [train_graphs[i] for i in val_idx]
    batch_size = 32

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test1_loader = DataLoader(test1_graphs, batch_size=batch_size)
    test2_loader = DataLoader(test2_graphs, batch_size=batch_size)

    # ---------- 3. 模型、优化器、损失 ----------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DuoToxNet(gin_input_dim=1288, gin_output_dim=256,
                      hand_input_dim=300, hand_output_dim=300).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-5)

    focal_loss = FocalLoss(alpha=[0.3, 0.7], gamma=2.0, reduction='mean')
    criterion = focal_loss # nn.CrossEntropyLoss()

    # ---------- 4. 训练循环 ----------
    best_val_acc = 0
    patience = 30
    counter = 0
    best_epoch = 0
    best_epoch_ls = []

    for epoch in range(200):
        start_time = time.time()
        model.train()
        total_loss = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch)
            loss = criterion(logits, batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)

        # 验证
        val_metrics = evaluate(val_loader, model, device)
        test1_metrics = evaluate(test1_loader, model, device)
        test2_metrics = evaluate(test2_loader, model, device)

        print(f"Epoch {epoch:3d} | Train Loss: {avg_loss:.4f} | Val BACC: {val_metrics['bacc']:.4f} | "
              f"Val AUC: {val_metrics['auc']:.4f} | Val MCC: {val_metrics['mcc']:.4f} || "
              f"Test1 ACC: {test1_metrics['acc']:.4f} | Test1 BACC: {test1_metrics['bacc']:.4f} | Test1 AUC: {test1_metrics['auc']:.4f} | "
              f"Test1 SN: {test1_metrics['sensitivity']:.4f} | Test1 SP: {test1_metrics['specificity']:.4f} | Test1 MCC: {test1_metrics['mcc']:.4f} || "
              f"Test2 ACC: {test2_metrics['acc']:.4f} | Test2 BACC: {test2_metrics['bacc']:.4f} | Test2 AUC: {test2_metrics['auc']:.4f} | "
              f"Test2 SN: {test2_metrics['sensitivity']:.4f} | Test2 SP: {test2_metrics['specificity']:.4f} | Test2 MCC: {test2_metrics['mcc']:.4f} | "
              f"time={time.time()-start_time:.2f}s")

        with open('print_log.txt', 'a') as f:
            f.write(f"Epoch {epoch:3d} | "
                    f"Test1 ACC: {test1_metrics['acc']:.8f} | Test1 BACC: {test1_metrics['bacc']:.8f} | Test1 AUC: {test1_metrics['auc']:.8f} | "
                    f"Test1 SN: {test1_metrics['sensitivity']:.8f} | Test1 SP: {test1_metrics['specificity']:.8f} | Test1 MCC: {test1_metrics['mcc']:.8f} || "
                    f"Test2 ACC: {test2_metrics['acc']:.8f} | Test2 BACC: {test2_metrics['bacc']:.8f} | Test2 AUC: {test2_metrics['auc']:.8f} | "
                    f"Test2 SN: {test2_metrics['sensitivity']:.8f} | Test2 SP: {test2_metrics['specificity']:.8f} | Test2 MCC: {test2_metrics['mcc']:.8f}")
            f.write('\n')

        # 早停
        val_met = val_metrics['mcc']
        if val_met > best_val_acc:
            best_val_acc = val_met
            torch.save(model.state_dict(), "final_best_model.pt")
            best_epoch = epoch
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print("Early stopping triggered.")
                if best_epoch not in best_epoch_ls:
                    best_epoch_ls.append(best_epoch)
                # counter = 0
                break

    # ---------- 5. 最终测试 ----------
    model.load_state_dict(torch.load("final_best_model.pt"))
    test1_metrics = evaluate(test1_loader, model, device)
    test2_metrics = evaluate(test2_loader, model, device)
    print('All Best Epoch:', best_epoch_ls)
    print(f'Final Best Epoch: {best_epoch}')
    print_metrics(test1_metrics, "Test1")
    print_metrics(test2_metrics, "Test2")


