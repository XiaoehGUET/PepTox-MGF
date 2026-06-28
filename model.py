import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GENConv, global_mean_pool, global_max_pool
from torch_geometric.utils import scatter

class EGNNLayer(nn.Module):
    """
    等变图神经网络层。
    坐标更新：coord_diff * scalar_weight（保证等变性）
    节点更新：聚合边消息 + MLP + 残差
    """
    def __init__(self, hidden_dim, edge_dim=1, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim

        # 边消息网络：输入 = h_i || h_j || edge_attr || ||x_i-x_j||^2
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim + 1, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU()
        )

        # 坐标更新权重（标量，保证等变）
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, bias=False)
        )

        # 节点更新
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 可学习残差缩放
        self.alpha_coord = nn.Parameter(torch.ones(1))
        self.alpha_node = nn.Parameter(torch.ones(1))

    def forward(self, x, pos, edge_index, edge_attr):
        row, col = edge_index

        # 相对坐标与平方距离（旋转/平移不变标量）
        coord_diff = pos[row] - pos[col]                          # (E, 3)
        radial = torch.sum(coord_diff ** 2, dim=1, keepdim=True)  # (E, 1)

        # 边消息
        edge_input = torch.cat([x[row], x[col], edge_attr, radial], dim=-1)
        edge_msg = self.edge_mlp(edge_input)                      # (E, hidden_dim)

        # 坐标更新（等变：向量 * 标量）
        coord_weight = self.coord_mlp(edge_msg)                   # (E, 1)
        coord_trans = coord_diff * coord_weight                   # (E, 3)
        pos_new = pos + self.alpha_coord * scatter(
            coord_trans, row, dim=0, dim_size=x.size(0), reduce='mean'
        )

        # 节点更新
        agg = scatter(edge_msg, row, dim=0, dim_size=x.size(0), reduce='mean')  # (N, hidden_dim)
        node_input = torch.cat([x, agg], dim=-1)
        x_new = x + self.alpha_node * self.node_mlp(node_input)

        return x_new, pos_new

class HybridEquivariantEncoder(nn.Module):
    """
    混合等变-不变编码器：
    - 等变阶段：多层 EGNN
    - 不变阶段：多层 GENConv（带边特征，残差+BN）
    """
    def __init__(self, input_dim=1288, hidden_dim=512, output_dim=256,
                 num_equiv_layers=2, num_inv_layers=2, edge_dim=16,
                 hand_dim=256, dropout=0.3):
        super().__init__()

        # 输入投影
        self.node_proj = nn.Linear(input_dim, hidden_dim)

        # 等变层
        self.equiv_layers = nn.ModuleList()
        for _ in range(num_equiv_layers):
            self.equiv_layers.append(EGNNLayer(hidden_dim, edge_dim=edge_dim, dropout=dropout))


        # 不变层：GENConv
        self.inv_convs = nn.ModuleList()
        self.inv_bns = nn.ModuleList()
        for i in range(num_inv_layers):
            self.inv_convs.append(
                GENConv(hidden_dim + 4 if i == 0 else hidden_dim,
                        hidden_dim, edge_dim=edge_dim, aggr='softmax', t=1.0, learn_t=False)
            )
            self.inv_bns.append(nn.BatchNorm1d(hidden_dim))

        # 不变层残差缩放参数
        self.residual_alphas = nn.ParameterList([
            nn.Parameter(torch.ones(1)) for _ in range(num_inv_layers)
        ])

    def forward(self, x, pos, edge_index, edge_attr, batch):
        # 节点投影
        x = self.node_proj(x)

        # ========== 等变阶段 ==========
        for layer in self.equiv_layers:
            x, pos = layer(x, pos, edge_index, edge_attr)

        # ========== 几何桥：坐标 → 几何节点特征 ==========
        # 计算每个节点的局部几何描述符（基于最终坐标）
        with torch.no_grad():  # 几何特征无需梯度，作为条件输入
            # 最近邻距离统计（局部密度）
            row, col = edge_index
            edge_dist = torch.sqrt(torch.sum((pos[row] - pos[col]) ** 2, dim=1) + 1e-8)  # (E,)

            # 平均距离、最大距离、距离方差（按节点聚合）
            mean_dist = scatter(edge_dist, row, dim=0, dim_size=x.size(0), reduce='mean')
            max_dist = scatter(edge_dist, row, dim=0, dim_size=x.size(0), reduce='max')
            min_dist = scatter(edge_dist, row, dim=0, dim_size=x.size(0), reduce='min')
            # 协调数（邻居数量）
            degree = torch.bincount(row, minlength=x.size(0)).float()

            geo_feat = torch.stack([mean_dist, max_dist, min_dist, degree], dim=1)  # (N, 4)
            # 归一化
            geo_feat = (geo_feat - geo_feat.mean(dim=0, keepdim=True)) / (geo_feat.std(dim=0, keepdim=True) + 1e-8)

        # 拼接到节点特征
        x = torch.cat([x, geo_feat], dim=-1)  # (N, hidden_dim+4)


        # ========== 不变阶段 ==========
        for i, conv in enumerate(self.inv_convs):
            x_res = x
            x = conv(x, edge_index, edge_attr=edge_attr)
            x = self.inv_bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=0.2, training=self.training)
            if x_res.shape == x.shape:
                x = x + self.residual_alphas[i] * x_res


        x_avg = global_mean_pool(x, batch)
        x_max = global_max_pool(x, batch)

        x_graph = torch.cat([x_avg, x_max], dim=-1)  # (B, 2*hidden_dim)
        return x_graph

class DuoToxNet(nn.Module):
    """
    双分支：混合等变-不变图编码 + 手工特征
    """
    def __init__(self, gin_input_dim=1288, gin_output_dim=256,
                 hand_input_dim=300, hand_output_dim=300,
                 num_classes=2, edge_dim=16, dropout=0.2, fusion_type='gate'):
        super().__init__()

        # 图编码分支（混合等变-不变）
        self.gin_encoder = HybridEquivariantEncoder(
            input_dim=gin_input_dim,
            hidden_dim=512,
            output_dim=gin_output_dim,
            num_equiv_layers=2,
            num_inv_layers=2,
            edge_dim=edge_dim,
            hand_dim=hand_input_dim,
            dropout=dropout
        )


        self.fusion_type = fusion_type

        # 投影层（用于 add 和 gate）
        self.proj_graph = nn.Linear(gin_output_dim * 4, hand_output_dim)  # 投影到手工特征维度
        if fusion_type == 'gate':
            self.gate = nn.Sequential(
                nn.Linear(hand_output_dim * 2, hand_output_dim),
                nn.Sigmoid()
            )
            self.classifier = nn.Sequential(
                nn.Linear(hand_output_dim, 128),
                nn.LayerNorm(128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, 64),
                nn.LayerNorm(64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, num_classes)
            )

        elif fusion_type == 'add':
            self.classifier = nn.Sequential(
                nn.Linear(hand_output_dim, 64),
                nn.LayerNorm(64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, num_classes)
            )
        else:  # concat
            self.classifier = nn.Sequential(
                nn.Linear(gin_output_dim * 4 + hand_output_dim, 256),
                nn.LayerNorm(256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, 64),
                nn.LayerNorm(64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, num_classes)
            )

    def forward(self, data):
        # 手工特征分支
        batch_size = data.y.size(0)
        x_hand = data.hand_feat.view(batch_size, -1)  # (batch_size, hand_dim)

        # 图分支：需要 data.pos（Cα 坐标）
        x_graph = self.gin_encoder(
            data.x, data.pos, data.edge_index,
            data.edge_attr, data.batch
        )

        if self.fusion_type == 'concat':
            fused = torch.cat([x_graph, x_hand], dim=-1)
        elif self.fusion_type == 'add':
            x_graph_proj = self.proj_graph(x_graph)
            fused = x_graph_proj + x_hand
        elif self.fusion_type == 'gate':
            x_graph_proj = self.proj_graph(x_graph)
            gate_weight = self.gate(torch.cat([x_graph_proj, x_hand], dim=-1))
            fused = gate_weight * x_graph_proj + (1 - gate_weight) * x_hand


        return self.classifier(fused)


