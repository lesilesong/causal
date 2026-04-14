
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, original_layer, rank=4, alpha=1):
        super(LoRALinear, self).__init__()
        self.original_layer = original_layer  # 预训练好的 nn.Linear 层
        self.original_layer.weight.requires_grad = False  # 冻结原始权重
        
        in_features = original_layer.in_features
        out_features = original_layer.out_features
        
        # 定义低秩矩阵 A 和 B
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.scaling = alpha / rank
        
        # 初始化：A 用高斯分布，B 初始化为 0（保证初始状态 Delta W = 0）
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        # 原始输出 + LoRA 增量输出
        return self.original_layer(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling

# 在你的 CATE 模型中使用
# 1. 加载源域预训练模型
model = PretrainedCATEModel() 
model.load_state_dict(torch.load("source_domain_model.pth"))

# 2. 注入 LoRA (只给特定的层注入)
model.cate_head[0] = LoRALinear(model.cate_head[0], rank=8)

# 3. 训练时只优化 LoRA 参数
optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
