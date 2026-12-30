import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

# 添加 EmbeddingDelta 类
class EmbeddingDelta(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        # 为WanTextEncoder创建与text_embedding尺寸匹配的delta参数
        self.tokenwise_delta = nn.Parameter(torch.zeros(dim), requires_grad=True)
        # 初始化权重
        nn.init.normal_(self.tokenwise_delta, std=0.01)
        print('tokenwise_delta',self.tokenwise_delta)
        
    def apply(self, embeddings: torch.Tensor, token_mask: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        """
        应用delta到嵌入向量上
        
        Args:
            embeddings: [B, L, D] 形状的嵌入向量
            token_mask: [B, L] 形状的掩码，1表示应用delta，0表示不应用
            alpha: delta应用的缩放因子
            
        Returns:
            应用delta后的嵌入向量
        """
        dtype = embeddings.dtype
        # 确保掩码形状正确并添加维度用于广播
        if token_mask.ndim == 2:
            token_mask = token_mask.unsqueeze(-1) # [1,512,1]
            
        # 应用delta到选定的token
        #print('embeddings',embeddings.shape,alpha,token_mask.shape,self.tokenwise_delta.unsqueeze(0).unsqueeze(0).shape)
        #embeddings torch.Size([1, 512, 4096]) 1.0 torch.Size([1, 512, 1]) torch.Size([1, 1, 4096])
        delta_applied = embeddings + alpha * token_mask * self.tokenwise_delta.unsqueeze(0).unsqueeze(0).to(embeddings.dtype)
        return delta_applied.to(dtype)
    

# 创建一个包装器类来扩展WanTextEncoder的功能
class WanTextEncoderWithDelta:
    def __init__(self, text_encoder, embedding_delta):
        self.text_encoder = text_encoder
        self.embedding_delta = embedding_delta
        # 复制原始text_encoder的属性和方法
        self.__dict__.update(text_encoder.__dict__)
    
    def forward(self, ids, mask=None, token_delta_mask=None, delta_alpha=1.0):
        # 先获取原始embedding
        x = self.text_encoder.token_embedding(ids)
        x = self.text_encoder.dropout(x)
        
        # 应用embedding delta
        if self.embedding_delta is not None and token_delta_mask is not None:
            x = self.embedding_delta.apply(x, token_delta_mask, delta_alpha)
        
        # 继续原始的前向传播
        e = self.text_encoder.pos_embedding(x.size(1), x.size(1)) if self.text_encoder.shared_pos else None
        for block in self.text_encoder.blocks:
            x = block(x, mask, pos_bias=e)
        x = self.text_encoder.norm(x)
        x = self.text_encoder.dropout(x)
        return x
    

# 创建PromptCombinationDataset类
class PromptCombinationDataset(torch.utils.data.Dataset):
    def __init__(self, prompts: List[Dict[str, str]], prefixes: List[str]):
        super().__init__()
        self.prompts = prompts
        self.prefixes = prefixes
        
        # 生成所有组合
        self.combinations = []
        for prompt in prompts:
            for prefix in prefixes:
                combined = {k: (f'{prefix} {v}' if 'prompt' in k else v) 
                           for k, v in prompt.items()}
                self.combinations.append(combined)
    
    def __len__(self) -> int:
        return len(self.combinations)
    
    def __getitem__(self, index) -> Dict[str, str]:
        return self.combinations[index]
