#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Transformer Inspector - 可视化 Transformer 模型内部状态
适合初学者理解模型如何工作
"""

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from typing import List, Dict, Optional


class TransformerInspector:
    """Transformer 模型检查器"""
    
    def __init__(self, model_name: str):
        """
        初始化检查器
        
        Args:
            model_name: HuggingFace 模型名称，如 "hfl/chinese-roberta-wwm-ext"
        """
        print(f"加载模型：{model_name} ...")
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()  # 设置为评估模式
        print(f"✓ 模型加载完成\n")
    
    def inspect(self, text: str, verbose: bool = True) -> Dict:
        """
        检查模型对文本的处理
        
        Args:
            text: 输入文本
            verbose: 是否打印详细信息
            
        Returns:
            包含所有输出的字典
        """
        # 分词
        inputs = self.tokenizer(text, return_tensors="pt")
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        
        # 前向传播，开启所有输出
        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                output_attentions=True
            )
        
        result = {
            'text': text,
            'tokens': tokens,
            'input_ids': inputs['input_ids'][0],
            'last_hidden_state': outputs.last_hidden_state,
            'hidden_states': outputs.hidden_states,
            'attentions': outputs.attentions,
            'num_layers': len(outputs.hidden_states) - 1,  # 减 1 是因为包含 embedding 层
            'hidden_size': outputs.last_hidden_state.shape[-1],
            'num_heads': outputs.attentions[0].shape[1],
        }
        
        if verbose:
            self._print_summary(result)
        
        return result
    
    def _print_summary(self, result: Dict):
        """打印模型输出摘要"""
        print("=" * 70)
        print(f"输入文本：{result['text']}")
        print(f"分词结果：{result['tokens']}")
        print("=" * 70)
        print(f"模型层数：{result['num_layers']}")
        print(f"隐藏层维度：{result['hidden_size']}")
        print(f"注意力头数：{result['num_heads']}")
        print(f"序列长度：{len(result['tokens'])}")
        print("=" * 70)
    
    def visualize_attention(self, result: Dict, layer: int = 0, head: int = 0):
        """
        可视化指定层和头的注意力权重
        
        Args:
            result: inspect() 返回的结果
            layer: 层索引 (0 到 num_layers-1)
            head: 注意力头索引 (0 到 num_heads-1)
        """
        tokens = result['tokens']
        attn = result['attentions'][layer][0, head, :, :].numpy()
        
        print(f"\n{'='*70}")
        print(f"注意力权重可视化 - 第{layer}层，第{head}头")
        print(f"{'='*70}")
        
        # 打印列标题
        print(f"{'':>10}", end="")
        for t in tokens:
            # 截断过长的 token
            t_display = t[:8] if len(t) > 8 else t
            print(f"{t_display:>10}", end="")
        print()
        
        # 打印每一行
        for i, t1 in enumerate(tokens):
            t1_display = t1[:8] if len(t1) > 8 else t1
            print(f"{t1_display:>10}", end="")
            for j in range(len(tokens)):
                val = attn[i, j]
                # 用不同符号表示强度
                if val > 0.5:
                    print(f" {val:>6.3f}█", end="")
                elif val > 0.1:
                    print(f" {val:>6.3f}▓", end="")
                elif val > 0.05:
                    print(f" {val:>6.3f}░", end="")
                else:
                    print(f" {val:>6.3f} ", end="")
            print()
        
        print(f"\n图例：█ >0.5  ▓ >0.1  ░ >0.05  空格 <0.05")
    
    def print_attention_focus(self, result: Dict, layer: int = 0, token_idx: int = 0, top_k: int = 3):
        """
        打印某个 token 最关注的其他 token
        
        Args:
            result: inspect() 返回的结果
            layer: 层索引
            token_idx: 关注的 token 索引
            top_k: 显示前 k 个最关注的 token
        """
        tokens = result['tokens']
        # 平均所有注意力头的权重
        attn = result['attentions'][layer][0, :, token_idx, :].mean(dim=0).numpy()
        
        # 获取 top-k
        top_indices = np.argsort(attn)[::-1][:top_k]
        
        print(f"\n{'='*70}")
        print(f"Token '{tokens[token_idx]}' 最关注的其他 token (第{layer}层，所有头平均)")
        print(f"{'='*70}")
        for idx in top_indices:
            if idx != token_idx:  # 排除自己
                print(f"  {tokens[idx]:>15} : {attn[idx]:.4f}")
    
    def compare_layers(self, result: Dict, token_idx: int = 0):
        """
        比较不同层对同一个 token 的注意力模式
        
        Args:
            result: inspect() 返回的结果
            token_idx: 关注的 token 索引
        """
        tokens = result['tokens']
        print(f"\n{'='*70}")
        print(f"Token '{tokens[token_idx]}' 在不同层的注意力模式对比")
        print(f"{'='*70}")
        print(f"{'层数':>6} {'最关注的 Token':>20} {'注意力值':>12}")
        print(f"{'-'*70}")
        
        for layer in range(result['num_layers']):
            attn = result['attentions'][layer][0, :, token_idx, :].mean(dim=0).numpy()
            top_idx = np.argmax(attn)
            print(f"{layer:>6} {tokens[top_idx]:>20} {attn[top_idx]:>12.4f}")
    
    def hidden_state_stats(self, result: Dict):
        """
        打印隐藏层的统计信息
        
        Args:
            result: inspect() 返回的结果
        """
        print(f"\n{'='*70}")
        print("各隐藏层统计信息 (均值/标准差)")
        print(f"{'='*70}")
        print(f"{'层数':>6} {'均值':>12} {'标准差':>12} {'最大值':>12} {'最小值':>12}")
        print(f"{'-'*70}")
        
        for i, hidden in enumerate(result['hidden_states']):
            h = hidden[0].numpy()  # 取第一个样本
            mean = h.mean()
            std = h.std()
            max_val = h.max()
            min_val = h.min()
            layer_name = "Embedding" if i == 0 else f"Layer {i-1}"
            print(f"{layer_name:>12} {mean:>12.6f} {std:>12.6f} {max_val:>12.6f} {min_val:>12.6f}")
    
    def get_token_embedding(self, result: Dict, token_idx: int = 0) -> np.ndarray:
        """
        获取某个 token 的嵌入向量
        
        Args:
            result: inspect() 返回的结果
            token_idx: token 索引
            
        Returns:
            嵌入向量
        """
        # 第一层隐藏状态就是 embedding
        embedding = result['hidden_states'][0][0, token_idx, :].numpy()
        return embedding
    
    def similarity_matrix(self, result: Dict, layer: int = -1):
        """
        计算 token 之间的相似度矩阵（余弦相似度）
        
        Args:
            result: inspect() 返回的结果
            layer: 使用哪层的隐藏状态 (-1 表示最后一层)
        """
        tokens = result['tokens']
        hidden = result['hidden_states'][layer][0].numpy()  # [seq_len, hidden_size]
        
        # 归一化
        norms = np.linalg.norm(hidden, axis=1, keepdims=True)
        hidden_norm = hidden / (norms + 1e-8)
        
        # 计算余弦相似度
        similarity = np.dot(hidden_norm, hidden_norm.T)
        
        print(f"\n{'='*70}")
        print(f"Token 相似度矩阵 (第{layer if layer >= 0 else '最后'}层，余弦相似度)")
        print(f"{'='*70}")
        
        # 打印矩阵
        print(f"{'':>10}", end="")
        for t in tokens:
            t_display = t[:6] if len(t) > 6 else t
            print(f"{t_display:>8}", end="")
        print()
        
        for i, t1 in enumerate(tokens):
            t1_display = t1[:6] if len(t1) > 6 else t1
            print(f"{t1_display:>10}", end="")
            for j in range(len(tokens)):
                sim = similarity[i, j]
                if sim > 0.9:
                    print(f" {sim:>6.3f}█", end="")
                elif sim > 0.7:
                    print(f" {sim:>6.3f}▓", end="")
                elif sim > 0.5:
                    print(f" {sim:>6.3f}░", end="")
                else:
                    print(f" {sim:>6.3f} ", end="")
            print()
        
        print(f"\n图例：█ >0.9  ▓ >0.7  ░ >0.5  空格 <0.5")


def demo():
    """演示示例"""
    print("\n" + "="*70)
    print("Transformer Inspector 演示")
    print("="*70 + "\n")
    
    # 使用中文 RoBERTa 模型
    model_name = "hfl/chinese-roberta-wwm-ext"
    inspector = TransformerInspector(model_name)
    
    # 示例 1：基础检查
    print("\n【示例 1】基础检查")
    print("-"*70)
    result = inspector.inspect("今天天气不错")
    
    # 示例 2：注意力可视化
    print("\n【示例 2】注意力可视化")
    print("-"*70)
    inspector.visualize_attention(result, layer=0, head=0)
    
    # 示例 3：查看某个 token 关注什么
    print("\n【示例 3】查看 [CLS] token 关注什么")
    print("-"*70)
    inspector.print_attention_focus(result, layer=0, token_idx=0, top_k=5)
    
    # 示例 4：比较不同层
    print("\n【示例 4】比较不同层的注意力模式")
    print("-"*70)
    inspector.compare_layers(result, token_idx=0)
    
    # 示例 5：隐藏层统计
    print("\n【示例 5】隐藏层统计信息")
    print("-"*70)
    inspector.hidden_state_stats(result)
    
    # 示例 6：相似度矩阵
    print("\n【示例 6】Token 相似度矩阵")
    print("-"*70)
    inspector.similarity_matrix(result, layer=-1)
    
    # 示例 7：对比不同句子
    print("\n" + "="*70)
    print("【示例 7】对比不同句子的注意力模式")
    print("="*70)
    
    sentences = [
        "我喜欢吃苹果",
        "我不喜欢吃苹果",
        "昨天买的那个苹果很好吃"
    ]
    
    for sent in sentences:
        print(f"\n句子：{sent}")
        r = inspector.inspect(sent, verbose=False)
        # 查看"苹果"这个 token 的注意力
        apple_idx = r['tokens'].index('苹果') if '苹果' in r['tokens'] else 1
        inspector.print_attention_focus(r, layer=5, token_idx=apple_idx, top_k=3)
    
    print("\n" + "="*70)
    print("演示完成！")
    print("="*70 + "\n")


if __name__ == "__main__":
    demo()
