#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_model_inference.py - 加载预训练模型并进行推理

这是第一阶段第一个练习：理解如何加载和使用预训练模型

学习目标:
1. 使用 Hugging Face Transformers 加载预训练模型
2. 理解模型输入输出的格式
3. 进行简单的文本生成/分类推理

模型：DistilBERT-base-uncased
- 参数量：66M（BERT-base 的 40%）
- 速度：比 BERT 快 60%
- 性能：保留 BERT 97% 的性能
"""

from transformers import AutoModel, AutoTokenizer
import torch


def load_model_and_tokenizer(model_name: str = "distilbert-base-uncased"):
    """
    加载预训练模型和分词器
    
    Args:
        model_name: Hugging Face 模型名称
        
    Returns:
        tokenizer: 分词器
        model: 预训练模型
    """
    print(f"📥 正在加载模型：{model_name}")
    
    # 加载分词器 - 负责将文本转换为模型可理解的 token IDs
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # 加载模型 - 使用预训练权重
    model = AutoModel.from_pretrained(model_name)
    
    # 设置模型为评估模式（重要！训练时需要改为 train()）
    model.eval()
    
    print(f"✅ 模型加载完成")
    print(f"   - 模型类型：{model.config.model_type}")
    print(f"   - 隐藏层维度：{model.config.hidden_size}")
    print(f"   - 注意力头数：{model.config.num_attention_heads}")
    print(f"   - 编码器层数：{model.config.num_hidden_layers}")
    
    return tokenizer, model


def tokenize_text(tokenizer, text: str):
    """
    使用分词器处理文本
    
    Args:
        tokenizer: 分词器
        text: 输入文本
        
    Returns:
        encoding: 分词结果（包含 input_ids, attention_mask 等）
    """
    # 分词并转换为 tensor
    encoding = tokenizer.encode_plus(
        text,
        add_special_tokens=True,      # 添加 [CLS] 和 [SEP] 等特殊 token
        return_tensors="pt",          # 返回 PyTorch tensor
        padding=True,                 # 自动填充到最长序列
        truncation=True,              # 超过最大长度时截断
        max_length=512                # DistilBERT 最大支持 512 tokens
    )
    
    return encoding


def get_model_output(model, encoding):
    """
    获取模型输出
    
    Args:
        model: 预训练模型
        encoding: 分词结果
        
    Returns:
        outputs: 模型输出
    """
    # 禁用梯度计算（推理时不需要）
    with torch.no_grad():
        outputs = model(**encoding)
    
    return outputs


def main():
    """主函数 - 演示完整的推理流程"""
    
    print("=" * 60)
    print("🚀 DistilBERT 推理示例")
    print("=" * 60)
    
    # 1. 加载模型
    tokenizer, model = load_model_and_tokenizer()
    
    # 2. 准备输入文本
    texts = [
        "Hello, how are you?",
        "今天天气真好，适合出去散步。",
        "The quick brown fox jumps over the lazy dog."
    ]
    
    print("\n" + "=" * 60)
    print("📝 推理测试")
    print("=" * 60)
    
    for i, text in enumerate(texts, 1):
        print(f"\n【示例 {i}】")
        print(f"输入文本：{text}")
        
        # 3. 分词
        encoding = tokenize_text(tokenizer, text)
        
        # 打印分词信息
        input_ids = encoding['input_ids'][0]
        attention_mask = encoding['attention_mask'][0]
        
        print(f"Token 数量：{len(input_ids)}")
        print(f"Token IDs: {input_ids.tolist()}")
        
        # 将 token IDs 转换回文本（查看分词效果）
        tokens = tokenizer.convert_ids_to_tokens(input_ids)
        print(f"Tokens: {tokens}")
        
        # 4. 模型推理
        outputs = get_model_output(model, encoding)
        
        # 5. 解析输出
        # last_hidden_state: 每个 token 的隐藏状态表示
        last_hidden_state = outputs.last_hidden_state
        print(f"输出形状：{last_hidden_state.shape}")
        print(f"   - batch_size: {last_hidden_state.shape[0]}")
        print(f"   - sequence_length: {last_hidden_state.shape[1]}")
        print(f"   - hidden_size: {last_hidden_state.shape[2]}")
        
        # [CLS] token 的表示（常用于分类任务）
        cls_embedding = last_hidden_state[0, 0, :]
        print(f"\n[CLS] 向量维度：{cls_embedding.shape}")
        print(f"[CLS] 前 5 个值：{cls_embedding[:5].tolist()}")
    
    print("\n" + "=" * 60)
    print("✅ 推理完成！")
    print("=" * 60)
    
    # 保存模型信息到文件（可选）
    model_info = {
        "model_name": "distilbert-base-uncased",
        "hidden_size": model.config.hidden_size,
        "num_layers": model.config.num_hidden_layers,
        "num_heads": model.config.num_attention_heads
    }
    
    print(f"\n📊 模型信息：{model_info}")


if __name__ == "__main__":
    main()
