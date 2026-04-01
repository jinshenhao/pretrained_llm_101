#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
quick_start.py - 5 分钟快速上手示例

这是一个最简单的入门示例，展示如何使用预训练模型进行推理。
适合第一次接触 Transformers 的用户。

运行方式:
    python examples/quick_start.py
"""

from transformers import AutoTokenizer, AutoModel
import torch


def main():
    print("🚀 5 分钟快速上手 - DistilBERT 推理\n")
    
    # ========== 1. 加载模型 ==========
    print("1️⃣  加载模型...")
    model_name = "distilbert-base-uncased"
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    
    print(f"   ✅ 模型加载完成：{model_name}\n")
    
    # ========== 2. 准备输入 ==========
    print("2️⃣  准备输入文本...")
    text = "I love machine learning and natural language processing!"
    print(f"   文本：{text}\n")
    
    # ========== 3. 分词 ==========
    print("3️⃣  分词处理...")
    inputs = tokenizer(text, return_tensors="pt")
    print(f"   Token 数量：{len(inputs['input_ids'][0])}")
    print(f"   分词结果：{tokenizer.tokenize(text)}\n")
    
    # ========== 4. 模型推理 ==========
    print("4️⃣  模型推理...")
    with torch.no_grad():
        outputs = model(**inputs)
    
    # ========== 5. 查看结果 ==========
    print("5️⃣  输出结果...")
    last_hidden = outputs.last_hidden_state
    print(f"   输出形状：{last_hidden.shape}")
    print(f"   - Batch size: {last_hidden.shape[0]}")
    print(f"   - 序列长度：{last_hidden.shape[1]}")
    print(f"   - 隐藏层维度：{last_hidden.shape[2]}")
    
    # [CLS] token 表示（常用于分类）
    cls_vector = last_hidden[0, 0, :]
    print(f"\n   [CLS] 向量统计:")
    print(f"   - 维度：{cls_vector.shape[0]}")
    print(f"   - 均值：{cls_vector.mean().item():.4f}")
    print(f"   - 标准差：{cls_vector.std().item():.4f}")
    
    print("\n" + "=" * 50)
    print("✅ 恭喜！你完成了第一次预训练模型推理！")
    print("=" * 50)
    
    # ========== 额外：批量处理 ==========
    print("\n💡 额外演示：批量处理多个句子\n")
    
    sentences = [
        "First sentence.",
        "Second sentence here.",
        "Third and final sentence."
    ]
    
    # 批量编码
    batch_inputs = tokenizer(
        sentences,
        padding=True,
        return_tensors="pt"
    )
    
    # 批量推理
    with torch.no_grad():
        batch_outputs = model(**batch_inputs)
    
    print(f"   处理句子数：{len(sentences)}")
    print(f"   批量输出形状：{batch_outputs.last_hidden_state.shape}")
    
    # 提取每个句子的 [CLS] 表示
    print(f"\n   每个句子的 [CLS] 向量:")
    for i, sent in enumerate(sentences):
        cls = batch_outputs.last_hidden_state[i, 0, :]
        print(f"   {i+1}. \"{sent}\" -> [{cls.shape[0]} 维]")
    
    print("\n🎉 学习愉快！")


if __name__ == "__main__":
    main()
