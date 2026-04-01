#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_tokenizer_explained.py - 深入理解 Tokenizer 工作原理

学习目标:
1. 了解 Tokenizer 如何将文本转换为 token
2. 理解特殊 token 的作用（[CLS], [SEP], [PAD], [UNK]）
3. 掌握 subword 分词算法（WordPiece）
4. 学会处理不同语言的文本
"""

from transformers import AutoTokenizer
import torch


def explain_special_tokens(tokenizer):
    """
    解释特殊 token 的含义
    """
    print("\n" + "=" * 60)
    print("🔑 特殊 Token 说明")
    print("=" * 60)
    
    special_tokens = {
        "[CLS]": "句子开始标记，用于分类任务",
        "[SEP]": "句子分隔符，分隔两个句子",
        "[PAD]": "填充标记，使序列长度一致",
        "[UNK]": "未知 token，词汇表中不存在的词",
        "[MASK]": "掩码标记，用于预训练任务"
    }
    
    for token, meaning in special_tokens.items():
        token_id = tokenizer.convert_tokens_to_ids([token])[0]
        print(f"  {token:8s} (ID: {token_id:5d}) - {meaning}")


def demonstrate_wordpiece(tokenizer):
    """
    演示 WordPiece 分词算法
    WordPiece 会将未知词拆分为已知的子词单元
    """
    print("\n" + "=" * 60)
    print("🧩 WordPiece 分词演示")
    print("=" * 60)
    
    # 测试词：包含常见词、生僻词、复合词
    test_words = [
        "playing",      # playing -> play + ##ing
        "unbelievable", # 可能被拆分
        "transformer",  # 技术术语
        "OpenAI",       # 专有名词
        "机器学习",      # 中文（会被拆为单个字符）
    ]
    
    for word in test_words:
        tokens = tokenizer.tokenize(word)
        token_ids = tokenizer.convert_tokens_to_ids(tokens)
        
        print(f"\n  原始词：{word}")
        print(f"  分词结果：{tokens}")
        print(f"  Token IDs: {token_ids}")
        
        # 检查是否有 ## 前缀（表示是子词）
        subwords = [t for t in tokens if t.startswith("##")]
        if subwords:
            print(f"  子词单元：{subwords}")


def show_encoding_process(tokenizer):
    """
    展示完整的编码过程
    """
    print("\n" + "=" * 60)
    print("📦 完整编码过程")
    print("=" * 60)
    
    text = "Hello world!"
    
    print(f"\n原始文本：{text}")
    
    # 步骤 1: 分词
    tokens = tokenizer.tokenize(text)
    print(f"1. 分词后：{tokens}")
    
    # 步骤 2: 添加特殊 token
    tokens_with_special = ["[CLS]"] + tokens + ["[SEP]"]
    print(f"2. 添加特殊 token: {tokens_with_special}")
    
    # 步骤 3: 转换为 IDs
    token_ids = tokenizer.convert_tokens_to_ids(tokens_with_special)
    print(f"3. Token IDs: {token_ids}")
    
    # 步骤 4: 使用 encode_plus（自动化所有步骤）
    encoding = tokenizer.encode_plus(
        text,
        add_special_tokens=True,
        return_tensors="pt"
    )
    
    print(f"\n4. encode_plus 结果:")
    print(f"   input_ids: {encoding['input_ids'][0].tolist()}")
    print(f"   attention_mask: {encoding['attention_mask'][0].tolist()}")
    print(f"   token_type_ids: {encoding['token_type_ids'][0].tolist()}")


def compare_texts(tokenizer):
    """
    比较不同文本的编码结果
    """
    print("\n" + "=" * 60)
    print("📊 不同文本对比")
    print("=" * 60)
    
    texts = [
        "Short",
        "A medium length sentence for testing.",
        "This is a much longer sentence that will have more tokens and therefore take up more space in the sequence.",
    ]
    
    print(f"\n{'文本':<15} {'Token 数':<10} {'最大长度':<10}")
    print("-" * 35)
    
    for text in texts:
        encoding = tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            return_tensors="pt",
            max_length=512,
            truncation=True
        )
        
        num_tokens = len(encoding['input_ids'][0])
        display_text = text[:12] + "..." if len(text) > 15 else text
        
        print(f"{display_text:<15} {num_tokens:<10} {512:<10}")


def main():
    """主函数"""
    
    print("=" * 60)
    print("🔍 Tokenizer 工作原理详解")
    print("=" * 60)
    
    # 加载分词器
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    print(f"\n使用模型：{model_name}")
    print(f"词汇表大小：{tokenizer.vocab_size:,}")
    
    # 1. 解释特殊 token
    explain_special_tokens(tokenizer)
    
    # 2. 演示 WordPiece 分词
    demonstrate_wordpiece(tokenizer)
    
    # 3. 展示编码过程
    show_encoding_process(tokenizer)
    
    # 4. 比较不同文本
    compare_texts(tokenizer)
    
    print("\n" + "=" * 60)
    print("💡 关键要点")
    print("=" * 60)
    print("""
    1. Tokenizer 将文本转换为模型可理解的数字 IDs
    2. 特殊 token ([CLS], [SEP] 等) 提供结构信息
    3. WordPiece 算法平衡词汇表大小和覆盖范围
    4. attention_mask 告诉模型哪些是真实内容，哪些是填充
    5. 不同语言的文本都会被转换为统一的 token 表示
    """)
    
    print("\n✅ Tokenizer 学习完成！")


if __name__ == "__main__":
    main()
