# 📖 第一阶段学习指南

## 概述

第一阶段目标是**理解基础**，让你熟悉预训练模型的使用方式。

**预计时间**: 2-3 小时  
**难度**: ⭐⭐☆☆☆

---

## 📋 学习清单

### 任务 1: 环境搭建 (15 分钟)

```bash
# 1. 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 验证安装
python -c "import torch; import transformers; print('✅ 环境就绪')"
```

### 任务 2: 运行快速示例 (10 分钟)

```bash
# 运行最简单的示例
python examples/quick_start.py
```

**预期输出**: 看到模型加载成功并输出推理结果

### 任务 3: 学习 Tokenizer (30-45 分钟)

```bash
# 运行 Tokenizer 详解脚本
python scripts/02_tokenizer_explained.py
```

**学习目标**:
- 理解特殊 token 的作用
- 掌握 WordPiece 分词原理
- 了解 attention_mask 的意义

### 任务 4: Jupyter Notebook 练习 (60 分钟)

```bash
# 启动 Jupyter Lab
jupyter lab notebooks/
```

**完成以下 Notebook**:
1. `01_first_inference.ipynb` - 第一个推理练习
2. `02_tokenizer_deep_dive.ipynb` - Tokenizer 深入理解

**练习要求**:
- 逐格运行代码
- 理解每个输出的含义
- 修改示例中的文本，观察变化
- 完成 Notebook 中的练习任务

### 任务 5: 模型推理实践 (30 分钟)

```bash
# 运行完整推理示例
python scripts/01_model_inference.py
```

**学习目标**:
- 掌握完整的推理流程
- 理解模型输出格式
- 学会批量处理

---

## 🎯 关键概念

### 1. Tokenizer
将文本转换为模型可理解的数字 IDs

```python
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
inputs = tokenizer("Hello world!", return_tensors="pt")
# inputs['input_ids'] -> [[101, 7592, 2088, 999, 102]]
```

### 2. 特殊 Token
- `[CLS]`: 句子开始，用于分类
- `[SEP]`: 句子分隔符
- `[PAD]`: 填充
- `[UNK]`: 未知词

### 3. Attention Mask
告诉模型哪些 token 是真实的，哪些是填充

```python
# 1 = 真实内容，0 = 填充
attention_mask = [1, 1, 1, 0, 0]
```

### 4. 模型输出
- `last_hidden_state`: 每个 token 的隐藏状态
- `[CLS]` 位置的向量常用于分类任务

---

## ❓ 常见问题

### Q1: 模型下载很慢怎么办？
A: 使用镜像源：
```bash
export HF_ENDPOINT=https://hf-mirror.com
pip install -r requirements.txt
```

### Q2: 内存不足怎么办？
A: 
- 减小 batch_size
- 使用更小的模型（如 TinyBERT）
- 使用 GPU（如有）

### Q3: 中文效果不好？
A: DistilBERT 主要针对英文，中文建议使用：
- `bert-base-chinese`
- `hfl/chinese-roberta-wwm-ext`

---

## 📝 学习笔记模板

在 `memory/` 目录下创建你的学习笔记：

```markdown
# 第一阶段学习心得

## 日期
2026-04-XX

## 学到的关键点
1. ...
2. ...

## 遇到的问题
- 问题：...
- 解决：...

## 下一步计划
- ...
```

---

## ✅ 完成检查

完成第一阶段后，你应该能够：

- [ ] 独立加载预训练模型
- [ ] 理解 tokenizer 工作原理
- [ ] 进行单次和批量推理
- [ ] 解释模型输出的含义
- [ ] 使用 Jupyter Notebook 进行实验

---

## 🚀 准备进入第二阶段

完成第一阶段后，你将学习：
- 数据准备和处理
- 模型微调流程
- 训练和评估

**加油！** 💪
