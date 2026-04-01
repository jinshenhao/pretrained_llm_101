# Pretrained LLM 101 - 预训练大语言模型入门

🎯 从零开始学习预训练语言模型的微调与实践

## 📚 学习路径

### 第一阶段：理解基础 ✅
- [x] 环境搭建（PyTorch + Transformers）
- [x] 加载预训练模型并做推理
- [x] 理解 Tokenizer 工作原理

### 第二阶段：动手微调（待完成）
- [ ] 准备一个小数据集
- [ ] 微调 DistilBERT 做文本分类
- [ ] 评估模型效果

### 第三阶段：进阶实践（待完成）
- [ ] 尝试不同模型架构
- [ ] 超参数调优
- [ ] 模型部署基础

## 🛠️ 环境要求

- Python 3.10+
- PyTorch 2.0+
- Transformers 4.30+
- Jupyter Lab / VSCode

## 📁 项目结构

```
pretrained_llm_101/
├── README.md           # 项目说明
├── requirements.txt    # Python 依赖
├── .gitignore         # Git 忽略文件
├── configs/           # 配置文件
├── data/              # 数据集（不提交到 Git）
├── models/            # 模型保存（不提交到 Git）
├── scripts/           # 训练/推理脚本
├── notebooks/         # Jupyter 实验笔记
└── examples/          # 示例代码
```

## 🚀 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行第一个示例
python scripts/01_model_inference.py

# 3. 打开 Jupyter Notebook 练习
jupyter lab notebooks/
```

## 📝 笔记与心得

在此记录学习过程中的关键发现和遇到的问题。

---

**学习者**: @jinshenhao  
**创建时间**: 2026-04-01  
**模型**: DistilBERT-base-uncased
