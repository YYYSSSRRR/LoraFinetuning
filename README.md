# Project2 Task A：Instruction Fine-tuning 实践实验报告
[仓库链接：https://github.com/YYYSSSRRR/LoraFinetuning](https://github.com/YYYSSSRRR/LoraFinetuning)
## 1. 任务选择
本小组选择 **任务A：Instruction Fine-tuning 实践**。

本项目参考 Stanford Alpaca 的 Instruction Tuning 思想，基于开源大语言模型完成 Alpaca-style 指令微调实验，使用参数高效微调（LoRA）方法训练模型，使模型能够更好地理解和执行用户指令。

---

## 2. 小组成员及分工
| 成员  | 分工               |
|-----|------------------|
| 余诗蕊 | 数据集下载与预处理，LoRA训练与参数调优       |
| 贺芸嫣 | 推理测试、结果分析与实验报告撰写 |

---

## 3. 使用的模型、数据集和训练方法
### 3.1 基础模型
模型名称：`Qwen2.5-0.5B-Instruct`

模型特点：
- 参数规模约0.5B
- 原生支持中英文指令跟随
- 参数量小，适配本地电脑设备开展LoRA微调实验
- 显存/统一内存占用低，硬件门槛小

### 3.2 数据集
本实验采用标准 Alpaca 格式指令数据集。

单条数据JSON格式示例：
```json
{
  "instruction": "请解释什么是机器学习",
  "input": "",
  "output": "机器学习是一种通过数据训练模型的方法..."
}
```
字段说明：
- `instruction`：用户核心指令
- `input`：补充输入上下文，可为空字符串
- `output`：指令对应的标准回答（模型学习目标）

数据集划分：
- 训练集：1000条指令样本
- 测试集：手工构造多类型测试指令若干条

### 3.3 Prompt模板
训练统一采用 Alpaca 对齐模板，区分指令、输入、回答三部分：
```
### Instruction:
{instruction}
### Input:
{input}
### Response:
{output}
```
格式完全对齐 Stanford Alpaca 训练范式，保证输入输出边界清晰。

### 3.4 微调方法
采用 **LoRA（Low-Rank Adaptation）低秩自适应参数高效微调**。
核心原理：冻结原始大模型全部权重，仅在注意力层训练少量低秩矩阵，大幅降低训练显存开销。

#### LoRA 超参数配置
| 参数 | 取值 |
| ---- | ---- |
| r | 8 |
| lora_alpha | 16 |
| lora_dropout | 0.05 |
| target_modules | q_proj、k_proj、v_proj、o_proj |

#### 全局训练超参数
| 参数 | 取值 |
| ---- | ---- |
| epoch | 2 |
| batch_size | 2 |
| gradient_accumulation_steps | 4 |
| learning_rate | 2e-4 |
| max_length | 512 |

---

## 4. 环境配置方法
### 硬件环境
- 设备：MacBook Pro M4 Pro
- 内存：24GB Unified Memory

### 软件依赖环境
- Python 3.12+
- PyTorch（Apple MPS后端）
- Transformers
- PEFT
- Datasets
- Accelerate
- sentencepiece
- matplotlib

### 依赖安装命令
```bash
pip install torch
pip install transformers
pip install datasets
pip install peft
pip install accelerate
pip install sentencepiece
pip install matplotlib
```

### 模型本地下载命令
```bash
hf download Qwen/Qwen2.5-0.5B-Instruct \
--local-dir ./models/Qwen2.5-0.5B-Instruct
```

---

## 5. 训练命令与训练信息
### 启动训练脚本
```bash
python train_lora.py
```

### 训练基础信息
- 训练轮数 Epochs：2
- 训练样本总量：1000
- Batch Size：2
- 学习率 Learning Rate：2e-4
- 总训练耗时：1789 秒（≈29.8 分钟）
- LoRA微调权重保存路径：`outputs/qwen-lora/`

---

## 6. 推理测试命令与测试样例
### 1）原始基座模型推理
```bash
python inference_base.py
```

### 2）微调后模型对比推理（推荐）
```bash
python inference_compare.py
```

### 测试Prompt示例
1. 请解释什么是机器学习
2. 请将下面句子翻译成英文：人工智能正在改变世界
3. 请总结Transformer模型的核心思想

---

## 7. 实验结果摘要
### 7.1 训练Loss变化
训练过程损失采样记录：
| Epoch进度 | Loss |
| --------- | ---- |
| 0.08 | 1.482 |
| 0.48 | 1.325 |
| 1.20 | 1.281 |
| 2.00 | 1.322 |

训练最终收敛Loss：`1.366`
损失可视化曲线文件：`results/loss_curve.png`

### 7.2 微调前后输出对比
测试指令：`请解释什么是机器学习`
- Base Model（原始基座）：输出简短定义，语句零散，结构松散
- Fine-tuned LoRA Model：
> 机器学习是一种通过数据训练模型的方法，使计算机能够自动发现规律并完成预测任务。

效果分析：
1. 回答段落结构规范完整
2. 严格贴合提问指令，指令跟随能力明显提升
3. 输出风格适配教学问答场景，无碎片化短句

### 7.3 模型能力变化分析
#### 优化提升点
- 指令跟随、对齐能力显著增强
- 生成输出格式稳定统一，减少无意义截断
- 通用问答、翻译、解释类任务效果提升明显

#### 现存不足
- 复杂多步逻辑推理能力提升幅度极小
- 数学计算、公式推导能力无明显改善
- 超长链式逻辑推理依旧容易出现事实、逻辑错误

#### 失败案例示例
测试指令：`证明哥德巴赫猜想`
微调后模型仍无法给出严谨、正确的推导证明。

结论：Instruction Fine-tuning 核心作用是**对齐输出格式、提升指令服从度**，不会大幅扩充模型内置知识、强化深度推理能力。

---

## 8. 实验遇到的问题与解决方案
### 问题1：HuggingFace 模型下载工具命令弃用报错
现象：旧版 `huggingface-cli download` 提示工具已弃用
解决方案：切换新版 `hf download` 命令完成本地模型拉取

### 问题2：Apple MPS 后端训练/推理显存溢出
报错关键词：`MPSNDArray total bytes > 2^32`
原因：Mac MPS 图形内存存在单张量大小限制
解决方案：
1. 模型加载强制使用 float32 精度
2. 推理阶段降低 `max_new_tokens` 生成长度
3. 调小训练 batch_size 降低单次内存占用
调整后可稳定完成全流程训练与推理

### 问题3：训练Loss日志仅打印控制台，无持久化文件
现象：训练过程loss仅实时输出终端，无文件保存
解决方案：
1. 手动复制控制台训练日志保存至 `results/training_log.txt`
2. 使用 matplotlib 读取日志绘制损失曲线，输出图片 `results/loss_curve.png`

---

## 实验总结
本实验成功完成基于 Qwen2.5-0.5B-Instruct 的 Alpaca 风格指令微调实践。采用 LoRA 参数高效微调方案，在 Mac 个人设备有限硬件条件下完成全流程训练。

通过基座模型与微调模型的推理对比验证：指令微调能够显著增强模型的指令理解与跟随能力，规范输出文本格式；但该方案仅优化输入输出对齐效果，对模型深层知识储备、复杂逻辑推理能力提升作用有限。~~