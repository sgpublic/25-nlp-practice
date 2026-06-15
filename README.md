# NLP-Practice

此仓库是 [O2O商铺食品安全相关评论发现](https://www.datafountain.cn/competitions/370) 实践源码。

项目使用 Hugging Face Transformers 标准训练与推理流程：`AutoModelForSequenceClassification`、`AutoTokenizer`、`Trainer`、`DataCollatorWithPadding` 和项目内单模型 `ByteSafeClassifier`。默认基础模型是 `google/byt5-small`，训练结果保存为 Hugging Face 模型目录 `model_save/bytesafe-hf/`。

运行以下命令执行训练：

```shell
pixi run train-DeBERTa-320M
```

训练过程会按验证集 F1 保存最佳 Hugging Face 模型目录，早停与日志风格参考 `../bt-title-byte-ner`，但当前项目只保留一个模型入口。

训练参数可通过命令行或环境变量覆盖，例如：

```shell
pixi run train-DeBERTa-320M -- --batch_size 60 --lr 1e-4 --epochs 60 --max_length 288 --model_path model_save/bytesafe-hf
```

验证训练集划分出的验证集并生成 `utils.eval_threshold` 兼容的文件：

```shell
pixi run val
pixi run eval
```

训练完成后运行以下命令执行测试集推理，默认输出 `outputs/sample.csv`：

```shell
pixi run infer
```

也可以手动指定正例判定阈值，或指定预测为正例的比例：

```shell
pixi run infer -- --threshold 0.6
pixi run infer -- --positive_ratio 0.1511
```

也可以对单条文本推理：

```shell
pixi run infer -- --text "这家店后厨不干净" --threshold 0.5
```

推理输出保持原有格式：测试集输出 `id,predicted_label,positive_probability`，验证集输出 `text,true_label,predicted_label,positive_probability`，并按 `positive_probability` 降序排序。

### 实验环境

+ 内存：192G
+ 显卡：真武810E 96G

### 说明

当前主模型格式是 Hugging Face 目录，不再以 `model_save/bytesave.pt` 作为默认 checkpoint。训练默认全量微调 `google/byt5-small`，不冻结 encoder。
