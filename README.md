# NLP-Practice

此仓库是 [O2O商铺食品安全相关评论发现](https://www.datafountain.cn/competitions/370) 实践源码。

运行以下命令执行训练：

```shell
pixi run train
```

训练完成后运行以下命令执行推理：

```shell
pixi run infer
```

### 实验环境

+ 内存：192G
+ 显卡：真武810E 96G

### 说明

项目采用字节级词嵌入（因为我其他项目需要用到字节级词嵌入，所以提前实验一番），使用 `google/byt5-large` 作为预训练模型。
