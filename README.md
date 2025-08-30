# 介绍
一个作业, 用 `numpy` 实现分类网络. 实现了简单的 `Sequential`, `Linear`, `Softmax`, `CrossEntropy`, `SGD` 类. 无计算图实现, 通过各层分别维护 `forward` 和 `backward` 方法.

# 拉取数据集
先在 kaggle 上参加比赛后运行:
```sh
./fecth.sh
```

该数据集较大:
- 包含 `1229932` 个样本数据
- 每个样本有 `429` 个 feature
- 每个样本对应一个正确标签
