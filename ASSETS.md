# 代码和资料的共享边界

| 进 Git | 单独共享 |
|---|---|
| Agent 源码、图像工具、依赖清单、配置和测试代码 | 原始或匿名化实拍图片、标定图、真实标签和网表 |
| 小型合成协议样例、采集约定和训练记录格式 | 回归用仿真图片、模型参数权重、量化导出、完整回执与评分材料 |
| 去除隐私信息的小型统计与结论 | 含真实来源路径的清单、未发表论文材料和私有测试集 |

请通过团队私有存储发放 `local_assets/`。展开后保留以下目录层级。

```text
local_assets/
  agent_data/
    physical_boards/
    development/
    replay/
  capture_samples/wire_views/
  reference/labels/
  provenance/
  SHA256SUMS
```

收到资料后从工作区运行 `cd local_assets && shasum -a 256 -c SHA256SUMS`。将模型读取范围限制在对应的公开输入目录。参考标签、实际网表及评分材料只给标注或评分程序。新训练权重存到 `training/checkpoints/`，用训练记录中的批次、数据版本和哈希关联。凭据放进个人环境。

首批共享数据含 11 个标定实拍整板状态、20 组三视角跳线样例及对应主图端点参考。B12、B14 是已用过的开发样例。旧 YOLO 权重和导出已从本阶段工作区移出。
