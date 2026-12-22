# LabGuardian 实物协作仓库

这个仓库用于接下来一个月的实物面包板采集、端侧视觉模型和 Agent 实物适配。

| 工作 | 入口 |
|---|---|
| 实物采集 | [采集和标注说明](capture_samples/README.md) · [合成格式样例](capture_samples/assembly.example.json) |
| 端侧模型 | [训练记录和交付格式](training/README.md) |
| Agent | [代码、离线测试和实物验证](LabGuardian_Next/README.md) |
| 数据与 Git 边界 | [资料共享说明](ASSETS.md) · [协作约定](CONTRIBUTING.md) |

先在 Python 3.12 环境安装依赖，再从仓库根目录执行离线单元测试。

```sh
python -m pip install -r LabGuardian_Next/requirements.txt
PYTHONPATH=LabGuardian_Next/src:LabGuardian_Next python -m unittest discover -s LabGuardian_Next/tests
```

全新克隆会跳过需要单独图片的回归项。收到数据包并核验后，可以运行全部测试和实物流程。
