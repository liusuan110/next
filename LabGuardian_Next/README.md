# 实物 Agent

`src/` 是现用 Agent，`experiments/` 保留实拍验证所需的几何与 RGB 工具。项目支持 Python 3.12。安装依赖后，在本目录运行。

```sh
PYTHONPATH=src:. python -m unittest discover -s tests
```

拿到 [单独共享的数据](../ASSETS.md)后，将 local_assets 放在仓库根目录，重新运行上面的测试，再执行实物检查。

```sh
PYTHONPATH=src:. python check_physical.py
```

实物检查以固定模拟回答跑 B12、B14 的工具循环，并验证电气编译及零网络请求。输出保存在临时目录。
