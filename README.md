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

## 当前 Agent 架构

两套配置共用 `tool_loop_v1`、孔位状态和电气编译。现有实拍验证采用单图 Fixed。三视角 Active 已用于仿真，接入真实三机标定是下一阶段的工作。

### 从图像到实际网表

```mermaid
flowchart TB
    subgraph INPUT["输入与几何"]
        PHOTO["实拍单图或三张已标定图"]
        CAL["孔位投影、导电组、公开仪表端"]
        IMG["BoardImages<br/>校验图像并建立投影与坐标换算"]
        PHOTO --> IMG
        CAL --> IMG
    end

    subgraph AGENT["Agent 推理"]
        OPEN["首读<br/>发现器件、登记 ID、初判接点"]
        S0["S0<br/>器件登记、图像依据和初始孔位"]
        REVIEW["按配置复核<br/>单图 Fixed 或三视角 Active"]
        STATE["ToolLoopState<br/>孔位、仪表端、悬空和未决"]
        OPEN --> S0 --> REVIEW --> STATE
    end

    MODEL["模型接口<br/>VLM 或离线固定回复"]
    PROOF["图像与几何工具<br/>局部裁图、孔位候选、封装与导线提案"]
    IMG --> OPEN
    IMG --> PROOF
    MODEL <-->|首读请求和回复| OPEN
    MODEL <-->|局部复核请求和回复| REVIEW
    PROOF --> REVIEW

    subgraph OUTPUT["编译与独立评分"]
        NET["电气编译<br/>合并板内导电组及跳线，生成网表"]
        ART["预测输出<br/>S0、逐轮记录、最终预测和 RESULT"]
        SCORE["独立评分<br/>孔位、节点、端子对连接"]
        REF["评分侧参考<br/>人工核验接线或仿真真值"]
        NET --> ART --> SCORE
        REF --> SCORE
    end
    STATE --> NET
    S0 -.-> ART
```

### 复核循环与写回

```mermaid
flowchart TB
    START["读取 S0 和已有证据"] --> MODE{"复核策略"}
    MODE -->|单图 Fixed| FIX["固定使用 v01<br/>按当前器件请求裁图或孔位候选"]
    MODE -->|多视角 Active| ACTIVE["全板调度<br/>按未决、争孔、身份风险及电气影响选目标"]
    ACTIVE --> OBS["选择有互补信息的视角<br/>按需提供孔环、封装姿态或导线引导"]
    FIX --> PACK["交付本轮图像与问题"]
    OBS --> PACK
    PACK --> VLM["VLM 返回观察、写回或结束动作"]
    VLM --> CHECK{"格式、引用和孔位校验"}
    CHECK -->|需修正| RETRY["记录拒收<br/>预算内修正或换观察"]
    CHECK -->|请求观察| TOOL["执行允许的图像工具<br/>缓存图片与候选"]
    CHECK -->|提交接点| SELECT{"全局证据融合已启用"}
    SELECT -->|单图 Fixed| WRITE["统一状态入口校验并写回"]
    SELECT -->|多视角 Active| JOINT["保存模型判断与几何证据<br/>联合处理争孔、成对导线与封装假设"]
    JOINT --> WRITE
    WRITE --> STOP{"结束条件"}
    CHECK -->|结束动作| STOP
    RETRY --> STOP
    STOP -->|继续复核| MODE
    TOOL -->|有新的观察| PACK
    TOOL -->|重复或预算到限| STOP
    STOP -->|完成、证据收敛或到限| FINAL["保留有支持的接点与未决状态<br/>编译并输出网表"]
```

| 配置 | 已实现的范围 |
|---|---|
| [实拍单图 Fixed](LabGuardian_Next/configs/physical_single.json) | 拟合该照片的板面孔网格，登记器件和初始接点，再在固定视角 v01 复核。可保留悬空和未知。B12、B14 的离线工具流程已验证 |
| [标定多视角 Active](LabGuardian_Next/configs/terminal_review.json) | 首读可修正跨视角身份。复核启用单端独立判断、多视角及 RGB 证据融合、全局调度。配置上限为 24 个有效工具步骤、30 次复核尝试 |
| 独立评分 | 参考接线只在预测输出后使用。实拍流程保留逐轮记录和结果，历史冻结实验另由交接层生成预测封存 |

源码入口见 [复核循环](LabGuardian_Next/src/labguardian/tool_loop.py)、[全板调度](LabGuardian_Next/src/labguardian/global_review.py)、[状态写回](LabGuardian_Next/src/labguardian/tool_loop_state.py) 和 [网表编译](LabGuardian_Next/src/labguardian/compiler.py)。几何工具按配置提供证据和候选，接点写回经过状态校验。

## 上个月的仿真研究

仿真阶段用同一块面包板的三张固定视角图和公开标定，检验从元件、引脚孔位到实际电气连接的恢复流程。VLM 首读登记元件、跨视角身份和初始接线，得到 S0。复核阶段调用有明确输入和输出的工具，用局部裁图、孔位标记、封装几何和导线轨迹缩小歧义。Agent 汇总视觉证据并检查占孔冲突，电气编译器按板内导电组和跳线生成实际连接。预测先封存，再由独立评分器与参考连接比较。

### GPT-6.1 Terra 的 40 场景配对结果

80 场景的仿真计划中，首批 40 个场景完成了 Direct、Fixed、Full 三个条件，共 120 个任务。另从每个 Full 运行提取 S0。Direct 只做一次整板读图。Fixed 和 Full 共用同一份首读及相同的复核预算。Fixed 按固定策略复核，Full 可根据当前证据选择目标和补充视角。两组都可利用多视角。

下表为命名端子对的连接 Micro-F1。分难度汇总正确连接、误连和漏连后再算 F1。11 个异常封存任务均计入原分母。

| 难度 | 场景数 | Direct | S0 | Fixed | Full |
|---|---:|---:|---:|---:|---:|
| 低 | 10 | **0.985** | 0.817 | 0.938 | 0.938 |
| 中 | 17 | 0.794 | 0.861 | 0.947 | **0.953** |
| 高 | 13 | 0.659 | 0.574 | **0.877** | 0.854 |
| **全部** | **40** | **0.745** | **0.698** | **0.906** | **0.894** |
| 严格整板正确 | 40 | 18/40 | 9/40 | 16/40 | 17/40 |

Full 从 S0 的 350 条正确连接提升到 519 条，误连从 47 条降至 36 条。相比 Direct，Full 在中、高难度分别提升约 16.0 和 19.4 个百分点，在低难度下降约 4.7 个百分点。Fixed 的总体 Micro-F1 比 Full 高约 1.2 个百分点。首批结果支持继续研究几何辅助和复核在复杂场景中的作用，主动调度的独立收益仍需验证。

该批记录有 1,388 份成功 API 回执，共约 801 万 Token。按当时冻结费率估算约 US$8.68，另有 14 条历史请求的用量未核定。该表为首批仿真阶段评分，完整 80 场景的结果尚未跑完。

### Qwen3.8-Max 仿真试跑

另一批开发试跑使用 Qwen3.8-Max 和当时的端点复核配置。各场景为单次整板实跑，并沿用冻结评分。

| 布局 | 最终连接 F1 | API 请求数 |
|---|---:|---:|
| 双电容 | 0.700 | 29 |
| 串联电位器 | 0.526 | 23 |
| 电桥读出 | 0.824 | 12 |
| DIP8 缓冲滤波 | 0.984 | 24 |
| 射极跟随器 | 0.698 | 30 |
| 差分平衡 | 0.593 | 35 |

这些布局没有与上述 GPT 40 场景形成同条件配对，结果用于定位实物阶段值得重点检查的器件和接线。现阶段用新采集的真实图像验证标定、跨视角身份和端点恢复，并在实际设备上测试端侧模型。

记录来自原项目的首批 GPT 阶段评分与 12 月 13 日的 Qwen 试跑封存。本仓库仅收录汇总数字，逐轮回执、原图和评分明细沿用独立存放。
