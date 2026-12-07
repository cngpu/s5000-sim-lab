# S5000 MuJoCo Warp 与 MjLab 兼容性审计

2026-12-06，8× MTT S5000 节点兼容性审计。隔离 venv、冒烟脚本和已应用的 MjLab 补丁均在隔离目录验证，正式冒烟命令把单张物理卡映射为唯一可见 GPU。

## 源码和版本

| 用途 | MuJoCo Warp | MjLab |
| --- | --- | --- |
| 主分支审计 | `3601425f75767a3a9d5f3e33b03143da05bdd024`，4.1.0 | `a982b2105607524dd5f3567e12ae6cbc325113de`，1.6.0 |
| Python 3.10 运行环境 | `v3.10.0.3`，`710c34ca96745a44bfb701cdbda89e1434845728` | `v1.5.3`，`598668bf99072fe686f5a6d8ffbea36bb5471694` |

主分支分别位于远端 `/tmp/s5000-mjlab-w2/mujoco_warp` 和 `/tmp/s5000-mjlab-w2/mjlab`，两个工作树均通过 `git status --porcelain`。GitHub 全量传输超时后，使用真实的 shallow partial clone，按 Git 对象哈希校验并检出全部 Python 源码及能从发布包复用的资源。运行环境使用固定版本的发布 wheel，其中 Cartpole、Humanoid MJCF 与 G1 的 35 个网格均已实测加载。支持 Python 3.10 的发布版本和主分支有不同的 API 与依赖范围。 [MuJoCo Warp 主分支](https://github.com/google-deepmind/mujoco_warp/blob/3601425f75767a3a9d5f3e33b03143da05bdd024/pyproject.toml) · [MjLab 主分支](https://github.com/mujocolab/mjlab/blob/a982b2105607524dd5f3567e12ae6cbc325113de/pyproject.toml) · [MuJoCo Warp 3.10.0.3](https://github.com/google-deepmind/mujoco_warp/blob/v3.10.0.3/pyproject.toml) · [MjLab 1.5.3](https://github.com/mujocolab/mjlab/blob/v1.5.3/pyproject.toml)

### Python 3.10.12

| 检查项 | 主分支结果 |
| --- | --- |
| Python 语法 | S5000 上用 Python 3.10.12 实际编译全部 110 个 MuJoCo Warp 文件和 302 个 MjLab 文件，零语法错误。Notebook 的 Python 单元也通过 3.10 语法解析。 |
| 标准库 | 未发现 `typing.Self`、`enum.StrEnum`、`tomllib`、`ExceptionGroup`、`asyncio.TaskGroup`、`except*` 或 PEP 695 类型声明。MjLab 的 `override` 和 `assert_never` 来自 `typing_extensions`。`match`、联合类型 `X | Y` 和 `zip(strict=...)` 在 3.10 可用。|
| 安装元数据 | MuJoCo Warp 主分支要求 Python `>=3.11`。MjLab 主分支要求 `>=3.11,<3.15`。pip 在源码 import 前就会拒绝。 |
| MuJoCo 核心绑定 | MuJoCo Warp 要求 `mujoco-core>=4.0.0`，MjLab 要求 `mujoco-core[rendering]~=4.0.1`。S5000 pip 在官方索引确认已列出的 4.0.0、4.0.1 和 4.1.0 均要求 Python `>=3.11`，无可用的 cp310 包。 |
| MjLab 的浏览器依赖 | `mjviser>=0.0.17`。S5000 pip 确认 0.0.15–0.0.17 要求 Python `>=3.11`，3.10 上可用的最高版本为 0.0.14。 |
| Torch 和发布线 | MjLab 主分支的 `torch>=2.14.0` 超出厂商栈 `2.11.0.post2`。它要求 `mujoco-warp~=4.0.1`，本次审计的 Warp 主分支 4.1.0 在这个版本范围之外。 |
| 可解析的其余关键约束 | RSL-RL 5.5.2 wheel 接受 Python 3.10。SciPy 1.15.3 满足 `>=1.15`，Viser 1.1.1 有 Python 3.10 发行包。上游 Warp 的 Python 版本随发布线变化，实际加载的是 W1 提供的 Python 3.10 构建。 |

因此采用官方标明支持 Python 3.10 的组合，避免将主分支元数据的下限硬改后尝试加载不匹配的二进制接口。尚未在 Python 3.10 上导入主分支依赖闭包，运行期的隐式版本假设仍可能存在。 [MuJoCo 核心索引](https://py.mujoco.org/mujoco-core/) · [mjviser 发布记录](https://pypi.org/project/mjviser/0.0.17/) · [Warp 安装要求](https://github.com/NVIDIA/warp/blob/main/docs/user_guide/installation.rst)

## Warp 调用清单

[Warp API 逐处清单](warp_api_inventory.tsv) 含模块符号、内部命名空间、导入、调用、注解及文本引用。可按 `repository`、`revision`、`kind=call` 和 `symbol` 筛选。行号取自固定提交或对应 wheel，Notebook 引用使用单元序号和单元内行号。主分支范围包含仓库 Python 源码、测试、示例和 Notebook，并索引文档与配置里的字面引用。发布版范围为 wheel 内的 Python 源码及随附测试。[Warp 对象成员索引](warp_object_references.tsv) 补充了静态扫描能定位的数组、设备、stream、mesh 和 BVH 对象成员。动态对象类型按调用上下文核对。

| 仓库 | 主分支直接调用数 / 不同符号 | 发布 wheel 直接调用数 / 不同符号 |
| --- | ---: | ---: |
| MuJoCo Warp | 10,756 / 182 | 5,685 / 145 |
| MjLab | 92 / 21 | 82 / 21 |

| 接口族 | MuJoCo Warp 主分支 | MjLab 主分支及 1.5.3 |
| --- | --- | --- |
| Tile | `tile_arange`、`tile_argmin`、`tile_assign`、`tile_cholesky_inplace`、`tile_cholesky_solve`、`tile_empty`、`tile_extract`、`tile_load`、`tile_load_indexed`、`tile_lower_solve_inplace`、`tile_map`、`tile_matmul`、`tile_max`、`tile_ones`、`tile_reduce`、`tile_reshape`、`tile_scan_exclusive`、`tile_scan_inclusive`、`tile_scatter_add`、`tile_scatter_masked`、`tile_sort`、`tile_store`、`tile_sum`、`tile_transpose`、`tile_upper_solve_inplace`、`tile_view`、`tile_zeros` | 经 MuJoCo Warp 间接使用 |
| Atomic | `atomic_add`、`atomic_cas`、`atomic_max`、`atomic_min`、`atomic_or`、`atomic_sub` | 经 MuJoCo Warp 间接使用 |
| Graph | `ScopedCapture` 178 处，`capture_launch` 201 处，`capture_if` 7 处，`capture_while` 6 处，含测试。主分支的求解器、island、导数和 flex 相关调用见 TSV。 | `ScopedCapture` 和 `capture_launch` 各 4 处，用于 step、forward、reset、sense。`get_cuda_driver_version` 与 `is_mempool_enabled` 各 1 处。 |
| BVH / Mesh | `Mesh` 4 处，`Bvh` 2 处。`bvh_get_group_root`、`bvh_query_next`、`bvh_query_ray`、`mesh_eval_face_normal`、`mesh_get_group_root`、`mesh_query_ray`、`mesh_query_ray_anyhit`。对象的 `id`、`refit` 等成员见对象索引。 | 经 MuJoCo Warp 碰撞和传感器间接使用 |
| Stream / Torch | `Stream` 1 处，另外用 `get_stream`、`ScopedStream` 和 stream 对象同步。 | 11 处 `wp.to_torch`，分布于数组桥与传感器路径。`dtype_to_torch` 处理空数组。数组桥用 `get_stream` 获取句柄。 |
| 直接调用为空 | 两仓库在两个审计版本中都没有 `wp.get_cuda_device`、`wp.from_torch`、`wp.capture_begin` 或 `wp.capture_end` 的直接调用。脚本额外验证 `wp.from_torch` 的反向桥接。 | 同左 |

发布版 MuJoCo Warp 3.10.0.3 的 tile 范围也包含 `tile_broadcast`。它实际使用 22 种 tile 符号，以及 `atomic_add/max/min/or/sub`。该版本的 `Mesh` 3 处、`Bvh` 1 处、`ScopedCapture` 7 处、`capture_launch` 9 处、`capture_if` 和 `capture_while` 各 1 处。需要重点验证共享内存、tile 载入和归约、tile Cholesky/三角求解、带组的 BVH 查询和各类原子操作。这些由 Warp-MUSA 内核与运行时提供。Torch 适配器负责 PyTorch 侧张量和 stream。

## MjLab 的 CUDA、渲染和 RSL-RL 假设

[MjLab 后端逐处清单](mjlab_backend_inventory.tsv) 收录 PyTorch CUDA 与 cuDNN、环境变量、EGL/GLFW/OpenGL、Viser/mjviser、RSL-RL、训练与渲染相关入口。以下是对 S5000 的处置。

| 路径 | 假设及处置 |
| --- | --- |
| `scripts/train.py`、`utils/gpu.py` | 原版按 `CUDA_VISIBLE_DEVICES` 选卡并推导本地 rank，GPU 分支设置 `MUJOCO_EGL_DEVICE_ID`。实测 torchada 0.1.83 重定向 `torch.cuda.device_count()`，且将 Torch 的 `cuda:0` 映射到 `musa:0`。补丁的 MUSA 分支使用单设备 Warp 别名，使用外部设置的 `MUSA_VISIBLE_DEVICES`，跳过 EGL 设备号和 NVIDIA 后端调优。 |
| `scripts/play.py`、`scripts/csv_to_npz.py`、`terrains/config.py`、`tasks/tracking/scripts/evaluate.py` | `torch.cuda.is_available()` 在这套 torchada 下仍为 `False`。播放和跟踪评估的自动设备选择会落到 CPU，可显式传设备。CSV 转换的 CUDA 分支有可用性检查。`terrains/config.py` 命中的是独立地形可视化入口。单卡 Cartpole 训练无需这些入口。 |
| `sim/sim_data.py` | `torch.cuda.Stream` 类型、`ExternalStream`、`current_stream`、`stream` 由 torchada 重定向。实测非零 MUSA stream 句柄可原样包装，零句柄传给 `ExternalStream` 会得到另一个句柄。补丁把零句柄显式映射到 `default_stream`，其余句柄用 Warp 逻辑设备别名包装。训练入口和冒烟 PPO 在对应的 Torch stream 下运行。已用真实 MUSA 句柄验证两个设备别名的映射。Warp 实际返回的指针和跨框架排序由冒烟脚本验证。 |
| `utils/torch.py` | 配置 NVIDIA matmul TF32 及 cuDNN 的精度、确定性与 benchmark。实测 `torch.backends.cudnn.is_available()` 为假。补丁在 MUSA 训练分支跳过这些调优。 |
| `__init__.py` 和 MuJoCo | Linux 默认 `MUJOCO_GL=egl`，需要在 MuJoCo 首次导入前覆盖。`disable` 与 `disabled` 均被 3.10.0 接受。补丁在 `MJLAB_USE_MUSA=1` 时先导入 torchada，再默认设为 `disable`。 |
| `envs/manager_based_rl_env.py`、`viewer/offscreen_renderer.py`、`utils/wrappers/video_recorder.py` | `render_mode="rgb_array"` 初始化 MuJoCo Renderer，`--video` 会打开这条路径。冒烟使用 `render_mode=None`，MUSA 训练入口要求 `video=False`。 |
| `viewer/native`、`viewer/viser`、地形与 NaN 可视化脚本 | Native viewer 使用 `mujoco.viewer` 和窗口上下文。Viser 使用浏览器端渲染及服务器、GUI、mesh 转换，部分相机和视频路径仍会调用渲染 API。导入依赖仍安装在隔离 venv。状态观测 Cartpole 不启动 viewer、浏览器服务或相机。相机观测可能调用 Warp 渲染和 BVH，超出本次 GPU 冒烟范围。 |
| `rl/vecenv_wrapper.py`、`rl/runner.py`、`rl/spatial_softmax.py`、任务专用 runner | RSL-RL 的 VecEnv 与 TensorDict 需要一致的设备及 shape。单卡使用 `RslRlVecEnvWrapper` 和 `MjlabOnPolicyRunner`。空间 softmax/CNN、跟踪专用 runner、W&B 上传和 ONNX 导出属于其他路径。冒烟使用本地、无日志目录的 MLP PPO。 |
| RSL-RL 5.4.0 多卡分支 | RSL-RL 依据 `WORLD_SIZE`、`LOCAL_RANK`、`RANK` 启用多卡，检查字符串 `cuda:{local_rank}`，调用 NCCL 和 `torch.cuda.set_device`。torchada 0.1.83 可转接部分调用，实测 MCCL 可用。当前补丁限定单进程单 GPU，因此避开分布式初始化。多卡还需验证 launcher 环境传播、设备字符串检查和集合通信。 [RSL-RL 5.4.0 runner](https://github.com/leggedrobotics/rsl_rl/blob/v5.4.0/rsl_rl/runners/on_policy_runner.py) |

### Graph 路径

[MjLab 1.5.3 补丁](patches/mjlab-v1.5.3-musa-headless.patch) 同时关闭外层 graph 捕获和内层 `wp_model.opt.graph_conditional`。外层本来检查 CUDA 驱动版本与 mempool，随后分别捕获 step、forward、reset 和可选的 sense，数组更新后还会重新捕获。内层条件图由模型选项独立控制。直接运行 MuJoCo Warp 的 parity 脚本使用现有模型选项关闭内层条件图，因此无需修改 MuJoCo Warp 源码。

约 1,900 的 S5000 图节点上限来自任务交接，目前未实测。保守策略是用普通 kernel dispatch 完成第一轮 PPO，并让脚本检查两个 graph 标志。要启用 graph，需要通过实际 MUSA 图 API 测量各捕获图及条件子图的节点数，再按具体运行时限制决定是否捕获或分段。Python 源码中的调用次数无法给出运行时图节点数。

## S5000 隔离环境和验证

解释器 `/tmp/s5000-mjlab-w2/venv/bin/python` 为 Python 3.10.12。venv 自己的 site-packages 优先，`s5000-torch-musa.pth` 追加厂商 venv、其 torchvision egg 及系统 site-packages，以复用 PyTorch `2.11.0.post2`、torch_musa `2.11.0.post2+7896673`、torchada `0.1.83` 和 NumPy `1.26.4`。未继承厂商 venv 的 editable 启动钩子。NumPy 2.2.6 曾触发厂商 Torch 的 NumPy ABI 警告，1.26.4 实测支持 MUSA Tensor 转 CPU NumPy。环境本地安装包括 MuJoCo 3.10.0、MuJoCo Warp 3.10.0.3、MjLab 1.5.3、RSL-RL 5.4.0、TensorDict 0.15.6、Viser 1.0.30、mjviser 0.0.14 及其余运行依赖。远端 `overlay-installed.txt` 记录了 venv 本地安装的版本。

厂商 venv 和其余指定保护目录仅通过 import 或读取引用使用。venv 中无 NVIDIA Warp，`pip check` 对本项目仍报告两处 `warp-lang` 缺项。若以 `PYTHONPATH` 加载 W1 的构建，import 可以满足运行需求，pip 的发行包检查仍取决于该构建是否带有 `warp-lang` 元数据。

| 验证 | S5000 实测 |
| --- | --- |
| MuJoCo CPU Cartpole | 30 步，`nq=2`、`nv=2`，30 步发生接触，状态有限。 |
| MuJoCo CPU Humanoid | 30 步，`nq=28`、`nv=27`，30 步发生接触，状态有限。 |
| MuJoCo CPU Unitree G1 | 30 步，`nq=36`、`nv=35`，35 个 mesh 实际编译，加入 plane 后 22 步发生接触，状态有限。 |
| Torch / MUSA | 导入 `torch`、`torch_musa`、`torchada`，单卡张量运算、MLP forward/backward、Adam、非零 external stream 指针往返通过。 |
| RSL-RL / MUSA | 独立 TensorDict 测试环境上跑完两轮 PPO，512 个 transition，reward 与训练后的参数有限，参数确实更新。 |
| MjLab 补丁 | 在原版 wheel 上 `patch --dry-run` 成功，已应用到隔离 venv。 |
| 完整 GPU 验收 | Warp-MUSA 尚未进入 W2 环境。GPU/CPU parity、Warp/PyTorch 零拷贝与 MjLab Cartpole 的 reward gain、steps/s 待实际执行。 |

## 冒烟命令

脚本为 [run_mjlab_s5000_smoke.py](run_mjlab_s5000_smoke.py)，已复制到 S5000。W1 若以源码目录交接，`WARP_MUSA_ROOT` 指向包含 `warp/` 和匹配 native 库的交接目录。若交接 wheel，可用 W2 venv 中的 pip `--no-deps` 安装该 wheel，再省略 `PYTHONPATH`。只将发布版本放在运行时 import 路径上。独立源码 checkout 用于审计。 [Warp cache 配置](https://nvidia.github.io/warp/v1.15/api_reference/_generated/warp.config.kernel_cache_dir.html)

```bash
cd /tmp/s5000-mjlab-w2
export MUSA_VISIBLE_DEVICES=2 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=disable
export WARP_CACHE_PATH="$PWD/cache/warp" XDG_CACHE_HOME="$PWD/cache"
venv/bin/python run_mjlab_s5000_smoke.py --mode cpu

# WARP_MUSA_ROOT 由 W1 的交接产物位置确定。
PYTHONPATH="$WARP_MUSA_ROOT" venv/bin/python run_mjlab_s5000_smoke.py --mode all
```

`--mode parity` 逐步比较相同初始状态和控制输入下三个模型的 `qpos` 和 `qvel`，报告峰值绝对误差与容差比，默认 `atol=0.005`、`rtol=0.02`。`--mode ppo` 使用 64 个环境、30 轮 PPO、每轮 32 个 rollout step。它检查训练奖励和最终参数有限、参数确实更新，并要求同一种子下的确定性评估均值有正增益。FPS 是 61,440 个环境步除以同步后的训练耗时，含 PPO 更新和奖励监测。阈值和训练轮数是冒烟默认值，仍需用 S5000 实测校准。

也可通过补丁后的正常 MjLab CLI 运行同一 Cartpole 任务。如下命令假设已在上述 shell 设置缓存、mask 和 Warp 路径。

```bash
MJLAB_USE_MUSA=1 PYTHONPATH="$WARP_MUSA_ROOT" \
  venv/bin/python -m mjlab.scripts.train Mjlab-Cartpole-Balance \
  --env.scene.num-envs 64 --agent.logger tensorboard --agent.max-iterations 30
```
