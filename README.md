# Image-Matting

基于 BiRefNet 的自动抠图监视程序：监控指定目录，对新放入的图片自动去背景并保存为透明底 PNG，支持多线程并发处理。

## 功能

- **监视目录**：将图片放入 `watch` 文件夹后自动触发抠图
- **仅保留结果**：处理完成后删除原图，只保留 `原名_nobg.png`
- **哈希与目录同步**：已处理记录只对应「当前目录内仍存在的 _nobg 文件」；若你删掉某张 _nobg 或清空目录，同一张原图再放进来会重新处理
- **多线程**：多张图同时放入时并行处理，大图不会阻塞后续文件（默认 4 线程）

## 环境要求

- Python 3.x
- 依赖见 `requirements.txt`（不固定版本，由 pip 安装最新）

## 快速开始

### 1. 虚拟环境（推荐）

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# 或 source .venv/bin/activate  # Linux/macOS
pip install -r requirements.txt
```

### 2. 放置模型

将 BiRefNet 模型放在项目下的 `BiRefNet` 目录（或修改 `watcher.py` 中的 `MODEL_PATH`）。模型文件已通过 `.gitignore` 排除，不会随仓库推送。

### 3. 运行

**方式一：双击脚本（Windows）**

```
run_watcher.bat
```

会自动激活 `.venv`、安装依赖并启动监视。

**方式二：命令行**

```bash
# 已激活 .venv 时
python watcher.py
```

**方式三：VS Code / Cursor**

- 选择解释器为 `.venv`
- 运行和调试 → 选择「Watcher」配置后 F5

## 使用说明

1. 启动后程序会先扫描 `watch` 目录内已有图片，未在记录中的会立即排队处理
2. 之后放入 `watch` 的新图会自动加入处理队列
3. 支持格式：`.jpg`、`.jpeg`、`.png`、`.webp`、`.bmp`
4. 输出统一为：`原名_nobg.png`（透明背景 PNG）
5. 若删除某张 `*_nobg.png`，该图对应的「已处理」记录会被清除，同一张原图再放进来会重新抠图

## 配置

在 `watcher.py` 顶部可修改：

| 变量 | 含义 | 默认 |
|------|------|------|
| `WATCH_FOLDER` | 监视目录 | `./watch` |
| `MODEL_PATH` | BiRefNet 模型路径 | `./BiRefNet` |
| `MAX_WORKERS` | 并发处理线程数 | `4` |

## 项目结构

```
Image-Matting/
├── watcher.py           # 主程序：监视 + 抠图 + 多线程
├── run_watcher.bat      # Windows 一键运行
├── requirements.txt    # Python 依赖（不锁版本）
├── processed_hashes.json  # 已处理记录（自动维护，可忽略提交）
├── watch/               # 监视目录（输入/输出）
├── BiRefNet/            # 模型目录（需自行放置，不随 git 推送）
└── README.md
```

## 说明

- 首次运行或目录清空后，同一张图再放入会被重新处理
- 模型权重未包含在仓库中，需自行下载并放入 `BiRefNet` 目录
