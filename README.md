# Qwen3-TTS Studio V2.0

基于原来的单文件命令生成器，增加本地 Python HTTP 服务、生成队列与音色样本库。无需 Node.js、Flask 或 FastAPI；服务端只使用 Python 标准库，并调用你已安装的 MLX-Audio CLI。

完整环境依赖、安装步骤、全部模型与下载链接见 [依赖环境与模型下载指南](依赖环境与模型下载指南.md)。

## 启动（macOS Apple Silicon）

1. 解压 ZIP，在终端进入 `qwen3-tts-studio` 目录。
2. 激活已安装 MLX-Audio 的 Python 环境，例如：

```bash
source ~/AI/QwenAudio/.venv/bin/activate
python server.py
```

如果虚拟环境不在此路径，换成你实际使用的路径。也可直接执行：

```bash
bash start.sh
```

启动脚本优先使用 `QWEN_PYTHON` 环境变量，然后使用已激活的虚拟环境、项目上级目录的 `.venv/bin/python`，再尝试 `~/AI/QwenAudio/.venv/bin/python`，最后尝试系统 Python。找不到 MLX-Audio 会明确提示。

3. 浏览器打开 <http://127.0.0.1:8766>（不是直接双击 index.html）。
4. 选择内置音色 / 设计音色 / 克隆音色，填写文案、自定义音色名称，点击生成音频。
5. 在下方历史查看状态、日志、音频播放器、下载、收藏与配置复用。

如果端口冲突：`python server.py --port 8767`。输出目录也可自定义：`python server.py --output-dir ~/AI/QwenAudio/studio-outputs`。请勿同时启动多个服务实例写入同一输出目录。

## 生成与音色管理

- 三种模式及原有精度、语言、语速、instruct、格式、离线和日志选项均保留。
- 默认 BF16、WAV、合并音频。使用 `--join_audio` 时新版 CLI 输出 `音色名称.wav`；未合并则保留实际分段文件名。
- 选择「生成完成后浏览器试听」会尝试自动播放；浏览器自动播放限制可能要求手动点击播放器。流式模式为 Mac 本机扬声器播放，并强制保存文件（`--stream --save --play`），不是浏览器实时 PCM 流。
- 每个任务都有独立目录（UUID），重复名称绝不会覆盖之前的样本。任务顺序执行，每个任务通过独立 Python 子进程加载模型；目前未做模型常驻缓存。
- 点击「作为克隆参考」，自动切换到 Base 模型，填入参考音频的本地绝对路径与原文。检查实际音频与文本是否一致后再生成。未合并的多段文件不提供自动回填，以免参考文本不匹配。
- VoiceDesign 的同一提示词仍可生成不同声音；收藏喜欢的样本，之后通过 Base 复用。
- 外部参考文件请使用服务所在 Mac 的绝对路径（支持 `~`）；相对路径以项目目录为基准。仅使用本人或获得授权的音色。
- 首次调用未下载的模型可能触发下载；与原环境使用同一 Hugging Face 缓存与环境变量。若勾选离线模式，未缓存模型将报错。

## 语音转文字（Qwen3-ASR）

左侧第一个页签「语音转文字」可把音频 / 视频转成文字：

页签从左到右依次为：语音转文字、内置音色、设计音色、克隆音色、音色分析。

- 支持 WAV、MP3、M4A、FLAC、OGG、AAC、MP4、MOV、MKV 等，单文件不超过 100 MB、30 分钟。上传音频只写入本机临时目录，任务结束或失败后自动删除。
- 默认模型 `mlx-community/Qwen3-ASR-1.7B-bf16`，可切换 `Qwen3-ASR-1.7B-8bit`；`0.6B-8bit` 需本机已有缓存或联网首次下载。未缓存模型在强制离线环境下会显示「未缓存」并禁用。
- 语言可选自动检测，或指定中文、粤语、英语、德语、西班牙语、法语、意大利语、葡萄牙语、俄语、韩语、日语。
- 「上下文 / 热词」可填写人名、专有名词或领域词汇，提升识别准确率。
- 结果可在线编辑、复制、下载 TXT，或点「填入合成文本」直接带入 TTS 合成页签继续配音。
- 转写任务与 TTS、音色分析共用单 worker 串行队列；长音频会占用队列直到转写完成。

## 目录

```text
qwen3-tts-studio/
├── index.html             # 原页面扩展版
├── server.py              # HTTP API、队列、子进程执行、音频 Range 请求
├── asr.py                 # 语音转文字：上传、预处理、Qwen3-ASR 推理
├── voice_analysis.py      # 音色分析：Qwen2-Audio 听感描述与原创音色提示词
├── subtitle_alignment.py  # 强制对齐与 SRT/ASS/VTT/JSON/CSV/LRC 导出
├── start.sh
├── README.md
└── outputs/               # 首次运行自动创建
    └── <任务UUID>/
        ├── 音色名称.wav
        ├── generation.log
        └── metadata.json
```

`metadata.json` 保存名称、原文、模型、音色、指令、参数、状态、耗时、文件路径及收藏。服务重启后会恢复历史；中途退出的任务标记为中断，可复用配置后重新提交。备份整个 `outputs` 即可保留生成样本与历史。若迁移项目，历史音频路径会按新输出目录更新，但旧克隆参考路径/实际命令可能需要手动调整。

## API（本地）

- `GET /api/config`：Python 路径、MLX-Audio 安装检测及写入令牌
- `POST /api/jobs`：提交结构化任务，返回 202 和任务 ID
- `GET /api/jobs`：任务历史
- `GET /api/jobs/<id>`：任务详情和尾部日志
- `POST /api/jobs/<id>/favorite`：收藏状态（JSON `{ "favorite": true }`）
- `GET /api/audio/<id>/<filename>`：音频数据，支持 HTTP Range
- `GET /api/asr/config`：ASR 模型、语言、缓存与限制
- `POST /api/asr?filename=&language=&model=&offline=&context=`：上传音频（`application/octet-stream`），返回 202 和任务 ID
- `GET /api/asr/<id>`：转写状态与结果
- `GET /api/voice-analysis/config`、`POST /api/voice-analysis`、`GET /api/voice-analysis/<id>`：音色分析
- `GET /api/subtitles/<id>/<name>`：字幕与时间轴文件

服务仅监听 `127.0.0.1`，检查 Host、Origin 和写入令牌；命令在服务端从白名单参数构造，以 `subprocess.Popen` 参数数组执行，不接收任意 Shell 字符串。它是单机个人工具，不适合直接暴露公网或不可信用户。不要使用 Caddy 将其无鉴权公开。

## 兼容性及验证

基于 MLX-Audio 当前公开 CLI 的 `--model`、`--voice`、`--instruct`、`--ref_audio`、`--ref_text`、`--lang_code`、`--speed`、`--output_path`、`--file_prefix`、`--audio_format`、`--join_audio` 等参数构建。不同版本的参数支持与模型行为可能有变化。先运行 `python -m mlx_audio.tts.generate --help` 检查；如果失败，在页面查看后端日志。语速效果及 MP3/FLAC 编码、浏览器解码取决于当前模型和环境，建议优先使用 WAV。

已做 Python / JS 语法检查，以及模拟 MLX-Audio 子进程生成 WAV 的接口与页面联动测试。测试环境不是实体 Apple Silicon，未验证真实 Metal 推理和实际语音听感。

语音转文字另已在本机 MLX-Audio 0.6.9 环境验证：通过 HTTP 上传 8.24 秒中文 WAV，以默认 `Qwen3-ASR-1.7B-bf16` 离线完成真实推理并返回中文文本、语言和分段；现有 12 项 ASR / 音色分析单元测试通过，浏览器确认了最左侧页签和 BF16 默认选项。
