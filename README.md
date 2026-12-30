# LiveKit 中文实时语音助手

一个可本地运行的中文 Voice Agent。浏览器通过 LiveKit 发送麦克风音轨，Python 服务负责流式语音识别、话轮判断和打断，再把千问生成的文字逐段合成为语音。适合在同一套应用里研究语音交互延迟、调试打断规则和替换模型。

## 架构

```mermaid
flowchart LR
    Mic["浏览器麦克风"] -->|"WebRTC 音轨"| Audio["LiveKit → 16 kHz 单声道 PCM"]
    Audio --> VAD["Silero VAD · 32 ms 分帧"]
    Audio --> ASR["流式 Paraformer"]
    VAD --> Turn["动态尾点与打断"]
    ASR -->|"Partial"| Turn
    Turn -->|"确认话轮结束"| ASR
    ASR -->|"Final"| LLM["千问 · 流式 SSE"]
    LLM -->|"可选工具请求"| Agent["AgentLoop · 四则运算与时区查询"]
    Agent -->|"本轮工具结果"| LLM
    LLM -->|"原始模式文本"| TTS["按边界切分 · Edge TTS"]
    Agent -->|"TextEvent"| TTS
    TTS -->|"24 kHz PCM"| Output["LiveKit AudioSource"]
    Output -->|"WebRTC 助手音轨"| Player["浏览器音频元素"]
    Output -->|"完整片段出队"| History["提交对话历史"]
    TTS -->|"可选 PCM 数据通道"| Worklet["AudioWorklet"]
    Worklet -->|"已消费采样数"| History
```

## 技术亮点

| 模块 | 实现 |
| --- | --- |
| **流式 ASR** | Paraformer 每个话轮独立维护缓存，按 480 ms 音频块接收新增数据。尾点确认后用同一个会话处理剩余音频并定稿。应用启动时预热模型，也可切换为 faster-whisper CPU。 |
| **动态尾点** | Silero 检出停顿后，LiveKit 本地 mini 模型用最近约 2 秒音频和话轮长度预测结束概率。中文续接词优先延长等待，模型结果可将等待调整到配置的上下限。 |
| **两阶段打断** | 播放中检测到约 128 ms 人声时先短暂暂停。ASR 文本用于识别打断指令、过滤短附和，并确认是否取消原回复。证据不足时可以恢复播放。 |
| **流式生成与合成** | LLM 生成和 TTS 消费由两个异步任务通过有界队列衔接。首段文本沿标点等合法边界提交，PyAV 将 Edge 返回的 MP3 增量解码为 PCM。 |
| **播放对齐与追踪** | 默认模板使用 WebRTC 助手音轨，服务端按完整片段出队提交历史。PCM 模式使用 AudioWorklet 回报已消费采样位置。连接代次和回复代次用于过滤过期事件。服务端记录 Trace ID 与阶段耗时。 |

当前版本使用混合的单声道麦克风输入。浏览器会请求回声消除和降噪，应用暂未接入旁人语音隔离或目标说话人识别。会话历史存储在内存中，适合本地和单进程部署。

## 尾点和播放设置

在本地 `.env` 设置以下选项，修改后重启应用。新建配置使用 `hybrid` 和 `webrtc`，旧配置缺少这些字段时沿用规则尾点和 PCM 播放。

| 设置 | 行为 |
| --- | --- |
| `EOT_MODE=hybrid` | 本地 CPU 推理，需 Python 3.12–3.14 和 `livekit-local-inference==0.3.2`。静音达到约 224 ms 发起预测，用户继续说话时丢弃旧结果。模型尚未返回时使用规则。 |
| `EOT_MODE=rules` | 使用停顿统计、句尾能量、音高和 Partial 规则。设置非零 `EOT_FIXED_MS` 可优先使用固定等待时间。 |
| `PLAYBACK_MODE=webrtc` | 服务端发布助手音轨，浏览器直接订阅。暂停会停止送帧，确认打断时清空发送队列。历史以服务端音频队列为准，浏览器和设备仍可能有缓冲。 |
| `PLAYBACK_MODE=pcm` | 使用可靠数据通道和 AudioWorklet。需要浏览器逐段确认播放进度时选此模式。 |

两种播放模式使用同一套中文打断规则。通过 `/readyz` 查看模式，通过 `/api/metrics` 查看 `eot_inference`、`eot_silence` 和播放指标。WebRTC 的 `turn_to_track_drained` 量到服务端出队，PCM 的 `turn_to_playback_end_ack` 量到浏览器确认。

## 可靠性回归

重连时旧连接立即失效，网关在后台限时回收。每条回复单独记录工具状态，取消等待后仍在运行的任务不会被当成已停止。Edge TTS 按连接、首包、流内空闲、重试预算和整段分别计时，收到 MP3 后禁止重试。配置及状态说明见[架构文档](docs/ARCHITECTURE.md)。

用模拟 SSE 连续生成 40 个分段，单个 LLM 槽位，延迟 TTS 120 ms。每组 10 次，测量第二个请求从启动到取得首文本的中位数。旧队列容量为 3，新队列以单次回复字符预算为上限。

| 场景 | 原始模式旧 / 新 | Agent 模式旧 / 新 |
| --- | ---: | ---: |
| 短包，未填满播放窗口 | 132.3 / 0.39 ms | 136.8 / 0.38 ms |
| 60 ms 音频包，客户端不确认播放 | 5132.5 / 0.30 ms | 5138.3 / 0.34 ms |

第二组旧版在 5 秒发送等待超时后释放槽位，新版在播放仍阻塞时已读完 SSE。结果仅反映本地模拟调度。真实 Edge 短句前后各 3 次全部成功，首 PCM 中位数分别为 1695 和 1197 ms。样本不足以证明网络延迟改善。

## 实测延迟与失败率

可靠性调整前，在 Windows 本机连续测试两组固定文本，独立调用 Edge TTS 各 12 次，均完成。短句和长句的首个 PCM 中位数分别为 1.68 秒、1.32 秒。浏览器联调通过测试音轨输入同一段中文问句，使用真实千问、Paraformer、LiveKit 和 Edge TTS，采用 PCM 播放模式。

| 模式 | 完成 / 尝试 | 首包中位数 | 录音结束到首次播放确认中位数 | 完整播放中位数 |
| --- | ---: | ---: | ---: | ---: |
| 原始 | 9 / 10 | 4.42 s | 6.02 s | 15.36 s |
| Agent | 6 / 10 | 6.39 s | 7.95 s | 12.61 s |

首包和首次播放确认包含后续失败但已到达相应阶段的样本。完整播放仅统计完成的回复。两组各 10 次，生成文本和网络波动不同，无法据此归因于 Agent 开销。首包前的 WebSocket 断开及重试、单段合成的 20 秒总期限是本轮的主要问题。测试使用无头浏览器，没有实体麦克风和扬声器测量。[逐次结果、测量口径与代码审查](docs/AGENT_REVIEW.md)

### 历史基线

以下为引入混合尾点和 WebRTC 下行前的 PCM 基线。Windows 本机，RTX 3060 Laptop 6 GB。同一段 2.09 秒合成中文问句，经浏览器麦克风测试轨、LiveKit、真实 ASR、千问和 Edge TTS。

| 指标 | Whisper small CPU INT8，3 次成功的中位数 | Paraformer GPU，1 次完整测试 |
| --- | ---: | ---: |
| 服务端确认尾点 → 最终转写 | 2.70 s | 93 ms |
| 测试语音结束 → AudioWorklet 开始消费回复采样 | 5.80 s | 3.63 s |

这是一组本机联调结果。Paraformer 这一轮的 Edge TTS 首包为 2.00 s。正式评估还需要更多真实语料、连续对话、噪声场景和设备录音。此前另有一次 Whisper 连续提问在最终识别阶段失败，未纳入成功样本统计。

## 快速启动（Windows）

需要 [uv](https://docs.astral.sh/uv/getting-started/installation/)、Node.js 22.12+ 或 24 LTS，以及 [LiveKit Server Windows x64](https://github.com/livekit/livekit/releases)。将项目放在 D 盘，解压 LiveKit 的 `livekit-server.exe` 到项目的 `.livekit` 目录。在项目根目录运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

脚本会在项目目录内准备 Python、安装锁定依赖、构建前端并生成本地 `.env`。默认是演示模式，用固定转录和提示音验证链路。另开两个终端，在第一个终端启动 LiveKit。

```powershell
powershell -ExecutionPolicy Bypass -File .\start-livekit.ps1
```

在第二个终端启动应用。

```powershell
.\.venv\Scripts\python.exe -m uvicorn voice.app:create_app --factory --host 127.0.0.1 --port 8000
```

打开 [http://localhost:8000](http://localhost:8000)，连接麦克风并说一段话。使用 `127.0.0.1` 访问时，将 `APP_ORIGIN` 同步改为该地址。如果本机有多块网卡，可向 `start-livekit.ps1` 传入 `-NodeIp` 指定 ICE 候选 IP。

### 启用真实模型

建议使用 D 盘的 Python 3.12，初始化依赖时可向 `setup.ps1` 传入 `-Python` 和解释器路径。选定该环境后，安装与显卡驱动兼容的 [PyTorch 和 torchaudio](https://pytorch.org/get-started/locally/)，以及 `silero-vad==6.2.0`。使用 Paraformer 时再安装 `funasr==1.3.0`，下载 [官方流式权重](https://huggingface.co/funasr/paraformer-zh-streaming) 到本地 `.models/paraformer-zh-streaming`，目录内包含 `model.pt`、配置、词表和前处理文件。

在本地 `.env` 填写下列设置。千问凭证仅由 Python 服务读取，仓库模板中的 `LLM_API_KEY` 留空。

```dotenv
VOICE_MODE=real
ASR_PROVIDER=paraformer
PARAFORMER_MODEL=.models/paraformer-zh-streaming
PARAFORMER_DEVICE=cuda:0
LLM_MODEL=qwen3.7-flash
AGENT_ENABLED=true
LLM_API_KEY=
TTS_PROVIDER=edge
EDGE_TTS_VOICE=zh-CN-XiaoxiaoNeural
```

- 无 CUDA 时可选择 `PARAFORMER_DEVICE=cpu`。使用 Whisper 时安装 `faster-whisper`，设置 `ASR_PROVIDER=whisper`，并填写 `WHISPER_MODEL` 指向 CTranslate2 模型目录。
- Edge TTS 需要联网，使用 Edge 时 `TTS_API_KEY` 可留空。
- 已按项目的 Conda 目录布局安装到 `D:\conda\envs\test` 时，可用 `start-app.ps1` 启动，或通过 `-CondaEnv` 指定环境目录。

### 语音工具调用

在本地 `.env` 设置 `AGENT_ENABLED=true` 并重启 Python 服务。通过 `/readyz` 确认生效。设置为 `false` 或省略该项时使用原有 `chat()`。真实模式可试说“请计算十七乘以六”或“东京现在几点”。演示模式只提供固定回复。

每条回复独立运行 [AgentLoop](agent/loop.py)，串行执行四则运算和时区查询。模型的工具请求与结果只存在于本次调用的上下文中。文本经 [分句和过渡语处理](voice/agent_speech.py) 后进入原有 TTS 队列。过渡语由模型在本轮直接生成，可能多用一次 TTS 合成。完成声明通过提示词约束和常见表达过滤，仍可能漏掉新的措辞。

PCM 模式按浏览器确认的完整播放片段写入历史。WebRTC 模式以服务端音轨排空为准。确认打断会取消当前回复的模型流、工具等待和合成任务。异步取消依赖工具配合，已经启动的外部操作需要工具自身支持停止或撤销。

### 异步音乐任务

在本机启动独立的 ACE-Step 服务后，设置 `AGENT_ENABLED=true`、`PARAFORMER_DEVICE=cpu` 和 `MUSIC_SERVICE_URL=http://127.0.0.1:18736`，重启 Voice Agent。留空音乐地址可关闭这组工具。通过 `/readyz` 查看工具是否启用，通过音乐服务的 `/health` 查看服务状态。

可以说“请生成一首十五秒的轻快钢琴纯音乐”“刚才的音乐生成进度怎么样了”“取消刚才的音乐任务”。人声歌曲需要歌词。每次查询只发一次请求，成功后可以在浏览器下载 WAV。打断播报不会取消音乐任务。

这台 16 GB 机器在共存测试中出现过 Windows 内存耗尽。运行前请先查看[启动说明、资源证据和测试范围](docs/MUSIC.md)。

## 阅读代码与测试

| 路径 | 内容 |
| --- | --- |
| [`voice/gateway.py`](voice/gateway.py) | 房间连接、麦克风订阅和媒体入口 |
| [`voice/turn.py`](voice/turn.py) | 动态尾点、打断规则与文本切分 |
| [`voice/endpoint.py`](voice/endpoint.py) | LiveKit 本地尾点预测、异步撤销与指标 |
| [`voice/streaming_asr.py`](voice/streaming_asr.py) | Paraformer 增量推理和话轮缓存 |
| [`voice/runtime.py`](voice/runtime.py) | 会话状态、生成与播放调度 |
| [`web/playback.js`](web/playback.js) | 浏览器 PCM 播放及进度事件 |
| [架构和协议](docs/ARCHITECTURE.md) | 音频格式、事件协议、会话隔离和背压 |
| [Agent 审查与测试报告](docs/AGENT_REVIEW.md) | 三阶段变更、失败恢复、Edge TTS 分项计时与逐次结果 |

```powershell
.\.venv\Scripts\python.exe -m pytest -q
npm test
```

`/healthz` 检查进程存活，`/readyz` 检查前端和 LiveKit 连通性，`/api/metrics` 提供 ASR、LLM、TTS 和播放阶段统计。
