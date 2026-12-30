# 第四阶段音乐任务与实测

## 运行方式

独立服务的源码位于 ACE-Step 的 `feature/voice-music-service`。在 Windows PowerShell 中执行以下命令，沿用已有 WSL 环境和离线权重。只运行一个工作进程。

```powershell
wsl.exe -d Ubuntu-24.04 -- bash -lc 'cd /mnt/d/sonicmelos1 && ~/venvs/acestep-triton/bin/python -B -m uvicorn voice_music3060:app --host 127.0.0.1 --port 18736 --workers 1 --no-access-log'
```

Voice Agent 的本地 `.env` 配置如下，保留现有千问凭证和本地语音模型路径。音乐配置默认关闭。启用音乐时强制 Paraformer 使用 CPU。先检查 Windows 物理内存及提交额度。若余量不足，可暂时将音乐地址留空，单独运行语音服务。

```dotenv
VOICE_MODE=real
AGENT_ENABLED=true
LLM_MODEL=qwen3.7-flash
ASR_PROVIDER=paraformer
PARAFORMER_DEVICE=cpu
MUSIC_SERVICE_URL=http://127.0.0.1:18736
```

在 Voice Agent 项目目录执行 `npm run build`，分别启动 `start-livekit.ps1` 和 `start-app.ps1`。浏览器使用既有会话连接。音乐服务的 `GET /health` 检查进程，`model_loaded` 在首次任务加载完成后变为 true。

## 数据流与取消

```text
浏览器 → LiveKit → Paraformer → 千问 SSE → AgentLoop → ToolExecutor
                                               ↓
                                  MusicClient → WSL HTTP /tasks
                                               ↓
                                  有界队列 → 单 GPU 工作线程
                                               ↓
                             Text Encoder → INT8 DiT → VAE → WAV
                                               ↓
   会话任务索引 ← 真实任务状态 → 程序生成通知 → TTS → 播放确认
   成功结果 → 浏览器下载按钮 → Voice Agent 校验会话 → 读取 WAV
```

`generate_music` 需要风格、5 至 30 秒的整数时长和纯音乐标记。人声需要歌词。查询与取消可省略任务标识，默认使用当前会话最近一次提交。工具只在 Agent 模式启用。服务端通过独立的随机归属标识校验任务，浏览器通过原会话恢复凭证校验下载权限。任务记录与已播放文本分开存放。

每次提交生成一个稳定的 UUID，发出请求前就写入会话记录。服务端以请求标识作为任务 ID，重复请求按归属和内容去重。超时或响应不明确时，工具返回 UNKNOWN，保留原标识供后续查询。同一会话中相同参数的未确认提交会被拦截。后台 HTTP 请求通过 shield 与当前语音等待分离。迟到结果可更新原会话任务记录，不能向旧回复补发文本或写入已播放历史。

程序在音乐工具返回后结束该轮 LLM 流，用服务端的状态和阶段选择通知。没有额外的音乐状态轮询。可见状态包括 queued、running、succeeded、failed、cancel_requested 和 cancelled。运行时额外区分 loading_model 和 rendering。未生成百分比。排队任务可直接撤销，运行中取消等待底层调用退出并同步 GPU，随后丢弃结果。播放打断只终止语音任务。取消指令还需要当前用户文本明确指向音乐任务，规则可能漏掉含糊说法。

## 测试记录

以下是这台 RTX 3060 Laptop GPU 6 GB、Windows 物理内存 16163 MiB 机器的实测。音乐服务在 Ubuntu-24.04 WSL 使用原 `acestep-triton` 环境，语音服务使用 Windows D 盘 `test` 环境。WSL 可用内存上限约 9945 MiB，Swap 8192 MiB。

| 场景 | 结果 | Windows 最低可用物理内存 | WSL 最低可用内存 | Swap 峰值 | Windows CPU 平均 / 峰值 |
| --- | --- | ---: | ---: | ---: | ---: |
| 首次共存，HTTP 直接提交 | 音乐模型加载 33.863 秒，随后 RuntimeError。语音合成因 metrics 未初始化失败，已修复 | 1 MiB | 6544 MiB | 34 MiB | 52.9% / 100% |
| 独立真实音乐推理 | 15 秒纯音乐成功，模型加载 18.768 秒，推理 60.728 秒 | 2 MiB | 4579 MiB | 34 MiB | 34.3% / 100% |
| 先预热音乐模型 | 加载 18.399 秒，语音服务卡在启动阶段，无任务提交 | 2 MiB | 6568 MiB | 34 MiB | 40.2% / 100% |
| 修复后共存，HTTP 直接提交 | 浏览器完成一次问答。音乐模型加载 29.069 秒，随后采样及 HTTP 查询超时 | 39 MiB | 6515 MiB | 34 MiB | 53.7% / 99.93% |

Windows 通过 GlobalMemoryStatusEx 和 GetSystemTimes 采样，WSL 读取 /proc/meminfo 和进程状态。独立推理期间 Windows 通过 nvidia-smi 总量减空闲量采得整卡峰值 3548 MiB，WSL 通过 CUDA mem_get_info 采得峰值 4315 MiB，两个采样口径不同。PyTorch 峰值分配 3181.6 MiB，保留 3252 MiB，WSL 进程 RSS 高水位 9322 MiB。共存实验未获得完整 GPU 推理阶段的显存峰值。

生成文件为 48 kHz 双声道 FLOAT WAV，720000 帧，时长 15.000 秒。全部数值有限，绝对峰值 0.989796，RMS 0.083010。运行时记录 `lm_loaded=false`、`nano_worker=false`、`int8=true`。未进行听感或歌词准确度评估。

最后一次共存测试在音乐加载期间由无头 Edge 注入 2.09 秒测试语音，真实 LiveKit、Paraformer、千问和 Edge TTS 完成一次普通问答。最终识别耗时 438 ms，LLM 首文本 625 ms，TTS 首 PCM 2204 ms，录音结束至首播放确认 4350 ms，至完整播放 11190 ms。Paraformer 模型参数位于 CPU，Silero 使用 CPUExecutionProvider，语音进程未初始化 CUDA。混合尾点使用本地 EOT，未单独测得该模型的设备或推理时间。未使用实体麦克风或扬声器。

最后一次 Windows 提交额度最低仅 93 MiB，PowerShell 报 System.OutOfMemoryException，采样进程无法继续，WSL 健康检查超时。原始本地采样和日志保存在被 Git 忽略的 `.smoke` 目录。不能据此断定具体 CUDA 错误。测试未证明两服务能在该机器上稳定同时推理。

模拟测试覆盖任务管理、语音打断、跨轮查询、任务归属、网络超时、迟到结果和取消。真实千问文本测试使用模拟音乐服务，普通对话没有调用工具，生成、查询、取消依次选择了三个工具。一次测试发现模型直接说已取消却未发请求，已增加程序兜底和相应回归测试。独立音乐推理和浏览器问答为不同实验。尚未完成从语音请求到真实 ACE-Step 成品的全链路验证。

## 限制

任务索引仅在进程内有效，服务重启后不能凭会话恢复旧索引。音乐服务的任务记录上限为 128 条，Voice Agent 每会话最多 32 条。输出文件保留在本地，需要单独管理。建议先解决物理内存与提交额度问题，再验证连续生成、真实打断和实体设备体验。
