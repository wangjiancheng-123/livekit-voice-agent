# 实施状态

| 任务 | 状态 | 范围 |
| --- | --- | --- |
| 旧版审查 | implemented | 检查 `app.py`、VAD、ASR、LLM、TTS、会话入口。旧版 WebSocket 路径在原目录，LLM 改从 `DASHSCOPE_API_KEY` 读凭证。当前工作区没有 Git 元数据。本机的系统 Python 缺少旧版依赖，旧版没有做真实模型基线。 |
| 有界任务和协议 | implemented / mock-tested | 输入背压、最终 ASR 并行于收音、原子数据包、单 writer、短期房间令牌、失败关闭、进度与连接代次校验。 |
| 动态 EOT | implemented / local-tested | LiveKit 本地 mini 模型与中文规则联合判断，支持固定阈值和纯规则模式。仍需用标注语料评估抢答率。 |
| 播放和打断 | implemented / mock-tested | 播放控制、短窗暂停、超时恢复、确认后取消、完整片段对齐；真实设备回声、双讲和停声时延为 blocked。 |
| 会话恢复和有效历史 | implemented / mock-tested | 内存 store、恢复凭证、客户端代次栅栏、回收/删除接口。跨进程或 Redis 恢复为 planned。 |
| 服务端及浏览器 SDK | implemented / real-tested | 本机 LiveKit 验证原生 WebRTC 助手音轨和浏览器订阅，也验证了 PCM 模式的 AudioWorklet。历史十路并发结果见跑测报告。 |
| 模型提供方 | implemented / local-tested | 流式 Paraformer、可选 faster-whisper、Silero、千问和 Edge TTS。真实模式需要本地 ASR 权重和 LLM 凭证。Edge TTS 每段独立合成，MP3 增量解码为 PCM。 |
| 可观测性 | implemented / mock-tested | 日志不包含转录、历史、模型密钥或 PCM。分阶段累积分位数、取消/溢出/失败/恢复计数。没有真实端点标注，旧版与新版真机时延为 N/A。 |
| 扩展部署 | planned | Redis、LiveKit Agents Job 分发、多租户身份、长期峰值压测、弱网/真实设备评估。 |

旧版曾包含硬编码的 DashScope 凭证。源码已切换到环境变量，应在供应商处撤销或轮换原凭证。本工作区没有 `.git`，无法核查历史版本或生成 Git 提交。旧版已有产物、备份或历史发布包中的凭证需要按原存放位置处理。
