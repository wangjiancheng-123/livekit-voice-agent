# 实施状态

| 任务 | 状态 | 范围 |
| --- | --- | --- |
| 旧版审查 | implemented | 检查 `app.py`、VAD、ASR、LLM、TTS、会话入口。旧版 WebSocket 路径在原目录，LLM 改从 `DASHSCOPE_API_KEY` 读凭证。当前工作区没有 Git 元数据。本机的系统 Python 缺少旧版依赖，旧版没有做真实模型基线。 |
| 有界任务和协议 | implemented / mock-tested | 输入背压、最终 ASR 并行于收音、原子数据包、单 writer、短期房间令牌、失败关闭、进度与连接代次校验。 |
| 动态 EOT | implemented / mock-tested | 带固定阈值回退，规则可解释且有显式等待上限。标注数据、模型概率校准与等错误率对比为 planned。 |
| 播放和打断 | implemented / mock-tested | 播放控制、短窗暂停、超时恢复、确认后取消、完整片段对齐；真实设备回声、双讲和停声时延为 blocked。 |
| 会话恢复和有效历史 | implemented / mock-tested | 内存 store、恢复凭证、客户端代次栅栏、回收/删除接口。跨进程或 Redis 恢复为 planned。 |
| 服务端及浏览器 SDK | implemented / real-tested | 本机 LiveKit 验证真实 WebRTC 传输，浏览器验证真实 AudioWorklet。源音频及模型输出均为合成数据。十路同时连接时有握手超时，详见跑测报告。 |
| 模型提供方 | implemented / blocked | faster-whisper 本地 CPU、Silero、异步兼容 LLM。真实模式默认用免 Key 的 Edge TTS，将每段 MP3 增量解码为 PCM，也可配置兼容 Audio Speech 的语音服务。Whisper 权重和 LLM 凭证需另行配置。原生增量 ASR、双向增量文本 TTS 为 planned。 |
| 可观测性 | implemented / mock-tested | 日志不包含转录、历史、模型密钥或 PCM。分阶段累积分位数、取消/溢出/失败/恢复计数。没有真实端点标注，旧版与新版真机时延为 N/A。 |
| 扩展部署 | planned | Redis、LiveKit Agents Job 分发、多租户身份、长期峰值压测、弱网/真实设备评估。 |

旧版曾包含硬编码的 DashScope 凭证。源码已切换到环境变量，应在供应商处撤销或轮换原凭证。本工作区没有 `.git`，无法核查历史版本或生成 Git 提交。旧版已有产物、备份或历史发布包中的凭证需要按原存放位置处理。
