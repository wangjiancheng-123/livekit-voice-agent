# 架构与协议

```mermaid
flowchart LR
  User["浏览器麦克风"] -->|WebRTC 音轨| Room["LiveKit Room"]
  Room -->|16 kHz 单声道| VAD["分帧 / 会话独立 VAD / 动态尾点"]
  VAD --> ASR["局部及最终 ASR"]
  ASR --> Turn["话轮和打断控制"]
  Turn --> LLM["异步 LLM SSE"]
  LLM --> Commit["文本安全边界"]
  Commit --> TTS["分段合成 / 流式 PCM"]
  TTS -->|WebRTC 助手音轨| Browser["浏览器音频元素"]
  TTS -->|可选可靠 Data Packet| Room
  Room --> Player["AudioWorklet"]
  Player -->|累积已消费 PCM 采样| Room
  Room --> Store["有效历史 / TTL / 连接代次"]
```

传输使用 LiveKit RTC Python SDK 和 JS SDK 2.22.4。应用内的话轮控制是唯一决策入口。ASR 和 TTS 的资源容量由各适配器限制。输入、输出可并行处理。

混合尾点使用 LiveKit 本地推理库。每次连续静音达到 7 帧时，后台线程读取最近 62 帧和当前话轮总采样数。低于模型内置中文阈值时延长等待，否则使用下限。续接词规则优先。重新开口、话轮结束和断线都会使当前预测失效。

WebRTC 模式每个房间发布一条助手音轨。服务端用 100 ms 的 AudioSource 队列控制发送速度，暂停时阻止后续送帧，取消时清空队列。完整片段出队后才写入历史。发送队列无法确认浏览器实际听到的内容。下文的 PCM 数据包、播放 ACK 和 AudioWorklet 缓冲仅适用于 `PLAYBACK_MODE=pcm`。

## 连接与状态

`POST /api/session` 接受空对象或 `{session_id,resume_token}`，响应是本次房间 token、房间 URL、逻辑会话 ID、物理连接 ID 与单调递增的 `connection_version`，以及恢复凭证。LiveKit token 的签发有效期为五分钟，只能加入本次的私有房间。浏览器发布麦克风及数据；服务端身份订阅音轨、发送定向数据。恢复凭证保存在单标签页 `sessionStorage`，服务端只存 SHA-256 摘要。每次恢复建新房间，并关闭原连接及任务。若标签页被复制并带有同一份凭证，最后一次连接将接管该会话。新会话使用独立标签页且不复制会话凭证，或先用「清除会话」删除旧会话。

连接建立后由 `hello → session_ready` 握手，活跃端每 10 秒发送 `ping`，重复 `hello` 幂等。SFU 正在重连、用户离开或看门狗超时会结束本代，浏览器退避重连。旧房间的音频以及无法确认的累计状态会放弃。删除使用同一凭证调用 `DELETE /api/session`。

- 输入从空闲，经三帧确认转到讲话，先保留最多十帧 pre-roll；低于 VAD_OFF 时统计静音。EOT 规则使用静音、语音时长、已确认句中停顿、句尾能量和可得的音高、部分文本稳定度及中文续接规则。规则输出是静音等待时间。20 秒上限会显式结束当前输入并在客户端提示。
- 输出在生成、播放、暂停、取消、完成之间变化。重叠输入先做短窗声学暂停，短的语音候选或证据不足时恢复，暂停自动恢复上限 750ms；短指令或具有足够语音证据的内容才可确认打断。判断仍会受扬声器回声、背景说话与 ASR 误差影响。
- 音频队列最多 25×32ms，SDK 缓冲最多 32 帧并监控溢出，待处理最终识别队列上限 2。Paraformer 在尾点后等待当前增量推理，再用同一话轮缓存处理剩余音频。Whisper 使用整句 PCM。转录慢时，下一句继续接收。
- LLM/TTS 通过大小为 3 的文本队列并行，任一任务失败由 TaskGroup 取消另一任务。发送端按连接串行发送，PCM 在途窗口为 800ms，播放端缓存上限为 1 秒并在约 120ms 水位起播。音频发送等待 ACK，超时会结束回复。上游文本和回复时长有独立上限。

## Data Packet v1

Topic 为 `voice.v1`。客户端命令使用 UTF-8 JSON（最大 1024 字节），携带 `v`、`type` 和 `connection_version`。音频反馈包括 `playback_progress` 和 `playback_end`，使用 `response_id`、累计源端域采样数 `samples` 和累计 `underruns`。重复、倒退、超范围、跨房间和过期响应的 ACK 都会被忽略或拒绝。控制命令按参与者每秒最多 35 条。

服务器下发单个原子数据包。开头为 2 字节大端 JSON 长度，随后是 JSON Header，`tts_audio` 附加 PCM 字节。整包上限 8192 字节。通用头包含协议版本、连接 ID、连接代次、类型。话轮相关事件按需携带 `utterance_id`、`turn_id`、`response_id`、`request_id`、`trace_id`，服务器阶段日志带 `span_id`。

| 事件 | 内容 |
| --- | --- |
| `session_ready` | 逻辑会话、恢复标记、显示用的最近消息摘要 |
| `speech_start`、`speech_end`、`speech_ignored` | 输入编号和状态，长输入结束时包含 `limit` |
| `asr_partial`、`asr_final` | 文本和识别请求 ID，正式输入带话轮 ID |
| `response_start`、`llm_delta` | 新回复代次、增量文本 |
| `tts_audio` | 递增的 `seq/chunk_id`、`segment_id`、Unicode 字符区间 `text_span`、回复内起始采样位置、样本数、PCM16LE 单声道 24kHz |
| `pause_audio`、`resume_audio`、`stop_audio` | 操作当前回复，暂停保留待放采样，停止丢弃 |
| `tts_end`、`response_done` | 前者表示所有采样已发送，后者表示服务端已收到浏览器完整播放确认 |
| `error` | 固定错误代码，不传上游响应或凭证 |

浏览器逐包验证发送者、连接代次、回复代次、序号和采样位置，并使用文本节点显示文字。服务端只有在一个合成文本片段的全部采样被 ACK 后，才把这个片段写入有效历史。已播放到一半的片段以及发生打断后尚未到达的 ACK 可能被保守舍弃。AudioWorklet 采样消耗衡量浏览器渲染位置，设备缓冲、用户静音以及实际听清与否都需要闭环音频测量。回复 PCM 走 SCTP 可靠数据通道，链路丢包时有排队或重传，弱网表现需要独立测试。

历史按完整话轮和字符预算截取，字符预算是 token 的近似约束。实时音频、推理状态和任务只在 worker 内存，诊断日志以阶段、ID、耗时与状态为主。部署者控制代理、SFU 及外部供应商的日志和保留策略。
