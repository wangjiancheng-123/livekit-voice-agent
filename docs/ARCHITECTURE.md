# 架构与协议

```mermaid
flowchart LR
  User["浏览器麦克风"] -->|WebRTC 音轨| Room["LiveKit Room"]
  Room -->|16 kHz 单声道| VAD["分帧 / 会话独立 VAD / 动态尾点"]
  VAD --> ASR["局部及最终 ASR"]
  ASR --> Turn["话轮和打断控制"]
  Turn --> LLM["异步 LLM SSE"]
  LLM -->|可选工具调用| Agent["AgentLoop / 串行工具执行"]
  Agent -->|本次回复的工具结果| LLM
  LLM -->|原始模式文本| Commit["TextCommit 分句"]
  Agent -->|TextEvent| Commit
  Commit -->|有界回复队列| TTS["分段合成 / 流式 PCM"]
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
- LLM/TTS 并行，每条回复的文本队列容量等于 1600 字符上限。每个分段至少含一个字符，因此音频背压期间仍可读完限长 SSE 并释放 LLM 槽位。客户端数据发送仍有独立超时。PCM 在途窗口为 800ms，播放端缓存上限为 1 秒并在约 120ms 水位起播。音频发送等待 ACK，超时会结束回复。

## Agent 执行与异常恢复

`AGENT_ENABLED=false` 使用 `Real.chat()`，由 Provider 添加系统提示词。开启后，`Connection.generate_agent()` 将 `Session.messages()` 的快照交给 `AgentLoop.run()`。每次运行新建上下文，只添加一次系统提示词。工具请求和结果属于本次回复，下一次回复仅从用户输入与确认播放的助手文本重建历史。

1. `_chat_data()` 持有一个 LLM 槽位并读取千问 SSE。工具参数按 index 拼接，只有收到合法的 `finish_reason=tool_calls`、`[DONE]` 并验证整批调用后才可执行。两种模式都将未收到 `[DONE]` 的 EOF 视为失败。已播完的片段可能已经写入历史。
2. `AgentLoop` 先关闭本轮流并释放槽位，再逐个执行工具。工具名、JSON 参数及 Schema 由 `ToolExecutor` 校验。结果按 `tool_call_id` 回填私有上下文，每次调用默认限时 5 秒。最多 4 轮，每轮最多 256 个输出 token，总预算 1024。流式服务省略用量时按请求上限扣减。
3. 只有 `TextEvent` 进入语音分句。模型是否主动说过渡语、是否准确陈述工具状态由提示词引导。程序只对工具边界处的未完成句子使用过渡语白名单。已经分出的完整句子按常见结果表达暂存，其他句子仍可提前播放。该过滤无法验证语义，详见[审查报告](AGENT_REVIEW.md)。
4. `reply()` 的 TaskGroup 管理生成和合成，确认打断使当前 Response 失效并取消两个任务。暂停只影响播放，生成可能继续到队列满。工具在等待首包之前也能被打断。取消依赖协程配合，外部操作需自行支持停止。连接代次、回复对象以及播放 ACK 共同约束迟到数据。
5. SSE 或合成失败时取消同组任务，向客户端发送停止和错误事件。播放设备报告 `playback_error` 时先标记连接关闭。重连、删除和回收在锁内同步撤销旧代并更新映射，关闭由后台任务执行。回收器每秒检查一次。连接任务等待上限 1 秒，SDK 连接、音轨和房间分别等待最多 1、2、5 秒。服务关闭最多等待网关回收 10 秒。超时仅终止等待，迟到任务继续受代次隔离。

SSE 使用空行分隔事件，同一事件的多行 `data:` 以换行拼接，单事件上限 16 KiB。跨轮重复 `call_id` 会在执行前拒绝整批新调用。每条回复保存独立的 `ToolExecution` 表，取消和迟到结果不会写入下一条回复。

| 状态 | 含义 |
| --- | --- |
| PENDING / RUNNING | 等待串行调度 / 已启动处理协程 |
| SUCCEEDED / FAILED | 已收到有效结果 / 明确失败或参数拒绝 |
| CANCELLED | 尚未启动即撤销，或确认本地处理任务已取消 |
| UNKNOWN | 已取消等待但处理协程仍运行，或外部结果无法确认。迟到成功不会覆盖此状态。 |

外部工具注册时声明 `external=True`，处理函数收到私有参数 `execution`，可设置 `external_task` 供观察。未提供句柄或句柄已取消时 `external_running` 为未知。已登记的任务尚未完成、被取消或以异常结束时，即使处理函数返回字典，结果也记为 `UNKNOWN`。即使处理协程已退出，也不能推断远端已停止。程序生成的失败提示依据全部调用状态，部分成功不会覆盖先前的失败。模型文本的措辞仍受提示词和有限的表达过滤影响。

## 合成与计时边界

每段 Edge TTS 都新建 WebSocket。首个 MP3 音频块经 PyAV 解析、解码和重采样，积累 1440 个采样后输出 60 ms 的 PCM。末尾允许短包。默认 20 秒合成期限覆盖等待 TTS 槽位、连接、重试、解码、发送和窗口背压。后续分段重新计时。

| 配置 | 默认秒数 | 计时范围 |
| --- | ---: | --- |
| `TTS_CONNECT_TIMEOUT` | 10 | 建立 TCP/TLS 连接 |
| `TTS_FIRST_PACKET_TIMEOUT` | 20 | 连接就绪到首个 MP3，含 WebSocket 升级及请求发送 |
| `TTS_IDLE_TIMEOUT` | 60 | 首包后的每次等待音频，排除下游消费时间 |
| `TTS_RETRY_BUDGET` | 20 | 从首次尝试到重试首包，包含失败等待和退避 |
| `TTS_TIMEOUT` | 20 | 整段合成和送帧的外层期限，优先于较长的阶段期限 |

仅首包前的 `ConnectionClosedBeforeAudio` 可按原策略退避 1 秒、2 秒，最多重试两次。收到任何 MP3 字节后禁止重试，防止重复播放。Edge SDK 的时钟校正仍由 SDK 处理。日志保留错误类型和阶段，不记录错误正文、文本和请求头。

| 指标 | 起止位置 |
| --- | --- |
| `tts_queue` | 文本准备入队到合成任务取出，包含队列满时的等待 |
| `tts_slot_wait` | 等待 TTS 并发槽位 |
| `tts_connect`、`tts_first_packet`、`tts_idle` | Edge 各次连接、首包及流内等待 |
| `tts_retry_backoff`、`tts_decode` | 每次重试退避、增量解码到 PCM 输出 |
| `tts_segment_elapsed` | 整段期限内的耗时，包含失败与取消 |
| `tts_first_pcm` | 取出文本到首个 PCM，包含槽位和上游等待 |
| `tts_segment` | 取出文本到合成和发送结束，WebRTC 还包括音轨排空 |
| `turn_to_first_playback_ack` | 服务端确认尾点到收到首个正采样 ACK，仅 PCM 模式 |
| `turn_to_playback_end_ack` | 服务端确认尾点到收到完整播放确认，仅 PCM 模式 |

独立的 DNS、TCP、TLS 时间以及首包发送到 ACK 的细分时间来自本地测试探针。浏览器首次回报的是已消费采样位置，无法单独测量扬声器出声时间。

## 异步音乐任务

音乐工具仅在启用 Agent 且配置了本地服务后注册。工具调用使用独立的 HTTP 客户端。会话保留任务索引及私有归属标识，播放历史只保存确认播出的文本。音乐操作在收到首个音乐工具结果后结束当前生成，状态播报由程序生成。详情见[音乐服务与实测](MUSIC.md)。

## Data Packet v1

Topic 为 `voice.v1`。客户端命令使用 UTF-8 JSON（最大 1024 字节），携带 `v`、`type` 和 `connection_version`。音频反馈包括 `playback_progress` 和 `playback_end`，使用 `response_id`、累计源端域采样数 `samples` 和累计 `underruns`。重复、倒退、超范围、跨房间和过期响应的 ACK 都会被忽略或拒绝。控制命令按参与者每秒最多 35 条。

服务器下发单个原子数据包。开头为 2 字节大端 JSON 长度，随后是 JSON Header，`tts_audio` 附加 PCM 字节。整包上限 8192 字节。通用头包含协议版本、连接 ID、连接代次、类型。话轮相关事件按需携带 `utterance_id`、`turn_id`、`response_id`、`request_id`、`trace_id`，服务器阶段日志带 `span_id`。

| 事件 | 内容 |
| --- | --- |
| `session_ready` | 逻辑会话、恢复标记、显示用的最近消息摘要 |
| `speech_start`、`speech_end`、`speech_ignored` | 输入编号和状态，长输入结束时包含 `limit` |
| `asr_partial`、`asr_final` | 文本和识别请求 ID，正式输入带话轮 ID |
| `response_start`、`llm_delta` | 新回复代次、增量文本 |
| `music_task` | 当前回复的任务编号、服务状态、阶段和可用结果。客户端仅在成功时提供下载按钮 |
| `tts_audio` | 递增的 `seq/chunk_id`、`segment_id`、Unicode 字符区间 `text_span`、回复内起始采样位置、样本数、PCM16LE 单声道 24kHz |
| `pause_audio`、`resume_audio`、`stop_audio` | 操作当前回复，暂停保留待放采样，停止丢弃 |
| `tts_end`、`response_done` | 前者表示所有采样已发送，后者表示服务端已收到浏览器完整播放确认 |
| `error` | 固定错误代码，不传上游响应或凭证 |

浏览器逐包验证发送者、连接代次、回复代次、序号和采样位置，并使用文本节点显示文字。服务端只有在一个合成文本片段的全部采样被 ACK 后，才把这个片段写入有效历史。已播放到一半的片段以及发生打断后尚未到达的 ACK 可能被保守舍弃。AudioWorklet 采样消耗衡量浏览器渲染位置，设备缓冲、用户静音以及实际听清与否都需要闭环音频测量。回复 PCM 走 SCTP 可靠数据通道，链路丢包时有排队或重传，弱网表现需要独立测试。

历史按完整话轮和字符预算截取，字符预算是 token 的近似约束。实时音频、推理状态和任务只在 worker 内存，诊断日志以阶段、ID、耗时与状态为主。部署者控制代理、SFU 及外部供应商的日志和保留策略。
