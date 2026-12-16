# chotu_tts — Chotu-TTS v0.3.4 的纯 C 运行器

[Chotu-TTS v0.3](https://huggingface.co/KingNish/Chotu-TTS-v0.3) 是 792K 参数、24 kHz、
只支持英文的流式 TTS，官方只发布 ONNX 模型文件（Apache-2.0），没有 C 代码。
这里用一个 `chotu_tts.c`（约 600 行，C11 + Win32，无第三方库）把它跑起来：

```
文本 --espeak-ng--> IPA --vocab.json--> 音素 id --onnxruntime--> 24 kHz 音频 --> WAV
```

单核 CPU、`int8_mm` 模型实测 **RTF ≈ 0.033（约 30 倍实时）**——6.15 s 音频 203 ms CPU。
性能怎么来的、试过什么没用，都记在下面「性能」一节。

## 快速开始

```bat
build.bat                                   :: 自动挑 gcc，没有就找 MSVC
chotu_tts.exe "Hello world, this is Chotu TTS." -o hello.wav
```

`build.bat` 的行为：PATH 里有 `gcc` 就用 `gcc -O2 -std=c11 -static`；否则找 MSVC——`cl`
已在 PATH（开“x64 Native Tools Command Prompt”）、或设了 `%VCVARS%`、或 C/D/E:\Program Files
下有 `vcvars64.bat`，三条任意一条命中即可。两个工具链编出的 exe 输出逐字节相同。

只有 `chotu_tts.exe` 一个可执行文件 + 下面这些运行时文件，全部放在同一目录：

| 文件 | 必需 | 说明 |
| --- | --- | --- |
| `onnxruntime.dll` | 是 | 运行时 `LoadLibrary` 加载，无需 .lib |
| `onnxruntime_c_api.h` 等 3 个头文件 | 编译时 | 与 DLL 同版本即可（ABI 向后兼容） |
| `chotu_tts_v0_3_int8_mm.onnx` | 是 | 也支持 `int8_all` / `fp32`，按此顺序自动挑选 |
| `vocab.json` | 是 | 114 个音素 → id 的映射 |
| `<voice>.bin` | 是 | 音色向量，224 × float32 = 896 B，共 8 个（见下表） |
| `espeak-ng.dll` + `espeak-ng-data\` | 仅纯文本输入 | 做英文 G2P；用 `--ipa` 可省掉 |

## 命令行

```
chotu_tts.exe "text to say" [-o out.wav] [-v af_heart] [--ipa]
                          [--chunk 32] [--halo 8] [-j threads] [-p] [-q]
                          [-i | -f FILE | --serve PORT]

  -o, --out      输出 WAV（默认 out.wav，24 kHz / 16 bit / 单声道）
  -v, --voice    音色名，读同目录下的 <name>.bin（默认 af_heart）
      --ipa      参数当 IPA 直接合成，跳过 espeak-ng
      --chunk    每次提交的音素数（默认 32；模型自带默认值是 8，见「性能」）
      --halo     每次附带的前瞻音素数（默认 8，见下面「流式协议」）
  -p, --play     边生成边播放（waveOut），同时照常写 -o 指定的 WAV
  -j, --threads  onnxruntime 线程数（默认 1；模型很小，多线程基本没用）
  -q, --quiet    只输出最终一行统计
  -i, --stdin-lines  stdin 一行 = 一句，说一句再读下一行（session 不重建）
  -f, --follow FILE  常驻：跟随 FILE，谁往里追加一行就念一行，直到被 kill
      --serve PORT   常驻：监听 127.0.0.1:PORT，收到一行念一行（不落盘、不轮询）
      --token S      --serve 时每个连接的第一行必须是 S，否则直接断开
无文本参数时从 stdin 读（方便管道）

## 音色与控制命令

目录里 8 个音色向量都在（每个 896 B，来自 Kokoro 命名：`af/am` 美式女/男，`bf/bm` 英式女/男）：

| 音色 | 音色 | 音色 | 音色 |
| --- | --- | --- | --- |
| `af_heart`（默认） | `af_bella` | `af_nicole` | `am_adam` |
| `am_fenrir` | `am_michael` | `bf_emma` | `bm_lewis` |

常驻模式下不用重启进程也能切——**以 `@` 开头的行是命令，不是要念的内容**：

```
@voice am_adam    切音色（下一句生效，已排队的句子跟着换）
@rate 1.25        语速/音高，1.0 = 原速。（不能低于 3× 实时）
@stop             立刻停：驱动里已提交的音频最多丢 150 ms，其余当场丢弃
@voices           列出可用音色
```

控制连接和语音连接是**两条不同待遇的路**：控制行到达即刻执行（哪怕正在念长句），
语音行按到达顺序排队、一句不丢。所以 agent 可以一边说话一边被打断，也可以把十句话
一口气塞进来，全都念完。

`-p` 是真正的边生成边播：模型一出声就往声卡里塞，不等整句。缓冲区是 3 × 50 ms，
所以首音延迟 ≈ 模型出第一块的时间 + 50 ms。实测 2.10 s 的句子，`cpu` 仍是 31 ms（模型
没变慢），`wall` 变成 2.1 s（被声卡拖成实时）——这就是它应该有的样子。

## 给 agent 用：常驻口

一次调用只吭一声，进程一死就没了，agent 握不住它。所以有两种常驻形态，模型只加载一次：

**`--serve PORT`（推荐）** 监听 127.0.0.1，一行一句，阻塞读、不落盘、不轮询：

```bat
start /b chotu_tts.exe --serve 7788 -p
```

```powershell
$c = New-Object Net.Sockets.TcpClient('127.0.0.1',7788); $s = $c.GetStream()
$b = [Text.Encoding]::UTF8.GetBytes("The build is green.`n")
$s.Write($b,0,$b.Length); $s.Flush(); $c.Close()
```

Python 一行就能发：`socket.create_connection(('127.0.0.1',7788)).sendall(b"hello\n")`。
只绑回环地址，不对外网开放；每次连接可以发多行，也可以一行一个连接。

- **监听在模型加载之前就打开**（session 建一次约 3 s），所以客户端可以立刻连上排队，
  不会碰到 `ECONNREFUSED`。第一句话会在模型就绪后才念。
- **`--token S`**：本机任何进程都能连上它说话，介意就加这个。设了之后每个连接的第一行
  必须是 S，不匹配的连接直接被关掉，一声不响。

   ```powershell
   $b = [Text.Encoding]::UTF8.GetBytes("s3cret`nThe build is green.`n")
   ```

### 一句话说完：`tools/say.ps1`

不用自己拼 socket。**脚本发完立刻返回，声音在后面继续放**；daemon 没起会顺手拉起来
（只慢那一次）：

```powershell
.\tools\say.ps1 "The build is green."
.\tools\say.ps1 -Stop                                 # 打断正在说的
.\tools\say.ps1 -Voice am_adam -Rate 1.2 "Lower, faster."
```

实测 warm 路径 **43–47 ms** 从调用到入队（脚本冷启 ~290 ms）。换端口用 `-Port`，
带 token 用 `-Token`。

### 作为 skill 装给 agent

`skill/chotu-tts/SKILL.md` 是一份可直接放进 `~/.agents/skills/` 的说明：何时该开口、
怎么一次说完、怎么说停。

```powershell
Copy-Item -Recurse skill\chotu-tts $HOME\.agents\skills\
```

**`-f FILE`（备选）** 适合纯批处理脚本，没有 socket 的地方：

```bat
start /b chotu_tts.exe --follow talk.txt -p
echo The build is green.>> talk.txt
```

两者都是：发送瞬时返回、不用等音频播完；念的事由常驻进程负责，所以句间不会出现
「进程重建 + 重新加载模型」的间隙。每念完一句会把 WAV 头补好，kill 掉也不留坏文件。
`--ipa` 模式下直接发 IPA。

**只收英文**：输入里出现 CJK/假名/韩文/emoji（U+0800 以上）会被直接跳过并打一行提示，
不会念成噪音。这条是写死的，模型本来就是英文的。
```

## 流式协议（读 ONNX 图 + `config.json` 反推出来的）

模型是**带状态**的：12 个输入、10 个输出，一次调用推进若干音素。

```
输入                                    输出
0 phoneme_chunk  int64[1, C]            0 audio_chunk      float[N]        ← 本次提交音素的音频
1 voice_vec      float[1,224]           1 new_enc_kv       float[...]      ┐
2 commit_len     int64[1]               2 new_dec_kv       float[...]      │ 状态张量，
3 enc_kv         float[4,2,1,4,60,24]   3 new_enc_pos      int64[1]        │ 下一次调用
4 dec_kv         float[4,2,1,4,122,40]  4 new_dec_pos      int64[1]        │ 原样喂回去
5 enc_pos        int64[1]               5 new_stem_buf     float[1,88,3]   │
6 dec_pos        int64[1]               6 new_conv_buf     float[1,120,90] │
7 stem_buf       float[1,88,3]          7 new_phase_state  float[1]        │
8 conv_buf       float[1,120,90]        8 new_ola_tail     float[1,212]    │
9 phase_state    float[1]               9 new_noise_pos    int64[1]        ┘
10 ola_tail      float[1,212]
11 noise_pos     int64[1]
```

关键点：

- **`C` = `commit_len` + halo**。前 `commit_len` 个音素是"本次要出声的"，后面多送的
  音素只作为右侧上下文（前瞻），不会重复出声。`commit_len` 是**累计值以外**的
  本次提交数。
- 状态张量 = 输入 3..11，把输出 1..9 原样写回同名输入即可，形状不变。
- **halo 必须 > 0**。实测同一句 49 音素：`halo=0` 只出 209 帧，`halo=8` 出 243–245 帧，
  整句 batch 一次出 242 帧。halo=0 会持续吞掉尾巴（模型需要前瞻才能定音素时长）。
- 一次调用推进多少音素由 `commit_len` 决定。推进越多，每次调用都要重做的固定开销
  （KV 窗口的 concat/slice）就摊得越薄，所以 `--chunk` 直接决定快慢，见下一节。
- 音频是 80 Hz 帧率、300 samples/帧（24 kHz），所以输出长度总是 300 的整数倍。

## 性能

node 级 profiler（`int8_mm`，30 s 音频）拆出来：

- 固定成本 ≈ **7 ms / 次调用**：60/122 帧 KV 窗口的 `Concat` / `Slice` / `Transpose` /
  `Unsqueeze` / `Gather` 等纯搬运节点占全部节点时间的 **24%**，并且与 commit 大小无关；
- 可变成本 ≈ **0.12–0.28 ms / 音频帧**；
- 剩下的主要是 int8 动态量化的 matmul（21%）和 elementwise（22%）。

The G2P 一侧曾经是隐藏的大头：`espeak_Initialize`（重读 0.8 MB 词典，~100 ms）原来**每句
都重跑一次**，连 `LoadLibrary` + `GetProcAddress` 也每句重来。现在进程内只初始化一次并缓存
函数指针（启动时预热一笔），常驻模式下同一句 3.44 s 音频从 **277/141 ms 降到 86–110 ms**，
首句不再比后面的慢。这是本轮性价比最高的一笔改动。

所以唯一的大杠杆是「一次调用提交多少音素」。实测曲线（30.4 s 音频 ≈ 600 音素，
进程 CPU 时间，4 轮交错取最小值）：

| `--chunk` | 调用次数 | CPU | 实时倍速 |
| --- | --- | --- | --- |
| 4 | 150 | 813 ms | 37× |
| 8（模型默认） | 75 | 484 ms | 63× |
| 16 | 38 | 375 ms | 81× |
| **32（本工具默认）** | **19** | **281 ms** | **108×** |
| 64 | 10 | 234 ms | 130× |
| 128 | 5 | 281 ms | 108× |

32–64 是平台期（64 略超 `enc_window=60`，128 开始反向）。要低首包延迟就用 `--chunk 4..8`，
要多倍吞吐就用 32/64。短句倍速会低一些：3.25 s 一句话 min 46.9 ms ≈ 69×，因为每次调用
那 ~7 ms 固定开销摊不薄。

改变 chunk 会让波形变化，这不是 bug：vocoder 带 `noise_pos` 噪声状态，不同切分就是
「同一句话的不同 take」。以「整句一次调用」为基准（对齐后对数谱相关，103 音素的一句话）：

| `--chunk` | 4 | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- | --- |
| 与整句 batch 的相关 | 0.908 | **0.878** | 0.920 | 0.908 | 0.909 |
| 输出帧数 | 1107 | 1112 | 1107 | 1110 | 1107 |

也就是说大 commit 并不比 8 差，**反而是 8 离 batch 最远**，而且 32 还快 2.7 倍。
峰值都是 62% FS 不削波，RMS 一致（0.080）。另外模型卡里的 JS 实现本身就是
`commit 4 → 64` 逐步拉满，大 commit 就是它的稳态工作区。

启动成本是另一笔账：进程从起跑到能出声约 **3.2 s**，而合成本身只要 51 ms——其中 2.9–3.5 s
全是 onnxruntime `CreateSession`（1.2 MB / 1590 节点的量化图），`ort_load` 只占 190 ms、
vocab <1 ms。`ENABLE_ALL` 已经是三者里最快的（`BASIC` / `DISABLE_ALL` 各慢约 1.5 s）。
想绕开它的三条路都试过，收效 ≤11%：

| 想省掉 CreateSession | 结果 |
| --- | --- |
| `session.optimized_model_filepath` 缓存优化后的图 | 会写（1.39 MB），重载仍 3.2 s（1590 → 1289 节点） |
| `.ort` flatbuffer（跳过 protobuf 解析） | 3.08 s，快 11% |
| `.ort` + 预跑运行时优化 | 5.11 s，更慢 |

对照实验说明这笔钱跟着**节点数**走：现场造一个 201 节点的小模型只要 51 ms，1590 节点的真实
模型要 3.4 s。所以它是「这张图 + 这台机器」的硬成本，本侧改不了——答案就是常驻模式
（`--serve`），启动只付这一次。

试过、但在这台机器上没用的：

| 尝试 | 结果 |
| --- | --- |
| `-j 1/2/4/8` | 245 / 254 / 236 / 279 ms，无收益（图是串行依赖，必须单线程） |
| `DisableCpuMemArena()` | 反而更差（344 ms 起） |
| `int8_all` / `fp32` 权重 | min 297 / 313 ms，三者互相在噪声内，`int8_mm` 最小 |
| IoBinding + 预分配输出 | 没做：状态 memcpy + 输出分配实测 < 1%（节点时间已占总时间 95%） |

测量方法很关键：这台机器噪声极大（同一配置 281–735 ms），所以计时用 `GetProcessTimes`
的**进程 CPU 时间**而不是墙钟，并交错轮流跑各配置取最小值；`GetTickCount64` 只有 15.6 ms
分辨率，测这个（单次 10–15 ms）完全不够用。


## 依赖从哪来

- **onnxruntime.dll**：直接用 `D:\vs2022cs\cpro\MOSS-TTS-Nano` 里带的那份
  （1.31.0，17 MB），连同 3 个头文件一起复制过来。用 `LoadLibraryA("onnxruntime.dll")`
  + `GetProcAddress("OrtGetApiBase")` 动态取 API 表，所以**不需要 .lib / 不用管
  DLL 导入库**，任何一个 ≥ 本头文件版本的 dll 都能用。
- **espeak-ng.dll + espeak-ng-data**：来自 pip 包 `espeakng_loader`（wheel 里就是
  Windows 版的 dll + data，0.8 MB）。只是为了把英文文本转成 IPA，换成别的 G2P
  也行——只要给它和 `vocab.json` 一致的 IPA，或者自己传 `--ipa`。

## 已知限制

- **只支持英文**，且这一条在代码里写死了：输入含 U+0800 以上字符（CJK/假名/韩文/emoji）
  会整句跳过并打提示，不会念成噪音。模型训练数据是英文，中文场景请用 MOSS-TTS-Nano。
- 音色共 8 个，都已入库（每个 896 B）：`af_heart / af_bella / af_nicole`（女声美音）、
  `am_adam / am_fenrir / am_michael`（男声美音）、`bf_emma`（女声英音）、
  `bm_lewis`（男声英音）。`-v` 选，比如 `-v bf_emma`。同名 `.bin` 放在 exe 旁边即可，
  要加新音色就从 HF 仓库的 `voices/` 目录拿。
- 不做文本规整（数字、缩写、标点靠 espeak-ng 自己处理）。
- 播放走 WinMM `waveOut`（系统自带，不引入依赖），不支持选设备。打断只在常驻模式可用
  （`@stop` 控制行）；一次性调用没法被打断。要支持选设备/更低的延迟就换成 WASAPI，
  sink 接口不用动。
- gcc（mingw ucrt64）和 MSVC 19.51 都实测通过，两个 exe 的输出逐字节相同（73500 samples
  完全一致）。两个都是 ~175 KB，除 kernel32 外只引用 shell32 + winmm（MSVC `/MT` 连 CRT
  也静态链；gcc `-static` 仍然走 Win10+ 自带的 UCRT `api-ms-win-crt-*`）。32 位没测。

## 验证

`tools/ref.py` 是同一套协议用 Python + onnxruntime 写的参考实现，用来做逐字节比对：

```bat
chotu_tts.exe --ipa "həlˈoʊ wˈɜːld" -o _c.wav -q
python tools\ref.py "həlˈoʊ wˈɜːld" 8 8 _p.wav
:: 两个 wav 完全相同（14400 samples，maxdiff = 0）
```

这套比对是唯一的正确性卡口：gcc 版、MSVC 版、Python 版三方逐字节一致。

`tools/probe.py` 用来观察协议本身：不同 `--chunk/--halo` 下的输出帧数、状态张量形状变化、
CPU 时间，用来确认上面那些取值不是拍脑袋。

## 文件

| 文件 | 说明 |
| --- | --- |
| `src/chotu_tts.c` | 全部实现（ORT 动态加载、vocab 解析、espeak G2P、WAV、流式主循环） |
| `include/` | `onnxruntime_c_api.h` 及其 2 个依赖头文件（编译时用，与 DLL 同版本） |
| `build.bat` | 一行 gcc 编译 |
| `tools/ref.py` | Python 参考实现（逐字节比对用） |
| `tools/probe.py` | 协议探针（chunk/halo 扫描、状态观察） |
| `hello.wav` | 示例输出（不入库） |

仓库里提交的只有源码 + `vocab.json` / `config.json` / 8 个 `*.bin` 音色（加起来不到 15 KB）。
16 MB 的 `onnxruntime.dll`、`.onnx` 权重、`espeak-ng*` 都在 `.gitignore` 里，按下文自取。
