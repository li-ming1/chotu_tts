# chotu_tts — Chotu-TTS v0.3.4 的纯 C 运行器

[Chotu-TTS v0.3](https://huggingface.co/KingNish/Chotu-TTS-v0.3) 是 792K 参数、24 kHz、
只支持英文的流式 TTS，官方只发布 ONNX 模型文件（Apache-2.0），没有 C 代码。
这里用一个 `chotu_tts.c`（约 600 行，C11 + Win32，无第三方库）把它跑起来：

```
文本 --espeak-ng--> IPA --vocab.json--> 音素 id --onnxruntime--> 24 kHz 音频 --> WAV
```

单核 CPU、`int8_mm` 模型实测 **RTF ≈ 0.01（约 70–110 倍实时）**，首包 5 ms 级别。

## 快速开始

```bat
build.bat                                   :: 或 gcc -O2 -std=c11 -Iinclude -static -o chotu_tts.exe src\chotu_tts.c
chotu_tts.exe "Hello world, this is Chotu TTS." -o hello.wav
```

只有 `chotu_tts.exe` 一个可执行文件 + 下面这些运行时文件，全部放在同一目录：

| 文件 | 必需 | 说明 |
| --- | --- | --- |
| `onnxruntime.dll` | 是 | 运行时 `LoadLibrary` 加载，无需 .lib |
| `onnxruntime_c_api.h` 等 3 个头文件 | 编译时 | 与 DLL 同版本即可（ABI 向后兼容） |
| `chotu_tts_v0_3_int8_mm.onnx` | 是 | 也支持 `int8_all` / `fp32`，按此顺序自动挑选 |
| `vocab.json` | 是 | 114 个音素 → id 的映射 |
| `af_heart.bin` | 是 | 音色向量，224 × float32 = 896 B |
| `espeak-ng.dll` + `espeak-ng-data\` | 仅纯文本输入 | 做英文 G2P；用 `--ipa` 可省掉 |

## 命令行

```
chotu_tts.exe "text to say" [-o out.wav] [-v af_heart] [--ipa]
                          [--chunk 8] [--halo 8] [-j threads] [-q]

  -o, --out      输出 WAV（默认 out.wav，24 kHz / 16 bit / 单声道）
  -v, --voice    音色名，读同目录下的 <name>.bin（默认 af_heart）
      --ipa      参数当 IPA 直接合成，跳过 espeak-ng
      --chunk    每次提交的音素数（默认 8，模型自带默认值）
      --halo     每次附带的前瞻音素数（默认 8，见下面「流式协议」）
  -j, --threads  onnxruntime 线程数（默认 1；模型很小，多线程基本没用）
  -q, --quiet    只输出最终一行统计
无文本参数时从 stdin 读（方便管道）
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
- 一次调用推进多少音素由 `commit_len` 决定，`--chunk 64` 就等于接近整句 batch，
  速度最快（112×），但也就没有流式意义了。
- 音频是 80 Hz 帧率、300 samples/帧（24 kHz），所以输出长度总是 300 的整数倍。

## 依赖从哪来

- **onnxruntime.dll**：直接用 `D:\vs2022cs\cpro\MOSS-TTS-Nano` 里带的那份
  （1.31.0，17 MB），连同 3 个头文件一起复制过来。用 `LoadLibraryA("onnxruntime.dll")`
  + `GetProcAddress("OrtGetApiBase")` 动态取 API 表，所以**不需要 .lib / 不用管
  DLL 导入库**，任何一个 ≥ 本头文件版本的 dll 都能用。
- **espeak-ng.dll + espeak-ng-data**：来自 pip 包 `espeakng_loader`（wheel 里就是
  Windows 版的 dll + data，0.8 MB）。只是为了把英文文本转成 IPA，换成别的 G2P
  也行——只要给它和 `vocab.json` 一致的 IPA，或者自己传 `--ipa`。

## 已知限制

- **只支持英文**。模型训练数据是英文，`vocab.json` 虽然收了 IPA 全集，但中文走
  espeak 出来的音素不在训练分布内，效果不会好。中文场景请用 MOSS-TTS-Nano。
- 只带了 `af_heart` 一个音色文件。config 里另有 `af_bella / af_nicole / am_adam /
  am_fenrir / am_michael / bf_emma / bm_lewis`，从 HF 仓库的 `voices/` 目录下拿
  对应的 `.bin` 放进来，`-v am_fenrir` 就能换。
- 不做文本规整（数字、缩写、标点靠 espeak-ng 自己处理）。
- 没有实时播放，只写 WAV。要边合成边播，把 `wav_write()` 换成 waveOut/WasAPI 即可，
  状态机不用动。
- 只编译验证过 MSVC 的 `/MT` 和 mingw gcc `-static`；32 位没测。

## 验证

`tools/ref.py` 是同一套协议用 Python + onnxruntime 写的参考实现，用来做逐字节比对：

```bat
chotu_tts.exe --ipa "həlˈoʊ wˈɜːld" -o _c.wav -q
python tools\ref.py "həlˈoʊ wˈɜːld" 8 8 _p.wav
:: 两个 wav 完全相同（14400 samples，maxdiff = 0）
```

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

仓库里提交的只有源码 + `vocab.json` / `config.json` / `af_heart.bin`（都是几百字节到几 KB）。
16 MB 的 `onnxruntime.dll`、`.onnx` 权重、`espeak-ng*` 都在 `.gitignore` 里，按下文自取。
