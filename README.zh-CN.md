# chotu_tts

[English](README.md) | 简体中文

Windows x64、macOS 和 Linux 上的本地英文朗读工具。C11 引擎在 CPU 上运行 Chotu-TTS v0.3，可边合成边播放，也能把声音保存为 24 kHz、16 位单声道 WAV。提供八个音色，运行时无需 Python、ONNX Runtime 或云服务。

| 用途 | 选择 | 入口 |
| --- | --- | --- |
| 让 Agent 开口、换声、调速、打断 | `chotu-tts-skill-win-x64.zip` | `chotu-tts/scripts/say.ps1` |
| 播放、导出 WAV、接入自己的程序 | `chotu-tts-win-x64.zip` | `chotu-tts-win-x64/chotu_tts.exe` |
| macOS CLI | `chotu-tts-macos-arm64.tar.gz` 或 `chotu-tts-macos-x64.tar.gz` | 解压后运行 `./chotu_tts` |
| Linux CLI | `chotu-tts-linux-x64.tar.gz` 或 `chotu-tts-linux-arm64.tar.gz` | 解压后运行 `./chotu_tts` |
| 从源码构建 | 项目根目录 | `.\build.bat` 或 `./build.sh` |

正式版和预发布版见 [Releases](https://github.com/li-ming1/chotu_tts/releases)。试用构建可在 [Actions](https://github.com/li-ming1/chotu_tts/actions/workflows/build.yml) 下载成功运行中的 `release-candidate`。各包都带有运行器、权重、词表、八个音色和许可。普通英文另装 eSpeak NG。macOS 和 Linux 用户见 [快速开始](docs/QUICKSTART.md)，以下示例使用 PowerShell。

## 从这里开始

CLI 包从下载到出声：

1. 从 [最新发布](https://github.com/li-ming1/chotu_tts/releases/latest) 下载 `chotu-tts-win-x64.zip`。
2. 解压，在 `chotu-tts-win-x64` 目录里打开 PowerShell。
3. 执行一次 `.\tools\setup-english.ps1`。它从 PyPI 下载约 9 MB、校验 SHA-256，之后完全离线。
4. 执行 `.\chotu_tts.exe 'Hello, how are you?' -p -o hello.wav`。

安装到此为止：不用装 Python、不用运行时、不用注册。`-p` 边合成边播放，去掉则只保存 WAV。某一步失败会打印原因和解决办法，`--help` 列出其余参数。

## 性能

在笔记本上实测：无 GPU，单核跑在 1.7 GHz 基础频率，没有升频。频率更高的桌面级核心会按比例更快。

| 项目 | 数值 |
| --- | --- |
| 模型参数 | 806,015（以随包 `config.json` 为准） |
| 运行时文件 | 3 MB：可执行文件 712 KB、权重 2.1 MB、词表和八个音色 8 KB |
| 常驻内存 | 16.5 MB |
| 合成速度 | 12 至 17 倍实时（RTF 0.06 至 0.08） |
| 首段出声 | 约 230 毫秒 |
| 启动 | 10 毫秒以内 |
| 输出 | 24 kHz、16 位单声道 |

21 秒的语音用 1.2 秒 CPU 时间合成，6 秒的句子约 0.4 秒。核心频率更高时按比例变快。x86 上走向量 AVX2，ARM 上走 NEON，都没有时退回可移植标量实现，老机器也能跑，只是慢些。每次运行都会打印 `[startup]`、`[first]` 和 `[RTF]` 三项自己的实测值，可自行核对。

上游模型卡对同一份权重给出最高 125 倍实时的数据，那是在另一台机器上测的：对方核心远高于 1.7 GHz，而且本实现把 int8 权重放宽成 int16 成对存储，每帧要多搬一倍字节。同样输入下 AVX2 内核比标量回退快 6.6 倍，能拿的速度已经拿了。

## 安装 Agent 技能

在技能 ZIP 所在目录执行。示例使用当前用户的 `.agents\skills` 目录，其他支持 Agent Skills 的客户端可换成对应的技能目录。

```powershell
$skills = Join-Path $HOME '.agents\skills'
Expand-Archive -LiteralPath .\chotu-tts-skill-win-x64.zip -DestinationPath $skills
$say = Join-Path $skills 'chotu-tts\scripts\say.ps1'
& $say -Setup
& $say 'Hello. I can read this aloud for you.'
```

让客户端重新加载技能后，可以说「用英文读一下刚才的结论」或「停止朗读」。Agent 从技能目录解析脚本路径，部署时保留完整的 `chotu-tts` 目录。已有本地安装可将环境变量 `CHOTU_TTS` 指向 `chotu_tts.exe` 的绝对路径。[技能说明](skill/chotu-tts/SKILL.md)

```powershell
& $say -Voice am_adam -Rate 1.15 'Your report is ready.'
& $say -Stop
& $say -Voice af_heart -Rate 1
```

脚本按需启动本机常驻进程，发送后立即返回。音色和语速持续生效，`-Rate` 接受 0.5 到 2，音高会随语速变化。默认端口为 `7788`，换端口后每次调用传同一个 `-Port`。脚本成功表示已发送，实际发声取决于服务和默认音频设备。

## 命令行播放和保存

在解压出的 `chotu-tts-win-x64` 目录执行。第一行只需安装一次。省略 `-p` 可静默导出文件。

```powershell
.\tools\setup-english.ps1
.\chotu_tts.exe 'Hello, how are you?' -v bf_emma -p -o hello.wav
.\chotu_tts.exe --ipa 'həlˈoʊ wˈɜːld' -o ipa.wav
.\chotu_tts.exe --help
```

直接传国际音标（`--ipa`）可跳过安装。离线机器可以用 `-Wheel` 指定已下载的 Windows x64 安装文件。如果英文前端提示缺少 `VCRUNTIME140` 或 `MSVCP140`，安装微软的 x64 运行库。[离线安装](docs/QUICKSTART.md) · [Visual C++ 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)

| 类别 | 音色名 |
| --- | --- |
| 美式女声 | `af_heart`（默认）、`af_bella`、`af_nicole` |
| 美式男声 | `am_adam`、`am_fenrir`、`am_michael` |
| 英式 | `bf_emma`、`bm_lewis` |

模型只支持英文，含中文、日文、韩文或表情的句子会被跳过。常见弯引号、破折号和省略号可直接使用。

## 批量合成和常驻播放

`-i` 从标准输入逐行读取，复用模型，每行重置合成状态。下例将两句话写入同一个 WAV。

```powershell
'First sentence.', '@voice am_michael', '@rate 1.1', 'Second sentence.' | .\chotu_tts.exe -i -o report.wav
```

单次合成和普通 `-i` 默认写 `out.wav`。`-i -p` 和 `--serve` 仅在指定 `-o` 时写文件。常驻模式每行最多 1,048,575 字节，每句最多 8,192 个音素，超限时跳过当前行。

自己的客户端可用 `.\chotu_tts.exe --serve 7788 -p` 接收 UTF-8 文本。服务监听 `127.0.0.1`，一行一句。`@voice NAME`、`@rate R`、`@stop` 和 `@voices` 为控制命令。播放途中每个控制连接发送一条命令，`@voices` 输出到服务端日志。启用 `--token S` 时语音连接首行须为 `S`，本机控制连接仍可直接发送命令。

## 从源码构建

在项目根目录运行 `.\build.bat`。构建脚本优先使用 MinGW-w64 GCC，也可从已配置的 MSVC x64 开发者终端调用。仓库提供 `src/model_plan.c` 和配套的 `model.weights`，构建后即可运行上面的命令行示例。源码目录也可以用 `.\tools\say.ps1 -Setup` 和 `.\tools\say.ps1 'Hello.'` 试用技能。PowerShell 技能仅支持 Windows。

### macOS 和 Linux

在项目根目录运行 `./build.sh`。它使用 C11 编译器、`-lpthread`、`-lm` 构建 `./chotu_tts`，Linux 还链接 `-ldl`，macOS 额外链接 AudioToolbox 用于播放。普通英文需要先安装 eSpeak NG（macOS：`brew install espeak-ng`；Debian/Ubuntu：`sudo apt-get install espeak-ng`），或直接传 `--ipa` 跳过。Python 3.10+ 仅测试时需要。`./build.sh engine_test` 可构建可选的数值测试程序。

```sh
./build.sh
./chotu_tts 'Hello, how are you?' -p -o hello.wav
python3 -m unittest tools.test_cli tools.test_real_usage
```

开发、回归和发布步骤见 [开发与打包](docs/DEVELOPMENT.md)。在本仓库工作的 Agent 请先读 [AGENTS.md](AGENTS.md)。

## 许可

- 原创运行器、脚本、文档和技能采用 MIT。[LICENSE](LICENSE)
- KingNish 发布的 Chotu-TTS v0.3 采用 Apache-2.0。模型相关文件包含转换后的执行计划、权重、配置、词表和八个音色。[上游模型卡](https://huggingface.co/KingNish/Chotu-TTS-v0.3) · [Apache-2.0](licenses/Apache-2.0.txt)
- eSpeak NG 采用 GPL-3.0-or-later，由安装脚本单独获取。模型版本、转换说明及数值实现引用见 [NOTICE](NOTICE)。
