# chotu_tts

## macOS 与 Linux

解压后在含有 `chotu_tts` 的目录执行。选择与 CPU 匹配的 x64 或 ARM64 包。macOS 使用系统 AudioToolbox，Linux 播放需要 ALSA 和可用的默认输出设备。

```sh
./chotu_tts --ipa 'həlˈoʊ wˈɜːld' -o offline.wav
# macOS
brew install espeak-ng
# Ubuntu 24.04
sudo apt-get install espeak-ng libasound2t64
./chotu_tts 'Hello, how are you?' -v bf_emma -p -o hello.wav
```

第一行可离线验证。普通英文只需执行对应系统的安装命令。去掉 `-p` 可仅导出 WAV。日志出现 `--play ignored` 表示设备打开失败，程序会继续导出 WAV。

## Windows x64

解压完整目录，在 `chotu_tts.exe` 所在目录打开 PowerShell。模型、词表和八个音色已随包提供。合成在本机 CPU 上完成，输出为 24 kHz 单声道 16 位 PCM。

**直接试音**。IPA 音标可以离线合成，下面的命令同时播放和保存音频。

```powershell
.\chotu_tts.exe --ipa 'həlˈoʊ wˈɜːld' -p -o hello.wav
```

**朗读普通英文**。首次运行安装命令，从 PyPI 获取 eSpeak NG 英文前端。安装脚本用 Windows PowerShell 解包并校验 SHA-256。以后可以离线合成。

```powershell
.\tools\setup-english.ps1
.\chotu_tts.exe 'Hello, how are you?' -v bf_emma -p -o emma.wav
```

离线安装可把 `espeakng_loader-0.2.4-py3-none-win_amd64.whl` 复制到当前目录后运行 `.\tools\setup-english.ps1 -Wheel .\espeakng_loader-0.2.4-py3-none-win_amd64.whl`。[PyPI 文件](https://pypi.org/project/espeakng-loader/0.2.4/#files)

`-p` 播放，`-o` 指定输出路径，`-v` 选择同目录的音色文件名，省略 `.bin`。默认为 `af_heart`。用 `.\chotu_tts.exe --help` 查看全部选项。模型仅支持英文，含中文或表情的句子会被跳过。

如已安装英文前端，仍提示缺少 `VCRUNTIME140` 或 `MSVCP140`，请安装微软的 x64 运行库。[Visual C++ 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)

原创代码按 MIT 授权。Chotu-TTS 模型、权重、词表和音色按 Apache-2.0 授权。单独安装的 eSpeak NG 采用 GPL-3.0-or-later。详见包内 `LICENSE`、`NOTICE` 和 `licenses/`。
