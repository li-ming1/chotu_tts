# chotu_tts · Agent 指南

本仓库提供 Windows x64、macOS 和 Linux 本地英文 TTS。Windows 用户要求听语音时，先看 [朗读技能](skill/chotu-tts/SKILL.md)。用户只要音频文件时，直接用 CLI 输出 WAV。

## 在项目根目录使用

- macOS/Linux 用 `./build.sh` 构建，`./chotu_tts 'All tests passed.' -p -o report.wav` 播放并保存。普通英文需要系统 eSpeak NG。Linux 播放使用 ALSA。
- `chotu_tts.exe` 缺失时运行 `.\build.bat`，源码已带执行计划、权重、词表和八个音色。
- 普通英文首次使用 `.\tools\say.ps1 -Setup` 获取 eSpeak NG。若已有 `espeak-ng.dll` 和 `espeak-ng-data`，可直接朗读。`--ipa` 可直接离线合成。
- 朗读用 `.\tools\say.ps1 'All tests passed.'`，打断用 `.\tools\say.ps1 -Stop`。一次发送完整英文回复。脚本返回表示请求已发送。
- 保存文件用 `.\chotu_tts.exe 'All tests passed.' -o report.wav`。检查退出码、WAV 帧数和采样率。模型仅支持英文，含中文或表情的输入可能产生空文件。

## 修改项目

- `skill/chotu-tts/` 存放独立技能。维护 `scripts/say.ps1` 这一份实现，`tools/say.ps1` 是项目快捷入口。脚本从安装目录定位资源。
- `src/chotu_tts.c` 负责命令行、分块、播放和 TCP。`src/engine.c` 与 `include/engine.h` 负责纯 C 推理。`src/model_plan.c` 由 `tools/onnx2c.py` 生成，与 `model.weights` 配套。
- 先用现有 `unittest` 复现相关行为。构建后按改动运行 `python -m unittest tools.test_cli tools.test_real_usage tools.test_release`。引擎或图变更还需进行数值对照。发布前核对 `NOTICE` 与压缩包内容。[开发与打包](docs/DEVELOPMENT.md)
