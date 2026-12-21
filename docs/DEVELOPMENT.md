# 构建、验证和打包

以下命令在源码根目录执行。Windows x64 使用 PowerShell：MinGW-w64 GCC，或在配置好 MSVC 的 x64 开发者终端执行 `build.bat`，脚本优先选用 PATH 中的 GCC。本地预发布使用 GCC 15.2.0。macOS/Linux 在 POSIX shell 中执行 `./build.sh`，普通英文需安装 `espeak-ng`（macOS：`brew install espeak-ng`，Debian/Ubuntu：`sudo apt-get install espeak-ng`）。

## 构建与测试

```powershell
.\build.bat
.\chotu_tts.exe --ipa 'həlˈoʊ wˈɜːld' -o hello.wav
.\tools\setup-english.ps1
python -m unittest tools.test_cli tools.test_real_usage tools.test_release
```

IPA 示例应生成 24 kHz、14,400 采样的单声道 WAV。英文前端可[离线安装](QUICKSTART.md)。三组黑盒测试使用 Python 3.10+ 标准库，发布测试还会启动 Windows PowerShell 5.1（仅 Windows 运行，其他平台跳过）。未安装英文前端时，依赖纯文本的三个用例自动跳过。`python tools/benchmark.py --runs 5` 测固定 IPA 输入的推理耗时，追加 `--scalar` 可测标量路径。macOS/Linux 上对应命令为 `./build.sh`、`./chotu_tts` 和 `python3 -m unittest ...`；发布打包 `tools/package.ps1` 仍只针对 Windows。CI 在 macOS 和 Linux 上用 `CFLAGS=-DCHOTU_NO_SIMD OUT=chotu_tts_scalar ./build.sh` 另编标量二进制，与 SIMD 输出逐字节比较。

## 模型和数值回归

`src/chotu_tts.c` 把英文文本经 eSpeak NG 转成 IPA，或接收 `--ipa` 输入。`vocab.json` 将音素映射为 ID。`src/engine.c` 执行 `src/model_plan.c` 中的计算图，程序加载与之配套的 `model.weights`。

每步提交 `commit_len` 个音素，额外附带右侧上下文 `halo`。模型只生成已提交部分的音频，九个状态张量从输出 1–9 传到下一步输入 3–11，在新句开始时清零。`--chunk` 默认 32，`--halo` 默认 8。播放或服务模式的首块默认取 `min(8, chunk)`。分块会影响输出时长和波形，所以逐字节对照须用相同音色和分块。张量形状见 [config.json](../config.json)。

仅在重新提取权重或运行数值回归时需要原始 ONNX。将下列固定版本的 `chotu_tts_v0_3_int8_mm.onnx` 放入项目根目录，按 [NOTICE](../NOTICE) 核对 SHA-256。[下载该版本模型](https://huggingface.co/KingNish/Chotu-TTS-v0.3/resolve/1af3810a58e16ab40b0585a3601f8b1fe97d27fd/chotu_tts_v0_3_int8_mm.onnx)

```powershell
python -m pip install numpy onnx
python tools\extract_weights.py --out rebuilt.weights
fc.exe /b model.weights rebuilt.weights
```

以下是开发时使用的离线参考测试。`--strict` 比较流式输出，绝对误差上限 `1e-4`。

```powershell
python -m pip install onnxruntime
./build.sh engine_test        # Windows: .\build.bat engine_test
python tools/test_engine.py --strict
```

修改图转换器或内核时，在独立副本执行 `python tools\onnx2c.py --fixtures`。它会重写 `src/model_plan.c`、`model.weights`，同时生成逐节点参考数据。再运行 `.\build.bat engine_test` 和 `python tools\test_engine.py --kernels` 检查各个节点。更新上游版本时同步核对许可、文件清单、`NOTICE` 和打包脚本的权重校验值。

## 生成预发布包

```powershell
.\tools\package.ps1
```

使用刚构建的 EXE 生成 `release/chotu-tts-win-x64.zip`、`release/chotu-tts-skill-win-x64.zip` 和 `release/SHA256SUMS.txt`。每个包另附包内清单。若旧目录含其他文件，用 `-Destination` 选择项目内的新目录。分发这三个输出即可，eSpeak NG 由用户在本机安装。

发布前在新目录按 [README](../README.zh-CN.md) 解压试听，确认英语安装、切声、停止和再次朗读。`.\build.bat clean` 可清除本地构建和测试产物。

## 打标签

仓库版本按语义化版本从 `v0.0.1` 起算，用 `gh release create v0.0.1 release\chotu-tts-win-x64.zip release\chotu-tts-skill-win-x64.zip release\SHA256SUMS.txt --latest` 上传三个产物，标签指向发布代码所在的提交。`config.json` 的 `revision`（如 `v0.3.4-s15`）是上游 ONNX 模型版本，与仓库版本无关，不要混用。
