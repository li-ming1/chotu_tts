# chotu_tts

Local English text-to-speech for Windows x64, macOS and Linux. A C11 engine runs Chotu-TTS v0.3 on the CPU, speaking while it synthesizes or writing 24 kHz 16-bit mono WAV files. Eight voices. No Python, no ONNX Runtime and no cloud service at runtime.

English | [简体中文](README.zh-CN.md)

| What you want | Get | Entry point |
| --- | --- | --- |
| Let an agent speak, switch voice, change rate, interrupt | `chotu-tts-skill-win-x64.zip` | `chotu-tts/scripts/say.ps1` |
| Play, export WAV, drive it from your own program | `chotu-tts-win-x64.zip` | `chotu-tts-win-x64/chotu_tts.exe` |
| macOS CLI | `chotu-tts-macos-arm64.tar.gz` or `chotu-tts-macos-x64.tar.gz` | `./chotu_tts` in the extracted folder |
| Linux CLI | `chotu-tts-linux-x64.tar.gz` or `chotu-tts-linux-arm64.tar.gz` | `./chotu_tts` in the extracted folder |
| Build from source | this repository | `.\build.bat` or `./build.sh` |

Download published builds from [Releases](https://github.com/li-ming1/chotu_tts/releases) or get `release-candidate` from a successful [Actions run](https://github.com/li-ming1/chotu_tts/actions/workflows/build.yml). Each archive carries the runner, weights, vocabulary, all eight voices and the licenses. Plain English needs eSpeak NG installed separately.

On macOS or Linux, extract the matching tarball, install eSpeak NG with `brew install espeak-ng` on macOS or `sudo apt-get install espeak-ng libasound2t64` on Ubuntu 24.04, then run `./chotu_tts 'Hello, how are you?' -p -o hello.wav`. Linux playback uses the default ALSA output. Omit `-p` for file output alone.

## Start here

The CLI package, from download to sound:

1. Download `chotu-tts-win-x64.zip` from the [latest release](https://github.com/li-ming1/chotu_tts/releases/latest).
2. Unpack it and open PowerShell in the `chotu-tts-win-x64` folder.
3. Run `.\tools\setup-english.ps1` once. It downloads about 9 MB from PyPI, verifies the SHA-256, and needs no network afterwards.
4. Run `.\chotu_tts.exe 'Hello, how are you?' -p -o hello.wav`.

That is the whole installation: no Python, no runtime, nothing to register. `-p` plays the audio while it synthesizes; drop it to write the WAV only. A failing step prints the reason and the fix, and `--help` lists the rest.

## Performance

Measured on a laptop with no GPU, not boosting: one core near its 1.7 GHz base clock. A desktop core that boosts will be proportionally faster.

| | |
| --- | --- |
| Model parameters | 806,015, as the shipped `config.json` reports |
| Runtime files | 3 MB: executable 712 KB, weights 2.1 MB, vocabulary and eight voices 8 KB |
| Resident memory | 16.5 MB |
| Synthesis | 12x to 17x real time (RTF 0.06 to 0.08) |
| Time to first sound | about 230 ms |
| Startup | under 10 ms |
| Output | 24 kHz, 16-bit mono |

A 21 second utterance renders in 1.2 seconds of CPU time and a six second sentence in 0.4 seconds. A core that boosts above base clock goes proportionally faster. The runner uses AVX2 on x86, NEON on ARM, and falls back to portable scalar code, so an older machine still works and only runs slower. Every run prints its own `[startup]`, `[first]` and `[RTF]` numbers, so you can check these claims on your own hardware.

Upstream reports up to 125x real time for the same weights on its own hardware. That machine boosts far past 1.7 GHz, and this runner widens the int8 weights to int16 pairs, so each frame streams twice the bytes it would with a true int8 kernel. The AVX2 kernels are 6.6x faster than the scalar fallback on identical input, so the speed that is there has been taken.

## Install the agent skill

Run this where the skill ZIP is. The example uses the current user's `.agents\skills` directory; other clients that support Agent Skills use their own skill directory.

```powershell
$skills = Join-Path $HOME '.agents\skills'
Expand-Archive -LiteralPath .\chotu-tts-skill-win-x64.zip -DestinationPath $skills
$say = Join-Path $skills 'chotu-tts\scripts\say.ps1'
& $say -Setup
& $say 'Hello. I can read this aloud for you.'
```

After the client reloads the skill, ask it to "read the last conclusion out loud in English" or "stop talking". The agent resolves the script path from the skill directory, so keep the whole `chotu-tts` folder together when deploying. An existing local install can instead be pointed at with the `CHOTU_TTS` environment variable, set to the absolute path of `chotu_tts.exe`. See the [skill reference](skill/chotu-tts/SKILL.md).

```powershell
& $say -Voice am_adam -Rate 1.15 'Your report is ready.'
& $say -Stop
& $say -Voice af_heart -Rate 1
```

The script starts the local resident process on demand and returns as soon as the request is sent. Voice and rate persist between calls, and `-Rate` accepts 0.5 to 2 with pitch following the rate. The default port is `7788`; pass the same `-Port` to every call after changing it. A successful script exit means the request was delivered — the sound still depends on the service and the default audio device.

## Command line: play and save

Run this inside the unpacked `chotu-tts-win-x64` directory. Only the first line is needed once. Drop `-p` to write the file silently.

```powershell
.\tools\setup-english.ps1
.\chotu_tts.exe 'Hello, how are you?' -v bf_emma -p -o hello.wav
.\chotu_tts.exe --ipa 'həlˈoʊ wˈɜːld' -o ipa.wav
.\chotu_tts.exe --help
```

Passing IPA directly (`--ipa`) skips the install entirely. An offline machine can point `-Wheel` at an already downloaded Windows x64 wheel. If the English front end reports a missing `VCRUNTIME140` or `MSVCP140`, install Microsoft's x64 runtime. [Offline install (Chinese)](docs/QUICKSTART.md) · [Visual C++ runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe)

| Accent | Voices |
| --- | --- |
| American female | `af_heart` (default), `af_bella`, `af_nicole` |
| American male | `am_adam`, `am_fenrir`, `am_michael` |
| British | `bf_emma`, `bm_lewis` |

The model speaks English only. Sentences containing Chinese, Japanese, Korean or emoji are skipped. Curly quotes, dashes and ellipses are fine.

## Batch and resident playback

`-i` reads one line at a time from standard input, reusing the model and resetting the synthesis state per line. This writes two sentences into a single WAV.

```powershell
'First sentence.', '@voice am_michael', '@rate 1.1', 'Second sentence.' | .\chotu_tts.exe -i -o report.wav
```

A single run and plain `-i` write `out.wav` by default. `-i -p` and `--serve` only write a file when `-o` is given. Resident mode accepts at most 1,048,575 bytes per line and 8,192 phonemes per sentence; a line over either limit is skipped.

Your own client can feed it with `.\chotu_tts.exe --serve 7788 -p`, which takes UTF-8 text one line per sentence. The service listens on `127.0.0.1`. `@voice NAME`, `@rate R`, `@stop` and `@voices` are control commands; send one command per connection, and `@voices` prints to the server log. With `--token S` the first line of a speech connection must be `S`, while local control connections still accept commands directly.

## Build from source

Run `.\build.bat` in the repository root. The script prefers MinGW-w64 GCC and also works from a configured MSVC x64 developer prompt. The repository ships `src/model_plan.c` together with `model.weights`, so the command line examples above work right after building. You can also try the skill from the source tree with `.\tools\say.ps1 -Setup` and `.\tools\say.ps1 'Hello.'`. The PowerShell skill is Windows-only.

### macOS and Linux

Run `./build.sh` in the repository root. It builds `./chotu_tts` with a C11 compiler, `-lpthread`, `-lm`, and on Linux `-ldl`; macOS also links AudioToolbox for playback. Install eSpeak NG for plain English (`brew install espeak-ng` on macOS, `sudo apt-get install espeak-ng` on Debian/Ubuntu), or pass `--ipa` to skip it. Python 3.10+ is only needed for the tests. `./build.sh engine_test` builds the optional numerical test binary.

```sh
./build.sh
./chotu_tts 'Hello, how are you?' -p -o hello.wav
python3 -m unittest tools.test_cli tools.test_real_usage
```

Development, regression and release steps are in [development and packaging (Chinese)](docs/DEVELOPMENT.md). Agents working in this repository should read [AGENTS.md (Chinese)](AGENTS.md) first.

## License

- The original runner, scripts, documentation and skill are MIT. [LICENSE](LICENSE)
- Chotu-TTS v0.3 by KingNish is Apache-2.0. The model files here are the converted execution plan, weights, config, vocabulary and the eight voices. [Upstream model card](https://huggingface.co/KingNish/Chotu-TTS-v0.3) · [Apache-2.0](licenses/Apache-2.0.txt)
- eSpeak NG is GPL-3.0-or-later and is fetched separately by the install script. Model version, conversion notes and the numerical implementations referenced are in [NOTICE](NOTICE).
