"""Black-box acceptance checks for the real user paths of Chotu-TTS.

These checks intentionally exercise the executable instead of individual kernels.
Run them after ``build.bat`` or ``./build.sh`` from the project root.
"""

from array import array
from pathlib import Path
import ctypes.util
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import wave

ROOT = Path(os.environ.get('CHOTU_TEST_RUNTIME', Path(__file__).resolve().parents[1]))
EXE = ROOT / ('chotu_tts.exe' if os.name == 'nt' else 'chotu_tts')
IPA = "həlˈoʊ wˈɜːld, ðɪs ɪz ə tˈɛst ʌv sˈɪmpəl spˈiːtʃ."
VOICES = ("af_heart", "af_bella", "af_nicole", "am_adam",
          "am_fenrir", "am_michael", "bf_emma", "bm_lewis")


def _has_espeak():
    if os.name == "nt":
        return (ROOT / "espeak-ng.dll").exists()
    if ctypes.util.find_library("espeak-ng"):
        return True
    return any(Path(p).exists() for p in (
        "/opt/homebrew/lib/libespeak-ng.dylib", "/opt/homebrew/lib/libespeak-ng.1.dylib",
        "/usr/local/lib/libespeak-ng.dylib", "/usr/local/lib/libespeak-ng.1.dylib",
        "/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1",
        "/usr/lib/aarch64-linux-gnu/libespeak-ng.so.1", "/usr/lib/libespeak-ng.so.1"))


NEEDS_ESPEAK = unittest.skipUnless(
    'CHOTU_TEST_RUNTIME' in os.environ or _has_espeak(),
    "run tools/setup-english.ps1 or install espeak-ng for plain text")


def wav_stats(path: Path):
    with wave.open(str(path), "rb") as audio:
        raw = audio.readframes(audio.getnframes())
        samples = array("h", raw)
        if samples and sys.byteorder != "little":
            samples.byteswap()
        peak = max((abs(sample) for sample in samples), default=0)
        rms = (sum(sample * sample for sample in samples) / len(samples)) ** 0.5 if samples else 0.0
        return {
            "frames": audio.getnframes(),
            "rate": audio.getframerate(),
            "channels": audio.getnchannels(),
            "width": audio.getsampwidth(),
            "peak": peak,
            "rms": rms,
            "clipped": sum(abs(sample) >= 32767 for sample in samples),
            "raw": raw,
        }


def run_exe(exe: Path, args, *, cwd: Path, input_text: str | None = None, timeout: float = 90):
    encoded = input_text.encode("utf-8") if input_text is not None else None
    proc = subprocess.run(
        [str(exe), *(str(arg) for arg in args)],
        cwd=str(cwd),
        input=encoded,
        capture_output=True,
        timeout=timeout,
    )
    return proc, proc.stderr.decode("utf-8", errors="replace")


def copy_runtime(folder: Path, *, voices=("af_heart",), espeak=False):
    shutil.copy2(EXE, folder / EXE.name)
    for name in ("vocab.json", "model.weights"):
        shutil.copyfile(ROOT / name, folder / name)
    for voice in voices:
        shutil.copyfile(ROOT / f"{voice}.bin", folder / f"{voice}.bin")
    if espeak and os.name == "nt":
        shutil.copyfile(ROOT / "espeak-ng.dll", folder / "espeak-ng.dll")
        shutil.copytree(ROOT / "espeak-ng-data", folder / "espeak-ng-data")


def connect_when_ready(proc, address):
    deadline = time.monotonic() + 30
    while True:
        try:
            return socket.create_connection(address, timeout=5)
        except OSError:
            if proc.poll() is not None:
                raise RuntimeError("server exited before accepting a connection")
            if time.monotonic() >= deadline:
                raise TimeoutError("server did not start listening")
            time.sleep(0.05)


def finish_socket(sock: socket.socket):
    sock.shutdown(socket.SHUT_WR)
    while sock.recv(4096):
        pass
    sock.close()


class RealUsage(unittest.TestCase):
    @unittest.skipUnless('CHOTU_TEST_RUNTIME' in os.environ, 'packaged playback probe')
    def test_playback(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            output = folder / 'play.wav'
            args = [EXE, '--ipa', IPA, '-p', '-o', output]
            env = os.environ.copy()
            if sys.platform == 'linux':
                # Capture what the ALSA backend actually writes, including the last buffer.
                config = folder / 'asound.conf'
                capture = folder / 'alsa.raw'
                config.write_text('pcm.null { type null }\n'
                                  'pcm.!default { type file slave.pcm "null" '
                                  f'file "{capture}" format "raw" }}\n', encoding='utf-8')
                env['ALSA_CONFIG_PATH'] = str(config)
            proc = subprocess.run(args, cwd=folder, env=env, capture_output=True, timeout=20)
            log = proc.stderr.decode(errors='replace')
            self.assertEqual(proc.returncode, 0, log)
            sound = wav_stats(output)
            self.assertGreater(sound['rms'], 100)
            if sys.platform == 'linux':
                self.assertNotIn('--play ignored', log)
                self.assertEqual(capture.read_bytes(), sound['raw'])
                config.write_text('pcm.!default { type null_device_missing }\n', encoding='utf-8')
                output.unlink()
                fallback = subprocess.run(args, cwd=folder, env=env, capture_output=True, timeout=20)
                self.assertEqual(fallback.returncode, 0, fallback.stderr)
                self.assertIn(b'--play ignored', fallback.stderr)
                self.assertEqual(wav_stats(output)['raw'], sound['raw'])
            elif '--play ignored' in log:
                self.skipTest('no audio device, WAV fallback passed, playback unverified')
            self.assertIn('[play] drained', log)
            print('Playback drained successfully')

    @unittest.skipUnless('CHOTU_SAMPLES' in os.environ, 'release listening samples')
    def test_listening_samples(self):
        samples = Path(os.environ['CHOTU_SAMPLES'])
        samples.mkdir(parents=True, exist_ok=True)
        utterance = 'Hello, world. This is a test of simple speech.'
        cases = [
            ('ipa', ['--ipa', IPA], None),
            ('english', [utterance], None),
            ('voice-rate', ['-i'], f'@voice am_adam\n@rate 1.15\n{utterance}\n'
             'The second sentence should play through to the end.\n'),
        ]
        for name, args, text in cases:
            with self.subTest(sample=name):
                output = samples / f'{name}.wav'
                proc, log = run_exe(EXE, [*args, '-o', output], cwd=samples, input_text=text)
                self.assertEqual(proc.returncode, 0, log)
                stats = wav_stats(output)
                self.assertGreater(stats['rms'], 100, log)
                self.assertEqual(stats['clipped'], 0, log)
                print(f"{name}: {stats['frames']} frames, RMS {stats['rms']:.1f}, peak {stats['peak']}")

    @NEEDS_ESPEAK
    def test_unicode_paths(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            folder = root / "本地语音 English"
            folder.mkdir()
            copy_runtime(folder, espeak=True)
            for args in (["--ipa", IPA], ["Hello there."]):
                with self.subTest(args=args):
                    output = root / f"试音 {len(args)}.wav"
                    proc, log = run_exe(folder / EXE.name, [*args, "-o", output], cwd=root)
                    self.assertEqual(proc.returncode, 0, log)
                    self.assertIn("[voices] af_heart", log)
                    self.assertGreater(wav_stats(output)["rms"], 100.0)

    @NEEDS_ESPEAK
    def test_plain_text_unicode_numbers_and_audio_health(self):
        text = "Version 2.0 is ready—please test “smart quotes,” contractions, and an ellipsis…"
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            output = folder / "plain.wav"
            proc, log = run_exe(EXE, [text, "-o", output, "-q"], cwd=folder)
            self.assertEqual(proc.returncode, 0, log)
            self.assertNotIn("English only", log)
            stats = wav_stats(output)
            self.assertEqual((stats["rate"], stats["channels"], stats["width"]), (24000, 1, 2))
            self.assertGreater(stats["frames"], 0)
            self.assertGreater(stats["rms"], 100.0)
            self.assertLess(stats["peak"], 32767)
            self.assertEqual(stats["clipped"], 0)

    def test_stdin_state_and_rate_controls(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            output = folder / "lines.wav"
            single = folder / "single.wav"
            proc, log = run_exe(EXE, ["--ipa", IPA, "-o", single, "--first-chunk", 8, "-q"], cwd=folder)
            self.assertEqual(proc.returncode, 0, log)
            first = wav_stats(single)["raw"]
            lines = f"{IPA}\n@voice am_adam\n{IPA}\n@voice af_heart\n{IPA}\n"
            proc, log = run_exe(
                EXE, ["-i", "--ipa", "-o", output, "--first-chunk", 8],
                cwd=folder,
                input_text=lines,
            )
            self.assertEqual(proc.returncode, 0, log)
            self.assertIn("[cmd] voice am_adam", log)
            self.assertIn("[cmd] voice af_heart", log)
            combined = wav_stats(output)["raw"]
            self.assertTrue(combined.startswith(first))
            self.assertTrue(combined.endswith(first))
            middle = combined[len(first):-len(first)]
            self.assertNotEqual(first, middle)

            fast = folder / "fast.wav"
            proc, log = run_exe(
                EXE, ["-i", "--ipa", "-o", fast, "-q"],
                cwd=folder,
                input_text=f"@rate 2\n{IPA}\n",
            )
            self.assertEqual(proc.returncode, 0, log)
            self.assertLess(wav_stats(fast)["frames"], 73200)

    def test_all_voices_audio_health(self):
        text = "həlˈoʊ wˈɜːld, ðɪs ɪz ə nˈætʃərəl tˈɛst."
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            for voice in VOICES:
                output = folder / f"{voice}.wav"
                proc, log = run_exe(
                    EXE, ["--ipa", text, "-v", voice, "-o", output, "-q"], cwd=folder
                )
                self.assertEqual(proc.returncode, 0, f"{voice}: {log}")
                stats = wav_stats(output)
                self.assertGreater(stats["frames"], 0, voice)
                self.assertGreater(stats["rms"], 100.0, voice)
                self.assertLess(stats["peak"], 32767, voice)
                self.assertEqual(stats["clipped"], 0, voice)

    def test_long_line_and_overflow_recovery(self):
        long_ipa = chr(0x2C8) * 6000  # 18,000 UTF-8 bytes, still below MAX_PHON
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            output = folder / "long.wav"
            proc, log = run_exe(
                EXE, ["-i", "--ipa", "-o", output, "--chunk", 128, "--first-chunk", 128],
                cwd=folder,
                input_text=long_ipa + "\n",
                timeout=90,
            )
            self.assertEqual(proc.returncode, 0, log[-2000:])
            self.assertIn("[utt 1]", log)
            self.assertNotIn("[utt 2]", log)
            self.assertGreater(wav_stats(output)["frames"], 1000000)

            output = folder / "recovered.wav"
            too_long = chr(0x2C8) * 9000
            proc, log = run_exe(
                EXE, ["-i", "--ipa", "-q", "-o", output],
                cwd=folder,
                input_text=f"{too_long}\n{IPA}\n",
            )
            self.assertEqual(proc.returncode, 0, log)
            self.assertIn("phoneme sequence is too long", log)
            self.assertGreater(wav_stats(output)["frames"], 0)

            output = folder / "line_limit.wav"
            too_wide = "x" * (1 << 20)
            proc, log = run_exe(
                EXE, ["-i", "--ipa", "-q", "-o", output],
                cwd=folder,
                input_text=f"{too_wide}\n{IPA}\n",
            )
            self.assertEqual(proc.returncode, 0, log)
            self.assertIn("input line exceeds", log)
            self.assertGreater(wav_stats(output)["frames"], 0)

    def test_token_controls_stop_and_daemon_wav(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            port = self._free_port()
            output = folder / "daemon.wav"
            options = []
            env = os.environ.copy()
            if 'CHOTU_TEST_RUNTIME' in env:
                options.append('-p')
                if sys.platform == 'linux':
                    config = folder / 'asound.conf'
                    config.write_text('pcm.!default { type null }\n', encoding='utf-8')
                    env['ALSA_CONFIG_PATH'] = str(config)
            proc = subprocess.Popen(
                [str(EXE), "--serve", str(port), "--ipa", "--token", "secret", "-q", "-o", str(output),
                 *options], env=env,
                cwd=str(folder),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                probe = connect_when_ready(proc, ("127.0.0.1", port))
                probe.close()

                control = connect_when_ready(proc, ("127.0.0.1", port))
                control.sendall(b"@rate 1.25\n@voice am_adam\n")
                finish_socket(control)

                long_ipa = chr(0x2C8) * 6000
                speech = connect_when_ready(proc, ("127.0.0.1", port))
                speech.sendall(("secret\n" + long_ipa + "\n").encode("utf-8"))
                speech.shutdown(socket.SHUT_WR)
                time.sleep(0.05)
                stop = connect_when_ready(proc, ("127.0.0.1", port))
                stop.sendall(b"@stop\n")
                stop.shutdown(socket.SHUT_WR)
                stop.close()
                time.sleep(0.2)
                while speech.recv(4096):
                    pass
                speech.close()

                interrupted_size = output.stat().st_size
                follow_up = connect_when_ready(proc, ("127.0.0.1", port))
                follow_up.settimeout(15)
                follow_up.sendall(("secret\n" + IPA + "\n").encode("utf-8"))
                finish_socket(follow_up)
                self.assertIsNone(proc.poll())
            finally:
                proc.terminate()
                try:
                    _, raw_log = proc.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    _, raw_log = proc.communicate(timeout=10)
            log = raw_log.decode("utf-8", errors="replace")
            self.assertIn("[cmd] rate 1.25x", log)
            self.assertIn("[cmd] voice am_adam", log)
            self.assertIn("[cmd] stop", log)
            self.assertNotIn('playback failed', log)
            if options:
                if sys.platform == 'linux':
                    self.assertNotIn('--play ignored', log)
                print('Daemon stop and resume:', 'WAV fallback' if '--play ignored' in log else 'playback')
            self.assertGreater(output.stat().st_size, interrupted_size)
            stats = wav_stats(output)
            self.assertGreater(stats["frames"], 0)
            self.assertLess(stats["frames"], 2500000)
            self.assertEqual(stats["clipped"], 0)

    def test_missing_runtime_files_have_actionable_errors(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            shutil.copy2(EXE, folder / EXE.name)
            shutil.copyfile(ROOT / "vocab.json", folder / "vocab.json")
            proc, log = run_exe(folder / EXE.name, ["--ipa", IPA], cwd=folder)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("extract_weights.py", log)

            if os.name == "nt":
                copy_runtime(folder, espeak=False)
                (folder / "espeak-ng.dll").unlink(missing_ok=True)
                proc, log = run_exe(folder / EXE.name, ["hello world"], cwd=folder)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("--ipa", log)

    @staticmethod
    def _free_port():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]


if __name__ == "__main__":
    unittest.main()
