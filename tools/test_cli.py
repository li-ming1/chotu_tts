"""Black-box checks for the built command. Run from any directory."""
from pathlib import Path
import ctypes.util
import os
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / ('chotu_tts.exe' if os.name == 'nt' else 'chotu_tts')


def _has_espeak():
    if os.name == 'nt':
        return (ROOT / 'espeak-ng.dll').exists()
    if ctypes.util.find_library('espeak-ng'):
        return True
    return any(Path(p).exists() for p in (
        '/opt/homebrew/lib/libespeak-ng.dylib', '/opt/homebrew/lib/libespeak-ng.1.dylib',
        '/usr/local/lib/libespeak-ng.dylib', '/usr/local/lib/libespeak-ng.1.dylib',
        '/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1',
        '/usr/lib/aarch64-linux-gnu/libespeak-ng.so.1', '/usr/lib/libespeak-ng.so.1'))


NEEDS_ESPEAK = unittest.skipUnless(
    _has_espeak(), 'run tools/setup-english.ps1 or install espeak-ng for plain text')
IPA = 'həlˈoʊ wˈɜːld, ðɪs ɪz ə tˈɛst ʌv sˈɪmpəl spˈiːtʃ.'


class Cli(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)

    def run_cli(self, *args, exe=EXE, lines='', env=None):
        proc = subprocess.run([exe, *args], input=lines.encode(), cwd=self.folder, env=env,
                              capture_output=True, timeout=45)
        log = proc.stderr.decode(errors='replace')
        self.assertEqual(proc.returncode, 0, log)
        return log

    def test_stream(self):
        log = self.run_cli('-i', '--ipa', '--first-chunk', '8',
                           lines=f'@rate 2\n{IPA}\n')
        self.assertIn('in= 8 (+8 halo)', log)
        self.assertIn('in=32 (+8 halo)', log)
        self.assertIn('[startup]', log)
        self.assertIn('[first]', log)
        with wave.open(str(self.folder / 'out.wav')) as audio:
            seconds = audio.getnframes() / audio.getframerate()
            self.assertIn(f'{seconds:.2f}s audio', log)

    @NEEDS_ESPEAK
    def test_daemon(self):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            address = sock.getsockname()
        with subprocess.Popen([EXE, '--serve', str(address[1])], cwd=self.folder,
                              stderr=subprocess.PIPE) as server:
            try:
                deadline = time.monotonic() + 30
                while True:
                    try:
                        client = socket.create_connection(address, timeout=30)
                        break
                    except ConnectionRefusedError:
                        if time.monotonic() > deadline or server.poll() is not None:
                            raise
                        time.sleep(0.05)
                with client:
                    client.sendall('“It’s a test”—and this is a longer sentence.\n'.encode())
                    client.shutdown(socket.SHUT_WR)
                    self.assertEqual(client.recv(1), b'')
            finally:
                server.terminate()
                log = server.communicate(timeout=10)[1].decode(errors='replace')
        self.assertFalse((self.folder / 'out.wav').exists())
        self.assertIn('in= 8 (+8 halo)', log)
        self.assertIn('[utt 1]', log)

    def test_portable_backend(self):
        for name in (EXE.name, 'vocab.json', 'af_heart.bin', 'am_adam.bin', 'model.weights'):
            shutil.copy2(ROOT / name, self.folder / name)
        # Repeating a speaker after a change must restart all nine states.
        args = ['--ipa', '--first-chunk', '8']
        exe = self.folder / EXE.name
        self.run_cli(*args, IPA, exe=exe)
        with wave.open(str(self.folder / 'out.wav')) as audio:
            first = audio.readframes(audio.getnframes())
            self.assertEqual(audio.getframerate(), 24000)
            self.assertTrue(any(first))
        lines = f'{IPA}\n@voice am_adam\n{IPA}\n@voice af_heart\n{IPA}\n'
        self.run_cli(*args, '-i', lines=lines, exe=exe)
        with wave.open(str(self.folder / 'out.wav')) as audio:
            data = audio.readframes(audio.getnframes())
        self.assertEqual(data[:len(first)], first)
        self.assertEqual(data[-len(first):], first)
        other = data[len(first):-len(first)]
        self.assertTrue(any(other))
        self.assertNotEqual(other, first)

    def test_scalar_avx2_parity(self):
        # Fixed IPA runs two steps (T=32 and T=17) over all model shapes,
        # including odd tail widths (40, 514, 771) and broadcast elementwise ops.
        scalar_env = {**os.environ, 'CHOTU_ENGINE_SCALAR': '1'}
        log = self.run_cli('--ipa', IPA, '-q', env=scalar_env)
        if '[c] scalar' not in log:
            self.skipTest('scalar override is not available for this SIMD backend')
        expected = (self.folder / 'out.wav').read_bytes()
        log = self.run_cli('--ipa', IPA, '-q')
        if '[c] avx2' not in log:
            self.skipTest('AVX2 not available')
        self.assertEqual((self.folder / 'out.wav').read_bytes(), expected)

    def test_ipa_portable(self):
        for name in (EXE.name, 'vocab.json', 'af_heart.bin', 'model.weights'):
            shutil.copy2(ROOT / name, self.folder / name)
        (self.folder / 'debug.bin').write_bytes(b'test')
        log = self.run_cli('--ipa', IPA, exe=self.folder / EXE.name)
        self.assertNotIn('debug', log)
        with wave.open(str(self.folder / 'out.wav')) as audio:
            self.assertEqual(audio.getnframes(), 73200)


if __name__ == '__main__':
    unittest.main()
