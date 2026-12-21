"""Build native packages and test the exact archives destined for release."""
import hashlib
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import unittest
import wave
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SHELL = ['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File']


def check_sums(folder):
    lines = (folder / 'SHA256SUMS.txt').read_text(encoding='ascii').splitlines()
    expected = {name: digest.lower() for digest, name in (line.split('  ', 1) for line in lines)}
    actual = {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in folder.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt'}
    return expected == actual and len(expected) == len(lines)


class ReleaseCollection(unittest.TestCase):
    def test_only_complete_matching_builds_are_collected(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            command = [sys.executable, ROOT / 'tools/collect_release.py', 'builds', 'dist', 'abc123']
            for target in ('linux-x64', 'linux-arm64', 'macos-x64', 'macos-arm64', 'win-x64'):
                job = work / 'builds' / f'native-{target}'
                packages = job / 'packages'
                packages.mkdir(parents=True)
                (job / 'commit.txt').write_text('abc123')
                names = [f'chotu-tts-{target}.tar.gz']
                if target == 'win-x64':
                    names = ['chotu-tts-win-x64.zip', 'chotu-tts-skill-win-x64.zip']
                lines = []
                for name in names:
                    data = name.encode()
                    (packages / name).write_bytes(data)
                    lines.append(f'{hashlib.sha256(data).hexdigest()}  {name}\n')
                (packages / 'SHA256SUMS.txt').write_text(''.join(lines))
            subprocess.run(command, cwd=work, check=True)
            self.assertTrue(check_sums(work / 'dist'))
            self.assertEqual(len(list((work / 'dist').iterdir())), 7)
            command[3] = 'bad'
            for failure in ('commit', 'checksum', 'missing'):
                with self.subTest(failure=failure):
                    (job / 'commit.txt').write_text('other' if failure == 'commit' else 'abc123')
                    if failure == 'checksum':
                        (packages / names[0]).write_bytes(b'truncated')
                    if failure == 'missing':
                        (packages / names[0]).unlink()
                    result = subprocess.run(command, cwd=work, capture_output=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse((work / 'bad').exists())


class NativeRelease(unittest.TestCase):
    def test_cli_archive(self):
        # CI keeps the tested archives. Local runs never replace release/.
        with tempfile.TemporaryDirectory(dir=ROOT, prefix='.release-') as name:
            output = Path(os.environ.get('CHOTU_CI_OUTPUT', name)).resolve()
            packages = output / 'packages'
            subprocess.run([sys.executable, ROOT / 'tools/package.py', packages],
                           cwd=ROOT, check=True, timeout=60)
            self.assertTrue(check_sums(packages))
            system = {'win32': 'win', 'darwin': 'macos', 'linux': 'linux'}[sys.platform]
            machine = platform.machine().lower()
            arch = {'amd64': 'x64', 'x86_64': 'x64', 'arm64': 'arm64', 'aarch64': 'arm64'}[machine]
            target = f'{system}-{arch}'
            self.assertEqual(os.environ.get('CHOTU_TARGET', target), target)
            base = f'chotu-tts-{target}'
            with tempfile.TemporaryDirectory(prefix='chotu package ') as folder:
                work = Path(folder)
                if os.name == 'nt':
                    with zipfile.ZipFile(packages / f'{base}.zip') as archive:
                        archive.extractall(work)
                else:
                    with tarfile.open(packages / f'{base}.tar.gz') as archive:
                        for entry in archive:
                            self.assertTrue(entry.isfile())
                            self.assertTrue(entry.name.startswith(base + '/'))
                            self.assertNotIn('..', Path(entry.name).parts)
                        if hasattr(tarfile, 'data_filter'):
                            archive.extractall(work, filter='data')
                        else:
                            archive.extractall(work)
                runtime = work / base
                self.assertTrue(check_sums(runtime))
                exe = runtime / ('chotu_tts.exe' if os.name == 'nt' else 'chotu_tts')
                self.assertTrue(os.access(exe, os.X_OK))
                self.assertEqual(exe.read_bytes(), (ROOT / exe.name).read_bytes())
                self.assertEqual((runtime / 'README.md').read_bytes(),
                                 (ROOT / 'docs/QUICKSTART.md').read_bytes())
                for path in ('LICENSE', 'NOTICE', 'licenses/Apache-2.0.txt',
                             'licenses/ONNXRuntime-MIT.txt', 'vocab.json', 'model.weights'):
                    self.assertEqual((runtime / path).read_bytes(), (ROOT / path).read_bytes())
                self.assertEqual(len(list(runtime.glob('*.bin'))), 8)
                for pattern in ('*espeak*', '*.onnx', '*.py', '*.wav'):
                    self.assertFalse(list(runtime.rglob(pattern)))
                subprocess.run([exe, '--ipa', 'həlˈoʊ wˈɜːld', '-o', 'offline.wav'],
                               cwd=work, timeout=30, check=True)
                with wave.open(str(work / 'offline.wav')) as audio:
                    self.assertEqual((audio.getframerate(), audio.getnframes()), (24000, 14400))
                if os.name == 'nt':
                    with zipfile.ZipFile(packages / 'chotu-tts-skill-win-x64.zip') as skill:
                        skill.extractall(work)
                    self.assertTrue(check_sums(work / 'chotu-tts'))
                    assets = work / 'chotu-tts/assets'
                    for path in runtime.rglob('*'):
                        if path.is_file() and path.suffix in ('.exe', '.ps1', '.weights', '.bin', '.json'):
                            self.assertEqual((assets / path.relative_to(runtime)).read_bytes(), path.read_bytes())
                if 'CHOTU_CI_OUTPUT' in os.environ:
                    self.check_candidate(runtime, work, output / 'samples')

    def check_candidate(self, runtime, work, samples):
        if os.name == 'nt':
            # Reuse the files verified by setup-english.ps1 after the offline test.
            shutil.copyfile(ROOT / 'espeak-ng.dll', runtime / 'espeak-ng.dll')
            shutil.copytree(ROOT / 'espeak-ng-data', runtime / 'espeak-ng-data')
        env = dict(os.environ, CHOTU_TEST_RUNTIME=str(runtime), CHOTU_SAMPLES=str(samples))
        subprocess.run([sys.executable, ROOT / 'tools/test_real_usage.py', '-v'],
                       cwd=work, env=env, check=True, timeout=240)
        for name in ('english.wav', 'ipa.wav', 'voice-rate.wav'):
            with wave.open(str(samples / name)) as audio:
                self.assertEqual((audio.getframerate(), audio.getsampwidth(), audio.getnchannels()),
                                 (24000, 2, 1))
                self.assertGreater(audio.getnframes(), 0)


@unittest.skipUnless(sys.platform == 'win32', 'Windows release packages')
class Release(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='chotu release ')
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.env = os.environ.copy()
        self.env.pop('CHOTU_TTS', None)

    def run_script(self, script, *args, cwd=None):
        return subprocess.run([*SHELL, script, *args], cwd=cwd or self.work, env=self.env,
                              capture_output=True, timeout=60)

    def test_distributions(self):
        # A second build must never pick up a local DLL or a previous user's WAV.
        project = self.work / 'project'
        for pattern in ('*.bin', '*.json', '*.weights', 'chotu_tts.exe', 'espeak-ng.dll',
                        'LICENSE', 'NOTICE', 'licenses/*', 'tools/*.ps1', 'docs/*.md',
                        'skill/chotu-tts/SKILL.md', 'skill/chotu-tts/scripts/*.ps1'):
            for path in ROOT.glob(pattern):
                dest = project / path.relative_to(ROOT)
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(path, dest)
        (project / 'espeak-ng-data').mkdir()
        (project / 'espeak-ng-data/old').write_bytes(b'local only')
        release = project / 'release'
        for _ in range(2):
            result = self.run_script(project / 'tools/package.ps1', cwd=project)
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((release / 'chotu-tts-win-x64.zip').is_file(), list(release.iterdir()))
        self.assertTrue(check_sums(release))
        for archive, name, runtime in [('chotu-tts-win-x64.zip', 'chotu-tts-win-x64', '.'),
                                       ('chotu-tts-skill-win-x64.zip', 'chotu-tts', 'assets')]:
            with zipfile.ZipFile(release / archive) as package:
                package.extractall(self.work)
            folder = self.work / name
            self.assertTrue(check_sums(folder))
            for filename in ('LICENSE', 'NOTICE', 'licenses/Apache-2.0.txt', 'licenses/ONNXRuntime-MIT.txt'):
                self.assertTrue((folder / filename).is_file(), filename)
            self.assertFalse(list(folder.rglob('espeak-ng*')))
            self.assertFalse(list(folder.rglob('*.onnx')))
            self.assertFalse(list(folder.rglob('*.py')))
            exe = folder / runtime / 'chotu_tts.exe'
            self.assertEqual(len(list(exe.parent.glob('*.bin'))), 8)
            output = folder / 'hello.wav'
            result = subprocess.run([exe, '--ipa', 'həlˈoʊ wˈɜːld', '-o', output],
                                    cwd=self.work, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            with wave.open(str(output)) as wav:
                self.assertEqual((wav.getframerate(), wav.getnframes()), (24000, 14400))

        skill = self.work / 'chotu-tts'
        self.assertTrue((skill / 'SKILL.md').is_file())
        script = skill / 'scripts/say.ps1'
        # Installation is explicit. A bad download must never become a local DLL.
        bad = self.work / 'bad.whl'
        bad.write_bytes(b'corrupt')
        result = self.run_script(skill / 'assets/tools/setup-english.ps1', '-Wheel', bad)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'SHA256', result.stderr)
        self.assertFalse((skill / 'assets/espeak-ng.dll').exists())
        # Reserve an unused port so the test never talks to a running user daemon.
        with socket.socket() as reservation:
            reservation.bind(('127.0.0.1', 0))
            port = str(reservation.getsockname()[1])
            result = self.run_script(script, '-Port', port, 'Read this and keep talking.')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'-Setup', result.stderr)

    def test_script_sends_each_control_separately(self):
        # The daemon can read exactly one control line per connection while speaking.
        with socket.socket() as server:
            server.bind(('127.0.0.1', 0))
            server.listen(8)
            server.settimeout(2)
            result = self.run_script(ROOT / 'tools/say.ps1', '-Port', str(server.getsockname()[1]),
                                     '-Voice', 'am_adam', '-Rate', '1.25', 'First. Second.')
            self.assertEqual(result.returncode, 0, result.stderr)
            packets = []
            while not packets or packets[-1] != b'First.\nSecond.\n':
                with server.accept()[0] as client, client.makefile('rb') as stream:
                    data = stream.read()
                    if data:
                        packets.append(data)
                self.assertLessEqual(len(packets), 3)
            self.assertCountEqual(packets[:-1], [b'@rate 1.25\n', b'@voice am_adam\n'])


if __name__ == '__main__':
    unittest.main()
