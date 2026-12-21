"""Exercise the Windows distribution from a clean directory after build.bat."""
import hashlib
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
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
