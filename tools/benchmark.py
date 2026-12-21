"""Benchmark the pure C executable without requiring ORT or Python model APIs."""
import argparse
import os
import re
import statistics
import subprocess
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IPA = "həlˈoʊ wˈɜːld, ðɪs ɪz ə tˈɛst ʌv sˈɪmpəl spˈiːtʃ."
DONE = re.compile(r"(?P<audio>[0-9.]+)s audio  (?P<cpu>[0-9.]+)ms cpu / (?P<wall>[0-9.]+)ms wall")
KERNEL = re.compile(r"\[c\] (\w+)")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--first-chunk", type=int)
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--halo", type=int, default=8)
    parser.add_argument("--scalar", action="store_true")
    parser.add_argument("--ipa", default=DEFAULT_IPA)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2")
    executable = ROOT / ("chotu_tts.exe" if os.name == "nt" else "chotu_tts")
    if not executable.exists():
        raise SystemExit("chotu_tts missing. Run build.bat (Windows) or ./build.sh first.")
    environment = None
    if args.scalar:
        environment = os.environ.copy()
        environment["CHOTU_ENGINE_SCALAR"] = "1"
    with tempfile.TemporaryDirectory(prefix="chotu-bench-") as directory:
        output = Path(directory) / "out.wav"
        command = [executable, "--ipa", args.ipa, "--chunk", str(args.chunk), "--halo", str(args.halo), "-q", "-o", output]
        if args.first_chunk is not None:
            command.extend(["--first-chunk", str(args.first_chunk)])
        audio, cpu, wall, frames = [], [], [], []
        backend = 'scalar' if args.scalar else 'auto'
        for _ in range(args.runs):
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60, env=environment)
            if result.returncode:
                raise SystemExit(result.stderr)
            match = DONE.search(result.stderr)
            if not match:
                raise SystemExit("missing timing line")
            kernel = KERNEL.search(result.stderr)
            if kernel:
                backend = kernel.group(1)
            audio.append(float(match.group("audio")))
            cpu.append(float(match.group("cpu")))
            wall.append(float(match.group("wall")))
            with wave.open(str(output), "rb") as wav:
                frames.append(wav.getnframes())
    print(f"runs={args.runs} backend={backend} audio={statistics.median(audio):.2f}s frames={statistics.median(frames):.0f} cpu_ms_median={statistics.median(cpu):.1f} wall_ms_median={statistics.median(wall):.1f} cpu_ms_min={min(cpu):.1f}")

if __name__ == "__main__":
    main()
