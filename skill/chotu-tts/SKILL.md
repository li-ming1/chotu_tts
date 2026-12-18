---
name: chotu-tts
description: Speak English aloud on Windows when the user asks to hear a reply or read text aloud. Use for Chotu voice, speed and stop requests (朗读、换声、调速、停止).
---

Run PowerShell from this skill's directory, or resolve `scripts/say.ps1` relative to this file. Choose the requested action.

```powershell
.\scripts\say.ps1 'The build passed. All tests are green.'
.\scripts\say.ps1 -Voice am_adam -Rate 1.15 'Here is the short version.'
.\scripts\say.ps1 -Stop
```

Send one reply per call with punctuation. English only. For other languages, offer an English rendering. Pass text as a string argument. A leading `@` is reserved for controls.

Voice and speed persist. Reset with `-Voice af_heart -Rate 1`. Rate 0.5–2 also changes pitch. Playback runs in the background. A successful call confirms sending only.

If prompted for setup, run `.\scripts\say.ps1 -Setup` once to download the English front end from PyPI, then retry. For a missing EXE, use the complete skill ZIP or set `CHOTU_TTS` to a local `chotu_tts.exe` path.
