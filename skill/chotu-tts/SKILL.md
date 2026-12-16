---
name: chotu-tts
description: Speak out loud through the user's speakers with a local 800K-parameter English TTS (Chotu-TTS v0.3, plain C, ~110x real time). Use whenever the user asks to hear something, wants a spoken answer, or asks you to talk instead of write. Also use to switch voice, change speed, or stop talking.
---

# chotu-tts — make the agent talk

Everything goes through one script. It returns in ~45 ms and the audio keeps playing
afterwards, so never wait for speech to finish.

```powershell
$TTS = "D:\vs2022cs\cpro\chotu_tts\tools\say.ps1"
& $TTS "Hello. I am speaking through Chotu T T S."
```

The first call after a cold boot starts a resident daemon and takes ~3 s; every call
after that is instant. The daemon stays up until Windows reboots — do not restart it.

## The one rule that matters

**Send the whole reply in ONE call.** The daemon queues sentences and speaks them in
order, so a single call with ten sentences is smooth; ten separate calls are also fine
but each costs a round trip.

Write it as you would say it: short sentences, real punctuation. Punctuation is turned
into prosody, so commas and full stops are load-bearing — do not strip them.

Do not send: code, file paths, URLs, tables, version numbers, or anything you would not
say out loud. Say "the build passed", not "exit code 0".

## Voice, speed, stop

```powershell
& $TTS -Voice am_adam "Deeper voice."          # switch voice, effective immediately
& $TTS -Rate 1.25 "A little faster."           # 1.0 = normal; jumps are audible, keep <= 1.4
& $TTS -Stop                                   # cut off whatever is being said, right now
```

Voices: `af_heart` (default, warm female), `af_bella`, `af_nicole`, `am_adam` (deep male),
`am_fenrir`, `am_michael`, `bf_emma` (British female), `bm_lewis` (British male).
Pick by mood, not at random; keep the same voice for a whole conversation unless the
user asks for a change or the tone clearly shifts.

`-Stop` is a control command on its own connection: it lands mid-sentence within ~150 ms.
Use it when the user interrupts, when you realise you are reading the wrong thing, or
before replacing a long answer with a short one.

## Pipelining while you are still writing

Text you send is spoken as it arrives, so you can keep the user listening while you
keep working: speak the first conclusion, then call other tools, then speak the rest.
That works because the call returns immediately — it does not block on playback.

Prefer this order: state the answer → speak it → do the slow work → speak the result.

## Limits (do not promise more)

- **English only.** Chinese/Japanese/Korean/emoji are dropped with a warning, silently
  from the user's point of view. For Chinese, this tool is the wrong one.
- 24 kHz mono, one voice at a time, no prosody markup, no SSML, no emphasis control.
- No microphone: it cannot hear the user. It is output only.
- Speaking costs ~1/100th of real time, but **playback is real time**: 30 s of text is
  30 s of audio. Keep spoken replies under ~10 sentences unless asked otherwise.
- The daemon plays at 1x. At `-Rate 1.0` the machine is idle ~97% of the time while
  talking, so raising the rate costs nothing in CPU.

## When the daemon misbehaves

```powershell
& $TTS -Stop                                   # usually all it needs
Get-Process chotu_tts | Stop-Process -Force    # last resort; next call restarts it
```

If the call throws "daemon did not come up", check that `chotu_tts.exe` is still next to
the repo and that nothing else holds port 7788 (`-Port 7789` moves it).
