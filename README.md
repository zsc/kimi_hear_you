# kimi_hear_you

Always-listening local assistant:

- Mic always on
- VAD segments utterances (no ASR during VAD)
- SenseVoiceSmall (local) transcribes each utterance
- (Optional) speaker diarization (online) via FunASR `cam++`
- (Optional) switch ASR engine to FunASR `paraformer-vad-punc-spk`
- Appends transcripts to `data/transcript.md`
- File append triggers `kimi` (PTY) for summary/response
- Always-on-top overlay shows the latest summary; click opens local Web UI

## Quickstart

1) Install deps:

```bash
pip install -r requirements.txt
```

2) (Optional) edit `config.yaml`:

```bash
# model is already set to: ~/.cache/huggingface/hub/models--FunAudioLLM--SenseVoiceSmall/
# change ports / VAD params here if needed
# enable speaker diarization under: sd.enabled
# switch ASR engine under: asr.engine (sensevoice-small / paraformer-vad-punc-spk)
cat config.yaml
```

3) Run:

```bash
python -m kimi_hear_you run
```

Options:

- `python -m kimi_hear_you run --no-ui` (no overlay window; keeps Web UI + backend)
- `python -m kimi_hear_you run --no-kimi` (only ASR → `transcript.md`)
- `python -m kimi_hear_you run --no-sd` (disable speaker diarization/embedding)

## Notes (macOS)

- Ensure Terminal/Python has microphone permission: **System Settings → Privacy & Security → Microphone**.
- `sounddevice` uses PortAudio; on some setups you may need to install PortAudio.
- If memory grows a lot on Apple Silicon, try `--no-sd` (or set `sd.device: cpu`), and consider setting `asr.mps_memory_fraction` / `sd.mps_memory_fraction` in `config.yaml`.
