# kimi_hear_you

Always-listening local assistant:

- Mic always on
- VAD segments utterances (no ASR during VAD)
- SenseVoiceSmall (local) transcribes each utterance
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
cat config.yaml
```

3) Run:

```bash
python -m kimi_hear_you run
```

Options:

- `python -m kimi_hear_you run --no-ui` (no overlay window; keeps Web UI + backend)
- `python -m kimi_hear_you run --no-kimi` (only ASR → `transcript.md`)

## Notes (macOS)

- Ensure Terminal/Python has microphone permission: **System Settings → Privacy & Security → Microphone**.
- `sounddevice` uses PortAudio; on some setups you may need to install PortAudio.
