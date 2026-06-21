# Full Voice AI Pipeline

An end-to-end voice assistant that records a short clip from your microphone, transcribes it with Deepgram, generates a reply with an OpenAI chat model, synthesizes the reply to speech with OpenAI Text-to-Speech, and plays it back. Each stage is timed, and a latency breakdown is printed at the end.

## Features

- Microphone recording (fixed-duration capture with countdown)
- Speech-to-text via Deepgram's REST API (`nova-3` model, smart formatting)
- LLM response generation via OpenAI (`gpt-4o-mini`, concise voice-optimized replies)
- Text-to-speech via OpenAI TTS (`tts-1`, `alloy` voice, raw 24 kHz PCM)
- Audio playback through your speakers
- Per-stage and end-to-end latency reporting

## Tech Stack

- Python 3
- [sounddevice](https://python-sounddevice.readthedocs.io/) — recording and playback
- [scipy](https://scipy.org/) — WAV encoding
- [numpy](https://numpy.org/) — PCM handling
- [openai](https://pypi.org/project/openai/) — LLM and TTS
- [httpx](https://www.python-httpx.org/) — Deepgram REST calls
- [python-dotenv](https://pypi.org/project/python-dotenv/) — environment variable loading

## Prerequisites

- Python 3.8+
- A working microphone and speakers
- A Deepgram API key ([sign up](https://deepgram.com/))
- An OpenAI API key ([sign up](https://platform.openai.com/))
- PortAudio (required by `sounddevice`; on macOS install via `brew install portaudio`)

## Setup

1. Create and activate a virtual environment:

   ```bash
   python3 -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Configure environment variables. Create a `.env` file in the project root (see `.env.example`):

   ```env
   DEEPGRAM_API_KEY=your_deepgram_api_key
   OPENAI_API_KEY=your_openai_api_key
   ```

   Required variables:

   | Variable           | Description                          |
   | ------------------ | ------------------------------------ |
   | `DEEPGRAM_API_KEY` | Your Deepgram API key (speech-to-text) |
   | `OPENAI_API_KEY`   | Your OpenAI API key (LLM + TTS)      |

## Usage

Run the pipeline and follow the on-screen countdown to speak:

```bash
python main.py
```

By default it records for 5 seconds at 16 kHz, then transcribes, responds, speaks, and prints a latency breakdown.

## Project Structure

```
full-voiceai-pipeline/
├── main.py             # Full pipeline: record → transcribe → LLM → TTS → play
├── requirements.txt    # Python dependencies
├── .env                # API keys (not committed)
└── README.md
```
