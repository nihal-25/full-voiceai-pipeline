"""
Full Voice AI Pipeline: Speech In → Text → Speech Out

Records audio from microphone, transcribes with Deepgram,
gets an LLM response from OpenAI, generates speech with OpenAI TTS,
and plays it back. Measures end-to-end latency.
"""

import io
import os
import sys
import time
import struct
import wave

import httpx
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write as wav_write
from dotenv import load_dotenv
from openai import OpenAI


def check_api_keys():
    """Validate all required API keys are present."""
    required = ["DEEPGRAM_API_KEY", "OPENAI_API_KEY"]
    missing = [k for k in required if not os.getenv(k)]
    if missing:
        print(f"ERROR: Missing environment variables: {', '.join(missing)}")
        print("Add them to the .env file in this directory.")
        sys.exit(1)


def record_audio(duration: int, sample_rate: int) -> bytes:
    """Record audio from microphone and return WAV bytes."""
    print(f"\n🎤 Get ready to speak...")
    for i in [3, 2, 1]:
        print(f"   {i}...")
        time.sleep(1)
    print(f"   🔴 RECORDING NOW for {duration} seconds — SPEAK!")

    try:
        audio_data = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
        )
        sd.wait()
    except sd.PortAudioError as e:
        print(f"ERROR: Audio device error: {e}")
        print("Make sure a microphone is connected and accessible.")
        sys.exit(1)

    print("   Recording complete.")

    # Write to in-memory WAV buffer
    wav_buffer = io.BytesIO()
    wav_write(wav_buffer, sample_rate, audio_data)
    return wav_buffer.getvalue()


def transcribe_deepgram(wav_bytes: bytes, api_key: str) -> str:
    """Send audio to Deepgram REST API and return transcript."""
    print("\n📝 Transcribing with Deepgram...")

    url = "https://api.deepgram.com/v1/listen"
    params = {"model": "nova-3", "smart_format": "true"}
    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": "audio/wav",
    }

    try:
        response = httpx.post(
            url, params=params, headers=headers, content=wav_bytes, timeout=30.0
        )
        response.raise_for_status()
    except httpx.HTTPError as e:
        print(f"ERROR: Deepgram API call failed: {e}")
        sys.exit(1)

    data = response.json()
    transcript = (
        data.get("results", {})
        .get("channels", [{}])[0]
        .get("alternatives", [{}])[0]
        .get("transcript", "")
    )

    print(f'   Transcript: "{transcript}"')
    return transcript


def get_llm_response(transcript: str, client: OpenAI) -> str:
    """Send transcript to OpenAI and return the response text."""
    print("\n🤖 Getting response from OpenAI...")

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful voice assistant. "
                        "Keep responses concise (1-2 sentences) "
                        "since they will be spoken aloud."
                    ),
                },
                {"role": "user", "content": transcript},
            ],
            max_tokens=150,
        )
    except Exception as e:
        print(f"ERROR: OpenAI API call failed: {e}")
        sys.exit(1)

    reply = response.choices[0].message.content
    print(f'   Reply: "{reply}"')
    return reply


def generate_speech_openai(text: str, client: OpenAI):
    """Use OpenAI TTS API and return (PCM bytes, sample_rate)."""
    print("\n🔊 Generating speech with OpenAI TTS...")

    try:
        response = client.audio.speech.create(
            model="tts-1",
            voice="alloy",
            input=text,
            response_format="pcm",  # raw 16-bit PCM at 24kHz
        )
    except Exception as e:
        print(f"ERROR: OpenAI TTS API call failed: {e}")
        sys.exit(1)

    pcm_bytes = response.content
    sample_rate = 24000  # OpenAI TTS PCM output is 24kHz
    print(f"   Generated {len(pcm_bytes)} bytes of audio")
    return pcm_bytes, sample_rate


def play_audio(pcm_bytes: bytes, sample_rate: int):
    """Play raw PCM audio bytes through speakers."""
    print("\n▶️  Playing response...")

    # Convert raw PCM bytes (16-bit signed little-endian) to numpy array
    num_samples = len(pcm_bytes) // 2
    audio_array = np.array(
        struct.unpack(f"<{num_samples}h", pcm_bytes), dtype=np.int16
    )

    sd.play(audio_array, samplerate=sample_rate)
    sd.wait()


def main():
    load_dotenv()
    check_api_keys()

    SAMPLE_RATE = 16000  # 16kHz for speech recognition
    DURATION = 5  # seconds

    openai_client = OpenAI()

    print("=" * 50)
    print("  FULL VOICE AI PIPELINE")
    print("  Speak → Transcribe → LLM → TTS → Play")
    print("=" * 50)

    total_start = time.perf_counter()

    # --- Stage 1: Record ---
    t1 = time.perf_counter()
    wav_bytes = record_audio(DURATION, SAMPLE_RATE)
    t1_end = time.perf_counter()

    # --- Stage 2: Transcribe (Deepgram) ---
    t2 = time.perf_counter()
    transcript = transcribe_deepgram(wav_bytes, os.getenv("DEEPGRAM_API_KEY"))
    t2_end = time.perf_counter()

    if not transcript.strip():
        print("\n⚠️  No speech detected. Try speaking louder or closer to the mic.")
        return

    # --- Stage 3: LLM Response (OpenAI) ---
    t3 = time.perf_counter()
    reply = get_llm_response(transcript, openai_client)
    t3_end = time.perf_counter()

    # --- Stage 4: Text-to-Speech (OpenAI TTS) ---
    t4 = time.perf_counter()
    pcm_bytes, tts_sample_rate = generate_speech_openai(reply, openai_client)
    t4_end = time.perf_counter()

    # --- Stage 5: Playback ---
    t5 = time.perf_counter()
    play_audio(pcm_bytes, tts_sample_rate)
    t5_end = time.perf_counter()

    total_end = time.perf_counter()

    # --- Latency Summary ---
    print("\n" + "=" * 50)
    print("  LATENCY BREAKDOWN")
    print("=" * 50)
    print(f"  1. Recording:      {t1_end - t1:6.2f}s")
    print(f"  2. Deepgram STT:   {t2_end - t2:6.2f}s")
    print(f"  3. OpenAI LLM:     {t3_end - t3:6.2f}s")
    print(f"  4. OpenAI TTS:     {t4_end - t4:6.2f}s")
    print(f"  5. Playback:       {t5_end - t5:6.2f}s")
    print(f"  {'─' * 30}")
    print(f"  TOTAL:             {total_end - total_start:6.2f}s")
    print(f"  (excl. recording:  {(total_end - total_start) - (t1_end - t1):6.2f}s)")
    print("=" * 50)


if __name__ == "__main__":
    main()
