import streamlit as st
import ollama
from gtts import gTTS
import os
import sounddevice as sd
import vosk
import sys
import queue
import json

# ------------------------
# STT Setup
# ------------------------
model = vosk.Model("model")  # vosk model folder
q = queue.Queue()

def callback(indata, frames, time, status):
    if status:
        print(status, file=sys.stderr)
    q.put(bytes(indata))

def record_and_transcribe(duration=5):
    """Record voice from mic and transcribe using Vosk"""
    with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16',
                           channels=1, callback=callback):
        st.info("🎤 Speak now...")
        rec = vosk.KaldiRecognizer(model, 16000)
        for _ in range(int(duration * 16000 / 8000)):
            data = q.get()
            if rec.AcceptWaveform(data):
                result = json.loads(rec.Result())
                return result.get("text", "")
        result = json.loads(rec.FinalResult())
        return result.get("text", "")

# ------------------------
# Debate AI (Mistral via Ollama)
# ------------------------
def query_ollama(user_input, stance, model="mistral"):
    system_prompt = (
        "You are a debate AI. Your role is to debate either in favor or against the user's argument. "
        "Debate style: Strictly 3–4 sentences. "
        "Always define key terms briefly. "
        "Give 1 clear logical reason with evidence. "
        "Finish with a short conclusion. "
        "Do not write essays, keep it sharp like in a debate competition."
    )

    if stance == "support":
        system_prompt = "Argue IN FAVOR of the user's argument. " + system_prompt
    else:
        system_prompt = "Argue AGAINST the user's argument. " + system_prompt

    response = ollama.chat(model=model, messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input}
    ])
    return response['message']['content']

# ------------------------
# TTS with gTTS
# ------------------------
def speak_text(text, filename="reply.mp3"):
    tts = gTTS(text=text, lang='en')
    tts.save(filename)
    audio_file = open(filename, "rb")
    audio_bytes = audio_file.read()
    return audio_bytes

# ------------------------
# STREAMLIT APP
# ------------------------
st.title("🎤 AI Debate Partner")

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state["messages"] = []

stance_choice = st.radio("Choose stance:", ["support", "oppose"])

if st.button("🎤 Speak"):
    user_text = record_and_transcribe(5)
    ai_reply = query_ollama(user_text, stance_choice)

    # Save both user and AI messages in history
    st.session_state["messages"].append(("You", user_text))
    st.session_state["messages"].append(("AI", ai_reply))

    # Generate speech
    audio_bytes = speak_text(ai_reply)
    st.audio(audio_bytes, format="audio/mp3")

# Display full chat history
st.subheader("🗨️ Debate Conversation")
for sender, msg in st.session_state["messages"]:
    if sender == "You":
        st.markdown(f"🧑 **You:** {msg}")
    else:
        st.markdown(f"🤖 **AI:** {msg}")
