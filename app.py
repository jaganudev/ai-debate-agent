import streamlit as st
import ollama
import os
import sounddevice as sd
import vosk
import sys
import queue
import json
import pyttsx3

# ------------------------
# ✅ STT Setup (Vosk)
# ------------------------
model = vosk.Model("model")  # Folder containing vosk model
q = queue.Queue()
DEVICE_INDEX = 1  # Change if your mic uses another index

def callback(indata, frames, time, status):
    if status:
        print(status, file=sys.stderr)
    q.put(bytes(indata))

def record_and_transcribe(duration=5):
    """Record voice from mic and transcribe using Vosk"""
    with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16',
                           channels=1, callback=callback, device=DEVICE_INDEX):
        st.info("🎤 Speak now...")
        rec = vosk.KaldiRecognizer(model, 16000)
        for _ in range(int(duration * 16000 / 8000)):
            data = q.get()
            if rec.AcceptWaveform(data):
                result = json.loads(rec.Result())
                text = result.get("text", "")
                print("🎙️ You said:", text)
                return text
        result = json.loads(rec.FinalResult())
        text = result.get("text", "")
        print("🎙️ Final text:", text)
        return text


# ------------------------
# 🧠 Debate AI (Gemma via Ollama) — Streaming Version
# ------------------------
def query_ollama_stream(user_input, stance, model="gemma:2b"):
    system_prompt = (
        "You are a debate AI. Format your answer in 3 parts:\n"
        "Definition – define key term briefly.\n"
        " Argument – give one logical reason with a fact/example.\n"
        " Conclusion – short closing line.\n"
        "Keep tone formal, concise, and debate-style."
    )

    if stance == "support":
        system_prompt = "Argue IN FAVOR of the user's argument. " + system_prompt
    else:
        system_prompt = "Argue AGAINST the user's argument. " + system_prompt

    if "context" not in st.session_state:
        st.session_state["context"] = []

    messages = [{"role": "system", "content": system_prompt}] + st.session_state["context"] + [
        {"role": "user", "content": user_input}
    ]

    placeholder = st.empty()
    full_reply = ""

    with st.spinner("🤖 AI is thinking..."):
        for chunk in ollama.chat(model=model, messages=messages, stream=True):
            if "message" in chunk and "content" in chunk["message"]:
                word = chunk["message"]["content"]
                full_reply += word
                placeholder.markdown(f"🤖 **AI:** {full_reply}▌")
        placeholder.markdown(f"🤖 **AI:** {full_reply}")

    st.session_state["context"].append({"role": "user", "content": user_input})
    st.session_state["context"].append({"role": "assistant", "content": full_reply})

    return full_reply


# ------------------------
# 🔊 Instant Offline Voice (pyttsx3)
# ------------------------
def speak_text(text):
    engine = pyttsx3.init()
    engine.setProperty("rate", 210)     # from 175 → 210 or 230
    engine.setProperty("volume", 1.0)
    voices = engine.getProperty("voices")
    engine.setProperty("voice", voices[1].id if len(voices) > 1 else voices[0].id)
    engine.say(text)
    engine.runAndWait()

# ------------------------
# 💬 STREAMLIT UI
# ------------------------
st.set_page_config(page_title="AI Debate Partner", page_icon="🎤")
st.title("🎤 AI Debate Partner :)")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

if st.button("🧹 Reset Debate"):
    st.session_state["context"] = []
    st.session_state["messages"] = []
    st.success("Debate history cleared!")

stance_choice = st.radio("Choose your stance:", ["support", "oppose"])

col1, col2 = st.columns(2)
with col1:
    speak_clicked = st.button("🎙️ Speak (voice)")
with col2:
    typed_input = st.text_input("💬 Or type your argument here:")

user_text = None
if speak_clicked:
    user_text = record_and_transcribe(5)
elif typed_input.strip() != "":
    user_text = typed_input

if user_text:
    # 🧑 Show user input
    st.markdown(f"🧑 **You:** {user_text}")

    # 🤖 Get AI reply
    ai_reply = query_ollama_stream(user_text, stance_choice)

    # 🔊 Play voice after full text generated
    speak_text(ai_reply)

    # 💾 Save message log
    st.session_state["messages"].append(("You", user_text))
    st.session_state["messages"].append(("AI", ai_reply))

# 🗨️ Show only past conversation (not current duplicate)
st.subheader("🗨️ Previous Debate Conversation")
for sender, msg in st.session_state["messages"][:-2]:  # skip last live-rendered reply
    if sender == "You":
        st.markdown(f"🧑 **You:** {msg}")
    else:
        st.markdown(f"🤖 **AI:** {msg}")
