import os
import whisper
import streamlit as st
from groq import Groq
from dotenv import load_dotenv
from gtts import gTTS
import pyttsx3
import tempfile
from playsound import playsound

# ---------------------------
# 🔐 Load environment
# ---------------------------
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ---------------------------
# 🎙️ Whisper model
# ---------------------------
model = whisper.load_model("small")

# ---------------------------
# 🔊 pyttsx3 setup (for English)
# ---------------------------
engine = pyttsx3.init()
engine.setProperty("rate", 170)

# ---------------------------
# 🧠 Detect Language
# ---------------------------
def detect_language(text):
    for ch in text:
        if '\u0900' <= ch <= '\u097F':  # Hindi Unicode range
            return "hi"
    return "en"

# ---------------------------
# 💬 Generate AI Response
# ---------------------------
def generate_response(prompt, lang="en"):
    client = Groq(api_key=GROQ_API_KEY)
    system_prompt = (
        "You are a helpful Hindi voice assistant." if lang == "hi"
        else "You are a helpful English voice assistant."
    )

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        return f"Error: {e}"

# ---------------------------
# 🗣️ Speak Response
# ---------------------------
def speak_text(text, lang="en"):
    try:
        if lang == "hi":
            # Use Google TTS for Hindi
            tts = gTTS(text=text, lang="hi")
            temp_path = tempfile.mktemp(suffix=".mp3")
            tts.save(temp_path)
            playsound(temp_path)
            os.remove(temp_path)
        else:
            # Use pyttsx3 for English
            engine.say(text)
            engine.runAndWait()
    except Exception as e:
        print("Speech error:", e)

# ---------------------------
# 🎧 Transcribe Audio
# ---------------------------
def transcribe_audio(file):
    try:
        result = model.transcribe(file, language=None)
        text = result["text"].strip()
        if not text:
            # fallback try Hindi
            result = model.transcribe(file, language="hi")
            text = result["text"].strip()
        return text
    except Exception as e:
        print("❌ Transcription error:", e)
        return ""


# ---------------------------
# 🌐 Streamlit UI
# ---------------------------
st.set_page_config(page_title="Voice Assistant", page_icon="🎙️")
st.title("🎙️ Auto-Detect Voice Assistant (English + Hindi)")

input_mode = st.radio("Choose Input Method:", ["🎤 Voice Input", "⌨️ Text Input"])

if input_mode == "🎤 Voice Input":
    audio_file = st.file_uploader("Upload your voice (WAV/MP3)", type=["wav", "mp3"])
    if audio_file:
        with open("temp_audio.wav", "wb") as f:
            f.write(audio_file.read())

        st.info("Transcribing your voice...")
        user_text = transcribe_audio("temp_audio.wav")
        st.write(f"🗣️ You said: {user_text}")

        lang = detect_language(user_text)
        st.write(f"🌐 Detected Language: {'Hindi' if lang=='hi' else 'English'}")

        st.info("Generating response...")
        response = generate_response(user_text, lang)
        st.success(f"🤖 Assistant: {response}")

        st.info("🔊 Speaking response...")
        speak_text(response, lang)

else:
    user_text = st.text_input("Type your message here:")
    if st.button("Send") and user_text.strip():
        lang = detect_language(user_text)
        st.write(f"🌐 Detected Language: {'Hindi' if lang=='hi' else 'English'}")

        st.info("Generating response...")
        response = generate_response(user_text, lang)
        st.success(f"🤖 Assistant: {response}")

        st.info("🔊 Speaking response...")
        speak_text(response, lang)
