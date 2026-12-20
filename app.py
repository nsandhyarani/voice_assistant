import os
import whisper
import pyttsx3
import streamlit as st
from groq import Groq
from tavily import TavilyClient
from dotenv import load_dotenv, find_dotenv
import tempfile
import warnings
warnings.filterwarnings("ignore")

# ===============================
# 🔑 Load Environment Variables
# ===============================
dotenv_path = find_dotenv()
if dotenv_path:
    load_dotenv(dotenv_path)

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ===============================
# 🔧 Initialize Models and Clients
# ===============================
@st.cache_resource
def load_whisper_model():
    return whisper.load_model("base")

@st.cache_resource
def init_groq():
    return Groq(api_key=GROQ_API_KEY)

@st.cache_resource
def init_tavily():
    return TavilyClient(api_key=TAVILY_API_KEY)

whisper_model = load_whisper_model()
groq_client = init_groq()
tavily_client = init_tavily()
engine = pyttsx3.init()

LLAMA_MODEL = "llama-3.3-70b-versatile"

# ===============================
# 🎙️ Transcribe Audio
# ===============================
def transcribe_audio(file_path):
    try:
        result = whisper_model.transcribe(file_path)
        return result.get("text", "").strip() or "(No speech detected)"
    except Exception as e:
        return f"(Error transcribing audio: {e})"

# ===============================
# 🌐 Web Search
# ===============================
def web_search(query, max_results=5):
    try:
        resp = tavily_client.search(query)
        snippets = [r["snippet"] for r in resp.get("results", [])[:max_results]]
        return "\n".join(snippets)
    except Exception as e:
        return f"(Search unavailable: {e})"

# ===============================
# 🧠 Generate AI Response
# ===============================
def generate_response(user_input):
    context = web_search(user_input)
    prompt = f"You are a helpful AI assistant.\nUser said: {user_input}\nRelevant info:\n{context}\n\nRespond naturally:"

    try:
        completion = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=LLAMA_MODEL,
            temperature=0.2,
            max_tokens=256
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        return f"(Error generating AI response: {e})"

# ===============================
# 🔊 Speak Response
# ===============================
def speak(text):
    try:
        engine.say(text)
        engine.runAndWait()
    except Exception:
        pass

# ===============================
# 🖥️ Streamlit Interface
# ===============================
st.set_page_config(page_title="Voice & Text Assistant", page_icon="🤖", layout="centered")
st.title("Voice-Enabled Al Assistant using Open-Source LLMs")
st.markdown("Talk or type — your personal local AI assistant!")

option = st.radio("Choose Input Type:", ["🎤 Voice", "⌨️ Text"], horizontal=True)

user_input = ""

if option == "⌨️ Text":
    user_input = st.text_area("Type your question here:")
    if st.button("Ask"):
        if user_input.strip():
            with st.spinner("Thinking..."):
                response = generate_response(user_input)
                st.markdown(f"**🤖 Assistant:** {response}")
                speak(response)
        else:
            st.warning("Please enter some text.")

else:  # 🎤 Voice input
    audio_file = st.file_uploader("Upload your voice (WAV/MP3/M4A):", type=["wav", "mp3", "m4a"])
    
    if audio_file is not None:
        # Save uploaded audio file to a temporary path
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_file.read())
            tmp_path = tmp.name

        st.info(f"✅ Audio saved temporarily at: {tmp_path}")

        # Transcribe with Whisper
        with st.spinner("🎧 Transcribing your audio..."):
            user_input = transcribe_audio(tmp_path)
            st.markdown(f"**🗣️ You said:** {user_input}")

        # Generate Groq response
        with st.spinner("🤔 Thinking..."):
            response = generate_response(user_input)
            st.markdown(f"**🤖 Assistant:** {response}")

        # Speak response
        speak(response)


# ===============================
# 📢 Footer
# ===============================
st.markdown("---")
st.caption("Batch M3 Voice-Enabled Al Assistant using Open-Source LLMs ")

