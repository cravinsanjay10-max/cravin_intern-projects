import streamlit as st
from langchain_community.llms import Ollama
from langchain_core.messages import AIMessage, HumanMessage
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import os
from PIL import Image
import io
import base64
import google.generativeai as genai
from typing import Optional, List, Dict
import sounddevice as sd
import numpy as np
import wave
import time
import speech_recognition as sr
import pyttsx3
import threading
import tempfile
import queue
from collections import defaultdict
import hashlib
from datetime import datetime
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError

# Global TTS variables
tts_engine = None
tts_lock = threading.Lock()

# Speaker recognition variables
speaker_profiles = defaultdict(dict)
current_speakers = {}
next_speaker_id = 1

def initialize_tts():
    """Initialize text-to-speech engine"""
    global tts_engine
    if tts_engine is None:
        try:
            tts_engine = pyttsx3.init()
            # Configure voice settings
            voices = tts_engine.getProperty('voices')
            if voices:
                # Try to set a female voice or use the first available
                for voice in voices:
                    if 'female' in voice.name.lower() or 'zira' in voice.name.lower():
                        tts_engine.setProperty('voice', voice.id)
                        break
                else:
                    tts_engine.setProperty('voice', voices[0].id)
            
            # Set speech rate and volume
            tts_engine.setProperty('rate', 180)  # Speed of speech
            tts_engine.setProperty('volume', 0.9)  # Volume (0.0 to 1.0)
            return True
        except Exception as e:
            st.error(f"Failed to initialize TTS engine: {str(e)}")
            return False
    return True

def speak_text(text):
    """Convert text to speech using pyttsx3"""
    global tts_engine, tts_lock
    
    if not text or not text.strip():
        return
    
    with tts_lock:
        try:
            if tts_engine is None:
                if not initialize_tts():
                    return
            
            # Clean text for better speech
            clean_text = text.replace('*', '').replace('#', '').replace('`', '')
            clean_text = clean_text.replace('**', '').replace('###', '')
            
            # Speak the text
            tts_engine.say(clean_text)
            tts_engine.runAndWait()
            
        except Exception as e:
            st.error(f"Error in text-to-speech: {str(e)}")

def reset_tts_engine():
    """Reset the TTS engine"""
    global tts_engine
    with tts_lock:
        if tts_engine:
            try:
                tts_engine.stop()
            except:
                pass
        tts_engine = None
    st.session_state.tts_initialized = False

def stop_tts_engine():
    """Stop the TTS engine"""
    global tts_engine
    with tts_lock:
        if tts_engine:
            try:
                tts_engine.stop()
            except:
                pass

class ContinuousTranscriber:
    """Continuous speech recognition transcriber with speaker identification"""
    
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.microphone = None
        self.is_listening = False
        self.transcription_queue = queue.Queue()
        self.audio_queue = queue.Queue()
        self.speaker_profiles = defaultdict(dict)
        self.current_speakers = {}
        self.next_speaker_id = 1
        
        # Configure recognizer for better performance
        self.recognizer.energy_threshold = 4000
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.pause_threshold = 1.0
        self.recognizer.phrase_threshold = 0.3
        self.recognizer.non_speaking_duration = 1.0
        
        # Initialize microphone
        self.setup_microphone()
    
    def setup_microphone(self):
        """Setup microphone with optimal settings"""
        try:
            self.microphone = sr.Microphone(sample_rate=16000, chunk_size=1024)
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
            return True
        except Exception as e:
            st.error(f"Failed to setup microphone: {str(e)}")
            return False
    
    def generate_speaker_id(self, audio_features):
        """Generate a unique speaker ID based on audio features"""
        # Create a hash of the audio features to identify speakers
        feature_str = str(audio_features).encode('utf-8')
        speaker_hash = hashlib.md5(feature_str).hexdigest()
        return f"Speaker-{speaker_hash[:8]}"
    
    def identify_speaker(self, audio_data):
        """Basic speaker identification based on audio characteristics"""
        try:
            # Extract basic audio features (pitch, energy, etc.)
            audio_array = np.frombuffer(audio_data.get_raw_data(), dtype=np.int16)
            
            # Simple features for demo (in a real app, use proper speaker diarization)
            mean_pitch = np.mean(np.abs(audio_array))
            energy = np.sum(audio_array**2) / len(audio_array)
            
            features = (mean_pitch, energy)
            speaker_id = self.generate_speaker_id(features)
            
            # Store or update speaker profile
            if speaker_id not in self.speaker_profiles:
                self.speaker_profiles[speaker_id] = {
                    'count': 1,
                    'last_seen': time.time(),
                    'features': features
                }
            else:
                self.speaker_profiles[speaker_id]['count'] += 1
                self.speaker_profiles[speaker_id]['last_seen'] = time.time()
            
            return speaker_id
        except Exception as e:
            print(f"Error in speaker identification: {str(e)}")
            return "Unknown"
    
    def listen_continuously(self):
        """Continuously listen for speech"""
        if not self.microphone:
            return
        
        def callback(recognizer, audio):
            """Callback function for continuous listening"""
            try:
                self.audio_queue.put(audio)
            except Exception as e:
                print(f"Error in callback: {str(e)}")
        
        # Start listening in background
        self.stop_listening = self.recognizer.listen_in_background(
            self.microphone, callback, phrase_time_limit=5
        )
        self.is_listening = True
    
    def process_audio_queue(self):
        """Process audio from queue and transcribe with speaker identification"""
        transcriptions = []
        
        while not self.audio_queue.empty():
            try:
                audio = self.audio_queue.get_nowait()
                
                # Identify speaker
                speaker_id = self.identify_speaker(audio)
                
                # Try Google Speech Recognition first
                try:
                    text = self.recognizer.recognize_google(audio, language='en-US')
                    if text and text.strip():
                        transcriptions.append({
                            'speaker': speaker_id,
                            'text': text.strip(),
                            'timestamp': time.time()
                        })
                except sr.UnknownValueError:
                    continue
                except sr.RequestError:
                    # Fallback to offline recognition
                    try:
                        text = self.recognizer.recognize_sphinx(audio)
                        if text and text.strip():
                            transcriptions.append({
                                'speaker': speaker_id,
                                'text': text.strip(),
                                'timestamp': time.time()
                            })
                    except:
                        continue
                        
            except queue.Empty:
                break
            except Exception as e:
                print(f"Error processing audio: {str(e)}")
                continue
        
        return transcriptions
    
    def get_transcription(self):
        """Get latest transcription with speaker info"""
        transcriptions = self.process_audio_queue()
        if transcriptions:
            return transcriptions[-1]  # Return the most recent transcription
        return None
    
    def stop_listening_continuous(self):
        """Stop continuous listening"""
        if hasattr(self, 'stop_listening') and self.stop_listening:
            self.stop_listening(wait_for_stop=False)
            self.is_listening = False

def initialize_session_state():
    """Initialize session state variables"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = "llama3:instruct"
    if "ollama_llm" not in st.session_state:
        st.session_state.ollama_llm = Ollama(model=st.session_state.selected_model)
    if "stop_generation" not in st.session_state:
        st.session_state.stop_generation = False
    if "uploaded_images" not in st.session_state:
        st.session_state.uploaded_images = []
    if "image_analyzed" not in st.session_state:
        st.session_state.image_analyzed = False
    if "gemini_api_key" not in st.session_state:
        st.session_state.gemini_api_key = ""
    if "system_prompt" not in st.session_state:
        st.session_state.system_prompt = "You are a helpful AI assistant talking to Rexa. Answer questions clearly and concisely, and remember you're talking to Rexa."
    if "generating" not in st.session_state:
        st.session_state.generating = False
    if "sidebar_collapsed" not in st.session_state:
        st.session_state.sidebar_collapsed = True
    if "response_complete" not in st.session_state:
        st.session_state.response_complete = False
    if "recording" not in st.session_state:
        st.session_state.recording = False
    if "audio_data" not in st.session_state:
        st.session_state.audio_data = None
    if "voice_assistant_enabled" not in st.session_state:
        st.session_state.voice_assistant_enabled = False
    if "speech_recognizer" not in st.session_state:
        st.session_state.speech_recognizer = None
    if "transcriber" not in st.session_state:
        st.session_state.transcriber = ContinuousTranscriber()
    if "listening_active" not in st.session_state:
        st.session_state.listening_active = False
    if "tts_initialized" not in st.session_state:
        st.session_state.tts_initialized = False
    if "voice_mode" not in st.session_state:
        st.session_state.voice_mode = False
    if "speaker_labels" not in st.session_state:
        st.session_state.speaker_labels = {}
    if "current_speaker" not in st.session_state:
        st.session_state.current_speaker = None
    if "audio_text" not in st.session_state:
        st.session_state.audio_text = ""
    if "audio_files" not in st.session_state:
        st.session_state.audio_files = []  # List to store multiple audio files
    if "audio_transcriptions" not in st.session_state:
        st.session_state.audio_transcriptions = {}  # Dict to store transcriptions with metadata
    if "audio_tags" not in st.session_state:
        st.session_state.audio_tags = {}  # Dict to store user-provided tags for audio files

def get_available_models():
    """Get available Ollama models"""
    return ["llama2", "gemma:2b", "phi", "neural-chat","llama3:instruct","llama3:latest","nous-hermes2:latest"]

def reset_conversation():
    """Reset the conversation history"""
    st.session_state.messages = []
    st.session_state.ollama_llm = Ollama(model=st.session_state.selected_model)
    st.session_state.stop_generation = False
    st.session_state.uploaded_images = []
    st.session_state.image_analyzed = False
    st.session_state.generating = False
    st.session_state.response_complete = False
    st.session_state.audio_data = None
    st.session_state.speaker_labels = {}
    st.session_state.current_speaker = None
    st.session_state.audio_text = ""
    st.session_state.audio_files = []
    st.session_state.audio_transcriptions = {}
    st.session_state.audio_tags = {}
    if st.session_state.transcriber:
        st.session_state.transcriber.speaker_profiles = defaultdict(dict)

def stop_generation():
    """Set the stop generation flag"""
    st.session_state.stop_generation = True
    st.session_state.generating = False
    st.session_state.response_complete = True

def create_pdf(content, filename="output.pdf"):
    """Create a PDF file from the given content"""
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    
    text = c.beginText(40, height - 40)
    text.setFont("Helvetica", 12)
    
    lines = []
    for paragraph in content.split('\n'):
        words = paragraph.split()
        line = ''
        for word in words:
            if c.stringWidth(line + ' ' + word, "Helvetica", 12) < (width - 80):
                line += ' ' + word
            else:
                lines.append(line)
                line = word
        if line:
            lines.append(line)
    
    for line in lines:
        text.textLine(line)
    
    c.drawText(text)
    c.save()
    
    buffer.seek(0)
    return buffer

def setup_gemini_api(api_key: str) -> Optional[genai.GenerativeModel]:
    """Setup Gemini API with the provided key"""
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-1.5-flash')
        return model
    except Exception as e:
        st.error(f"Failed to setup Gemini API: {str(e)}")
        return None

def analyze_image_with_gemini(img: Image.Image, api_key: str) -> str:
    """Analyze image using Google Gemini Vision model"""
    try:
        if not api_key:
            return "❌ Please provide a Gemini API key to enable advanced image analysis."
        
        model = setup_gemini_api(api_key)
        if not model:
            return "❌ Failed to initialize Gemini model. Please check your API key."
        
        # Prepare the image
        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        buffered.seek(0)
        
        # Create detailed prompt for comprehensive analysis
        prompt = """
        Analyze this image comprehensively and provide detailed information about:

        1. **Main Subject/Content**: What is the primary focus of this image? What does it show?

        2. **Objects and Elements**: List all visible objects, people, animals, or items in the image.

        3. **Scene Context**: Describe the setting, environment, or location where this image was taken.

        4. **Colors and Visual Style**: Describe the color palette, lighting, and overall visual aesthetic.

        5. **Text Content**: Identify and transcribe any text visible in the image (signs, labels, writing, etc.).

        6. **Actions/Activities**: Describe what's happening in the image - any actions, movements, or activities.

        7. **Emotions/Mood**: What emotions or mood does this image convey?

        8. **Purpose/Context**: What do you think this image is meant to represent or communicate? What might it be used for?

        9. **Technical Details**: Comment on image quality, composition, perspective, and any notable photographic aspects.

        10. **Additional Insights**: Any other interesting or notable details you observe.

        Please provide a thorough and detailed analysis covering all these aspects.
        """
        
        # Generate response
        response = model.generate_content([prompt, img])
        
        if response and response.text:
            return response.text
        else:
            return "❌ No response generated from Gemini model."
            
    except Exception as e:
        return f"❌ Error analyzing image with Gemini: {str(e)}"

def analyze_image_basic(img: Image.Image) -> str:
    """Basic image analysis without external APIs"""
    try:
        width, height = img.size
        mode = img.mode
        format_type = img.format if img.format else "Unknown"
        
        # Calculate file size
        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        size_bytes = len(buffered.getvalue())
        size_mb = size_bytes / (1024 * 1024)
        
        analysis = f"""
        **📊 Basic Image Analysis:**
        
        **Technical Properties:**
        - Dimensions: {width} × {height} pixels
        - Color Mode: {mode}
        - Format: {format_type}
        - File Size: {size_mb:.2f} MB
        - Aspect Ratio: {width/height:.2f}
        
        **Visual Assessment:**
        - Resolution: {"High" if width > 1920 or height > 1080 else "Standard" if width > 640 else "Low"}
        - Image Quality: {"Good" if size_mb > 0.5 else "Compressed"}
        
        **Note:** For detailed content analysis (objects, scenes, text recognition), please provide a Gemini API key in the sidebar.
        """
        
        return analysis
        
    except Exception as e:
        return f"❌ Error in basic image analysis: {str(e)}"

def analyze_image(img: Image.Image) -> str:
    """Main image analysis function that chooses between Gemini or basic analysis"""
    api_key = st.session_state.gemini_api_key.strip()
    
    if api_key:
        # Use advanced Gemini analysis
        return analyze_image_with_gemini(img, api_key)
    else:
        # Use basic analysis
        return analyze_image_basic(img)

def display_images():
    """Display uploaded images in the chat and analyze them"""
    for img in st.session_state.uploaded_images:
        with st.chat_message("human"):
            st.image(img, caption="Uploaded Image", use_container_width=True)
        
        if not st.session_state.image_analyzed:
            with st.spinner("🔍 Analyzing image with AI..."):
                analysis = analyze_image(img)
                st.session_state.image_analyzed = True
                
                with st.chat_message("ai"):
                    st.markdown("**🤖 AI Image Analysis:**")
                    st.markdown(analysis)
                
                st.session_state.messages.append(AIMessage(content=f"AI Image Analysis:\n{analysis}"))

def record_audio(duration=5, sample_rate=16000):
    """Record audio from microphone"""
    st.session_state.recording = True
    st.session_state.audio_data = None
    
    with st.spinner(f"🎤 Recording for {duration} seconds..."):
        audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
        sd.wait()  # Wait until recording is finished
        st.session_state.audio_data = audio
    
    st.session_state.recording = False
    return audio

def save_audio_to_wav(audio, sample_rate=16000):
    """Save audio data to temporary WAV file and return filename"""
    # Create a temporary file
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
    temp_filename = temp_file.name
    temp_file.close()
    
    # Write audio data to the temporary WAV file
    with wave.open(temp_filename, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes((audio * 32767).astype(np.int16))
    
    return temp_filename

def load_speech_recognizer():
    """Load speech recognizer"""
    if st.session_state.speech_recognizer is None:
        try:
            st.session_state.speech_recognizer = sr.Recognizer()
            # Adjust for ambient noise
            st.session_state.speech_recognizer.energy_threshold = 4000
            st.session_state.speech_recognizer.dynamic_energy_threshold = True
            st.session_state.speech_recognizer.pause_threshold = 0.8
            st.session_state.speech_recognizer.phrase_threshold = 0.3
            st.session_state.speech_recognizer.non_speaking_duration = 0.8
        except Exception as e:
            st.error(f"Failed to load speech recognizer: {str(e)}")
            return None
    return st.session_state.speech_recognizer

def convert_to_wav(input_file):
    """Convert any audio file to WAV format using pydub"""
    try:
        # Get file extension
        file_ext = os.path.splitext(input_file)[1].lower()
        
        # If already WAV, return as-is
        if file_ext == '.wav':
            return input_file
            
        try:
            # Load audio file
            audio = AudioSegment.from_file(input_file, format=file_ext[1:])
            
            # Create temp WAV file
            wav_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav').name
            
            # Export as WAV
            audio.export(wav_file, format='wav', parameters=[
                '-ac', '1',  # Mono
                '-ar', '16000',  # 16kHz sample rate
                '-sample_fmt', 's16'  # 16-bit PCM
            ])
            
            return wav_file
            
        except CouldntDecodeError:
            st.error(f"Could not decode audio file: {input_file}")
            return None
            
    except Exception as e:
        st.error(f"Error converting audio to WAV: {str(e)}")
        return None

def speech_to_text(audio_file):
    """Convert speech to text using Google Speech Recognition (enhanced version)"""
    recognizer = load_speech_recognizer()
    if recognizer is None:
        return ""
    
    try:
        with st.spinner("🔊 Processing speech with Google Speech Recognition..."):
            # Load audio file
            with sr.AudioFile(audio_file) as source:
                # Adjust for ambient noise
                recognizer.adjust_for_ambient_noise(source, duration=0.5)
                # Listen for audio
                audio_data = recognizer.record(source)
            
            # Try Google Speech Recognition first (free, but requires internet)
            try:
                text = recognizer.recognize_google(audio_data, language='en-US')
                return text.strip()
            except sr.UnknownValueError:
                # Try with different language if English fails
                try:
                    text = recognizer.recognize_google(audio_data)
                    return text.strip()
                except:
                    return "Could not understand audio"
            except sr.RequestError:
                # Fallback to offline recognition if no internet
                try:
                    text = recognizer.recognize_sphinx(audio_data)
                    return text.strip()
                except sr.UnknownValueError:
                    return "Could not understand audio"
                except sr.RequestError as e:
                    st.error(f"Speech recognition error: {str(e)}")
                    return "Speech recognition service error"
            
    except Exception as e:
        st.error(f"Error in speech recognition: {str(e)}")
        return ""

def process_audio_file(uploaded_audio, file_name=None, tag=None):
    """Process uploaded audio file and extract text with metadata"""
    try:
        # Create a temporary file with the original extension
        file_ext = os.path.splitext(uploaded_audio.name)[1].lower() if hasattr(uploaded_audio, 'name') else '.wav'
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            tmp_filename = tmp_file.name
            # Write the uploaded file to temporary file
            tmp_file.write(uploaded_audio.read())
        
        # Convert to WAV format if needed
        wav_filename = convert_to_wav(tmp_filename)
        
        if not wav_filename:
            st.error("Failed to convert audio to WAV format")
            return None
        
        # Convert to text
        text = speech_to_text(wav_filename)
        
        # Generate a unique ID for this audio file
        audio_id = hashlib.md5((str(time.time()) + (file_name or "")).encode()).hexdigest()[:8]
        
        # Store metadata and transcription
        st.session_state.audio_transcriptions[audio_id] = {
            "text": text if text else "Could not extract text from audio",
            "file_name": file_name or f"Audio {len(st.session_state.audio_transcriptions) + 1}",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "tag": tag or ""
        }
        
        # Clean up temporary files
        try:
            os.unlink(tmp_filename)
            if wav_filename != tmp_filename:
                os.unlink(wav_filename)
        except:
            pass
            
        return audio_id
    
    except Exception as e:
        st.error(f"Error processing audio file: {str(e)}")
        return None

def format_speaker_message(speaker_id, text):
    """Format message with speaker identification"""
    # Get or create a friendly name for the speaker
    if speaker_id not in st.session_state.speaker_labels:
        speaker_num = len(st.session_state.speaker_labels) + 1
        st.session_state.speaker_labels[speaker_id] = f"Speaker {speaker_num}"
    
    speaker_name = st.session_state.speaker_labels[speaker_id]
    return f"**{speaker_name}:** {text}"

def get_audio_context():
    """Generate a context string from all audio transcriptions"""
    if not st.session_state.audio_transcriptions:
        return ""
    
    context = "\n\n**Audio Files Context:**\n"
    for audio_id, data in st.session_state.audio_transcriptions.items():
        context += f"\n- **{data['file_name']}**"
        if data['tag']:
            context += f" (Tag: {data['tag']})"
        context += f" - {data['timestamp']}\n"
        context += f"  Content: {data['text']}\n"
    
    return context

def voice_assistant_ui():
    """Voice assistant UI components with speaker recognition"""
    with st.expander("🎙️ Voice Assistant", expanded=True):
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🎤 Start Recording (5s)"):
                if st.session_state.voice_assistant_enabled:
                    try:
                        audio = record_audio()
                        if audio is not None:
                            audio_file = save_audio_to_wav(audio)
                            user_text = speech_to_text(audio_file)
                            
                            if user_text and user_text.strip():
                                # Identify speaker
                                speaker_id = st.session_state.transcriber.identify_speaker(
                                    sr.AudioData(audio.tobytes(), 16000, 2)
                                )
                                st.session_state.current_speaker = speaker_id
                                
                                # Format message with speaker info
                                formatted_message = format_speaker_message(speaker_id, user_text)
                                
                                st.session_state.messages.append(HumanMessage(content=formatted_message))
                                with st.chat_message("human"):
                                    st.markdown(formatted_message)
                                
                                # Generate response
                                st.session_state.generating = True
                                with st.chat_message("ai"):
                                    message_placeholder = st.empty()
                                    full_response = ""
                                    
                                    # Prepare conversation context with audio context
                                    conversation_context = [{"role": "system", "content": st.session_state.system_prompt}]
                                    
                                    # Add audio context if available
                                    audio_context = get_audio_context()
                                    if audio_context:
                                        conversation_context.append({
                                            "role": "system",
                                            "content": audio_context
                                        })
                                    
                                    for msg in st.session_state.messages:
                                        if isinstance(msg, HumanMessage):
                                            conversation_context.append({"role": "user", "content": msg.content})
                                        elif isinstance(msg, AIMessage):
                                            conversation_context.append({"role": "assistant", "content": msg.content})
                                    
                                    # Stream response from Ollama
                                    try:
                                        for chunk in st.session_state.ollama_llm.stream(
                                            user_text,
                                            temperature=st.session_state.get("temperature", 0.7),
                                            context=conversation_context
                                        ):
                                            if st.session_state.stop_generation:
                                                full_response += " [Generation stopped by user]"
                                                break
                                            full_response += chunk
                                            message_placeholder.markdown(full_response + "▌")
                                    except Exception as e:
                                        full_response = f"Error: {str(e)}"
                                    
                                    message_placeholder.markdown(full_response)
                                    ai_message = AIMessage(content=full_response)
                                    st.session_state.messages.append(ai_message)
                                    
                                    # Convert response to speech
                                    if st.session_state.voice_assistant_enabled and full_response:
                                        speak_text(full_response)
                                
                                st.session_state.generating = False
                                st.session_state.response_complete = True
                                st.rerun()
                            else:
                                st.warning("⚠️ No speech detected. Please try speaking more clearly or check your microphone.")
                    except Exception as e:
                        st.error(f"Error in voice assistant: {str(e)}")
                        st.session_state.generating = False
                        st.session_state.response_complete = True
                else:
                    st.warning("⚠️ Please enable voice responses first!")
        
        with col2:
            voice_enabled = st.checkbox(
                "Enable Voice Responses",
                value=st.session_state.voice_assistant_enabled,
                key="voice_enabled_checkbox",
                help="Enable text-to-speech for AI responses"
            )
            if voice_enabled != st.session_state.voice_assistant_enabled:
                st.session_state.voice_assistant_enabled = voice_enabled
                # Initialize TTS when voice is enabled
                if voice_enabled and not st.session_state.tts_initialized:
                    if initialize_tts():
                        st.session_state.tts_initialized = True
                        st.success("✅ Text-to-Speech initialized!")
                st.rerun()
        
        # Continuous listening option
        continuous_listening = st.checkbox(
            "Enable Continuous Listening",
            value=st.session_state.listening_active,
            help="Continuously listen for speech and identify different speakers"
        )
        
        if continuous_listening != st.session_state.listening_active:
            st.session_state.listening_active = continuous_listening
            if continuous_listening:
                st.session_state.transcriber.listen_continuously()
                st.success("Continuous listening started! Speak now...")
            else:
                st.session_state.transcriber.stop_listening_continuous()
                st.success("Continuous listening stopped.")
        
        # Display speaker information if continuous listening is active
        if st.session_state.listening_active:
            st.markdown("**👥 Detected Speakers:**")
            transcription = st.session_state.transcriber.get_transcription()
            if transcription:
                speaker_id = transcription['speaker']
                text = transcription['text']
                
                if speaker_id not in st.session_state.speaker_labels:
                    speaker_num = len(st.session_state.speaker_labels) + 1
                    st.session_state.speaker_labels[speaker_id] = f"Speaker {speaker_num}"
                
                st.markdown(f"**{st.session_state.speaker_labels[speaker_id]}**: {text}")
                
                # Add to conversation if not already there
                formatted_message = format_speaker_message(speaker_id, text)
                if not st.session_state.messages or st.session_state.messages[-1].content != formatted_message:
                    st.session_state.messages.append(HumanMessage(content=formatted_message))
                    st.rerun()

def display_audio_files():
    """Display uploaded audio files and their transcriptions"""
    if st.session_state.audio_transcriptions:
        with st.expander("🎧 Audio Files & Transcriptions", expanded=False):
            st.markdown("### Uploaded Audio Files")
            
            for audio_id, data in st.session_state.audio_transcriptions.items():
                with st.container():
                    col1, col2 = st.columns([3, 1])
                    
                    with col1:
                        st.markdown(f"**{data['file_name']}**")
                        if data['tag']:
                            st.markdown(f"*Tag: {data['tag']}*")
                        st.markdown(f"*Uploaded: {data['timestamp']}*")
                    
                    with col2:
                        if st.button(f"🗑️ Delete", key=f"del_{audio_id}"):
                            del st.session_state.audio_transcriptions[audio_id]
                            st.rerun()
                    
                    with st.expander(f"View Transcription"):
                        st.text_area("Transcription", value=data['text'], height=150, key=f"ta_{audio_id}")
                        
                        # Add button to use this audio in chat
                        if st.button(f"💬 Use in Chat", key=f"use_{audio_id}"):
                            formatted_prompt = f"🎧 Audio File: {data['file_name']}\n\nContent: {data['text']}"
                            if data['tag']:
                                formatted_prompt += f"\n\nTag: {data['tag']}"
                            
                            human_message = HumanMessage(content=formatted_prompt)
                            st.session_state.messages.append(human_message)
                            st.rerun()

def main():
    st.set_page_config(page_title="Enhanced Rexa AI Bot", page_icon="🤖", layout="wide")
    
    st.markdown("""
    <style>
    /* Main app styling */
    .stApp {
        background-color: white !important;
        color: black !important;
    }
    
    /* Chat container styling */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 6rem;
        max-width: 100%;
    }
    
    /* Chat message styling */
    .stChatMessage {
        padding: 12px 16px;
        border-radius: 8px;
        margin: 8px 0;
        max-width: 80%;
        word-wrap: break-word;
        box-shadow: 0 1px 2px rgba(0,0,0,0.1);
    }
    
    /* Human message styling */
    .stChatMessage[data-testid="chat-human-message"] {
        background-color: #f0f2f6;
        margin-left: auto;
        margin-right: 10px;
        color: black;
    }
    
    /* AI message styling */
    .stChatMessage[data-testid="chat-ai-message"] {
        background-color: #ffffff;
        margin-left: 10px;
        color: black;
        border: 1px solid #e1e4e8;
    }
    
    /* Speaker label styling */
    .speaker-label {
        font-weight: bold;
        color: #4a6fa5;
        margin-right: 5px;
    }
    
    /* Chat input styling */
    .stChatInput {
        position: fixed;
        bottom: 0;
        left: 0;
        right: 0;
        background-color: white;
        padding: 1rem;
        border-top: 1px solid #e1e4e8;
        z-index: 100;
    }
    
    /* Chat input container */
    .stChatInputContainer {
        max-width: 800px;
        margin: 0 auto;
        padding-bottom: 1rem;
    }
    
    /* Chat title styling */
    .chat-title {
        font-size: 1.5rem;
        font-weight: bold;
        color: black;
        margin-bottom: 1rem;
        text-align: center;
    }
    
    /* Sidebar styling */
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
        color: black;
    }
    
    /* Voice Assistant Styling */
    .stExpander {
        background-color: #e6f7ff !important;
        border: 1px solid #b3e0ff !important;
        border-radius: 8px !important;
        margin-bottom: 1rem !important;
    }
    
    .stExpander > div:first-child {
        background-color: #e6f7ff !important;
        color: #0066cc !important;
        font-weight: bold !important;
    }
    
    .stExpander > div:first-child:hover {
        background-color: #d0ebff !important;
    }
    
    /* Voice Assistant Buttons */
    .voice-assistant .stButton > button {
        background-color: #007bff !important;
        color: white !important;
        border: none !important;
        border-radius: 4px !important;
    }
    
    .voice-assistant .stButton > button:hover {
        background-color: #0069d9 !important;
    }
    
    /* Audio Message Styling */
    .audio-message {
        background-color: #f8f9fa !important;
        border-left: 4px solid #6c757d !important;
        padding-left: 12px !important;
    }
    
    .audio-icon {
        font-size: 1.2rem;
        margin-right: 8px;
        color: #6c757d;
    }
    
    /* Disabled chat input */
    .disabled-chat-input {
        opacity: 0.7;
        pointer-events: none;
    }
    
    /* Responsive adjustments */
    @media (max-width: 768px) {
        .stChatMessage {
            max-width: 90%;
        }
    }
    </style>
    """, unsafe_allow_html=True)
    
    initialize_session_state()
    
    # Hidden sidebar for settings
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Gemini API Key Input
        st.subheader("🔑 AI Vision Setup")
        gemini_key = st.text_input(
            "Gemini API Key (for advanced image analysis)",
            type="password",
            value=st.session_state.gemini_api_key,
            help="Get your free API key from: https://makersuite.google.com/app/apikey"
        )
        
        if gemini_key != st.session_state.gemini_api_key:
            st.session_state.gemini_api_key = gemini_key
        
        if st.session_state.gemini_api_key:
            st.success("✅ Advanced AI image analysis enabled!")
        else:
            st.info("ℹ️ Add API key for detailed image understanding")
        
        st.divider()
        
        # Audio File Upload
        st.subheader("🎧 Audio Upload")
        uploaded_audio = st.file_uploader(
            "Upload an audio file for transcription",
            type=["wav", "mp3", "ogg", "m4a", "flac", "aac"],
            key="audio_uploader"
        )
        
        if uploaded_audio is not None:
            # Get file name or use default
            file_name = uploaded_audio.name if hasattr(uploaded_audio, 'name') else None
            
            # Get optional tag from user
            tag = st.text_input("Tag this audio file (optional)", key="audio_tag_input")
            
            if st.button("Process Audio File"):
                with st.spinner("🔊 Processing audio file..."):
                    audio_id = process_audio_file(uploaded_audio, file_name, tag)
                    
                    if audio_id:
                        st.success("🎵 Audio processed successfully!")
                        st.rerun()
        
        st.divider()
        
        # Model Selection
        available_models = get_available_models()
        new_model = st.selectbox(
            label="Select Ollama Model",
            options=available_models,
            index=available_models.index(st.session_state.selected_model),
            key="model_selectbox"
        )
        
        if new_model != st.session_state.selected_model:
            st.session_state.selected_model = new_model
            reset_conversation()
        
        temperature = st.slider(
            "Creativity (Temperature)",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.1,
            help="Higher values produce more creative but less predictable outputs"
        )
        
        st.session_state.system_prompt = st.text_area(
            "System Prompt",
            value=st.session_state.system_prompt,
            help="Guides the model's behavior throughout the conversation"
        )
        
        st.divider()
        
        # Image Upload
        st.subheader("📷 Image Upload")
        uploaded_file = st.file_uploader(
            "Upload an image for AI analysis", 
            type=["jpg", "jpeg", "png", "gif", "bmp", "webp"],
            accept_multiple_files=False,
            key="file_uploader"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.session_state.uploaded_images = [image]
            st.session_state.image_analyzed = False
            st.success("📸 Image uploaded successfully!")
            
            # Show thumbnail in sidebar
            st.image(image, caption="Uploaded Image", width=200)
        
        st.divider()
        
        # Control Buttons
        col1, col2 = st.columns(2)
        with col1:
            st.button("🔄 Clear Chat", on_click=reset_conversation)
        with col2:
            st.button("⏹️ Stop", on_click=stop_generation)
        
        # Voice Control Section
        st.divider()
        st.subheader("🎙️ Voice Control")
        
        if st.button("🔄 Reset Voice Engine"):
            reset_tts_engine()
            st.success("Voice engine reset successfully!")
        
        if st.button("⏹️ Stop Speaking"):
            stop_tts_engine()
            st.success("Speech stopped!")
        
        st.markdown("---")
        st.markdown("💡 **Tips:**")
        st.markdown("• Press Shift+Enter to send messages")
        st.markdown("• Upload multiple audio files for reference")
        st.markdown("• Tag audio files for better organization")
        st.markdown("• Get Gemini API key for advanced features")
        st.markdown("• Voice powered by Google Speech Recognition")
        st.markdown("")
        st.markdown("**Powered by:**")
        st.markdown("• [Ollama](https://ollama.ai/)")
        st.markdown("• [Google Gemini](https://ai.google.dev/)")
        st.markdown("• [Google Speech Recognition](https://cloud.google.com/speech-to-text)")
        st.markdown("• [Streamlit](https://streamlit.io/)")

    # Main Chat Interface
    with st.container():
        st.markdown('<div class="chat-title">🤖 Enhanced Rexa AI Bot</div>', unsafe_allow_html=True)
        
        # Voice Assistant UI
        voice_assistant_ui()
        
        # Display audio files section
        display_audio_files()
        
        # Display conversation history
        for message in st.session_state.messages:
            if isinstance(message, HumanMessage):
                with st.chat_message("human"):
                    # Check if this is an audio-related message
                    if "audio file:" in message.content.lower():
                        st.markdown('<div class="audio-message"><span class="audio-icon">🎧</span> <strong>Audio File Reference:</strong></div>', 
                                  unsafe_allow_html=True)
                        st.markdown(message.content)
                    else:
                        st.markdown(message.content)
            elif isinstance(message, AIMessage):
                with st.chat_message("ai"):
                    st.markdown(message.content)
        
        # Display and analyze uploaded images
        display_images()

    # Chat Input - Placed at the bottom
    if st.session_state.generating:
        # Show disabled input during generation
        st.markdown("""
        <div class="disabled-chat-input">
            <input class="stChatInput" placeholder="💬 Bot is responding... (type will be enabled when done)" disabled>
        </div>
        """, unsafe_allow_html=True)
    else:
        if prompt := st.chat_input("💬 Type your message here...", key="chat_input"):
            # Check if we have audio transcriptions to provide context
            audio_context = get_audio_context()
            if audio_context:
                # Add the audio context to the prompt
                prompt = f"{audio_context}\n\nUser question: {prompt}"
            
            st.session_state.stop_generation = False
            st.session_state.generating = True
            st.session_state.response_complete = False
            
            # Format message with current speaker if available
            if st.session_state.current_speaker:
                formatted_prompt = format_speaker_message(st.session_state.current_speaker, prompt)
            else:
                formatted_prompt = prompt
            
            human_message = HumanMessage(content=formatted_prompt)
            st.session_state.messages.append(human_message)
            
            with st.chat_message("human"):
                st.markdown(formatted_prompt)
            
            with st.chat_message("ai"):
                message_placeholder = st.empty()
                full_response = ""
                
                # Prepare conversation context
                conversation_context = [{"role": "system", "content": st.session_state.system_prompt}]
                
                # Add audio context if available
                if audio_context:
                    conversation_context.append({
                        "role": "system",
                        "content": audio_context
                    })
                
                for msg in st.session_state.messages:
                    if isinstance(msg, HumanMessage):
                        conversation_context.append({"role": "user", "content": msg.content})
                    elif isinstance(msg, AIMessage):
                        conversation_context.append({"role": "assistant", "content": msg.content})
                
                # Stream response from Ollama
                try:
                    for chunk in st.session_state.ollama_llm.stream(
                        prompt,
                        temperature=temperature,
                        context=conversation_context
                    ):
                        if st.session_state.stop_generation:
                            full_response += " [Generation stopped by user]"
                            break
                        full_response += chunk
                        message_placeholder.markdown(full_response + "▌")
                except Exception as e:
                    full_response = f"Error: {str(e)}"
                
                message_placeholder.markdown(full_response)
                
                # PDF Download option
                if "pdf" in prompt.lower() or "download" in prompt.lower():
                    pdf_buffer = create_pdf(full_response)
                    st.download_button(
                        label="📄 Download as PDF",
                        data=pdf_buffer,
                        file_name="chat_response.pdf",
                        mime="application/pdf"
                    )
                
                # Convert response to speech if voice assistant is enabled
                if st.session_state.voice_assistant_enabled and full_response:
                    speak_text(full_response)
            
            ai_message = AIMessage(content=full_response)
            st.session_state.messages.append(ai_message)
            st.session_state.generating = False
            st.session_state.response_complete = True
            st.rerun()

if __name__ == "__main__":
    main()