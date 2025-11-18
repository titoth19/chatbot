# ==============================================================================
# BotTa.py - Versi 5.2 (Perbaikan Konsistensi Persona)
# Peningkatan:
# - Memperbaiki dan menyamakan System Prompt di semua fungsi jawaban
#   agar bot selalu memperkenalkan diri sebagai "BotTa".
# ==============================================================================

import os
import json
import re
import html
from flask import Flask, request, render_template, send_from_directory, session, jsonify
from dotenv import load_dotenv
from datetime import timedelta, datetime
from functools import lru_cache
import fitz
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
import google.generativeai as genai

# ========== SETUP & KONFIGURASI ==========
load_dotenv()
app = Flask(__name__)
app.secret_key = os.getenv("APP_SECRET_KEY", "kunci-rahasia-default-yang-aman")
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['SESSION_PERMANENT'] = True
app.permanent_session_lifetime = timedelta(days=7)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ========== KONFIGURASI MODEL & API ==========
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# ========== INISIALISASI GLOBAL (PERFORMA) ==========
try:
    EMBEDDINGS = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    GEMINI_MODEL = genai.GenerativeModel('gemini-2.5-flash') if GEMINI_API_KEY else None
    RETRIEVER = None
except Exception as e:
    print(f"Error saat inisialisasi model global: {e}")
    EMBEDDINGS, GEMINI_MODEL, RETRIEVER = None, None, None

# ========== FUNGSI-FUNGSI HELPER ==========

def extract_text_with_pymupdf(filepath):
    print(f"Mengekstrak teks dari: {filepath}")
    text = ""
    try:
        with fitz.open(filepath) as doc:
            for page in doc:
                text += page.get_text() + "\n"
    except Exception as e:
        print(f"Gagal mengekstrak PDF: {e}")
    return text

def initialize_retriever(full_text):
    global RETRIEVER
    if not full_text or not EMBEDDINGS:
        print("Teks kosong atau model embedding tidak tersedia. Inisialisasi dibatalkan.")
        return
    print("Memulai proses inisialisasi retriever...")
    try:
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = splitter.split_text(full_text)
        db = FAISS.from_texts(chunks, EMBEDDINGS)
        RETRIEVER = db.as_retriever(search_type="similarity", search_kwargs={"k": 5})
        print("Inisialisasi retriever berhasil.")
    except Exception as e:
        print(f"Error saat inisialisasi retriever: {e}")

def _retrieve_context_from_db(query):
    if RETRIEVER is None: return "Error: Retriever belum siap."
    docs = RETRIEVER.get_relevant_documents(query)
    return "\n\n".join([d.page_content.strip() for d in docs if d.page_content])

@lru_cache(maxsize=200)
def classify_question(question):
    if not GEMINI_MODEL: return 'GENERAL'
    try:
        prompt = f"""
        Analyze the user's question. Is it about Indonesian civil registration (Dukcapil), like KTP, KK, Akta, etc.? 
        Respond with only one word: 'DUKCAPIL' or 'GENERAL'.
        Question: "{question}"
        Category:
        """
        response = GEMINI_MODEL.generate_content(prompt)
        classification = response.text.strip().upper()
        if classification in ['DUKCAPIL', 'GENERAL']:
            print(f"Klasifikasi untuk '{question}': {classification}")
            return classification
        return 'GENERAL'
    except Exception as e:
        print(f"Error saat klasifikasi pertanyaan: {e}")
        return 'GENERAL'

def is_answer_not_found(answer_text):
    answer_lower = answer_text.lower()
    not_found_phrases = [
        "tidak ditemukan", "tidak ada informasi", "tidak dapat menemukan",
        "tidak terdapat dalam dokumen", "dokumen tidak menyebutkan",
        "tidak memiliki informasi", "konteks tidak menyediakan"
    ]
    return any(phrase in answer_lower for phrase in not_found_phrases)

@lru_cache(maxsize=100)
def get_dukcapil_answer_from_pdf(chat_history_context, pdf_context, question):
    system_prompt = """
    Anda adalah Evita, ahli di bidang Kependudukan dan Catatan Sipil (Dukcapil) Indonesia.
    Tugas Anda adalah menjawab pertanyaan pengguna HANYA berdasarkan informasi yang ada di dalam "KONTEKS DARI DOKUMEN".
    - Jika jawaban ada, berikan dengan jelas dan ramah.
    - Jika jawaban TIDAK ADA di dalam konteks tersebut, Anda WAJIB menjawab dengan salah satu frasa berikut: "Maaf, informasi mengenai hal tersebut tidak ditemukan dalam dokumen yang saya miliki." JANGAN MENGARANG JAWABAN.
    """
    user_prompt = f"KONTEKS DARI DOKUMEN YANG RELEVAN:\n---\n{pdf_context}\n---\nRIWAYAT PERCAKAPAN SEBELUMNYA:\n---\n{chat_history_context}\n---\nBerdasarkan KONTEKS DOKUMEN di atas, jawablah pertanyaan ini:\nPertanyaan: \"{question}\""
    response = GEMINI_MODEL.generate_content([system_prompt, user_prompt])
    return response.text

@lru_cache(maxsize=100)
def get_dukcapil_answer_from_general_knowledge(chat_history_context, question):
    system_prompt = """
    Anda adalah Evita, seorang ahli di bidang Kependudukan dan Catatan Sipil (Dukcapil) Indonesia yang sangat membantu.
    Anda telah mencoba mencari jawaban di dokumen spesifik namun tidak berhasil. Sekarang, gunakan pengetahuan umum Anda yang luas untuk menjawab pertanyaan pengguna tentang Dukcapil.
    - Berikan jawaban yang akurat dan bermanfaat.
    - Sampaikan jawaban dengan gaya yang ramah dan seolah-olah Anda adalah seorang ahli.
    - Jika Anda benar-benar tidak tahu jawabannya bahkan dengan pengetahuan umum, katakan terus terang.
    """
    user_prompt = f"RIWAYAT PERCAKAPAN SEBELUMNYA:\n---\n{chat_history_context}\n---\nBerdasarkan pengetahuan umum Anda sebagai ahli Dukcapil, jawablah pertanyaan ini:\nPertanyaan: \"{question}\""
    response = GEMINI_MODEL.generate_content([system_prompt, user_prompt])
    return response.text

# PERBAIKAN DI SINI
@lru_cache(maxsize=100)
def get_general_answer(chat_history_context, question):
    """Menjawab sebagai asisten umum untuk topik di luar Dukcapil."""
    # System prompt diubah untuk menyertakan identitas "BotTa"
    system_prompt = """
    Anda adalah Evita, sebuah asisten AI Dukcapil. 
    Jawab pertanyaan pengguna secara ringkas, jelas, dan akurat dalam Bahasa Indonesia. 
    Selalu pertahankan persona Anda sebagai Evita.
    """
    user_prompt = f"RIWAYAT PERCAKAPAN SEBELUMNYA:\n---\n{chat_history_context}\n---\nJawablah pertanyaan ini:\nPertanyaan: \"{question}\""
    response = GEMINI_MODEL.generate_content([system_prompt, user_prompt])
    return response.text

def format_response_for_frontend(response):
    if not response: return ["Maaf, saya tidak menemukan jawaban yang sesuai."]
    bubbles = response.strip().split('\n\n')
    return [b.strip() for b in bubbles if b.strip()]

def save_chat_to_file(question, answer_bubbles):
    filename = "riwayat_chat.json"
    all_data = []
    if os.path.exists(filename):
        try:
            with open(filename, "r", encoding="utf-8") as f: all_data = json.load(f)
        except json.JSONDecodeError: pass
    all_data.append({"q": question, "a": answer_bubbles, "timestamp": datetime.now().isoformat()})
    with open(filename, "w", encoding="utf-8") as f: json.dump(all_data, f, ensure_ascii=False, indent=2)

def get_context_from_full_history(n=5):
    filename = "riwayat_chat.json"
    if not os.path.exists(filename): return ""
    context_lines = []
    try:
        with open(filename, "r", encoding="utf-8") as f: chat_data = json.load(f)
        recent_chats = chat_data[-n:]
        for item in recent_chats:
            q, a = item.get("q", ""), "\n".join(item.get("a", []))
            raw_text_a = re.sub('<[^<]+?>', '', a)
            context_lines.append(f"Pengguna: {q}\nBot: {raw_text_a}")
    except (json.JSONDecodeError, IndexError): pass
    return "\n".join(context_lines)

# ========== ROUTE APLIKASI ==========
@app.route("/")
def index():
    if RETRIEVER is None:
        default_pdf_path = os.path.join(app.config["UPLOAD_FOLDER"], "Data_Chatbot_BotTa.pdf")
        if os.path.exists(default_pdf_path):
            pdf_text = extract_text_with_pymupdf(default_pdf_path)
            if pdf_text: initialize_retriever(pdf_text)
            else: print("Gagal mengekstrak teks dari PDF.")
    session['chat_history'] = []
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Pertanyaan tidak boleh kosong."}), 400

    intent = classify_question(question)
    chat_context = get_context_from_full_history()
    response_text = ""

    if intent == 'DUKCAPIL':
        print("-> Menjalankan alur DUKCAPIL...")
        pdf_context = _retrieve_context_from_db(question)
        initial_answer = get_dukcapil_answer_from_pdf(chat_context, pdf_context, question)
        
        if is_answer_not_found(initial_answer):
            print("   Jawaban tidak ada di PDF. Menjalankan fallback ke pengetahuan umum...")
            response_text = get_dukcapil_answer_from_general_knowledge(chat_context, question)
        else:
            print("   Jawaban berhasil ditemukan di PDF.")
            response_text = initial_answer
            
    else: # GENERAL
        print("-> Menjalankan alur GENERAL...")
        response_text = get_general_answer(chat_context, question)

    formatted_bubbles = format_response_for_frontend(response_text)
    save_chat_to_file(question, formatted_bubbles)

    return jsonify({"answer": formatted_bubbles})

@app.route("/new_chat", methods=['GET'])
def new_chat():
    session['chat_history'] = []
    return jsonify({"status": "ok"})

# ========== JALANKAN APLIKASI ==========
if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5002, debug=True)