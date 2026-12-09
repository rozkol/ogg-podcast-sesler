import os, glob, json, time, wave, shutil, subprocess
from google import genai
from google.genai import types

API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
if not API_KEY:
    raise ValueError("GEMINI_API_KEY ortam değişkeni tanımlı değil.")

AUTO_GIT_PUSH = True
GIT_PUSH_EVERY = 3  # Her 3 MP3'te bir güvenli push yapar

client = genai.Client(api_key=API_KEY, http_options={"api_version": "v1beta"})
os.makedirs("podcast_senaryolar", exist_ok=True)
os.makedirs("podcast_sesler", exist_ok=True)
os.makedirs("podcast_mp3", exist_ok=True)

STATUS_FILE = "durum.json"

HAS_FFMPEG = shutil.which("ffmpeg") is not None
if not HAS_FFMPEG:
    raise RuntimeError("ffmpeg bulunamadı. Lütfen ffmpeg kurun.")

PRIMARY_TTS_MODEL = "gemini-3.8-flash-tts"
FALLBACK_TTS_MODEL = "gemini-3.8-flash-lite-tts"

DIALOGUE_PROMPT = """Sen bir Özel Güvenlik Görevlisi (ÖGG) eğitim podcasti yazarısın.
Aşağıdaki ders notundaki TÜM önemli bilgileri, kanun/madde numaralarını, sınav ipuçlarını ve uyarıları eksiksiz koruyarak
Ece (kadın, açıklayıcı) ve Mert (erkek, meraklı ve özetleyici) arasında doğal, samimi ve akıcı bir Türkçe podcast diyaloğuna dönüştür.

Kurallar:
- Sadece "Ece: ..." ve "Mert: ..." satırları kullan (başka başlık, madde işareti, Markdown veya sahne notu yazma).
- Kısaltmaları ve madde numaralarını okunuşa uygun yaz (ör. "5188" yerine "beş bin yüz seksen sekiz", "m. 7" yerine "madde yedi").
- Uzunluk yaklaşık 250-400 kelime olsun; gereksiz uzatma yapma ama sınav bilgisini atlama.

Ders notu:
"""

def load_status() -> dict:
    if os.path.exists(STATUS_FILE):
        with open(STATUS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_status(status: dict):
    with open(STATUS_FILE, "w", encoding="utf-8") as f:
        json.dump(status, f, ensure_ascii=False, indent=2, sort_keys=True)

def is_quota_error(err: Exception) -> bool:
    s = str(err)
    return "429" in s or "RESOURCE_EXHAUSTED" in s

def remove_if_exists(path: str):
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass

def call_with_retry(fn, retries=3):
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            if is_quota_error(e):
                raise
            if attempt == retries - 1:
                raise
            wait = 10 * (attempt + 1)
            print(f"Geçici hata ({e}), {wait} sn bekleniyor...")
            time.sleep(wait)

def parse_dialogue_parts(dialogue_text: str):
    parts = []
    style = "Samimi, akıcı, anlaşılır Türkçe eğitim podcasti sohbeti"
    for line in dialogue_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("Ece:"):
            txt = line[4:].strip()
            if txt:
                parts.append({"text": txt, "speech_metadata": {"speaker": "Ece", "style": style}})
        elif line.startswith("Mert:"):
            txt = line[5:].strip()
            if txt:
                parts.append({"text": txt, "speech_metadata": {"speaker": "Mert", "style": style}})
    return parts

def get_or_create_dialogue(stem: str, lesson_text: str) -> str:
    script_path = os.path.join("podcast_senaryolar", f"{stem}.txt")
    if os.path.exists(script_path):
        with open(script_path, "r", encoding="utf-8") as sf:
            return sf.read().strip()

    resp_text = call_with_retry(lambda: client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=DIALOGUE_PROMPT + lesson_text,
    ))
    dialogue = resp_text.text.strip()
    with open(script_path, "w", encoding="utf-8") as sf:
        sf.write(dialogue)
    time.sleep(1.5)
    return dialogue

def synthesize_to_mp3(stem: str, lesson_text: str, model_name: str):
    wav_path = os.path.join("podcast_sesler", f"{stem}.wav")
    tmp_mp3_path = os.path.join("podcast_sesler", f"{stem}_tmp.mp3")
    final_mp3_path = os.path.join("podcast_mp3", f"{stem}.mp3")

    remove_if_exists(wav_path)
    remove_if_exists(tmp_mp3_path)

    try:
        dialogue = get_or_create_dialogue(stem, lesson_text)
        turn_parts = parse_dialogue_parts(dialogue)
        if not turn_parts:
            raise ValueError("Geçerli Ece/Mert diyalog satırı üretilemedi.")

        resp_audio = call_with_retry(lambda: client.models.generate_content(
            model=model_name,
            contents=[{"role": "user", "parts": turn_parts}],
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                        speaker_voice_configs=[
                            types.SpeakerVoiceConfig(
                                speaker="Ece",
                                voice_config=types.VoiceConfig(
                                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Aoede")
                                ),
                            ),
                            types.SpeakerVoiceConfig(
                                speaker="Mert",
                                voice_config=types.VoiceConfig(
                                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Charon")
                                ),
                            ),
                        ]
                    )
                ),
            ),
        ))

        audio_bytes = resp_audio.candidates[0].content.parts[0].inline_data.data
        if audio_bytes[:4] == b"RIFF":
            with open(wav_path, "wb") as wf:
                wf.write(audio_bytes)
        else:
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(audio_bytes)

        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", wav_path, "-c:a", "libmp3lame", "-b:a", "96k", "-ac", "1", tmp_mp3_path],
            check=True,
        )
        os.replace(tmp_mp3_path, final_mp3_path)
        remove_if_exists(wav_path)
        time.sleep(3)
    except Exception:
        remove_if_exists(wav_path)
        remove_if_exists(tmp_mp3_path)
        raise

def git_push_updates():
    if not AUTO_GIT_PUSH or not os.path.isdir(".git"):
        return
    try:
        subprocess.run(["git", "add", "podcast_mp3", "podcast_senaryolar", STATUS_FILE], check=True)
        diff = subprocess.run(["git", "diff", "--cached", "--quiet"])
        if diff.returncode == 0:
            return
        subprocess.run(["git", "commit", "-m", "OGG podcast MP3 ve durum guncellemesi"], check=True)
        subprocess.run(["git", "push"], check=True)
        print("GitHub'a güvenli push tamamlandı.")
    except Exception as e:
        print(f"GitHub push uyarısı: {e}")

def main():
    status = load_status()
    txt_files = sorted(glob.glob("metinler/*.txt"))

    for txt_path in txt_files:
        stem = os.path.splitext(os.path.basename(txt_path))[0]
        mp3_path = os.path.join("podcast_mp3", f"{stem}.mp3")
        if stem not in status:
            status[stem] = "3.5" if os.path.exists(mp3_path) else "yok"
    save_status(status)

    produced_in_session = 0

    for txt_path in txt_files:
        stem = os.path.splitext(os.path.basename(txt_path))[0]
        mp3_path = os.path.join("podcast_mp3", f"{stem}.mp3")
        if status.get(stem) == "3.8" and os.path.exists(mp3_path):
            continue

        with open(txt_path, "r", encoding="utf-8") as f:
            lesson_text = f.read().strip()

        try:
            synthesize_to_mp3(stem, lesson_text, PRIMARY_TTS_MODEL)
            status[stem] = "3.8"
            save_status(status)
            produced_in_session += 1
            print(f"[3.8 KALICI] Hazır: {mp3_path}")
            if produced_in_session % GIT_PUSH_EVERY == 0:
                git_push_updates()
        except Exception as e:
            if is_quota_error(e):
                print("3.8 Flash günlük kotası doldu.")
                break
            print(f"Hata ({stem}): {e} — sonraki dosyaya geçiliyor.")

    git_push_updates()

    for txt_path in txt_files:
        stem = os.path.splitext(os.path.basename(txt_path))[0]
        mp3_path = os.path.join("podcast_mp3", f"{stem}.mp3")
        if os.path.exists(mp3_path):
            continue

        with open(txt_path, "r", encoding="utf-8") as f:
            lesson_text = f.read().strip()

        try:
            synthesize_to_mp3(stem, lesson_text, FALLBACK_TTS_MODEL)
            status[stem] = "3.5"
            save_status(status)
            produced_in_session += 1
            print(f"[3.5 GEÇİCİ] Hazır: {mp3_path}")
            if produced_in_session % GIT_PUSH_EVERY == 0:
                git_push_updates()
        except Exception as e:
            if is_quota_error(e):
                print("Yedek model günlük kotası da doldu.")
                break
            print(f"Hata ({stem}): {e} — sonraki dosyaya geçiliyor.")

    git_push_updates()
    total_38 = sum(1 for v in status.values() if v == "3.8")
    print(f"Oturum tamamlandı. 3.8 Kalıcı MP3 sayısı: {total_38} / {len(txt_files)}")

if __name__ == "__main__":
    main()