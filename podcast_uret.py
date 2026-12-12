import os, json, time, wave, shutil, subprocess
from google import genai
from google.genai import types

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

GIT_PUSH_EVERY = 6

def read_keys():
    raw = os.environ.pop("GEMINI_API_KEY", "")
    keys = list(dict.fromkeys(k.strip() for k in raw.replace("\n", ",").split(",") if k.strip()))
    if not keys:
        raise ValueError("GEMINI_API_KEY boş.")
    if os.getenv("GITHUB_ACTIONS"):
        for key in keys:
            print("::add-mask::" + key.replace("%", "%25").replace("\r", "%0D"))
    return keys

os.makedirs("podcast_senaryolar", exist_ok=True)
os.makedirs("podcast_sesler", exist_ok=True)
os.makedirs("podcast_mp3", exist_ok=True)

STATUS_FILE = "durum.json"

HAS_FFMPEG = shutil.which("ffmpeg") is not None
if not HAS_FFMPEG:
    raise RuntimeError("ffmpeg bulunamadı. Lütfen ffmpeg kurun.")

PRIMARY_TTS_MODEL = "gemini-3.8-flash-tts"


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
            if is_quota_error(e) or getattr(e, "code", None) in (400, 401, 403, 404):
                raise
            if attempt == retries - 1:
                raise
            wait = 10 * (attempt + 1)
            print(f"Geçici hata ({type(e).__name__}), {wait} sn bekleniyor...")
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

def get_or_create_dialogue(client, stem: str, lesson_text: str) -> str:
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

def synthesize_to_mp3(client, stem: str, lesson_text: str):
    wav_path = os.path.join("podcast_sesler", f"{stem}.wav")
    tmp_mp3_path = os.path.join("podcast_sesler", f"{stem}_tmp.mp3")
    final_mp3_path = os.path.join("podcast_mp3", f"{stem}.mp3")

    remove_if_exists(wav_path)
    remove_if_exists(tmp_mp3_path)

    try:
        dialogue = get_or_create_dialogue(client, stem, lesson_text)
        turn_parts = parse_dialogue_parts(dialogue)
        if not turn_parts:
            raise ValueError("Geçerli Ece/Mert diyalog satırı üretilemedi.")

        resp_audio = call_with_retry(lambda: client.models.generate_content(
            model=PRIMARY_TTS_MODEL,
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

def git_push_updates(paths):
    if not paths:
        return
    subprocess.run(["git", "add", STATUS_FILE, *paths], check=True)
    subprocess.run(["git", "commit", "-m", "OGG podcast 3.8 ve durum guncellemesi"], check=True)
    call_with_retry(lambda: subprocess.run(["git", "push"], check=True))
    paths.clear()


def produce(client, stem):
    lesson = Path("metinler", stem + ".txt").read_text(encoding="utf-8").strip()
    synthesize_to_mp3(client, stem, lesson)


def main():
    keys = read_keys()
    status = load_status()
    stems = sorted(p.stem for p in Path("metinler").glob("*.txt"))
    existing = {p.stem for p in Path("podcast_mp3").glob("*.mp3") if p.stat().st_size}
    done = {s for s in stems if s in existing and status.get(s) == "3.8"}
    queue = deque(s for s in stems if s not in done)
    print(f"Anahtar: {len(keys)}, hazır: {len(done)}, sıra: {len(queue)}")
    idle = deque(enumerate(keys, 1))
    pending = {}
    paths = []
    counts = [0] * len(keys)
    new = failed = 0
    with ThreadPoolExecutor(max_workers=len(keys)) as pool:
        while pending or (idle and queue):
            while idle and queue:
                index, key = idle.popleft()
                stem = queue.popleft()
                future = pool.submit(run_one, key, stem)
                pending[future] = (index, key, stem)
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                index, key, stem = pending.pop(future)
                try:
                    future.result()
                except Exception as exc:
                    code = getattr(exc, "code", None)
                    if is_quota_error(exc) or code in (401, 403, 404) or "API_KEY_INVALID" in str(exc):
                        print(f"Anahtar {index} durdu ({code or 'kota'}), {stem} yeniden sırada.")
                        queue.appendleft(stem)
                        continue
                    print(f"{stem} başarısız: {type(exc).__name__} ({code})")
                    failed += 1
                else:
                    status[stem] = "3.8"
                    counts[index-1] += 1
                    new += int(stem not in existing)
                    paths.extend([f"podcast_mp3/{stem}.mp3", f"podcast_senaryolar/{stem}.txt"])
                    print(f"[3.8] {stem} hazır, anahtar {index}, toplam {sum(counts)}")
                idle.append((index, key))
            if len(paths) >= 2 * GIT_PUSH_EVERY:
                save_status(status)
                git_push_updates(paths)
    if paths:
        save_status(status)
        git_push_updates(paths)
    total = sum(counts)
    report = (f"3.8 üretim: {total} | Yeni: {new} | Yenilenen: {total-new} | "
              f"Hazır: {len(done)+total}/{len(stems)} | Hata: {failed} | Anahtar başına: {counts}")
    print(report)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
            print(report, file=out)
    if failed or (queue and not total):
        raise SystemExit(1)


def run_one(key, stem):
    with genai.Client(api_key=key, http_options={"api_version": "v1beta", "timeout": 240000}) as client:
        produce(client, stem)


if __name__ == "__main__":
    main()
