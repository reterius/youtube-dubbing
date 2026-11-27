# YouTube Video İngilizce Ses Dublaj MVP (`%100 Sıfır Maliyet / Yerel VPS / Pacing Odaklı`)

## 1. Proje Amacı ve Temel Kurallar
Verilen tek bir YouTube video URL'si için **hiçbir ücretli veya harici bulut API kullanmadan** (%100 açık kaynak ve yerel modellerle, 4 core / 8 GB RAM CPU VPS üzerinde):
1. Videonun Türkçe transkriptini çeker; **Türkçe transkript yoksa videoyu anında es geçer (`SKIPPED_NO_TRANSCRIPT`)** ve ağır STT/Whisper işlemi çalıştırmaz.
2. YouTube'un 2–3 saniyelik kısa altyazı parçalarını noktalama ve duraksama boşluklarına göre doğal cümle bloklarına birleştirir; her bloğun zaman bütçesini (`start_sec`, `end_sec`, `duration_sec`, `available_window`) hesaplar.
3. Konuşmacının ses örneğini (`reference_voice.wav`) **doğrudan verilen videodan** otomatik olarak kesip temizler.
4. Yerel açık kaynak çeviri modeliyle Türkçe cümle bloklarını süre bütçesine sadık kalarak İngilizceye çevirir.
5. Yerel açık kaynak ses klonlama modeli (**Coqui XTTS-v2**) ile konuşmacının kendi ses tonuyla seslendirir, `ffmpeg` üzerinden **Pacing / Timing** kalibrasyonu yapar ve orijinal zaman çizelgesine oturtarak tek parça final İngilizce ses dosyası (`output_en.mp3` ve `output_en.wav`) üretir.

### Değişmez Teknik Kısıtlar
- **Sıfır Maliyet (0 TL / Zero Paid API):** OpenAI, ElevenLabs, Fish Audio vb. hiçbir ücretli API veya harici servis kullanılmaz.
- **Transcript Zorunluluğu (Skip Kuralı):** Videoda manuel veya otomatik Türkçe (`tr`) transkript bulunamazsa hiçbir ses indirme/model yükleme yapılmadan işlem `SKIPPED_NO_TRANSCRIPT` ile sonlandırılır.
- **Hedef Donanım:** 4 Core CPU, 8 GB RAM (GPU yok) Linux VPS.
- **Ardışık Bellek Yönetimi (Sequential RAM Lifecycle):** 8 GB RAM sınırında OOM (`Out of Memory`) yaşanmaması için çeviri modeli ve TTS modeli **asla aynı anda bellekte tutulmaz**. Her aşama tamamlandığında model `del` + `gc.collect()` ile bellekten tamamen temizlenir.
- **Senkron Odak:** Dudak senkronizasyonu (lip-sync) hedeflenmez; **cümle başlangıç/bitiş zamanlaması (pacing / timing)** ve **ses rengi tutarlılığı** en yüksek önceliktir.

---

## 2. Teknoloji Yığını (%100 Open-Source & CPU Optimize)
- **Dil & Çalışma Ortamı:** Python 3.10+ (`torch` CPU-only sürümü: `https://download.pytorch.org/whl/cpu`)
- **Transkript & Medya İndirme:** `youtube-transcript-api`, `yt-dlp`, `ffmpeg`
- **Yerel Çeviri Modeli (Hafif CPU):** `transformers` + `sentencepiece` ile `facebook/nllb-200-distilled-600M` (`tur_Latn` -> `eng_Latn`, ~1.2 GB RAM tüketir)
- **Yerel Ses Klonlama (TTS):** `coqui-tts` (`tts_models/multilingual/multi-dataset/xtts_v2`, ~3.5 GB RAM tüketir, CPU üzerinde `torch.set_num_threads(4)` ile çalışır)
- **Ses Analizi & Zamanlama:** `soundfile`, `numpy`, `ffmpeg` (`highpass`, `lowpass`, `loudnorm`, `atempo`, `adelay`, `amix`)

---

## 3. Uçtan Uca Mimari ve Veri Akışı

```text
[YouTube URL]
      │
      ▼
1. Transkript Kontrolü (src/extractor.py)
      ├──► Türkçe (tr) Transkript YOK ──► [LOG: SKIPPED_NO_TRANSCRIPT & ÇIKIŞ (Exit 0)]
      │
      ▼ (Transkript VAR)
2. Ses İndirme & Akıllı Cümle Birleştirme (src/extractor.py & src/segmenter.py)
      ├──► yt-dlp + ffmpeg ──► raw_audio.wav (44.1kHz, 16-bit PCM)
      └──► Sentence Merging ──► merged_segments.json (start_sec, end_sec, duration_sec, available_window)
      │
      ▼
3. Videodan Otomatik Referans Ses Çıkarma (src/voice_sampler.py)
      └──► İlk 10 sn jenerik atlanır, en temiz 15–22 sn konuşma aralığı kesilir
           ──► reference_voice.wav (22050 Hz, mono, 16-bit WAV)
      │
      ▼
4. Yerel Çeviri & Süre Bütçesi Kontrolü (src/translator.py) [RAM: ~1.2 GB]
      ├──► NLLB-200 yüklenir -> Süre bütçesine uygun İngilizce çeviri üretilir
      ├──► translated_segments.json kaydedilir
      └──► Model RAM'den tamamen silinir (del model, tokenizer; gc.collect())
      │
      ▼
5. Yerel Ses Klonlama & Pacing Kalibrasyonu (src/synthesizer.py) [RAM: ~3.5 GB]
      ├──► XTTS-v2 yüklenir -> reference_voice.wav latent'i 1 KEZ hesaplanır (cache)
      ├──► Her blok için chunk_raw_{id}.wav üretilir
      ├──► Süre kontrolü: actual_duration > available_window ise ffmpeg atempo (max 1.25x) uygulanır
      └──► Model RAM'den tamamen silinir (del tts; gc.collect())
      │
      ▼
6. Zaman Çizelgesi Montajı (src/assembler.py)
      └──► chunk_{id}.wav dosyaları start_sec zaman damgalarına yerleştirilir
           ──► output_en.mp3 & output_en.wav
```

---

## 4. Detaylı Modül Spesifikasyonları

### 4.1. `src/config.py` — Yapılandırma ve Donanım Limitleri
- `CPU_THREADS = 4` (`os.environ["OMP_NUM_THREADS"] = "4"`, `torch.set_num_threads(4)`)
- `COQUI_TOS_AGREED = "1"`
- `MAX_SEGMENT_DURATION_SEC = 10.0` (XTTS-v2 karakter/nefes sınırı ve timing hassasiyeti için)
- `MERGE_GAP_THRESHOLD_SEC = 0.45`
- `MAX_ATEMPO_SPEED = 1.25` (Doğal ses rengini bozmadan maksimum hızlandırma sınırı)
- `TARGET_WORDS_PER_SEC = 2.4` (İngilizce doğal konuşma hızı bütçesi)

### 4.2. `src/extractor.py` — Transkript Kontrolü (Skip) ve Ses İndirme
- Video ID ayrıştırma (`watch?v=`, `youtu.be/`, `shorts/`).
- `YouTubeTranscriptApi` ile önce manuel `tr`, yoksa otomatik oluşturulan `tr` transkriptini çeker.
- `TranscriptsDisabled`, `NoTranscriptFound` veya boş veri durumunda **indirme yapmadan** `{"status": "SKIPPED_NO_TRANSCRIPT", "video_id": video_id}` döndürür ve süreci temiz sonlandırır.
- Transkript varsa `raw_transcript.json` dosyasına kaydeder; `yt-dlp` + `ffmpeg` ile ses akışını `raw_audio.wav` (44.1 kHz, mono/stereo PCM) olarak indirir.

### 4.3. `src/segmenter.py` — Akıllı Cümle Birleştirme (Pacing Bütçesi)
- Kısa altyazı satırlarını anlamlı konuşma bloklarına dönüştürür:
  - Mevcut bloğun sonu `.`, `?`, `!` ile bitmiyorsa, sonraki satırla arasındaki boşluk `< 0.45 sn` ise ve toplam süre `10.0 sn` sınırını aşmıyorsa birleştirir.
- Her blok için kullanılabilir pencereyi hesaplar:
  - `available_window = next_segment["start_sec"] - current_segment["start_sec"]` (son blok için `duration_sec + 1.5`).
  - `max_word_budget = max(2, int(round(available_window * 2.4)))`
- Çıktıyı `merged_segments.json` olarak kaydeder.

### 4.4. `src/voice_sampler.py` — Otomatik Referans Ses Çıkarma (`reference_voice.wav`)
- Videonun ilk `10.0` saniyesini (olası giriş müziği/jenerik) atlar.
- `merged_segments.json` içindeki ardışık segmentlere bakarak duraksamaların en az olduğu, toplam **15–22 saniyelik** en yoğun konuşma penceresini otomatik seçer.
- `ffmpeg` ile bu pencereyi keser ve konuşma netleştirme filtresi (`highpass=f=85,lowpass=f=11000,loudnorm=I=-16:TP=-1.5:LRA=11`) uygulayarak `22050 Hz, 1 kanal (mono), 16-bit PCM` formatında `reference_voice.wav` olarak kaydeder.

### 4.5. `src/translator.py` — Yerel Çeviri ve Süre Bütçesi Kontrolü
- `facebook/nllb-200-distilled-600M` modelini CPU'da yükler.
- Her segmenti `tur_Latn` -> `eng_Latn` yönünde çevirir.
- Çeviri çıktısı `max_word_budget` değerini %20'den fazla aşıyorsa daha düşük `length_penalty` (ör. `0.7`) ile yeniden üretir ve gereksiz dolgu kelimelerini kırparak süre bütçesine yaklaştırır.
- `translated_segments.json` kaydedildikten sonra **model ve tokenizer bellekten tamamen silinir (`del model, tokenizer; gc.collect()`)**.

### 4.6. `src/synthesizer.py` — Yerel Ses Klonlama (XTTS-v2) & Pacing Kalibrasyonu
- `XTTS-v2` modelini CPU'da yükler (`torch.set_num_threads(4)`).
- **Kritik Hız Optimizasyonu:** `reference_voice.wav` üzerinden konuşmacı embedding'ini (`get_conditioning_latents`) **yalnızca 1 kez** hesaplar ve tüm segmentlerde bu önbelleği kullanır (CPU süresini ~%40 kısaltır).
- Her segment için `chunk_raw_{id:04d}.wav` üretir ve gerçek süresini (`actual_duration`) ölçer:
  - `actual_duration <= available_window`: Dosyayı doğrudan `chunk_{id:04d}.wav` olarak kopyalar.
  - `actual_duration > available_window`: `speed = min(actual_duration / available_window, 1.25)` hesaplar ve `ffmpeg -filter:a "atempo={speed:.4f}"` ile ses perdesini (pitch) bozmadan zaman penceresine sığdırır.
- Tüm segmentler tamamlanınca **XTTS-v2 modelini bellekten tamamen siler (`del tts; gc.collect()`)**.

### 4.7. `src/assembler.py` — Zaman Damgalı Final Montaj
- `raw_audio.wav` ile birebir aynı toplam süreye sahip sessiz bir temel ses izi oluşturur.
- Cümleleri uç uca eklemek yerine (kümülatif kaymayı önlemek için) her `chunk_{id:04d}.wav` dosyasını kendi `start_sec` milisaniye zaman damgasına (`adelay`) yerleştirir.
- Final çıktıyı `workspace/{video_id}/output_en.wav` ve `workspace/{video_id}/output_en.mp3` (192 kbps, 44.1 kHz) olarak dışa aktarır.

---

## 5. Klasör Yapısı

```text
yt-dub-local/
├── plan.md
├── requirements.txt
├── README.md
├── main.py                      # CLI: python main.py --url "https://www.youtube.com/watch?v=..."
├── src/
│   ├── __init__.py
│   ├── config.py                # Sabitler, CPU thread ayarları ve dosya yolları
│   ├── extractor.py             # Transkript kontrolü (yoksa skip) + yt-dlp ses indirme
│   ├── segmenter.py             # Altyazı satırlarını Pacing bloklarına birleştirme
│   ├── voice_sampler.py         # Videodan otomatik 15–22 sn referans ses çıkarma
│   ├── translator.py            # Yerel NLLB-200 çeviri + RAM temizliği
│   ├── synthesizer.py           # Yerel XTTS-v2 ses klonlama (cached latent) + atempo pacing
│   └── assembler.py             # Zaman damgalı final ses montajı (output_en.mp3)
└── workspace/                   # Video bazlı önbellek ve ara dosyalar (.gitignore)
    └── {video_id}/
        ├── raw_audio.wav
        ├── raw_transcript.json
        ├── merged_segments.json
        ├── reference_voice.wav
        ├── translated_segments.json
        ├── chunks/
        ├── output_en.wav
        └── output_en.mp3
```

---

## 6. Cursor Uygulama Adımları (Faz Bazlı Yol Haritası)

- [ ] **Faz 1: Proje İskeleti, Bağımlılıklar ve Sistem Kontrolü**
  - Klasör yapısını, `requirements.txt` (`youtube-transcript-api`, `yt-dlp`, `transformers`, `sentencepiece`, `coqui-tts`, `soundfile`, `numpy`, `rich`) ve kurulum talimatlarını içeren `README.md` dosyasını oluştur.
  - Başlangıçta sistemde `ffmpeg` kurulu olduğunu doğrulayan kontrol fonksiyonunu `src/config.py` içine ekle.
- [ ] **Faz 2: Transkript Kontrolü (Skip), Cümle Birleştirme ve Referans Ses**
  - `src/extractor.py` modülünü yaz; Türkçe transkript yoksa `SKIPPED_NO_TRANSCRIPT` ile temiz çıkış sağla.
  - `src/segmenter.py` ile cümle birleştirme ve `available_window` hesabını yap.
  - `src/voice_sampler.py` ile videodan otomatik `reference_voice.wav` çıkar.
- [ ] **Faz 3: Bellek Temizlemeli Yerel Çeviri Modülü**
  - `src/translator.py` içinde `facebook/nllb-200-distilled-600M` modelini çalıştır, süre bütçesi kontrolünü ekle ve çıkışta `gc.collect()` ile belleği temizle.
- [ ] **Faz 4: Cached Latent Destekli Yerel Ses Klonlama ve Pacing Montajı**
  - `src/synthesizer.py` içinde `XTTS-v2` ile cached speaker latent kullanarak segment seslerini üret ve `ffmpeg atempo` ile süre kalibrasyonu yap.
  - `src/assembler.py` ile zaman damgalı `output_en.mp3` ve `output_en.wav` dosyalarını oluştur.
- [ ] **Faz 5: Resume Destekli CLI ve Tek Video Testi**
  - `main.py` içinde adım bazlı önbellek/devam etme (örneğin `translated_segments.json` zaten varsa tekrar çeviri yapmadan doğrudan TTS adımına geçme) ve `rich` ile adım/süre/RAM loglaması ekle.

---

## 7. Kabul Kriterleri (Definition of Done)
1. **Sıfır API Maliyeti:** Hiçbir API anahtarı veya ücretli servis olmadan tek komutla çalışabilmeli:
   ```bash
   python main.py --url "https://www.youtube.com/watch?v=ORNEK_VIDEO_ID"
   ```
2. **Transkript Yoksa Atla:** Türkçe transkripti olmayan bir video verildiğinde indirme veya model yükleme yapmadan `SKIPPED_NO_TRANSCRIPT` loguyla 2–3 saniyede sonlanmalı.
3. **RAM Güvenliği:** 4 Core / 8 GB RAM VPS üzerinde tepe bellek kullanımı **6 GB altında** kalmalı (`OOM` yaşanmamalı).
4. **Pacing & Ses Tutarlılığı:** Üretilen `output_en.mp3` dosyası videodaki konuşmacının ses rengine sadık kalmalı ve her cümle orijinal videodaki başlangıç/bitiş zaman penceresiyle uyumlu akmalı.