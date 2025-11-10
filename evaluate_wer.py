import argparse
import torch
import soundfile as sf
import torchaudio
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from jiwer import wer, cer
from docx import Document
import re
import os


def load_reference_text(file_path: str) -> str:
    """Загружает текст из .txt или .docx."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Файл не найден: {file_path}")

    if file_path.lower().endswith('.docx'):
        doc = Document(file_path)
        paragraphs = [para.text for para in doc.paragraphs]
        return "\n".join(paragraphs).strip()
    else:
        # Пробуем UTF-8, затем windows-1251
        for encoding in ["utf-8", "windows-1251"]:
            try:
                with open(file_path, "r", encoding=encoding) as f:
                    return f.read().strip()
            except UnicodeDecodeError:
                continue
        raise ValueError(f"Не удалось прочитать файл {file_path} ни в одной из кодировок")


def transcribe_full_audio(audio_path: str, processor, model, device) -> str:
    """Транскрибирует ВЕСЬ аудиофайл с чанками и перекрытием."""
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Аудиофайл не найден: {audio_path}")

    print(f"Загрузка аудио: {audio_path}")
    audio_np, orig_sr = sf.read(audio_path, dtype='float32')

    if audio_np.ndim == 2:
        audio_np = audio_np.mean(axis=1)  # → моно

    audio = torch.from_numpy(audio_np).unsqueeze(0)

    if orig_sr != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=orig_sr, new_freq=16000)
        audio = resampler(audio)

    max_val = torch.max(torch.abs(audio))
    if max_val > 0:
        audio = audio / max_val

    audio_np = audio.squeeze().numpy()
    sr = 16000
    chunk_len = int(18 * sr)
    overlap_len = int(1.5 * sr)
    transcriptions = []
    start = 0
    total_samples = len(audio_np)

    print(f"Аудио загружено: {total_samples / sr / 60:.1f} минут")

    while start < total_samples:
        end = min(start + chunk_len, total_samples)
        chunk = audio_np[start:end]

        inputs = processor(chunk, sampling_rate=sr, return_tensors="pt")
        input_values = inputs.input_values.to(device)

        with torch.no_grad():
            logits = model(input_values).logits

        pred_ids = torch.argmax(logits, dim=-1)
        text = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
        transcriptions.append(text.strip())

        if end == total_samples:
            break
        start = end - overlap_len

    full_text = " ".join(transcriptions).strip()
    print(f"Транскрибация завершена. Длина: {len(full_text)} символов")
    return full_text


def normalize_text_for_wer(text: str) -> str:
    """
    Нормализация для WER на русском:
    - Приведение к нижнему регистру
    - Сохранение букв, цифр, дефисов и апострофов (для англ. сокращений)
    - Замена прочих символов на пробелы
    - Удаление лишних пробелов
    """
    if not text:
        return ""
    # Оставляем только "словоподобные" символы
    text = re.sub(r"[^а-яА-ЯёЁa-zA-Z0-9\-']", " ", text)
    # Удаляем начальные/конечные дефисы и апострофы в токенах и нормализуем пробелы
    tokens = []
    for token in text.lower().split():
        cleaned = token.strip("-'")
        if cleaned:
            tokens.append(cleaned)
    return " ".join(tokens)


def compute_metrics(reference: str, hypothesis: str):
    """Вычисляет WER и CER с защитой от пустых текстов."""
    # Нормализуем для WER (сохраняем структуру слов)
    ref_wer = normalize_text_for_wer(reference)
    hyp_wer = normalize_text_for_wer(hypothesis)

    # Для CER используем более агрессивную очистку (только буквы и цифры)
    def clean_for_cer(text):
        return re.sub(r"[^а-яА-ЯёЁa-zA-Z0-9]", "", text.lower())

    ref_cer = clean_for_cer(reference)
    hyp_cer = clean_for_cer(hypothesis)

    # Проверки
    if not ref_wer:
        raise ValueError("Эталонный текст пуст после нормализации для WER!")
    if not ref_cer:
        print("⚠️  Эталон пуст для CER — будет использован WER-only.")

    # WER
    try:
        wer_score = wer(ref_wer, hyp_wer)
    except Exception as e:
        print(f"❌ Ошибка при вычислении WER: {e}")
        print(f"Эталон (WER): '{ref_wer[:100]}...'")
        print(f"Гипотеза (WER): '{hyp_wer[:100]}...'")
        wer_score = float('inf')

    # CER
    cer_score = None
    if ref_cer:
        try:
            cer_score = cer(ref_cer, hyp_cer)
        except Exception as e:
            print(f"❌ Ошибка при вычислении CER: {e}")
            cer_score = None

    return wer_score, cer_score, ref_wer, hyp_wer, ref_cer, hyp_cer


def main():
    parser = argparse.ArgumentParser(
        description="Корректная оценка WER/CER для русской транскрибации"
    )
    parser.add_argument("--audio", required=True, help="Путь к аудиофайлу (.wav, .mp3 и др.)")
    parser.add_argument("--reference", required=True, help="Путь к эталону (.txt или .docx)")
    parser.add_argument(
        "--model",
        default="jonatasgrosman/wav2vec2-large-xlsr-53-russian",
        help="Модель с Hugging Face"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Сохранить нормализованные тексты для отладки"
    )
    args = parser.parse_args()

    # Загрузка модели
    print("Загрузка модели...")
    processor = Wav2Vec2Processor.from_pretrained(args.model)
    model = Wav2Vec2ForCTC.from_pretrained(args.model)
    device = torch.device("cpu")
    model.to(device)
    print("Модель готова.")

    # Загрузка эталона
    print("Загрузка эталонного текста...")
    reference = load_reference_text(args.reference)
    print(f"Эталон загружен ({len(reference)} символов)")

    # Транскрибация
    hypothesis = transcribe_full_audio(args.audio, processor, model, device)

    # Вычисление метрик
    wer_score, cer_score, ref_wer, hyp_wer, ref_cer, hyp_cer = compute_metrics(reference, hypothesis)

    if args.debug:
        with open("debug_ref_wer.txt", "w", encoding="utf-8") as f:
            f.write(ref_wer)
        with open("debug_hyp_wer.txt", "w", encoding="utf-8") as f:
            f.write(hyp_wer)
        if ref_cer:
            with open("debug_ref_cer.txt", "w", encoding="utf-8") as f:
                f.write(ref_cer)
            with open("debug_hyp_cer.txt", "w", encoding="utf-8") as f:
                f.write(hyp_cer)
        print("✅ Отладочные файлы сохранены.")

    # Проверка на валидность WER
    if not (0.0 <= wer_score <= 1.0):
        print(f"⚠️  Подозрительное значение WER: {wer_score}. Ограничиваем до [0, 1].")
        wer_score = min(max(wer_score, 0.0), 1.0)

    # Вывод
    print("\n" + "=" * 70)
    print(f"WER (Word Error Rate): {wer_score:.4f} → {wer_score * 100:.2f}%")
    if cer_score is not None:
        print(f"CER (Character Error Rate): {cer_score:.4f} → {cer_score * 100:.2f}%")
    print("=" * 70)

    # Интерпретация
    if wer_score <= 0.10:
        print("✅ Отлично! (WER ≤ 10%)")
    elif wer_score <= 0.20:
        print("👍 Хорошо (10% < WER ≤ 20%)")
    elif wer_score <= 0.30:
        print("⚠️ Удовлетворительно (20% < WER ≤ 30%)")
    else:
        print("❌ Низкая точность (WER > 30%)")

    # Предупреждение о сильном расхождении длин
    if abs(len(ref_wer) - len(hyp_wer)) > 0.7 * max(len(ref_wer), len(hyp_wer)):
        print("❗ Внимание: длина эталона и гипотезы сильно различается!")


if __name__ == "__main__":
    main()