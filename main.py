import asyncio
import uuid
import os
import zipfile
import json
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import torchaudio
import torch
import io
import numpy as np
from sentence_transformers import SentenceTransformer
import soundfile as sf
import librosa  # Убедитесь, что установлен
from docx import Document
from docx.shared import Inches, Pt
from io import BytesIO
from fastapi.middleware.cors import CORSMiddleware
import urllib.parse
import httpx
from urllib.parse import urljoin
from pathlib import Path
import xml.etree.ElementTree as ET
import re

app = FastAPI(title="ASR Russian Lecture Processor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Загрузка модели...")
processor = Wav2Vec2Processor.from_pretrained("jonatasgrosman/wav2vec2-large-xlsr-53-russian")
model = Wav2Vec2ForCTC.from_pretrained("jonatasgrosman/wav2vec2-large-xlsr-53-russian")
device = torch.device("cpu")
model.to(device)
print("Модель загружена.")

# Хранилище задач
tasks = {}
executor = ThreadPoolExecutor(max_workers=2)


class LectureProcessor:
    def __init__(self, zip_path: str, extract_to: str):
        self.zip_path = zip_path
        self.extract_to = extract_to
        self.audio_path = None
        self.slides_data = []
        self.presentation_texts = {}

    def extract_lecture(self):
        """Извлечение лекции из ZIP архива"""
        with zipfile.ZipFile(self.zip_path, 'r') as zip_ref:
            zip_ref.extractall(self.extract_to)

    def find_audio_file(self):
        """Поиск аудио/видео файла в распакованной директории рекурсивно"""
        # Поддерживаемые аудио/видео форматы
        audio_extensions = {'.wav', '.webm', '.wemn', '.mp3', '.flac', '.m4a'}

        # Рекурсивный обход всех файлов в директории
        for root, dirs, files in os.walk(self.extract_to):
            for file in files:
                if any(file.lower().endswith(ext) for ext in audio_extensions):
                    self.audio_path = os.path.join(root, file)
                    print(f"Найден аудио файл: {self.audio_path}")  # Для отладки
                    return self.audio_path
        return None  # Если файл не найден

    def parse_presentation_folders(self):
        """
        Парсинг папок и сбор информации о слайдах.
        Ищет все файлы slide-*.png рекурсивно ВО ВСЕЙ распакованной директории.
        Пытается найти соответствующий .txt файл рядом.
        Фильтрует пустые слайды.
        """
        # --- ОТЛАДКА: Показываем структуру распакованной директории ---
        print("--- Структура распакованной директории ---")
        for root, dirs, files in os.walk(self.extract_to):
            level = root.replace(self.extract_to, '').count(os.sep)
            indent = ' ' * 2 * level
            print(f"{indent}{os.path.basename(root)}/")
            subindent = ' ' * 2 * (level + 1)
            for file in files:
                print(f"{subindent}{file}")
        print("--- Конец структуры ---")
        # ---

        slides_data = []

        # Рекурсивный поиск PNG файлов слайдов ВО ВСЕЙ директории
        for root, dirs, files in os.walk(self.extract_to):
            slide_files = [f for f in files if f.startswith('slide-') and f.endswith('.png')]
            if slide_files:
                print(f"Найдены PNG слайды в: {root}") # Отладка
                for slide_file in slide_files:
                    slide_path = os.path.join(root, slide_file)
                    # Извлекаем номер слайда из имени файла
                    match = re.search(r'slide-(\d+)\.png', slide_file)
                    if match:
                        slide_num = int(match.group(1))

                        # Пытаемся найти соответствующий .txt файл
                        slide_txt_file = f"slide-{slide_num}.txt"
                        slide_txt_path = None

                        # 1. Ищем в той же папке, что и PNG
                        txt_path_in_same_dir = os.path.join(root, slide_txt_file)
                        if os.path.exists(txt_path_in_same_dir):
                            slide_txt_path = txt_path_in_same_dir
                            print(f"Найден текст для слайда {slide_num} в той же папке: {txt_path_in_same_dir}") # Отладка
                        else:
                            # 2. Ищем в подпапке textfiles рядом с PNG
                            textfiles_dir = os.path.join(root, 'textfiles')
                            if os.path.exists(textfiles_dir):
                                txt_path_in_textfiles = os.path.join(textfiles_dir, slide_txt_file)
                                if os.path.exists(txt_path_in_textfiles):
                                    slide_txt_path = txt_path_in_textfiles
                                    print(f"Найден текст для слайда {slide_num} в textfiles: {txt_path_in_textfiles}") # Отладка
                            # 3. Ищем в корне распакованной директории (редко, но на всякий случай)
                            else:
                                txt_path_in_root = os.path.join(self.extract_to, slide_txt_file)
                                if os.path.exists(txt_path_in_root):
                                    slide_txt_path = txt_path_in_root
                                    print(f"Найден текст для слайда {slide_num} в корне: {txt_path_in_root}") # Отладка

                        # Читаем текст слайда, если файл найден
                        slide_text = ""
                        if slide_txt_path:
                            try:
                                with open(slide_txt_path, 'r', encoding='utf-8') as f:
                                    slide_text = f.read()
                            except Exception as e:
                                print(f"Ошибка чтения текста слайда {slide_txt_path}: {e}")

                        # --- ФИЛЬТРАЦИЯ ПУСТЫХ СЛАЙДОВ ---
                        # Проверяем изображение на пустоту
                        if self._is_slide_empty_advanced(slide_path):
                            print(f"Пропущен пустой слайд {slide_num}: {slide_path}") # Отладка
                            continue # Пропускаем добавление этого слайда

                        # --- КОНЕЦ ФИЛЬТРАЦИИ ---

                        slides_data.append({
                            'number': slide_num,
                            'path': slide_path,
                            'text_path': slide_txt_path, # Может быть None
                            'text': slide_text
                        })
                        print(f"Добавлен слайд {slide_num}: {slide_path}, текст: '{slide_text[:50]}...'") # Отладка

        # Сортируем по номеру слайда
        slides_data.sort(key=lambda x: x['number'])
        self.slides_data = slides_data
        print(f"Итого найдено слайдов с изображениями: {len(slides_data)}") # Для отладки
        if slides_data: # Проверяем, что список не пустой
            print(f"Примеры: {slides_data[0]['number']} - {slides_data[0]['path']}, текст: '{slides_data[0]['text'][:50]}...'") # Для отладки
        return slides_data

    def _load_slide_texts(self):
        """Загрузка текстовых описаний слайдов из presentation_text.json"""
        text_file = os.path.join(self.extract_to, "presentation_text.json")
        if os.path.exists(text_file):
            try:
                with open(text_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # Парсим структуру JSON для извлечения текста слайдов
                    if isinstance(data, dict):
                        for slide_num, content in data.items():
                            try:
                                slide_num_int = int(slide_num)
                                if isinstance(content, dict) and 'text' in content:
                                    self.presentation_texts[slide_num_int] = content['text']
                                elif isinstance(content, str):
                                    self.presentation_texts[slide_num_int] = content
                            except ValueError:
                                continue
            except Exception as e:
                print(f"Ошибка загрузки текстов слайдов из JSON: {e}")

    def _is_slide_empty_basic(self, slide_path: str) -> bool:
        """Базовая проверка на пустой слайд (по размеру файла)"""
        try:
            file_size = os.path.getsize(slide_path)
            # Если файл очень маленький, вероятно это пустой слайд
            return file_size < 5000  # 5KB threshold
        except Exception as e:
            print(f"Ошибка проверки слайда {slide_path}: {e}")
            return False

    def _is_slide_empty_advanced(self, slide_path: str) -> bool:
        """Продвинутая проверка на пустой слайд с использованием PIL"""
        try:
            from PIL import Image
            import numpy as np

            with Image.open(slide_path) as img:
                # Конвертируем в RGB если нужно
                if img.mode != 'RGB':
                    img = img.convert('RGB')

                # Конвертируем в numpy array
                img_array = np.array(img) # img_array.shape будет (height, width, channels)

                # Проверяем процент "белых" пикселей
                white_threshold = 240
                white_pixels = np.sum(np.all(img_array > white_threshold, axis=2))
                total_pixels = img_array.shape[0] * img_array.shape[1] # height * width
                white_ratio = white_pixels / total_pixels

                # Если более 95% пикселей белые, считаем слайд пустым
                return white_ratio > 0.95
        except ImportError:
            # Если PIL не установлен, используем базовую проверку
            return self._is_slide_empty_basic(slide_path)
        except Exception as e:
            print(f"Ошибка проверки слайда {slide_path}: {e}")
            # В случае ошибки, считаем слайд НЕ пустым, чтобы не потерять его
            return False

    def get_audio_bytes(self) -> bytes:
        """Чтение аудио файла в bytes, конвертируя в .wav если нужно"""
        if self.audio_path and os.path.exists(self.audio_path):
            ext = os.path.splitext(self.audio_path)[1].lower()
            # Проверяем, является ли файл аудио/видео форматом, требующим конвертации
            if ext in ['.webm', '.wemn', '.mp3', '.flac', '.m4a']:
                # Загружаем аудио через librosa и сохраняем в буфер как WAV
                y, sr = librosa.load(self.audio_path, sr=16000, mono=True)
                buffer = io.BytesIO()
                sf.write(buffer, y, sr, format='WAV')
                buffer.seek(0)
                return buffer.getvalue()
            elif ext == '.wav':
                # Для .wav читаем напрямую
                with open(self.audio_path, 'rb') as f:
                    return f.read()
            else:
                # Неожиданное расширение
                print(f"Предупреждение: Найден файл с неожиданным расширением {ext}, пытаемся обработать как .wav")
                with open(self.audio_path, 'rb') as f:
                    return f.read()
        return None


def transcribe_audio_background(task_id: str, audio_bytes: bytes) -> str:
    try:
        # Теперь всегда читаем как WAV
        audio_np, orig_sr = sf.read(io.BytesIO(audio_bytes), dtype='float32')
        if audio_np.ndim == 2:
            audio_np = audio_np.mean(axis=1)

        audio = torch.from_numpy(audio_np).unsqueeze(0)

        # orig_sr всегда будет 16000 из-за librosa
        # Но оставим проверку на всякий случай, если формат другой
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
        total_samples = len(audio_np)

        if total_samples == 0:
            return ""

        transcriptions = []
        start = 0
        chunk_index = 0
        total_chunks = (total_samples + chunk_len - 1) // (chunk_len - overlap_len)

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

            chunk_index += 1
            # --- ИСПРАВЛЕНО ---
            # Обновляем прогресс в глобальном словаре tasks
            if task_id in tasks:
                tasks[task_id]["progress"] = f"Транскрибация: {chunk_index}/{total_chunks}"
            # ---

            if end == total_samples:
                break
            start = end - overlap_len

        return " ".join(transcriptions).strip()

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise e

@app.post("/process-lecture/start")
async def process_lecture(file: UploadFile = File(...)):
    if not file.filename.lower().endswith('.zip'):
        raise HTTPException(status_code=400, detail="Только .zip архивы с лекциями")

    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Пустой файл")

    original_filename = file.filename
    task_id = str(uuid.uuid4())

    # Сохраняем временный ZIP файл
    temp_dir = f"temp_{task_id}"
    os.makedirs(temp_dir, exist_ok=True)
    zip_path = os.path.join(temp_dir, "lecture.zip")

    with open(zip_path, 'wb') as f:
        f.write(contents)

    tasks[task_id] = {
        "status": "processing",
        "progress": "Извлечение лекции...",
        "result": None,
        "error": None,
        "original_filename": original_filename,
        "slides_count": 0,
        "temp_dir": temp_dir
    }

    def run_task():
        try:
            # Обработка лекции
            processor = LectureProcessor(zip_path, temp_dir)
            processor.extract_lecture()

            tasks[task_id]["progress"] = "Поиск аудио файла..."
            audio_path = processor.find_audio_file()
            if not audio_path:
                raise Exception("Аудио файл не найден в папке video или в других подпапках")

            tasks[task_id]["progress"] = "Анализ слайдов..."
            slides_data = processor.parse_presentation_folders()
            tasks[task_id]["slides_count"] = len(slides_data)
            tasks[task_id]["slides_data"] = slides_data

            tasks[task_id]["progress"] = "Транскрибация аудио..."
            audio_bytes = processor.get_audio_bytes()
            if not audio_bytes:
                raise Exception("Не удалось прочитать аудио файл")

            transcription = transcribe_audio_background(task_id, audio_bytes)

            # Сохраняем результаты
            result = {
                "transcription": transcription,
                "slides_count": len(slides_data),
                "slides": slides_data
            }

            tasks[task_id].update({
                "status": "completed",
                "result": result,
                "progress": "Завершено"
            })

        except Exception as e:
            tasks[task_id].update({
                "status": "error",
                "error": str(e),
                "progress": "Ошибка"
            })
            # Очистка временных файлов при ошибке
            import shutil
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)

    executor.submit(run_task)
    return JSONResponse({"task_id": task_id})


@app.get("/process-lecture/status/{task_id}")
async def get_lecture_status(task_id: str):
    task = tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Задача не найдена")

    # Возвращаем только необходимую информацию
    response = {
        "status": task["status"],
        "progress": task["progress"],
        "slides_count": task.get("slides_count", 0),
        "error": task.get("error")
    }

    if task["status"] == "completed":
        response["transcription_length"] = len(task["result"]["transcription"])

    return JSONResponse(response)


def make_content_disposition_header(original_filename: str, extension: str) -> str:
    import urllib.parse
    import os

    base = os.path.splitext(original_filename)[0]
    if not base or not base.strip():
        base = "lecture_transcription"

    fallback_name = ""
    for c in base:
        if 32 <= ord(c) <= 126 and c not in '"\\/:*?<>|':
            fallback_name += c
        else:
            fallback_name += "_"
    fallback_name = fallback_name.strip(" .")
    if not fallback_name:
        fallback_name = "lecture_transcription"

    if len(fallback_name) > 50:
        fallback_name = fallback_name[:50].rstrip(" .")
    fallback_filename = f"{fallback_name}.{extension}"

    utf8_filename = f"{base}.{extension}"
    safe_utf8 = "".join(c if c.isalnum() or c in "._- " else "_" for c in utf8_filename)
    encoded_utf8 = urllib.parse.quote(safe_utf8, safe="")

    header = f'attachment; filename="{fallback_filename}"; filename*=UTF-8\'\'{encoded_utf8}'

    try:
        header.encode('latin-1')
    except UnicodeEncodeError:
        return f'attachment; filename="{fallback_filename}"'

    return header


def find_best_match_position(transcription_text: str, slide_text: str) -> int:
    """
    Находит наилучшее место для вставки слайда в транскрибацию.
    """
    if not slide_text.strip() or not transcription_text.strip():
        return -1

    # Приводим к нижнему регистру и извлекаем ключевые слова
    slide_words = set(re.findall(r'\w+', slide_text.lower()))
    trans_lower = transcription_text.lower()

    # Ищем наиболее релевантный участок текста
    best_position = -1
    best_score = 0

    # Разбиваем транскрипцию на предложения для анализа
    sentences = re.split(r'(?<=[.!?])\s+', transcription_text)

    for i, sentence in enumerate(sentences):
        sentence_lower = sentence.lower()
        sentence_words = set(re.findall(r'\w+', sentence_lower))

        # Вычисляем меру схожести
        common_words = slide_words & sentence_words
        score = len(common_words)

        if score > best_score:
            best_score = score
            # Позиция конца этого предложения
            sentence_start = trans_lower.find(sentence_lower)
            if sentence_start != -1:
                best_position = sentence_start + len(sentence)

    # Если нашли хорошее соответствие (минимум 3 общих слова)
    if best_score >= 3:
        return best_position

    return -1

@app.get("/process-lecture/download/structured-docx/{task_id}")
async def download_structured_docx(task_id: str):
    task = tasks.get(task_id)
    if not task or task["status"] != "completed":
        raise HTTPException(status_code=404, detail="Результат ещё не готов")

    content_disposition = make_content_disposition_header(task["original_filename"], "docx")

    doc = Document()
    result = task["result"]

    # Заголовок документа
    title = doc.add_heading(f"Конспект лекции: {task['original_filename']}", 0)

    # Транскрибация
    doc.add_heading("Транскрибация лекции", level=1)

    # Используем ОРИГИНАЛЬНУЮ транскрибацию для сопоставления
    full_transcription = result["transcription"]
    slides_data = result["slides"]

    if not slides_data:
        doc.add_paragraph(full_transcription)
        buffer = BytesIO()
        doc.save(buffer)
        buffer.seek(0)
        temp_dir = task.get("temp_dir")
        if temp_dir and os.path.exists(temp_dir):
            import shutil
            shutil.rmtree(temp_dir)
        return StreamingResponse(
            buffer,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": content_disposition}
        )

    # --- СЕМАНТИЧЕСКОЕ СОПОСТАВЛЕНИЕ НА ОСНОВЕ ОРИГИНАЛЬНОЙ ТРАНСКРИПЦИИ ---
    model_name = "paraphrase-multilingual-MiniLM-L12-v2"
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
        embedding_model = SentenceTransformer(model_name)
    except ImportError:
        print("sentence-transformers не установлен, используем старый метод.")
        # Возвращаем простой текст без слайдов или сообщение об ошибке
        doc.add_paragraph("Ошибка: Требуется установка sentence-transformers для вставки слайдов.")
        doc.add_paragraph(full_transcription)
        buffer = BytesIO()
        doc.save(buffer)
        buffer.seek(0)
        temp_dir = task.get("temp_dir")
        if temp_dir and os.path.exists(temp_dir):
            import shutil
            shutil.rmtree(temp_dir)
        return StreamingResponse(
            buffer,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": content_disposition}
        )
    except Exception as e:
        print(f"Ошибка загрузки модели {model_name}: {e}")
        raise HTTPException(status_code=500, detail=f"Ошибка загрузки модели для сопоставления: {e}")

    # Разбиваем ОРИГИНАЛЬНУЮ транскрипцию на предложения
    raw_parts = re.split(r'\n\s*\n|(?<=[.!?])\s+', full_transcription)
    sentences = [s.strip() for s in raw_parts if s.strip()]
    if not sentences:
        doc.add_paragraph(full_transcription)
        for slide_info in slides_data:
            slide_path = slide_info['path']
            slide_num = slide_info['number']
            doc.add_paragraph("―" * 50).alignment = 1
            doc.add_heading(f"Слайд {slide_num}", level=2)
            if os.path.exists(slide_path):
                try:
                    p_img = doc.add_paragraph()
                    p_img.alignment = 1
                    run = p_img.add_run()
                    run.add_picture(slide_path, width=Inches(5.5))
                except Exception as e:
                    print(f"Ошибка вставки изображения {slide_path}: {e}")
                    doc.add_paragraph(f"[Изображение слайда недоступно: {slide_path}]").italic = True
            else:
                doc.add_paragraph(f"[Изображение слайда не найдено: {slide_path}]").italic = True
            doc.add_paragraph("―" * 50).alignment = 1
        buffer = BytesIO()
        doc.save(buffer)
        buffer.seek(0)
        temp_dir = task.get("temp_dir")
        if temp_dir and os.path.exists(temp_dir):
            import shutil
            shutil.rmtree(temp_dir)
        return StreamingResponse(
            buffer,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": content_disposition}
        )

    print("Вычисление эмбеддингов для транскрибации...") # Отладка
    sentence_embeddings = embedding_model.encode(sentences, show_progress_bar=True)

    structured_elements = []
    current_search_start_idx = 0
    used_slides = set()

    for slide_info in sorted(slides_data, key=lambda x: x['number']):
        slide_text = slide_info['text']
        slide_num = slide_info['number']
        slide_path = slide_info['path']

        if not slide_text.strip():
            continue

        best_sentence_idx = -1
        best_similarity_score = -2.0

        slide_embedding = embedding_model.encode([slide_text])[0]

        search_start_idx = current_search_start_idx
        print(f"Поиск для слайда {slide_num}...") # Отладка
        for i in range(search_start_idx, len(sentences)):
            sentence_embedding = sentence_embeddings[i]
            similarity = np.dot(slide_embedding, sentence_embedding) / (np.linalg.norm(slide_embedding) * np.linalg.norm(sentence_embedding))

            if similarity > best_similarity_score:
                best_similarity_score = similarity
                best_sentence_idx = i

        threshold = 0.4 # Порог можно настроить

        if best_similarity_score >= threshold and best_sentence_idx != -1:
            print(f"Слайд {slide_num} назначен после предложения (индекс {best_sentence_idx}, сходство: {best_similarity_score:.3f})")
            # --- ВАЖНО: Добавляем ОРИГИНАЛЬНЫЕ предложения ---
            for idx in range(current_search_start_idx, best_sentence_idx + 1):
                original_sentence = sentences[idx]
                structured_elements.append({
                    'type': 'text',
                    'content': original_sentence # Используем оригинальный текст
                })

            current_search_start_idx = best_sentence_idx + 1

            # --- ВСТАВЛЯЕМ ТОЛЬКО СЛАЙД (изображение) ---
            structured_elements.append({
                'type': 'slide', # Новый тип элемента
                'slide_path': slide_path, # Путь к изображению
                'slide_info': slide_info # Инфа о слайде (номер, текст и т.д.)
            })
            used_slides.add(slide_path)
        else:
            print(f"Слайд {slide_num} (путь: {slide_path}) не нашел подходящего места (лучшее сходство: {best_similarity_score:.3f}), будет добавлен в конец") # Отладка

    # Добавляем оставшиеся оригинальные предложения
    for idx in range(current_search_start_idx, len(sentences)):
        structured_elements.append({
            'type': 'text',
            'content': sentences[idx] # Используем оригинальный текст
        })

    # Добавляем несопоставленные слайды в конец
    for slide_info in slides_data:
        if slide_info['path'] not in used_slides:
            print(f"Слайд {slide_info['number']} (путь: {slide_info['path']}) не был сопоставлен, добавлен в конец") # Отладка
            structured_elements.append({
                'type': 'slide', # Новый тип элемента
                'slide_path': slide_info['path'], # Путь к изображению
                'slide_info': slide_info # Инфа о слайде
            })

    # Заполняем документ
    for elem in structured_elements:
        if elem['type'] == 'text':
            p = doc.add_paragraph(elem['content'])
        elif elem['type'] == 'slide': # Обрабатываем новый тип
            slide_path = elem['slide_path']
            slide_info = elem['slide_info']
            slide_num = slide_info['number']

            # Добавляем разделитель перед слайдом
            doc.add_paragraph("―" * 50).alignment = 1
            # Добавляем заголовок слайда
            doc.add_heading(f"Слайд {slide_num}", level=2)

            # Вставляем изображение слайда
            if os.path.exists(slide_path):
                try:
                    p_img = doc.add_paragraph()
                    p_img.alignment = 1  # Центрирование изображения
                    run = p_img.add_run()
                    run.add_picture(slide_path, width=Inches(5.5))  # Немного уменьшенная ширина
                except Exception as e:
                    print(f"Ошибка вставки изображения {slide_path}: {e}")
                    p_error = doc.add_paragraph()
                    p_error.add_run(f"[Изображение слайда недоступно: {slide_path}]").italic = True
            else:
                p_missing = doc.add_paragraph()
                p_missing.add_run(f"[Изображение слайда не найдено: {slide_path}]").italic = True

            # Добавляем разделитель после слайда
            doc.add_paragraph("―" * 50).alignment = 1

    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)

    temp_dir = task.get("temp_dir")
    if temp_dir and os.path.exists(temp_dir):
        import shutil
        shutil.rmtree(temp_dir)

    return StreamingResponse(
        buffer,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": content_disposition}
    )

@app.get("/process-lecture/raw/{task_id}")
async def get_raw_lecture_data(task_id: str):
    task = tasks.get(task_id)
    if not task or task["status"] != "completed":
        raise HTTPException(status_code=404, detail="Результат ещё не готов")

    return JSONResponse(task["result"])

@app.post("/process-lecture/structure-text")
async def structure_lecture_text(request: dict):
    """
    Первый шаг постобработки: восстановление структуры текста.
    """
    task_id = request.get("task_id")
    if task_id:
        task = tasks.get(task_id)
        if not task or task["status"] != "completed":
            raise HTTPException(status_code=404, detail="Задача не найдена или не завершена")
        raw_text = task["result"]["transcription"]
    else:
        raw_text = request.get("text", "").strip()

    if not raw_text:
        raise HTTPException(status_code=400, detail="Пустой текст")

    ollama_url = "http://localhost:11434/api/generate"
    # Промпт для восстановления структуры
    structuring_prompt = f"""
        Ниже приведён сплошной текст, полученный в результате автоматической транскрибации лекции. Он содержит много ошибок, пропущенных знаков препинания и слов.
        Твоя задача — **восстановить минимальную структуру** этого текста:
        1.  **Добавь пропущенные знаки препинания** (в первую очередь, точки в конце предложений, запятые для отделения вводных слов, союзов, перечислений).
        2.  **Исправь очевидные опечатки**, если они мешают пониманию. Не переформулируй и не обобщай.
        3.  **Не добавляй никаких пояснений, комментариев или заголовков.**
        4.  **Верни ТОЛЬКО исправленный и структурированный русский текст.**
        Текст для обработки:
        {raw_text}
    """

    payload_structuring = {
        "model": "qwen2:7b", # Попробуйте более легкую модель, например, qwen2:0.5b или qwen2:1.5b
        "prompt": structuring_prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_ctx": 4096 # Уменьшите num_ctx, если raw_text очень длинный
        }
    }

    structured_text = raw_text
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(ollama_url, json=payload_structuring)
            if response.status_code != 200:
                print(f"Ollama error при структуризации: {response.text}")
                # Если ошибка, используем оригинальный текст
            else:
                result = response.json()
                temp_structured = result.get("response", "").strip()
                if temp_structured:
                    structured_text = temp_structured
                    print("Текст успешно структурирован через Ollama.")
                else:
                    print("Ollama вернул пустой ответ при структуризации.")
    except Exception as e:
        print(f"Ошибка при вызове Ollama для структуризации: {str(e)}")
        # В случае ошибки Python, используем оригинальный текст

    # Сохраняем промежуточный результат в задаче (или используйте временное хранилище)
    if task_id and task:
        task["result"]["structured_transcription"] = structured_text

    return JSONResponse({"structured_text": structured_text})


@app.post("/process-lecture/refine-text")
async def refine_lecture_text(request: dict):
    """
    Второй шаг постобработки: уточнение стиля и финальная правка частей текста.
    """
    task_id = request.get("task_id")
    if task_id:
        task = tasks.get(task_id)
        if not task or task["status"] != "completed":
            raise HTTPException(status_code=404, detail="Задача не найдена или не завершена")
        # Берем структурированный текст из результата предыдущего шага
        structured_text = task["result"].get("structured_transcription")
        if not structured_text:
             # Если structured_transcription не найден, попробуем взять исходный
             # или вернуть ошибку, если его нет
             raw_text = task["result"].get("transcription", "")
             if not raw_text:
                  raise HTTPException(status_code=400, detail="Нет исходного текста для обработки")
             structured_text = raw_text
             print("Предупреждение: structured_transcription не найден, используется исходная транскрипция.")
    else:
        # Если task_id нет, ожидаем, что придет structured_text напрямую
        structured_text = request.get("structured_text", "").strip()
        if not structured_text:
             raise HTTPException(status_code=400, detail="Пустой структурированный текст")

    if not structured_text:
        raise HTTPException(status_code=400, detail="Пустой структурированный текст")

    # --- РАЗДЕЛЕНИЕ СТРУКТУРИРОВАННОГО ТЕКСТА НА ЧАСТИ ---
    import re

    # Разбиваем по точкам
    raw_parts = re.split(r'(?<=[.!?])\s+', structured_text)
    raw_parts = [part.strip() for part in raw_parts if part.strip()]
    print(f"Структурированный текст разбит на {len(raw_parts)} частей для финальной обработки.") # Отладка

    # --- ФИНАЛЬНАЯ ПОСТОБРАБОТКА ЧАСТЕЙ ---
    processed_parts = []
    base_prompt = """
        Ты — редактор академических текстов. Твоя задача — обработать текст строго по правилам ниже.
        **СТРОГИЕ ЗАПРЕТЫ:**
        - ЗАПРЕЩЕНО добавлять любые пояснения, комментарии, метатекст, заголовки, списки или вводные фразы.
        - ЗАПРЕЩЕНО писать что-либо кроме итогового исправленного текста.
        **ИНСТРУКЦИЯ:**
        1.  **Исправь ошибки:** Орфографические, грамматические, пунктуационные.
        2.  **Приведи к академическому стилю:** Замени разговорные и стилистически сниженные конструкции на академические. Сохрани исходную структуру и смысл предложений.
        3.  **Удали слова-паразиты:** Например, «это», «ну», «вот», «как бы», «эээ».
        4.  **Оформи термины:** Давай четкие и краткие определения для ключевых терминов при их первом упоминании, если они в этом нуждаются.
        **ФИНАЛЬНАЯ КОМАНДА:**
        Верни ТОЛЬКО исправленный текст на русском языке. Никаких других сообщений.
        Текст для обработки:
    """

    payload_template = {
        "model": "qwen2:7b", # Та же легкая модель для части
        "prompt": "",
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_ctx": 4096 # num_ctx для частей, обычно меньше
        }
    }

    ollama_url = "http://localhost:11434/api/generate"

    async with httpx.AsyncClient(timeout=300.0) as client:
        for i, part in enumerate(raw_parts):
            if not part:
                processed_parts.append("")
                continue

            prompt = f"{base_prompt}\n{part}"
            payload = payload_template.copy()
            payload["prompt"] = prompt

            try:
                response = await client.post(ollama_url, json=payload)
                if response.status_code != 200:
                    print(f"Ollama error на части {i}: {response.text}")
                    processed_parts.append(part) # Используем оригинальную (структурированную) часть
                    continue

                result = response.json()
                processed_part = result.get("response", "").strip()

                if processed_part:
                    processed_parts.append(processed_part)
                    print(f"Обработана часть {i+1}/{len(raw_parts)}")
                else:
                    print(f"Ollama вернул пустой ответ для части {i}. Используем оригинальную (структурированную).")
                    processed_parts.append(part)

            except Exception as e:
                print(f"Ошибка при финальной обработке части {i}: {str(e)}. Используем оригинальную (структурированную).")
                processed_parts.append(part)

    # Собираем финально обработанные части
    final_processed_text = "\n\n".join(processed_parts)

    # Обновляем задачу с финальным результатом
    if task_id and task:
        task["result"]["processed_transcription"] = final_processed_text

    return JSONResponse({"refined_text": final_processed_text})


# Очистка временных файлов при завершении
import atexit
import shutil


@atexit.register
def cleanup():
    for task_id, task in tasks.items():
        temp_dir = task.get("temp_dir")
        if temp_dir and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
            except:
                pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)