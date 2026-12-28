# Slang Adaptation

<p align="center">
  <img src="assets/slang-adaptation-banner.png" alt="Slang Adaptation" width="100%">
</p>

[HY-MT1.5-1.8B](https://huggingface.co/tencent/HY-MT1.5-1.8B) с адаптером LoRA переводит разговорный английский на русский. Задача в том, чтобы сохранить смысл реплики и её тон, от дружеской подколки до грубой ссоры.

## Оценка на тестовой выборке

Обе модели перевели одни и те же 1 140 пар с жадным декодированием и батчем 8 на GPU. Для прироста относительно HY-MT рассчитан парный 95% доверительный интервал по 10 000 бутстрэп-выборок.

| Метрика | HY-MT | LoRA после первой эпохи | Прирост | Парный 95% ДИ прироста |
|---|---:|---:|---:|---:|
| SacreBLEU | 10,509 | 21,893 | +11,384 | [10,621; 12,133] |
| chrF++ | 39,677 | 49,065 | +9,388 | [8,784; 10,009] |

## Примеры перевода

Комментарии с Двача из валидационной выборки. Обе модели использовали жадное декодирование.

| Оригинал | HY-MT | LoRA после первой эпохи |
|---|---|---|
| What the hell, I thought the thread was deleted. That's not a good sign... | Что за черт… Я думал, что этот пост уже удален. Это не хороший знак… | Что за хуйня, я думал что тред удален. Это нехороший знак... |
| I don't use a mouse at all, because it's a piece of garbage device. | Я вообще не использую мышку – это просто бесполезный прибор. | Я вообще не пользуюсь мышкой, потому что это хуйня. |
| Ah, right, how could I forget. This thread really confirms your opinion))) | Ах, да, как я мог забыть об этом. Этот пост действительно подтверждает вашу точку зрения. | Ах да, как я мог забыть. Этот тред действительно подтверждает ваше мнение))) |

Реплики из полных диалогов. Обе модели использовали beam search с четырьмя лучами.

| Оригинал | HY-MT | LoRA после первой эпохи |
|---|---|---|
| Is this a fuckin' joke? | Это же просто шутка, да? | Это ебучая шутка? |
| Because you're a fucking kid still. | Потому что ты все еще ребенок. | Потому что ты ещё ебучий ребёнок. |
| I killed that fuckin’ Emil Kolar and nothin’. | Я убил этого ублюдка Эмила Колара, и ничего больше. | Я убил этого хуя Эмиля Колара и ничего. |
| Why would I joke about this? | Зачем я должен шутить по этому поводу? | Зачем мне шутить на эту тему? |
| That’s it. I don’t wanna just survive. | Это все. Я не хочу просто выживать. | Вот именно. Я не хочу просто выживать. |

[Все переводы](TRANSLATIONS.md)

## Корпус

Корпус собран специально для проекта с ручной проверкой и исправлением отдельных переводов. Готовые выборки опубликованы на Kaggle: [Filtered Slang Adaptation Dataset](https://www.kaggle.com/datasets/brltmxm/filtered-slang-adaptation-dataset/data).

Две выборки Двача и [комментарии с Пикабу и Двача](https://www.kaggle.com/datasets/aybatov/toxic-russian-comments-from-pikabu-and-2ch) дали 25 412 русских реплик. [Qwen3-14B-abliterated](https://huggingface.co/bartowski/huihui-ai_Qwen3-14B-abliterated-GGUF) в квантизации Q5_K_M перевела их на английский. Эти переводы стали входами для HY-MT, а русские оригиналы остались эталонами.

Из корпуса исключили девять пустых ответов и один повтор инструкции. Замаскированную моделью лексику восстановили вручную по контексту, сохранив авторскую маскировку. После нормализации Unicode, регистра и пробелов нашли и убрали 172 дубликата пар.

Ещё 3 437 пар взяли из [OpenSubtitles](https://huggingface.co/datasets/sentence-transformers/parallel-sentences-opensubtitles). Русские реплики отобрали [классификатором токсичности](https://huggingface.co/textdetox/twitter-xlmr-toxicity-classifier), затем проверили язык, длину и близость смысла по LaBSE.

При разбиении исключили 627 длинных пар и проверили, что выборки не пересекаются по ID и нормализованному тексту ни на одном языке. В обучении 25 759 пар, в валидации и тесте по 1 140. У всех примеров одинаковый вес.

## Как воспроизвести результат

### Локальное дообучение

Для запуска нужны Linux, uv и одна или несколько видеокарт NVIDIA с поддержкой CUDA. Выполняйте команды из корня репозитория. Обычный `uv sync` устанавливает PyTorch для CPU, поэтому для обучения создайте отдельное окружение с автоматическим выбором сборки под драйвер NVIDIA.

```bash
uv venv --python 3.12 venv
source venv/bin/activate
uv pip install --no-sources --torch-backend auto --group hymt torch -e .
python -c "import torch; assert torch.cuda.is_available(), 'Нужна доступная CUDA-карта'"
```

Скачайте [Filtered Slang Adaptation Dataset с Kaggle](https://www.kaggle.com/datasets/brltmxm/filtered-slang-adaptation-dataset/data). Распакуйте содержимое ZIP прямо в `data/e03/`, без дополнительной вложенной папки. Рядом с [манифестом](data/e03/manifest.json) должны лежать три выборки.

```text
data/e03/
    manifest.json
    train.parquet
    validation.parquet
    test.parquet
```

Скачайте веса и токенизатор [HY-MT1.5-1.8B](https://huggingface.co/tencent/HY-MT1.5-1.8B) в `models/hymt/` и запустите одну эпоху дообучения. Команда ниже рассчитана на одну GPU.

```bash
hf download tencent/HY-MT1.5-1.8B \
  --revision dbad03788f49709801014c95d481a514c272ca52 \
  --local-dir models/hymt

python -m slang_adaptation.kaggle run outputs data/e03 models/hymt \
  model.mode=train model.epochs=1 seed=42 \
  model.world_size=1 model.batch_size=8 model.gradient_accumulation_steps=8 \
  model.val_every_n_epochs=1 model.save_every_n_epochs=1
```

Модуль `slang_adaptation.kaggle` запускает DDP локально через PyTorch. Для нескольких GPU укажите их число в `model.world_size`. При `model.batch_size=8` следующие сочетания дают эффективный батч 64.

| GPU | `model.world_size` | `model.gradient_accumulation_steps` |
|---:|---:|---:|
| 1 | 1 | 8 |
| 2 | 2 | 4 |
| 4 | 4 | 2 |

[Конфигурация обучения](configs/model/hymt.yaml) задаёт LoRA на `q_proj` и `v_proj` с рангом 16, alpha 32 и dropout 0,05, AdamW с постоянной скоростью обучения 0,0001, FP16 и лимит 672 токена.

### Оценка

Подставьте вместо `<каталог запуска>` имя папки, которую обучение создало в `outputs/runs/`. Команда сравнит базовую модель и адаптер на одних и тех же тестовых парах с жадным декодированием.

```bash
RUN="outputs/runs/<каталог запуска>"
python -m slang_adaptation.evaluate \
  --data data/e03 --base models/hymt \
  --checkpoint "$RUN/checkpoint-epoch-0001" --work "$RUN/test" \
  --split test --metrics bleu chrfpp \
  --overrides model.num_beams=1 model.max_new_tokens=512
```

### Запуск на Kaggle

Исходное обучение проходило на двух Tesla T4 в Kaggle. Для повторения соберите архив командой `uv run --locked python scripts/build_kaggle.py --only src`. В [ноутбуке обучения](notebooks/07_e03_train.ipynb) выберите две T4, включите интернет и укажите распакованный `dist/slang-adaptation-src.zip` в `SRC_PATH`, каталог датасета в `DATA_PATH` и папку модели в `BASE_MODEL_PATH`. Запустите Save & Run All.

В [ноутбуке оценки](notebooks/08_e03_test.ipynb) задайте те же пути. В `CHECKPOINT_PATH` укажите папку `checkpoint-epoch-0001` из распакованного архива обучения.
