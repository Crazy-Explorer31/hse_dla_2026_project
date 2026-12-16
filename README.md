# DeepSpeech2

* Зависимости
```bash
uv sync
```
* Датасет
```bash
mkdir -p data
wget -c https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2 -P data/
tar -xjf data/LJSpeech-1.1.tar.bz2 -C data/
```
* Обучение
```bash
uv run python3 train.py -cn=baseline
```
* Демонстрация на `sample_index` примере датасета LJSpeech
```bash
uv run python3 demonstrate.py <sample_index> &&  mpv test.wav
```
