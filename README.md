# 📚 Auto PDF Sorter (Offline AI)

Inteligentny skrypt do automatycznego sortowania plików PDF na podstawie ich treści.

Projekt wykorzystuje lokalny model NLP do analizy semantycznej dokumentów i grupuje je w tematyczne katalogi — w pełni offline.

Idealne rozwiązanie do porządkowania dużych bibliotek PDF (1000–10000+ plików).

---

# ✨ Funkcje

✅ Klasyfikacja po treści PDF (nie tylko nazwa pliku)  
✅ Działa w 100% offline  
✅ Automatyczne wykrywanie kategorii  
✅ Łączenie podobnych kategorii  
✅ Tryb DRY RUN (podgląd bez przenoszenia)  
✅ Zachowanie oryginalnych nazw plików  
✅ Bezpieczne przenoszenie (brak nadpisywania)  
✅ Skalowalne na tysiące dokumentów  

---

# 🧠 Jak to działa

1. Ekstrakcja tekstu z pierwszych stron PDF  
2. Zamiana tekstu na embeddingi semantyczne (SentenceTransformers)  
3. Grupowanie dokumentów (clustering)  
4. Automatyczne nadawanie nazw kategorii (TF-IDF)  
5. Łączenie podobnych kategorii  
6. Przenoszenie plików do folderów tematycznych  

---

# 🔧 Instalacja

## Wymagania systemowe

Linux + Python 3.10+

### Zainstaluj pdftotext:

```bash
sudo apt install poppler-utils


Środowisko Python (zalecane)
python3 -m venv venv
source venv/bin/activate

Instalacja bibliotek
pip install sentence-transformers scikit-learn tqdm numpy

▶️ Użycie
1️⃣ Ustaw ścieżki w skrypcie
SOURCE = "/folder_z_pdf"
DEST = "/folder_docelowy"

2️⃣ Test (bez przenoszenia)
DRY_RUN = True

python auto_sorterv1.py

3️⃣ Faktyczne sortowanie
DRY_RUN = False

📂 Przykładowy wynik
/posortowane
 ├── medical_surgery_disease
 ├── radio_circuit_engineering
 ├── world_war_history
 ├── agriculture_farming_soil
 └── inne

⚙️ Konfiguracja
Czułość łączenia kategorii
threshold = 0.75

Wartość	Efekt
0.65	dużo łączeń
0.75	zbalansowane
0.85	tylko bardzo podobne
⏱️ Wydajność
Liczba PDF	Czas (CPU)
100	~2–5 min
1000	~20–40 min
5000	~1–3 h

GPU znacząco przyspiesza embeddingi.

🔒 Prywatność

✔ Wszystko działa lokalnie
✔ Brak wysyłania danych do chmury
✔ Idealne do prywatnych archiwów

🗺️ Roadmap

 Tryb UNDO (cofanie operacji)

 Wykrywanie duplikatów treści

 Web UI do przeglądania biblioteki

 Wyszukiwarka semantyczna

 Tagowanie zamiast folderów

🤝 Wkład

Pull requesty mile widziane.
Pomysły na ulepszenia? Otwórz issue 🙂

📜 Licencja

MIT License

⭐ Autor

Projekt stworzony do organizacji dużych bibliotek wiedzy offline.

Jeśli projekt pomógł — zostaw ⭐
