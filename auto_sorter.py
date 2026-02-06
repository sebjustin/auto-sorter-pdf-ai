import os
import shutil
import subprocess
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

SOURCE = "/media/sdc1/pdfs"
DEST = "/media/sdc1/posortowane"

model = SentenceTransformer("all-MiniLM-L6-v2")

def extract_text(pdf):
    try:
        r = subprocess.run(
            ["pdftotext", "-l", "5", pdf, "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True
        )
        return r.stdout[:4000].lower()
    except:
        return ""

print("Czytanie PDF...")
files, texts = [], []

for f in tqdm(os.listdir(SOURCE)):
    if f.lower().endswith(".pdf"):
        txt = extract_text(os.path.join(SOURCE, f))
        if len(txt) > 200:
            files.append(f)
            texts.append(txt)

print("Embedding...")
embeddings = model.encode(texts, show_progress_bar=True)

print("Clustering dokumentów...")
clusterer = AgglomerativeClustering(
    n_clusters=None,
    distance_threshold=1.2
)
labels = clusterer.fit_predict(embeddings)

print("Nazwy kategorii...")
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X = vectorizer.fit_transform(texts)
terms = vectorizer.get_feature_names_out()

cluster_names = {}

for c in set(labels):
    idx = np.where(labels == c)[0]
    tfidf_mean = X[idx].mean(axis=0)
    top = np.argsort(tfidf_mean.A1)[-3:]
    name = "_".join(terms[t] for t in top)
    cluster_names[c] = name.lower()

# --- ŁĄCZENIE PODOBNYCH KATEGORII ---

print("Łączenie podobnych kategorii...")

name_list = list(cluster_names.values())
name_emb = model.encode(name_list, convert_to_tensor=True)

merge_map = {}
final_names = {}

threshold = 0.75  # im wyższy, tym mniej łączeń

for i, name in enumerate(name_list):
    if name in merge_map:
        continue
    merge_map[name] = name
    
    for j in range(i+1, len(name_list)):
        sim = util.cos_sim(name_emb[i], name_emb[j]).item()
        if sim > threshold:
            merge_map[name_list[j]] = name

# przypisz finalne nazwy
for c, name in cluster_names.items():
    final_names[c] = merge_map.get(name, name)

# --- PRZENOSZENIE ---

print("Przenoszenie plików...")
os.makedirs(DEST, exist_ok=True)

for i, f in enumerate(files):
    cat = final_names[labels[i]].capitalize()
    target_dir = os.path.join(DEST, cat)
    os.makedirs(target_dir, exist_ok=True)
    shutil.move(os.path.join(SOURCE, f), os.path.join(target_dir, f))

print("\n✅ GOTOWE")

