# LiteraryLens

Proiectul are acum două componente: un baseline lexical determinist și un MVP web Flask care cere sugestii literare de la Groq. Utilizatorul poate accepta, respinge sau edita fiecare sugestie și poate anula ultima modificare.

## Aplicația web cu Groq

Necesită Python 3.10+ și o cheie API Groq.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Completează `GROQ_API_KEY` în `.env`. Flask încarcă automat acest fișier. Apoi pornește aplicația:

```bash
flask --app app run --debug
```

Deschide `http://127.0.0.1:5000`. Aplicația folosește `openai/gpt-oss-20b` implicit; modelul poate fi schimbat cu `GROQ_MODEL`. Răspunsul este cerut prin JSON Schema strict, apoi dovezile sunt verificate local și offset-urile se calculează din fragment. Textul și feedback-ul se salvează local în `data/literarylens.sqlite3`. Textul introdus este trimis către Groq; evită datele personale și folosește doar texte pentru care ai drept de utilizare.

### Interfață minimalistă Streamlit

Cu același `.env`, pornește alternativa Streamlit:

```bash
streamlit run streamlit_app.py
```

Aceasta păstrează sugestiile și modificările în sesiunea curentă și include acceptare, respingere, editare și undo. Pasajele sugerate sunt evidențiate în text, cu o legendă de culori pentru teme, metafore și emoții.

Groq documentează [Chat Completions și SDK-ul Python](https://console.groq.com/docs/text-chat), [Structured Outputs](https://console.groq.com/docs/structured-outputs) și [modelele disponibile](https://console.groq.com/docs/models).

## Baseline lexical

Baseline-ul este un adnotator determinist, bazat pe lexicoane și expresii regulate. Identifică teme și emoții prin potrivirea unor expresii explicite în text și returnează adnotări cu dovezi și poziții de caractere.

Este o referință simplă pentru comparația cu sisteme mai avansate. Nu interpretează metafore, context, ironie sau negație și nu trebuie prezentat ca un model de înțelegere literară.

## Rulare

Cerință pentru baseline: Python 3.10 sau mai nou; fără dependențe externe.

```bash
python -m baseline.cli annotate "Camera era goală; simțea singurătate și tristețe."
python -m baseline.cli evaluate --gold data/demo/test.jsonl
```

Pentru evaluare, fiecare linie din fișierul JSONL conține `id`, `text` și `gold`, unde `gold` este o listă de perechi `{category, label}`. Evaluatorul raportează precision, recall și F1 micro, plus scoruri pe categorie. Setul inclus este doar un exemplu sintetic pentru verificarea fluxului, nu un gold standard academic.

## Structură

- `baseline/annotator.py`: reguli și schemă de ieșire.
- `baseline/evaluation.py`: evaluare multi-label.
- `baseline/cli.py`: interfață de linie de comandă.
- `data/demo/`: exemple sintetice, cu dezvoltare și test separate.

## Extindere

Adnotările folosesc câmpurile `category`, `label`, `start`, `end`, `evidence` și `source`. Interfața poate importa acest format ulterior; `start` și `end` sunt offset-uri Python, cu capătul din dreapta exclus. Pentru comparații, păstrați etichetele și împărțirea train/validation/test neschimbate după ce începeți evaluarea finală.
