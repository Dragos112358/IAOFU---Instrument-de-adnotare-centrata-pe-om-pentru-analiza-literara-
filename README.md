# LiteraryLens: baseline

Baseline-ul proiectului este un adnotator determinist, bazat pe lexicoane și expresii regulate. Identifică teme și emoții prin potrivirea unor expresii explicite în text și returnează adnotări cu dovezi și poziții de caractere.

Este o referință simplă pentru comparația cu sisteme mai avansate. Nu interpretează metafore, context, ironie sau negație și nu trebuie prezentat ca un model de înțelegere literară.

## Rulare

Cerință: Python 3.10 sau mai nou; fără dependențe externe.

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
