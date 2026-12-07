# LiteraryLens

LiteraryLens este o aplicatie pentru adnotarea asistata a fragmentelor literare in limba engleza. Varianta locala foloseste NLP si reguli; Groq este optional. Utilizatorul decide ce sugestii pastreaza, respinge sau modifica.

Aplicatia propune teme, metafore si emotii, fiecare cu fragmentul din text care sustine sugestia. Deciziile utilizatorilor sunt salvate si pot fi folosite in varianta Groq cu exemple few-shot si reranking.

## Cuprins

- [Functionalitati](#functionalitati)
- [Arhitectura](#arhitectura)
- [Instalare si pornire](#instalare-si-pornire)
- [Folosirea aplicatiei](#folosirea-aplicatiei)
- [Invatare din feedback](#invatare-din-feedback)
- [Importul adnotarilor XML](#importul-adnotarilor-xml)
- [Evaluare](#evaluare)
- [Pipeline-ul NLP local](#pipeline-ul-nlp-local)
- [Structura proiectului](#structura-proiectului)
- [Confidentialitate si securitate](#confidentialitate-si-securitate)
- [Limitari](#limitari)
- [Plan de lucru](#plan-de-lucru)

## Functionalitati

| Componenta | Ce ofera |
| --- | --- |
| Adnotare | Pipeline local spaCy, Porter, lexicon si WordNet; optional, model Groq |
| Pasaje candidate | Selecteaza propozitii sau versuri cu indicii lexicale pentru teme si emotii |
| Dovezi | Fiecare sugestie are un fragment si offset-uri din textul original |
| Revizuire | Acceptare, respingere cu motiv optional, modificarea etichetei si anularea ultimei actiuni |
| Vizualizare | Text integral cu evidentieri colorate si legenda |
| Favorite | Salveaza titlul, autorul, temele si metaforele acceptate |
| Conturi | Inregistrare si autentificare; favorite separate pentru fiecare cont |
| Feedback | Deciziile pot imbunatati exemplele si reranking-ul din varianta Groq |
| Seturi gold | Import de adnotari din XML cu etichete inline |
| Statistici | Compara variantele Groq baseline si learning printr-un test A/B |
| Chestionar | Nota de satisfactie de la 1 la 5 si comentariu optional |

## Arhitectura

```mermaid
flowchart LR
    A[Utilizatorul introduce un fragment] --> B{Motor ales}
    B -- Local --> C[spaCy si stem-uri Porter]
    C --> D[Pasaje, teme, emotii si candidati de metafora]
    B -- Groq --> E{Varianta A/B}
    E -- Baseline --> F[Model Groq]
    E -- Learning --> G[Exemple acceptate si respinse]
    G --> F
    F --> H[Validarea dovezilor]
    H --> I[Revizuire umana]
    D --> I
    I --> J[(SQLite: decizii, feedback, favorite)]
```

Pipeline-ul local ruleaza pe calculator si nu trimite textul catre un serviciu extern. Selectarea motorului Groq trimite fragmentul catre modelul configurat. Interfata aplicatiei este in engleza; acest README este in romana fara diacritice.

## Instalare si pornire

Este necesar Python 3.10 sau mai nou. Cheia Groq este optionala si necesara numai pentru motorul Groq.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python3 -m pip install -r requirements.txt
python3 -m spacy download en_core_web_sm
python3 -m nltk.downloader wordnet omw-1.4
```

Porneste interfata Streamlit din radacina proiectului:

```bash
streamlit run streamlit_app.py
```

Deschide adresa afisata in terminal, de obicei `http://localhost:8501`. Nu este necesar un server Flask separat pentru aplicatia Streamlit.

Pentru motorul Groq, copiaza fisierul de exemplu si adauga cheia in `.env`:

```bash
cp .env.example .env
```

```env
GROQ_API_KEY=cheia_ta
```

Nu publica si nu adauga fisierul `.env` in Git. Cheia poate fi configurata si prin variabile de mediu sau prin sistemul de secrete al platformei de gazduire.

Aplicatia creeaza automat baza SQLite `data/literarylens.sqlite3` la prima pornire. Pentru interfata Flask alternativa:

```bash
flask --app app run --debug
```

## Folosirea aplicatiei

Este necesar sa te autentifici sau sa creezi un cont. Parola trebuie sa aiba intre 10 si 128 de caractere.

### Annotate

1. Alege `Local stem-based NLP` sau `Groq LLM`.
2. Introdu titlul, autorul si un fragment in engleza de cel mult 12.000 de caractere. Titlul si autorul sunt necesare pentru salvarea la favorite.
3. Apasa `Generate suggestions`.
4. Verifica pasajele selectate in `Extracted passages` si sugestiile din `Suggestions`.
5. Accepta, respinge sau modifica fiecare eticheta. Motivul respingerii este optional; `Undo` anuleaza ultima actiune.
6. Salveaza lucrarea in `Favorites` dupa acceptarea cel putin a unei teme sau metafore.
7. Evalueaza sugestiile cu 1-5 stele si, optional, adauga un comentariu.

Modul local are nevoie de modelul spaCy. Regulile de metafora folosesc WordNet acolo unde este disponibil; o parte din regulile lexicale continua sa functioneze si fara corpusul WordNet.

### Celelalte pagini

- `Favorites`: afiseaza lucrarile salvate pentru contul curent si permite stergerea lor.
- `Dataset`: importa si exploreaza adnotari gold din fisiere XML.
- `Stats`: compara deciziile si notele utilizatorilor in variantele Groq baseline si learning.

## Invatare din feedback

Invatarea este activa in varianta `learning` a testului A/B pentru Groq. Analizele locale nu sunt antrenate din deciziile utilizatorilor.

### Exemple few-shot

Pentru fiecare categorie (tema, metafora, emotie), promptul poate include pana la trei exemple acceptate sau editate si pana la trei exemple respinse. Exemplele sunt folosite ca indrumare, nu ca dovezi pentru fragmentul curent.

### Reranking pe eticheta

Pentru o eticheta, aplicatia estimeaza frecventa acceptarii sau editarii folosind un prior Beta(1,1):

```text
p = (kept + 1) / (n + 2)
```

Dupa cel putin cinci evaluari, sugestiile unei etichete respinse frecvent pot fi eliminate; celelalte sunt rerangate in functie de istoricul feedbackului.

| Actiune | Recompensa | Este pastrata ca feedback pozitiv |
| --- | ---: | --- |
| Acceptare | +1.0 | Da |
| Editare | +0.5 | Da |
| Respingere | -1.0 | Nu |

## Importul adnotarilor XML

Pagina `Dataset` accepta XML cu etichetele inline `<theme>`, `<metaphor>` si `<emotion>`:

```xml
<corpus>
  <document id="d1" source="manual">
    Time is a <metaphor label="time is a thief">thief that steals our youth</metaphor>,
    and the poem is full of <theme label="mortality">quiet dread</theme>.
  </document>
</corpus>
```

Eticheta `label` este optionala; daca lipseste, textul segmentului devine eticheta. Reimportarea aceleiasi perechi `source` si `id` inlocuieste adnotarile existente. Adnotarile importate pot fi folosite ca exemple pozitive in varianta Groq learning.

### Conversia VU Amsterdam Metaphor Corpus

Scriptul `convert_vuamc.py` transforma XML-ul TEI VUAMC in formatul de mai sus. Obtine separat corpusul si verifica licenta inainte de utilizare.

```bash
python3 convert_vuamc.py VUAMC.xml gold.xml
```

Optiuni disponibile: `--include-borderline`, `--include-function-words`, `--include-conversation`, `--keep-unannotated`, `--min-words N`, `--utterances-per-doc N` si `--source NAME`. Implicit, sunt pastrate registrele scrise si cuvintele de continut; cazurile borderline si conversatiile sunt excluse.

Etichetele rezultate folosesc lemele cuvintelor adnotate. Cuvintele adiacente formeaza un singur segment. Scriptul foloseste `lxml` daca este instalat, altfel parserul standard Python, care necesita XML valid.

## Evaluare

Pagina `Stats` masoara deciziile si satisfactia utilizatorilor. Evaluatorul offline calculeaza precizie, recall si F1 pentru etichetele de teme si emotii si potrivirea segmentelor pentru metafore.

```bash
# Exemple sintetice pentru regresie, nu estimare de calitate
python3 -m baseline.cli evaluate --gold data/demo/test.jsonl

# Metafore adnotate in XML-ul VUAMC convertit
python3 -m baseline.cli evaluate --vuamc-xml gold.xml

# XML cu adnotari gold pentru teme, emotii si metafore
python3 -m baseline.cli evaluate --gold-xml data/my_reviewed_gold.xml

# PO-EMO in engleza; comparabil direct doar pentru Sadness
python3 -m baseline.cli evaluate --poemo-tsv data/raw/poetry-emotion/poetry-emotion-master/tsv/poemo.english.emotion.tsv

# Teste unitare si de regresie
python3 -m pytest
```

VUAMC contine fragmente cu metafore adnotate, nu neaparat documente complete; recall-ul calculat pe export nu reprezinta acoperire la nivelul intregului corpus. PO-EMO foloseste o schema de emotii estetice; adaptorul evalueaza numai cazurile Sadness asupra carora cei doi adnotatori sunt de acord. In repo nu exista un set real, adnotat independent, pentru toate temele si emotiile.

Cele sase inregistrari din `data/demo` sunt exemple sintetice, utile pentru verificari de baza. Un scor perfect pe ele nu masoara calitatea aplicatiei pe literatura reala.

### Studiu cu utilizatori

Pentru o evaluare exploratorie, participantii pot analiza fragmente care nu au fost folosite la reglarea regulilor, pot revizui sugestiile si pot acorda o nota. Analizele Groq sunt impartite aleator intre baseline si learning; analizele locale nu fac parte din comparatia A/B.

| Indicator | Interpretare |
| --- | --- |
| `reviewed` | Sugestii care au primit o decizie |
| `kept` / `acceptance_pct` | Sugestii acceptate sau editate si procentul lor |
| `metaphors_kept`, `themes_kept` | Metafore si teme acceptate sau editate |
| `mean_reward` | Recompensa medie pentru deciziile utilizatorilor |
| `avg_stars` | Nota medie de satisfactie |

## Pipeline-ul NLP local

Pipeline-ul din `baseline/annotator.py` proceseaza text in engleza cu `en_core_web_sm`: tokenizare, POS tagging, lematizare si dependency parsing. Lemele sunt transformate cu Porter Stemmer. Stop words nu sunt eliminate; cautarea lexiconului foloseste NOUN, VERB, ADJ si ADV.

### Teme si emotii

`baseline/lexicon_en.json` contine cate 10 termeni pentru cele 17 teme si 8 emotii din `ai/labels.py`. Potrivirea se face pe stem-uri, iar reguli de context reduc unele ambiguitati si cazuri negate. Fiecare sugestie are fragment, offset-uri, explicatie, sursa si un confidence fix de `0.4`; valoarea nu este o probabilitate calibrata. Nu este folosit NRC EmoLex si nu exista un model supravegheat antrenat pe corpus.

### Metafore

Detectorul local este un generator de candidati, nu o implementare completa MIPVU. Baza editabila `baseline/metaphor_lexicon_en.json` contine perechi conceptuale (de exemplu `time` + `thief`, `life` + `journey`, `love` + `battlefield`), termeni-sursa, verbe figurative si adjective. Acum sunt cautate mai multe tipare:

- constructii copulative si de legatura, precum `Time is a thief` sau `Her heart turned to stone`;
- comparatii cu `like` si structuri `as ... as`, precum `She runs like the wind` si `as cold as ice`;
- substantive-sursa in compuse, apozitii si constructii `of`, precum `stone heart`, `heart of stone` si `a sea of grief`;
- verbe figurative cu subiect abstract sau non-uman si verbe care actioneaza asupra unui obiect abstract, precum `time steals our youth` si `she buried her grief`;
- adjective figurative aplicate unor substantive abstracte sau non-umane, precum `a wounded heart` ori `the angry sea`.

Perechile din baza sunt acceptate numai cand apar intr-o structura explicita din fragment; WordNet este folosit ca semnal suplimentar, nu ca dependinta obligatorie pentru perechile curate. Listele lexicale ofera indicii, nu certitudini. Candidatele au offset-uri exacte, explicatii si confidence fix `0.25`; toate trebuie revizuite de un om. Extinderea regulilor creste numarul de forme acoperite, dar poate produce si false pozitive. Expresiile care nu folosesc un termen sau o structura cunoscuta pot ramane nedetectate.

Exemple CLI:

```bash
python3 -m baseline.cli annotate "Time is a thief, life is a journey, and she buried her grief."
python3 -m baseline.cli evaluate --gold data/demo/test.jsonl
```

## Configurare

| Variabila | Valoare implicita | Utilizare |
| --- | --- | --- |
| `GROQ_API_KEY` | optionala | Cheia Groq; necesara numai daca este ales motorul Groq |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Modelul folosit pentru adnotare |
| `LITERARYLENS_DB` | `data/literarylens.sqlite3` | Calea catre baza de date SQLite |

Apelul Groq foloseste temperatura `0`, maximum 3.000 de tokeni de raspuns si iesire JSON structurata.

## Structura proiectului

```text
.
|-- streamlit_app.py       # Interfata principala Streamlit
|-- storage.py             # Conturi, favorite, feedback, seturi gold si statistici
|-- ai/groq_client.py      # Apel Groq si validarea dovezilor
|-- convert_vuamc.py      # Conversie VUAMC in XML cu etichete inline
|-- app.py, templates/     # Interfata alternativa Flask
|-- baseline/              # spaCy, Porter, lexicon, WordNet si evaluare
|   `-- metaphor_lexicon_en.json # Perechi conceptuale si tipare lexicale pentru metafore
|-- tests/                 # Teste pytest pentru reguli si comportamente
|-- data/demo/             # Exemple in engleza pentru dezvoltare si testare
|-- docs/                  # Documentatia proiectului
|-- requirements.txt
`-- .env.example
```

## Confidentialitate si securitate

- In modul local, textul este procesat pe calculator. In modul Groq, fragmentul este trimis serviciului Groq.
- Evita datele personale si foloseste numai texte pe care ai dreptul sa le prelucrezi.
- Parolele sunt stocate cu salt si PBKDF2-HMAC-SHA256. Conturile vechi cu scrypt pot continua sa se autentifice.
- Favoritele pot fi citite, modificate si sterse doar din contul proprietarului.
- Caracterele speciale din text sunt convertite inainte de afisare, astfel incat acesta sa nu poata fi interpretat ca HTML activ.
- Nu adauga cheia API sau fisierul `.env` in Git.

## Limitari

- Aplicatia adnoteaza doar texte in engleza.
- Regulile si lexiconul sunt euristice; nu surprind toate sensurile, ironiile, negatiile sau metaforele literare.
- Confidence-ul local este fix si nu este calibrat.
- Nu exista un set gold reprezentativ, adnotat independent, pentru toate temele, emotiile si metaforele.
- Feedbackul este folosit la nivel de eticheta si nu este separat pe utilizator in exemplele learning.
- Impartirea A/B se face aleator pentru fiecare analiza, nu per utilizator.
- SQLite este potrivit pentru un grup mic, nu pentru o aplicatie cu trafic mare.

## Plan de lucru

### Interfata

- [x] Evidentierea fragmentelor si legenda de culori
- [x] Acceptare, respingere cu motiv optional si editarea etichetei
- [x] Interfata in engleza
- [x] Conturi si favorite per utilizator
- [x] Formular de satisfactie

### Date si adnotare

- [x] Import XML pentru adnotari gold
- [x] Convertor VUAMC
- [x] Pipeline local spaCy si Porter pentru teme si emotii
- [x] Reguli locale extinse pentru candidati de metafora

### Invatare si evaluare

- [x] Recompense pentru acceptare, editare si respingere
- [x] Comparatie A/B intre variantele Groq baseline si learning
- [x] Evaluare offline si teste unitare
- [ ] Studiu cu utilizatori si analiza chestionarului
- [ ] Documentatie finala despre echipa, fezabilitate si harta semantica
