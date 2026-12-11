# LiteraryLens

LiteraryLens te ajuta sa citesti atent un fragment literar in engleza. Lipesti textul, iar aplicatia iti propune teme, metafore si emotii. Fiecare propunere vine cu bucata de text pe care se sprijina, ca sa poti judeca singur daca are sens.

Decizia ramane la tine. Poti accepta o sugestie, o poti respinge sau o poti corecta. Varianta locala ruleaza pe calculatorul tau, cu NLP si reguli scrise de noi. Daca vrei, poti folosi si un model de limbaj prin Groq, care invata din deciziile utilizatorilor.

## Cuprins

- [Ce face aplicatia](#ce-face-aplicatia)
- [Arhitectura](#arhitectura)
- [Instalare si pornire](#instalare-si-pornire)
- [Folosirea aplicatiei](#folosirea-aplicatiei)
- [Exemple pentru demo](#exemple-pentru-demo)
- [Invatare din feedback](#invatare-din-feedback)
- [Importul adnotarilor XML](#importul-adnotarilor-xml)
- [Evaluare](#evaluare)
- [Pipeline-ul NLP local](#pipeline-ul-nlp-local)
- [Configurare si cost](#configurare-si-cost)
- [Date folosite](#date-folosite)
- [Structura proiectului](#structura-proiectului)
- [Confidentialitate si securitate](#confidentialitate-si-securitate)
- [Limitari](#limitari)
- [Plan de lucru](#plan-de-lucru)

## Ce face aplicatia

| Componenta | Ce ofera |
| --- | --- |
| Adnotare | Pipeline local cu spaCy, Porter, lexicon si WordNet. Optional, un model Groq |
| Pasaje candidate | Alege propozitiile sau versurile in care apar cuvinte legate de teme si emotii |
| Dovezi | Fiecare sugestie arata fragmentul si pozitia lui exacta in text |
| Revizuire | Accepti, respingi (cu un motiv, daca vrei), schimbi eticheta sau anulezi ultima actiune |
| Vizualizare | Textul intreg, cu fragmentele colorate si o legenda |
| Favorite | Pastreaza titlul, autorul, temele si metaforele acceptate |
| Conturi | Fiecare utilizator are contul si favoritele lui |
| Feedback | Deciziile imbunatatesc exemplele si ordinea sugestiilor in varianta Groq |
| Seturi gold | Poti importa adnotari din XML cu etichete inline |
| Statistici | Compara cele doua variante Groq, baseline si learning, printr-un test A/B |
| Chestionar | O nota de la 1 la 5 si un comentariu, daca vrei sa lasi unul |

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

Varianta locala ruleaza pe calculatorul tau si nu trimite textul nicaieri. Daca alegi Groq, fragmentul pleaca spre modelul configurat. Interfata aplicatiei e in engleza. README-ul e in romana, fara diacritice.

## Instalare si pornire

Ai nevoie de Python 3.10 sau mai nou. Cheia Groq iti trebuie doar daca vrei sa folosesti motorul Groq.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python3 -m pip install -r requirements.txt
python3 -m spacy download en_core_web_sm
python3 -m nltk.downloader wordnet omw-1.4
```

Porneste aplicatia din radacina proiectului:

```bash
streamlit run streamlit_app.py
```

Deschide adresa din terminal, de obicei `http://localhost:8501`. Nu ai nevoie de un server Flask separat.

Pentru Groq, copiaza fisierul de exemplu si pune cheia in `.env`:

```bash
cp .env.example .env
```

```env
GROQ_API_KEY=cheia_ta
```

Nu urca fisierul `.env` in Git si nu il trimite nimanui. Poti seta cheia si ca variabila de mediu.

La prima pornire, aplicatia isi creeaza singura baza SQLite `data/literarylens.sqlite3`. Exista si o interfata Flask mai simpla, ca alternativa:

```bash
flask --app app run --debug
```

## Folosirea aplicatiei

Mai intai intri in cont sau iti faci unul. Parola trebuie sa aiba intre 10 si 128 de caractere.

### Annotate

1. Alege `Local stem-based NLP` sau `Groq LLM`.
2. Scrie titlul, autorul si fragmentul, in engleza, de cel mult 12.000 de caractere. Titlul si autorul iti trebuie ca sa poti salva la favorite.
3. Apasa `Generate suggestions`.
4. Uita-te la pasajele din `Extracted passages` si la sugestiile din `Suggestions`.
5. Accepta, respinge sau corecteaza fiecare eticheta. Poti spune de ce respingi, dar nu e obligatoriu. `Undo` anuleaza ultima actiune.
6. Dupa ce ai acceptat macar o tema sau o metafora, poti salva lucrarea in `Favorites`.
7. Da o nota sugestiilor, de la 1 la 5 stele, si lasa un comentariu daca vrei.

Modul local are nevoie de modelul spaCy. Pentru metafore foloseste si WordNet, daca e instalat. Fara WordNet, o parte din reguli merg in continuare.

### Celelalte pagini

- `Favorites`: lucrarile salvate in contul tau. Le poti si sterge.
- `Dataset`: importi si rasfoiesti adnotari gold din fisiere XML.
- `Stats`: compari deciziile si notele din variantele Groq baseline si learning.

## Exemple pentru demo

Pentru demo, alege `Local stem-based NLP`. Pasajele de mai jos le-am scris noi, special ca sa acopere tipare diferite de metafora. Sugestiile sunt doar candidati, asa ca unele pot fi gresite. Slide-urile pentru demonstratie sunt in `docs/Prezentare_etapa_2.pptx`.

**Titlu:** The Clockmaker’s Garden  
**Autor:** Elena Vale  
**Pasaj:**

```text
The old clock swallowed the afternoon. Memory is a locked room, and grief is a key that no longer turns. I waited alone beneath the black trees.
```

**Titlu:** A Journey Through the Storm  
**Autor:** Adrian Cole  
**Pasaj:**

```text
Life is a journey across a restless sea. The storm attacked my courage and swallowed my fear.
```

**Titlu:** The Borrowed Flame  
**Autor:** Iris North  
**Pasaj:**

```text
Hope is a small flame inside my hands. Fear waited at the gate while the night covered the road in shadow.
```

**Titlu:** The House at the Shore  
**Autor:** Noah Reed  
**Pasaj:**

```text
She buried her grief beneath a sea of sorrow. The waves whispered her name, and silence built a wall around the house.
```

**Titlu:** The Paper Crown  
**Autor:** Lena Gray  
**Pasaj:**

```text
My heart is a cage, but anger is a burning fire. I walked like a ghost through the city, carrying a stone of regret.
```

| Pasaj | Ce tipare de metafora contine |
| --- | --- |
| The Clockmaker’s Garden | verb figurativ (`clock swallowed the afternoon`) si constructii cu `be` (`Memory is a locked room`, `grief is a key`) |
| A Journey Through the Storm | constructie cu `be` (`Life is a journey`), adjectiv (`restless sea`) si verbe figurative (`storm attacked my courage`, `swallowed my fear`) |
| The Borrowed Flame | constructie cu `be` (`Hope is a small flame`) si personificari (`Fear waited at the gate`, `night covered the road`) |
| The House at the Shore | verb cu obiect abstract (`buried her grief`), constructie cu `of` (`a sea of sorrow`) si personificari (`waves whispered`, `silence built a wall`) |
| The Paper Crown | constructii cu `be` (`My heart is a cage`, `anger is a burning fire`), comparatie (`like a ghost`) si constructie cu `of` (`a stone of regret`) |

Ce nu prinde inca pipeline-ul local (verificat pe 11.12.2026):

- `swallowed my fear`, `Fear waited at the gate` si `night covered the road` nu apar ca metafore.
- La `grief is a key that no longer turns` apare corect `grief is key`, dar si candidatul gresit `key is key`.
- `her name` duce la tema `identity`. E un fals pozitiv bun de respins in demo.

Pana pe 11.12.2026, `Hope` si `Fear` de la inceput de propozitie erau ignorate, pentru ca spaCy le lua drept nume proprii. Acum sunt recunoscute, iar `The Borrowed Flame` da trei sugestii in loc de una.

## Invatare din feedback

Invatarea functioneaza doar in varianta `learning` a testului A/B pentru Groq. Varianta locala nu invata din deciziile utilizatorilor.

### Exemple in prompt

Pentru fiecare categorie (tema, metafora, emotie), promptul poate primi pana la trei exemple acceptate sau corectate si pana la trei respinse. Modelul le foloseste ca indrumare. Ele nu sunt dovezi pentru fragmentul curent.

### Reordonarea sugestiilor

Pentru fiecare eticheta, aplicatia estimeaza cat de des a fost pastrata, cu un prior Beta(1,1):

```text
p = (kept + 1) / (n + 2)
```

Dupa cel putin cinci decizii, o eticheta respinsa des poate disparea din sugestii. Celelalte sunt ordonate dupa istoricul lor.

| Actiune | Recompensa | Conteaza ca feedback pozitiv |
| --- | ---: | --- |
| Acceptare | +1.0 | Da |
| Corectare | +0.5 | Da |
| Respingere | -1.0 | Nu |

## Importul adnotarilor XML

Pagina `Dataset` primeste XML cu etichetele inline `<theme>`, `<metaphor>` si `<emotion>`:

```xml
<corpus>
  <document id="d1" source="manual">
    Time is a <metaphor label="time is a thief">thief that steals our youth</metaphor>,
    and the poem is full of <theme label="mortality">quiet dread</theme>.
  </document>
</corpus>
```

Atributul `label` e optional. Daca lipseste, eticheta devine chiar textul marcat. Daca importi din nou aceeasi pereche `source` si `id`, adnotarile vechi sunt inlocuite. Adnotarile importate pot servi ca exemple pozitive in varianta Groq learning.

### Conversia VU Amsterdam Metaphor Corpus

Scriptul `Convert_vuamc.py` transforma XML-ul TEI din VUAMC in formatul de mai sus. Citeste conditiile de folosire din sectiunea [Date folosite](#date-folosite) inainte sa il rulezi.

```bash
python3 Convert_vuamc.py VUAMC.xml gold.xml
```

Optiuni: `--include-borderline`, `--include-function-words`, `--include-conversation`, `--keep-unannotated`, `--min-words N`, `--utterances-per-doc N` si `--source NAME`. Implicit, scriptul pastreaza textele scrise si cuvintele cu continut. Cazurile borderline si conversatiile sunt lasate deoparte.

Etichetele sunt lemele cuvintelor adnotate, iar cuvintele alaturate formeaza un singur segment. Daca `lxml` e instalat, scriptul il foloseste. Altfel merge cu parserul standard din Python, care cere un XML valid.

## Evaluare

Pagina `Stats` arata deciziile si notele utilizatorilor. Evaluarea offline calculeaza precizia, recall-ul si F1 pentru teme si emotii. La metafore compara pozitiile fragmentelor in text.

```bash
# Exemple sintetice, bune pentru teste de regresie, nu pentru a masura calitatea
python3 -m baseline.cli evaluate --gold data/demo/test.jsonl

# Metafore adnotate in XML-ul VUAMC convertit
python3 -m baseline.cli evaluate --vuamc-xml gold.xml

# XML cu adnotari gold pentru teme, emotii si metafore
python3 -m baseline.cli evaluate --gold-xml data/my_reviewed_gold.xml

# PO-EMO in engleza, comparabil direct doar pentru Sadness
python3 -m baseline.cli evaluate --poemo-tsv data/raw/poetry-emotion/poetry-emotion-master/tsv/poemo.english.emotion.tsv

# Teste unitare si de regresie
python3 -m pytest
```

VUAMC contine fragmente cu metafore adnotate, nu neaparat texte intregi. De aceea recall-ul calculat aici nu spune cat acopera sistemul din tot corpusul. PO-EMO foloseste alta schema, de emotii estetice, asa ca evaluam doar Sadness, pe versurile la care cei doi adnotatori sunt de acord. Inca nu avem un set real, adnotat independent, pentru toate temele si emotiile.

Cele sase exemple din `data/demo` sunt sintetice. Sunt utile ca verificare de baza, dar scorul perfect pe ele nu spune nimic despre literatura reala.

### Rezultate preliminare

Am rulat pipeline-ul local pe 11.12.2026, cu comenzile de mai sus:

| Date | Ce masuram | Precizie | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| VUAMC convertit (`gold.xml`) | 11.526 metafore adnotate in 1.968 fragmente, potrivite dupa pozitia in text | 0,58 | 0,06 | 0,11 |
| PO-EMO engleza | Sadness, pe 1.076 versuri la care adnotatorii sunt de acord (260 pozitive) | 0,75 | 0,05 | 0,09 |
| `pytest` | 15 teste unitare si de regresie | toate trec | | |

Pe scurt, sistemul propune putin, dar ce propune e des corect. Pe VUAMC conteaza si faptul ca setul marcheaza dupa MIPVU si metaforele conventionale, cum ar fi `reveals` sau `approach`, pe care regulile noastre nu le cauta. Varianta Groq nu a fost inca evaluata pe aceleasi date.

### Studiu cu utilizatori

Pentru un studiu exploratoriu, participantii lucreaza pe fragmente pe care nu le-am folosit cand am reglat regulile. Ei revizuiesc sugestiile si dau o nota. Analizele Groq sunt impartite la intamplare intre baseline si learning. Analizele locale nu intra in comparatia A/B.

| Indicator | Ce inseamna |
| --- | --- |
| `reviewed` | Sugestii care au primit o decizie |
| `kept` / `acceptance_pct` | Sugestii acceptate sau corectate si procentul lor |
| `metaphors_kept`, `themes_kept` | Metafore si teme acceptate sau corectate |
| `mean_reward` | Recompensa medie pentru deciziile utilizatorilor |
| `avg_stars` | Nota medie de satisfactie |

## Pipeline-ul NLP local

Codul e in `baseline/annotator.py`. Textul trece prin `en_core_web_sm`, care face tokenizare, POS tagging, lematizare si dependency parsing. Peste leme aplicam stemmerul Porter. Nu eliminam stop words.

In lexicon cautam substantive, verbe, adjective si adverbe. Cautam si cuvintele pe care spaCy le ia drept nume proprii, de exemplu `Hope` la inceput de propozitie, cu conditia sa nu le recunoasca drept entitati (persoane, locuri, organizatii).

### Teme si emotii

`baseline/lexicon_en.json` are cate 10 cuvinte pentru fiecare dintre cele 17 teme si 8 emotii din `ai/labels.py`. Potrivirea se face pe stem-uri. Cateva reguli de context reduc ambiguitatile si prind negatiile. Fiecare sugestie are fragmentul, pozitia, o explicatie, sursa si un confidence fix de `0.4`. Valoarea asta nu e o probabilitate calibrata. Nu folosim NRC EmoLex si nici un model antrenat pe un corpus.

### Metafore

Detectorul local propune candidati. Nu este o implementare completa MIPVU. Baza `baseline/metaphor_lexicon_en.json` poate fi editata. Contine perechi conceptuale (de exemplu `time` si `thief`, `life` si `journey`, `love` si `battlefield`), cuvinte din domeniul sursa, verbe figurative si adjective. Detectorul cauta cinci tipare:

- constructii cu `be` si alte verbe de legatura, ca `Time is a thief` sau `Her heart turned to stone`
- comparatii cu `like` si `as ... as`, ca `She runs like the wind` sau `as cold as ice`
- substantive sursa in compuse, apozitii si constructii cu `of`, ca `stone heart`, `heart of stone` sau `a sea of grief`
- verbe figurative cu subiect abstract sau neuman ori cu obiect abstract, ca `time steals our youth` sau `she buried her grief`
- adjective figurative puse langa substantive abstracte sau neumane, ca `a wounded heart` sau `the angry sea`

O pereche din baza e acceptata doar daca apare intr-una dintre aceste structuri. WordNet ajuta ca semnal in plus, dar perechile din baza merg si fara el. Toti candidatii au pozitia exacta, o explicatie si un confidence fix de `0.25`, si toti trebuie verificati de un om. Cu cat adaugam mai multe reguli, cu atat prindem mai multe forme, dar apar si mai multe greseli. O metafora care nu foloseste un cuvant sau o structura cunoscuta poate trece neobservata.

Exemple din linia de comanda:

```bash
python3 -m baseline.cli annotate "Time is a thief, life is a journey, and she buried her grief."
python3 -m baseline.cli evaluate --gold data/demo/test.jsonl
```

## Configurare si cost

| Variabila | Valoare implicita | La ce foloseste |
| --- | --- | --- |
| `GROQ_API_KEY` | lipsa | Cheia Groq, necesara doar pentru motorul Groq |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Modelul folosit pentru adnotare |
| `LITERARYLENS_DB` | `data/literarylens.sqlite3` | Calea catre baza de date SQLite |

Apelul Groq foloseste temperatura `0`, cel mult 3.000 de tokeni in raspuns si iesire JSON structurata.

Varianta locala nu costa nimic. La Groq, o analiza trimite cel mult in jur de 5.000 de tokeni (promptul, exemplele si un fragment de 12.000 de caractere) si primeste cel mult 3.000. La preturile publicate pentru `gpt-oss-20b` (intre 0,075 si 0,10 USD pe milion de tokeni la intrare si intre 0,30 si 0,50 USD pe milion la iesire), asta inseamna cel mult aproximativ 0,002 USD pe analiza, adica sub 2 USD la 1.000 de analize. Verifica pretul curent pe [groq.com/pricing](https://groq.com/pricing).

## Date folosite

| Date | De unde vin | Cum le putem folosi |
| --- | --- | --- |
| Pasajele demo din README | Scrise de echipa | Fara restrictii |
| `data/demo/*.jsonl` | Exemple sintetice scrise de echipa | Fara restrictii |
| `VUAMC.xml` | VU Amsterdam Metaphor Corpus (Steen et al., 2010), prin Oxford Text Archive | Doar in scop necomercial, dupa licenta BNC. Antetul fisierului trebuie pastrat in orice copie |
| `gold.xml` | Derivat din `VUAMC.xml` cu `Convert_vuamc.py` | Aceleasi conditii ca VUAMC |
| `data/raw/poetry-emotion/` | Copie a repository-ului public PO-EMO (Haider et al., 2020) | Repository-ul nu precizeaza o licenta, asa ca il folosim doar pentru evaluare, in cadrul cursului |

Textele introduse de utilizatori raman in baza SQLite locala si nu fac parte din repository.

## Structura proiectului

| Fisier sau folder | Ce contine |
| --- | --- |
| `streamlit_app.py` | Interfata principala |
| `storage.py` | Conturi, favorite, feedback, seturi gold si statistici |
| `ai/groq_client.py` | Apelul Groq si verificarea dovezilor |
| `ai/labels.py` | Listele inchise de teme si emotii |
| `baseline/` | spaCy, Porter, lexicon, WordNet si evaluare |
| `baseline/metaphor_lexicon_en.json` | Perechi conceptuale si liste de cuvinte pentru metafore |
| `Convert_vuamc.py` | Conversia VUAMC in XML cu etichete inline |
| `app.py`, `templates/` | Interfata Flask alternativa |
| `tests/` | Teste pytest pentru reguli si comportamente |
| `data/demo/` | Exemple in engleza pentru dezvoltare si testare |
| `docs/Etapa_2.docx` | Raportul pentru etapa 2 |
| `docs/Prezentare_etapa_2.pptx` | Slide-urile pentru demonstratie |
| `requirements.txt`, `.env.example` | Dependente si exemplu de configurare |

## Confidentialitate si securitate

- In modul local, textul ramane pe calculatorul tau. In modul Groq, fragmentul e trimis serviciului Groq.
- Nu introduce date personale si foloseste doar texte pe care ai dreptul sa le prelucrezi.
- Parolele sunt salvate cu salt si PBKDF2-HMAC-SHA256. Conturile vechi, create cu scrypt, se pot autentifica in continuare.
- Favoritele pot fi citite, modificate si sterse doar de proprietarul contului.
- Caracterele speciale din text sunt convertite inainte de afisare, ca textul sa nu poata rula ca HTML.
- Nu pune cheia API sau fisierul `.env` in Git.

## Limitari

- Aplicatia lucreaza doar cu texte in engleza.
- Regulile si lexiconul sunt euristice. Nu prind toate sensurile, ironia, negatiile sau metaforele literare.
- Confidence-ul local e fix si necalibrat.
- Nu avem inca un set gold reprezentativ, adnotat independent, pentru teme, emotii si metafore.
- Un nume de persoana pe care spaCy nu il recunoaste ca entitate poate fi luat drept emotie. De exemplu, `Joy went home after school` produce emotia `joy`.
- Feedbackul e folosit la nivel de eticheta, nu separat pentru fiecare utilizator.
- Impartirea A/B se face la fiecare analiza, nu pe utilizator.
- SQLite e potrivit pentru un grup mic, nu pentru trafic mare.

## Plan de lucru

### Interfata

- [x] Evidentierea fragmentelor si legenda de culori
- [x] Acceptare, respingere cu motiv optional si corectarea etichetei
- [x] Interfata in engleza
- [x] Conturi si favorite pentru fiecare utilizator
- [x] Formular de satisfactie
- [ ] Harta semantica a textului

### Date si adnotare

- [x] Import XML pentru adnotari gold
- [x] Convertor VUAMC
- [x] Pipeline local cu spaCy si Porter pentru teme si emotii
- [x] Reguli locale pentru candidati de metafora
- [ ] Set gold separat, adnotat de doi evaluatori

### Invatare si evaluare

- [x] Recompense pentru acceptare, corectare si respingere
- [x] Comparatie A/B intre variantele Groq baseline si learning
- [x] Evaluare offline si teste unitare
- [ ] Comparatie intre varianta locala si Groq pe acelasi set de test
- [ ] Studiu cu utilizatori si analiza chestionarului
