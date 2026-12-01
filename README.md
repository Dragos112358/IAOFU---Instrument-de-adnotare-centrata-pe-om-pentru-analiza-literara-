# 📖 LiteraryLens

**A human-centered literary annotation tool. The AI suggests, the reader decides, and the system learns from every decision.**

LiteraryLens analyzes English literary passages and proposes **themes**, **metaphors**, and **emotions**, each backed by an exact quote from the text. The reader accepts, rejects, or edits every suggestion. Those decisions are stored as reward signals and fed back into later analyses, so the suggestions improve over time. A built-in A/B setup measures whether this learning actually helps.

---

## Table of contents

- [Features](#features)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Using the app](#using-the-app)
- [Learning from feedback](#learning-from-feedback)
- [Gold datasets (XML)](#gold-datasets-xml)
- [Evaluation](#evaluation)
<<<<<<< HEAD
=======
- [Unit tests](#unit-tests)
>>>>>>> origin/main
- [Configuration](#configuration)
- [Data model](#data-model)
- [Flask alternative](#flask-alternative)
- [English keyword baseline](#english-keyword-baseline)
- [Project structure](#project-structure)
- [Privacy and security](#privacy-and-security)
- [Limitations](#limitations)
- [Roadmap](#roadmap)

---

## Features

| Area | What you get |
| --- | --- |
| **Annotation** | Themes, metaphors, and emotions with evidence quotes, short explanations, and estimated confidence |
| **Grounded evidence** | Every quote is verified against the source text; suggestions with invented evidence are discarded |
| **Highlighting** | Full passage rendered with color highlights and a legend (one color per theme, fixed colors for metaphors and emotions) |
<<<<<<< HEAD
| **Human review** | Accept, reject (with an optional reason), or edit the label; undo the latest change |
| **Favorites** | Save a work's accepted themes and metaphors to a personal, persistent list |
| **Accounts** | Sign up and sign in; favorites are private per account |
| **Learning** | Accepted, edited, and rejected suggestions become few-shot examples and label-level reranking |
=======
| **Human review** | Accept, reject (with an optional reason), or update a label; undo the latest change |
| **Favorites** | Save a work's accepted themes and metaphors to a personal, persistent list |
| **Accounts** | Sign up and sign in; favorites are private per account |
| **Learning** | Each user's accepted, edited, and rejected suggestions drive personal examples and label-level reranking |
>>>>>>> origin/main
| **Gold dataset** | Import XML files with inline tags (manually annotated or converted from the VU Amsterdam Metaphor Corpus) |
| **A/B evaluation** | Each analysis is randomly run with or without learned examples; the Stats page compares both arms |
| **Satisfaction survey** | A 1–5 star rating plus an optional comment after each analysis |

## How it works

```mermaid
flowchart LR
    A[Reader pastes passage] --> B{Random 50/50}
    B -- baseline --> C[Groq model]
    B -- learning --> D[Few-shot examples<br/>GOOD + BAD] --> C
    C --> E[Evidence validation<br/>exact quote match]
    E --> F{Learning arm?}
    F -- yes --> G[Rerank by label<br/>acceptance rate]
    F -- no --> H[Suggestions]
    G --> H
    H --> I[Reader: accept / reject / edit]
    I --> J[(SQLite<br/>rewards + feedback)]
    J --> D
    I --> K[Rating survey]
    K --> J
```

1. The reader pastes an English passage (up to 12,000 characters) and optionally adds a work title and author.
2. The passage is sent to a Groq-hosted model with a strict JSON schema. The prompt treats the passage as data, not instructions.
3. Every suggestion's `evidence` must be a contiguous quote from the passage. The app locates it with an exact match and computes character offsets; anything that cannot be found is dropped.
4. In the learning arm, past reviewed examples are injected into the prompt and suggestions are reranked by how often users kept each label.
5. The reader reviews the suggestions, and every action is logged with a reward.

## Quick start

<<<<<<< HEAD
**Requirements:** Python 3.10+ and a [Groq API key](https://console.groq.com/keys).
=======
**Requirements:** Python 3.11+ and a [Groq API key](https://console.groq.com/keys). Current Streamlit releases support Python 3.11 and newer.
>>>>>>> origin/main

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

<<<<<<< HEAD
Add your key to `.env`:

```env
GROQ_API_KEY=your_key_here
```

Start the app:

```bash
streamlit run streamlit_app.py
```

The SQLite database is created automatically at `data/literarylens.sqlite3` on first run.

## Using the app

The sidebar has four pages. You must sign in or create an account first (passwords need at least 10 characters).

### Annotate

1. Enter the work title and author (required only for saving favorites) and paste a passage.
2. Click **Generate suggestions**.
3. Read the highlighted passage. Overlapping annotations show the theme color first, and hovering a highlight shows its category and label.
4. For each suggestion card you can:
   - **Accept** it.
   - **Reject** it. A dialog asks for an optional reason.
   - **Edit** the label and click **Save label**.
   - Click **↶ Undo** to revert the latest change.
5. Click **⭐ Save to Favorites** to store the accepted themes and metaphors. Saving again updates the same favorite.
6. Rate the suggestions (1–5 stars, optional comment).

### Favorites

Your saved works with their accepted themes and metaphors, with a button to remove each one.

### Dataset

Import gold annotations from XML, then browse a per-source/category overview and the latest 50 annotations. See [Gold datasets](#gold-datasets-xml).

### Stats

A/B comparison of the baseline and learning variants: reviewed suggestions, acceptance rate, kept metaphors and themes, mean reward, and average star rating.

## Learning from feedback

Learning has two independent mechanisms, both active only in the **learning** arm of the A/B split.

### 1. Few-shot examples (`build_examples_block`)

For each category (theme, metaphor, emotion), up to `k = 3` of each of the following are added to the system prompt:

- **GOOD:** the highest-reward accepted or edited suggestions, plus random gold annotations
- **BAD:** the most recent rejected suggestions

The prompt tells the model that these examples are data, come from other passages, and may never be used as evidence.

### 2. Label-level reranking (`adjust_annotations`)

For each suggested label, the app looks up its history (accepted or edited vs. rejected) and computes a Beta(1,1) posterior mean:

```
p = (kept + 1) / (n + 2)
```

Once a label has at least 5 reviewed cases:

- If `p < 0.1`, users consistently reject it, so it is removed.
- Otherwise `confidence = 0.7 × model_confidence + 0.3 × p`.

Results are sorted by adjusted confidence.

### Reward signal

| Action | Reward | Counted as kept |
| --- | :---: | :---: |
| Accept | **+1.0** | yes |
| Edit | **+0.5** | yes |
| Reject | **−1.0** | no |

## Gold datasets (XML)

The **Dataset** page imports XML with inline tags. Allowed tags: `<theme>`, `<metaphor>`, `<emotion>`.

```xml
<corpus>
  <document id="d1" source="manual">
    Time is a <metaphor label="time is a thief">thief that steals our youth</metaphor>,
    and the poem is full of <theme label="mortality">quiet dread</theme>.
  </document>
</corpus>
```

- `label` is optional. If omitted, the lowercased span is used.
- Re-uploading a document with the same `source` and `id` **replaces** its previous annotations.
- Files are easy to author in any text editor (for example Notepad++).
- Imported spans are used as GOOD examples in the learning arm.

### Converting the VU Amsterdam Metaphor Corpus

`convert_vuamc.py` converts the VUAMC (TEI XML) into the format above. Obtain the corpus separately and check its license before use.
=======
On macOS, if `python3 --version` is older than 3.11, install a supported version with Homebrew and use its versioned command to create the environment:

```bash
brew install python@3.12
python3.12 -m venv .venv
```

Add your key to `.env`:

```env
GROQ_API_KEY=your_key_here
```

Start the app:
>>>>>>> origin/main

```bash
python convert_vuamc.py VUAMC.xml gold.xml
```

<<<<<<< HEAD
=======
The SQLite database is created automatically at `data/literarylens.sqlite3` on first run.

## Using the app

The sidebar has four pages. You must sign in or create an account first (passwords need at least 10 characters).

### Annotate

1. Enter the work title and author (required only for saving favorites) and paste a passage.
2. Click **Generate suggestions**.
3. Read the highlighted passage. Overlapping annotations show the theme color first, and hovering a highlight shows its category and label.
4. For each suggestion card you can:
   - **Accept** it.
   - **Reject** it. A dialog asks for an optional reason.
   - Change the label and click **Save label**. The status becomes **Label updated**. If the label is unchanged, saving counts as **Accepted**.
   - Click **↶ Undo** to revert the latest change.
5. Click **⭐ Save to Favorites** to store the accepted themes and metaphors. Saving again updates the same favorite.
6. Rate the suggestions (1–5 stars, optional comment).

### Favorites

Your saved works with their accepted themes and metaphors, with a button to remove each one.

### Dataset

Import gold annotations from XML, then browse a per-source/category overview and the latest 50 annotations. See [Gold datasets](#gold-datasets-xml).

### Stats

A/B comparison of the baseline and learning variants: reviewed suggestions, acceptance rate, kept metaphors and themes, mean reward, and average star rating.

## Learning from feedback

Learning has two independent mechanisms, both active only in the **learning** arm of the A/B split.

### 1. Few-shot examples (`build_examples_block`)

For each category (theme, metaphor, emotion), up to `k = 3` of each of the following are added to the system prompt:

- **GOOD:** this user's highest-reward accepted or edited suggestions, plus shared random gold annotations
- **BAD:** this user's most recent rejected suggestions, including the optional rejection reason

The prompt tells the model that these examples are data, come from other passages, and may never be used as evidence.

### 2. Label-level reranking (`adjust_annotations`)

For each suggested label, the app looks up the signed-in user's history (accepted or edited vs. rejected) and computes a Beta(1,1) posterior mean:

```
p = (kept + 1) / (n + 2)
```

Once a label has at least 5 reviewed cases:

- If `p < 0.1`, users consistently reject it, so it is removed.
- Otherwise `confidence = 0.7 × model_confidence + 0.3 × p`.

Results are sorted by adjusted confidence.

### Reward signal

| Action | Reward | Counted as kept |
| --- | :---: | :---: |
| Accept | **+1.0** | yes |
| Edit | **+0.5** | yes |
| Reject | **−1.0** | no |

## Gold datasets (XML)

The **Dataset** page imports XML with inline tags. Allowed tags: `<theme>`, `<metaphor>`, `<emotion>`.

```xml
<corpus>
  <document id="d1" source="manual">
    Time is a <metaphor label="time is a thief">thief that steals our youth</metaphor>,
    and the poem is full of <theme label="mortality">quiet dread</theme>.
  </document>
</corpus>
```

- `label` is optional. If omitted, the lowercased span is used.
- Re-uploading a document with the same `source` and `id` **replaces** its previous annotations.
- Files are easy to author in any text editor (for example Notepad++).
- Imported spans are used as GOOD examples in the learning arm.

### Converting the VU Amsterdam Metaphor Corpus

`Convert_vuamc.py` converts the VUAMC (TEI XML) into the format above. Obtain the corpus separately and check its license before use.

```bash
python Convert_vuamc.py VUAMC.xml gold.xml
```

>>>>>>> origin/main
Then upload `gold.xml` on the **Dataset** page.

| Option | Effect |
| --- | --- |
| *(default)* | Written registers only (news, academic, fiction); content words only; borderline cases excluded |
| `--include-borderline` | Also keep borderline (`WIDLII`) cases |
| `--include-function-words` | Also tag prepositions, determiners, etc. (very noisy) |
| `--include-conversation` | Also convert spoken-conversation fragments |
| `--keep-unannotated` | Keep paragraphs without any metaphor |
| `--min-words N` | Skip documents shorter than N words (default 5) |
| `--utterances-per-doc N` | Utterances grouped per document for conversation text (default 8) |
| `--source NAME` | Source name stored with the annotations (default `vuamc`) |

Notes:
<<<<<<< HEAD

- Labels are the lemmas of the metaphor-related words. Adjacent tagged words are merged into one span.
- `lxml` is used if installed (it tolerates truncated files); otherwise the standard library parser is used, which needs well-formed input.
- The output is checked for well-formedness before it is written.

## Evaluation

Evaluation is **user-based**. There is no automatic accuracy score against a fixed gold standard, because there is no single correct interpretation of a literary passage.

**Protocol**

1. Participants (for example classmates) create accounts and annotate passages of their choice.
2. Each analysis is randomly assigned to the **baseline** or **learning** variant, and participants are not told which.
3. Participants accept, reject, or edit suggestions and finish with the star rating and optional comment.
4. The questionnaire captures overall satisfaction.
5. The **Stats** page aggregates results per variant:

| Metric | Meaning |
| --- | --- |
| `reviewed` | Suggestions that received a decision |
| `kept` / `acceptance_pct` | Accepted or edited suggestions, and their share |
| `metaphors_kept`, `themes_kept` | Accepted or edited suggestions by category |
| `mean_reward` | Average reward (+1 / +0.5 / −1) |
| `avg_stars` | Average satisfaction rating per variant |

All results can be exported straight from the SQLite database (see [Data model](#data-model)).

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | *(required)* | Groq API key. Can also come from the host's secrets manager or Streamlit Secrets |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model used for annotation |
| `LITERARYLENS_DB` | `data/literarylens.sqlite3` | Path to the SQLite database |

Model call settings: `temperature=0`, up to 3,000 completion tokens, strict JSON-schema structured output.

## Data model

All data lives in one SQLite file (`storage.py`):

| Table | Contents |
| --- | --- |
| `users` | Email (case-insensitive, unique), salt, password hash, hashing scheme |
| `favorites` | Title, author, accepted themes and metaphors, owner |
| `suggestions` | Every suggestion with status, final label, reason, reward, and whether examples were used (A/B flag) |
| `streamlit_feedback` | Append-only log of accept, reject, and edit actions |
| `gold_annotations` | Imported gold spans with source, document id, text, offsets, category, label |
| `ratings` | Star ratings and comments per analysis |

## Flask alternative

The repository also includes a Flask UI:

```bash
flask --app app run --debug
```

It reads the same `.env` key and saves analyses and feedback to `data/literarylens.sqlite3`.

## English keyword baseline

The deterministic baseline matches English phrases for a small set of themes and emotions. It returns labels, evidence, and character offsets. It does not understand context, irony, negation, or metaphors, so use it only as a simple comparison system.

```bash
python3 -m baseline.cli annotate "In the empty room, she felt lonely and sad."
python3 -m baseline.cli evaluate --gold data/demo/test.jsonl
```

=======

- Labels are the lemmas of the metaphor-related words. Adjacent tagged words are merged into one span.
- `lxml` is used if installed (it tolerates truncated files); otherwise the standard library parser is used, which needs well-formed input.
- The output is checked for well-formedness before it is written.

## Evaluation

Evaluation is **user-based**. There is no automatic accuracy score against a fixed gold standard, because there is no single correct interpretation of a literary passage.

**Protocol**

1. Participants (for example classmates) create accounts and annotate passages of their choice.
2. Each analysis is randomly assigned to the **baseline** or **learning** variant, and participants are not told which.
3. Participants accept, reject, or edit suggestions and finish with the star rating and optional comment.
4. The questionnaire captures overall satisfaction.
5. The **Stats** page aggregates results per variant:

| Metric | Meaning |
| --- | --- |
| `reviewed` | Suggestions that received a decision |
| `kept` / `acceptance_pct` | Accepted or edited suggestions, and their share |
| `metaphors_kept`, `themes_kept` | Accepted or edited suggestions by category |
| `mean_reward` | Average reward (+1 / +0.5 / −1) |
| `avg_stars` | Average satisfaction rating per variant |

All results can be exported straight from the SQLite database (see [Data model](#data-model)).

## Unit tests

The 13 unit tests cover keyword matching and evidence offsets, evaluation metrics, account validation, favorite ownership, personal feedback examples, undo and reward restoration, user-scoped label reranking, and XML import/replacement. They use Python's standard library and a temporary SQLite database, so they do not need a Groq API key or a running Streamlit server.

```bash
python3 -m unittest discover -s tests -v
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | *(required)* | Groq API key. Can also come from the host's secrets manager or Streamlit Secrets |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model used for annotation |
| `LITERARYLENS_DB` | `data/literarylens.sqlite3` | Path to the SQLite database |

Model call settings: `temperature=0`, up to 3,000 completion tokens, strict JSON-schema structured output.

## Data model

All data lives in one SQLite file (`storage.py`):

| Table | Contents |
| --- | --- |
| `users` | Email (case-insensitive, unique), salt, password hash, hashing scheme |
| `favorites` | Title, author, accepted themes and metaphors, owner |
| `suggestions` | Every suggestion with status, final label, reason, reward, and whether examples were used (A/B flag) |
| `streamlit_feedback` | Append-only log of accept, reject, edit, and undo actions, including optional rejection reasons |
| `gold_annotations` | Imported gold spans with source, document id, text, offsets, category, label |
| `ratings` | Star ratings and comments per analysis |

## Flask alternative

The repository also includes a Flask UI:

```bash
flask --app app run --debug
```

It reads the same `.env` key and saves analyses and feedback to `data/literarylens.sqlite3`.

## English keyword baseline

The deterministic baseline matches English phrases for a small set of themes and emotions. It returns labels, evidence, and character offsets. It does not understand context, irony, negation, or metaphors, so use it only as a simple comparison system.

```bash
python3 -m baseline.cli annotate "In the empty room, she felt lonely and sad."
python3 -m baseline.cli evaluate --gold data/demo/test.jsonl
```

>>>>>>> origin/main
The JSONL examples are synthetic demonstrations, not an academic gold standard. Each line contains an `id`, `text`, and `gold` list of `{category, label}` pairs. The evaluator reports micro precision, recall, and F1, along with per-category scores.

## Project structure

```
.
├── streamlit_app.py     # Main interface: auth, annotate, favorites, dataset, stats
├── storage.py           # SQLite: accounts, favorites, feedback, rewards, gold data, A/B stats
├── ai/
│   └── groq_client.py   # Groq call, JSON schema, evidence validation
<<<<<<< HEAD
├── convert_vuamc.py     # VUAMC (TEI XML) → inline-tag XML for the Dataset page
├── app.py, templates/   # Flask alternative
├── baseline/            # Deterministic keyword baseline and evaluation
=======
├── Convert_vuamc.py     # VUAMC (TEI XML) → inline-tag XML for the Dataset page
├── app.py, templates/   # Flask alternative
├── baseline/            # Deterministic keyword baseline and evaluation
├── tests/               # Unit tests for baseline, evaluation, and storage
>>>>>>> origin/main
├── data/
│   ├── demo/            # English development and test examples
│   └── literarylens.sqlite3   # Created at runtime
├── requirements.txt
└── .env.example
```

## Privacy and security

- The passage is sent to Groq for analysis. **Avoid personal data and submit only text you have the right to use.**
- Passwords are stored as salted **PBKDF2-HMAC-SHA256** hashes (600,000 iterations). Accounts from the first version (scrypt) can still sign in.
- Passwords must be 10–128 characters.
- Favorites are scoped to the signed-in user for reading, updating, and deleting.
- Favorites saved by earlier versions without accounts remain unassigned and are not shown to new accounts.
- User-provided text is HTML-escaped before it is rendered with highlights.
- For hosted deployments, provide `GROQ_API_KEY` through an environment variable or the host's secrets manager. Never commit `.env`.

## Limitations

- Accounts are local to this app database. There is no email verification or password reset.
- Annotation is English-only by design.
- Confidence values are model estimates, not probabilities of correctness.
<<<<<<< HEAD
- Feedback is logged per suggestion, but not per user in the learning examples, so one user's decisions can influence another's suggestions.
- The A/B split is random per analysis, not per user.
=======
- Personal feedback examples and label reranking are scoped to the signed-in user; imported gold annotations are shared across users.
- A/B statistics aggregate across users, while the A/B split is random per analysis rather than per user.
>>>>>>> origin/main
- Small samples produce noisy A/B results; interpret early statistics with care.
- SQLite is suited to a small group of concurrent users, not large-scale deployment.

## Roadmap

**Interface**
- [x] Text highlighting with a color legend
- [x] Accept / reject buttons, with an optional rejection reason
- [x] English-only interface
- [x] Accounts and per-user favorites
- [x] Satisfaction rating form

**Data and annotation**
- [x] Gold annotation database with XML import
- [x] VUAMC converter
- [x] Larger curated set of themes and metaphors

**Learning**
- [x] Reward-based learning from accept / edit / reject
- [x] A/B comparison of baseline vs. learning
- [ ] Classical NLP pipeline (spaCy/NLTK: stemming, lemmatization, stopword removal) for themes
- [ ] Lemma-based metaphor identification

**Evaluation and documentation**
- [ ] User study with classmates
- [ ] Final questionnaire analysis
<<<<<<< HEAD
- [ ] Team, feasibility, and semantic-map documentation
=======
- [ ] Team, feasibility, and semantic-map documentation
>>>>>>> origin/main
