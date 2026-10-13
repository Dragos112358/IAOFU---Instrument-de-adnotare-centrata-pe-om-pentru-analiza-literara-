# LiteraryLens

LiteraryLens is a human-centered literary annotation MVP. It suggests themes, metaphors, and emotions in English passages; the reader decides which suggestions to keep.

## Streamlit app with Groq

Requires Python 3.10+ and a Groq API key.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your key to `.env` as `GROQ_API_KEY=...`, then start the app:

```bash
streamlit run streamlit_app.py
```

The app highlights the full passage, provides a color legend, and lets the reader accept, reject, or edit each suggestion. Rejecting opens an optional reason dialog; decisions and reasons are saved to the local SQLite database. Undo is available for the latest change. Add the work title and author to save accepted themes and metaphors to the persistent Favorites page. The Groq model is `openai/gpt-oss-20b` by default; override it with `GROQ_MODEL`.

Create an account or sign in to keep favorites private to that account. Passwords are stored as salted PBKDF2-HMAC-SHA256 hashes. Accounts are local to this app database; this MVP does not include email verification or password reset. Favorites saved by earlier versions without accounts remain unassigned and are not automatically shown to a new account.

The passage is sent to Groq for analysis. Avoid personal data and submit only text you have the right to use. For hosted deployments, provide `GROQ_API_KEY` as an environment variable or through the host's secrets manager. Streamlit reads `GROQ_API_KEY` from Streamlit Secrets as well.

Groq docs: [Chat Completions](https://console.groq.com/docs/text-chat), [Structured Outputs](https://console.groq.com/docs/structured-outputs), and [available models](https://console.groq.com/docs/models).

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

The JSONL examples are synthetic demonstrations, not an academic gold standard. Each line contains an `id`, `text`, and `gold` list of `{category, label}` pairs. The evaluator reports micro precision, recall, and F1, along with per-category scores.

## Project structure

- `streamlit_app.py`: minimal interactive interface.
- `storage.py`: persistent favorites and review feedback storage.
- `app.py` and `templates/`: Flask alternative.
- `ai/groq_client.py`: Groq integration and evidence validation.
- `baseline/`: deterministic keyword baseline and evaluation.
- `data/demo/`: English development and test examples.
