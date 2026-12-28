# PersonalWritingAgent

A local-first Streamlit writing workspace that describes your writing samples, saves a reusable JSON profile, and uses a local Ollama model to help you interpret assignments, outline, draft from your ideas, or revise your text. Generated material is labeled as a working suggestion and should be reviewed by you.

## Requirements

- Python 3.10 or newer
- Ollama installed and running locally
- A local model, for example `llama3.2:3b`
- No API keys or paid API access

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
ollama serve
```

In another terminal, from this folder:

```bash
source .venv/bin/activate
streamlit run app.py
```

If Ollama is unavailable, the app explains how to start it. The model dropdown is a text field; use a model shown by `ollama list`.

## Modules

- `brain.py`: local Ollama API, prompt assembly, and readable errors
- `style_engine.py`: sample statistics, descriptive observations, and short retrieval excerpts
- `memory.py`: local JSON profile persistence in `data/style_profile.json`
- `document_engine.py`: TXT, DOCX, and PDF text extraction
- `evaluation.py`: basic clarity/organization checks and rough phrase-based requirement coverage
- `app.py`: Style Lab, Assignment Workspace, and Evaluation interface

The style profile is context and retrieval data, not fine-tuning or permanent model learning. The evaluator is heuristic and does not determine assignment quality. Google Docs support is not implemented in this MVP; a future integration should use the official Docs API, OAuth with narrow scopes, and a user review step before applying changes. The MVP does not submit assignments.

## Tests

Run the included unit tests with `python -m unittest discover -s tests -v`.
# Writing-imitator
