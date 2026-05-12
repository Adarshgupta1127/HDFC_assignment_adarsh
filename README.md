# Sunrise AMC - Voice + Generative AI Assignment

Simple end-to-end prototype using only open-source local tools.

## 1. Project Structure

- `input/` -> place assignment inputs here
  - `SunriseAMC_FAQ.pdf`
  - `investor_sample.mp3`
- `data/` -> local runtime data (Chroma DB)
- `output/` -> generated outputs (JSON)
- `src/` -> Python source code

## 2. Setup

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

Install and start Ollama, then pull a model:

```bash
ollama pull llama3.1:8b
ollama serve
```

## 3. Run Full Pipeline (Single Command)

```bash
python -m src.main
```

## 4. Outputs

- `output/transcript.json`
- `output/rag_answer.json`
- `output/pipeline_output.json`

## 5. Optional: Run Parts Separately

```bash
python -m src.transcribe
python -m src.ingest
```

## 6. Notes

- All data stays local.
- No paid APIs used.
- If your machine struggles with `llama3.1:8b`, update `OLLAMA_MODEL` in `src/config.py` to a smaller local model.
