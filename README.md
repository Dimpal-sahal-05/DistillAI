# DistillAI — AI Text Summarizer

A web app that summarizes dialogues and long text using a fine-tuned **T5** model from Hugging Face Transformers. The backend is built with **FastAPI** and the frontend is plain HTML, CSS and JavaScript.

## Features

- Summarizes pasted dialogues or text with a fine-tuned T5 model
- FastAPI backend with a `/summarize/` REST endpoint
- Dark glass-style UI with an animated background and a tilt effect on the card
- Live character counter, Sample, Clear and Copy buttons
- Uses GPU (CUDA) or Apple Silicon (MPS) automatically if available, otherwise CPU

## Tech Stack

| Layer    | Tools                                  |
|----------|----------------------------------------|
| Model    | T5 (Hugging Face Transformers), PyTorch |
| Backend  | FastAPI, Uvicorn, Pydantic             |
| Frontend | HTML, CSS, JavaScript, Vanta.js        |

## Project Structure

```
Test app/
├── app.py                  # FastAPI server + model inference
├── index.html              # Frontend page
├── style.css               # Styling
├── saved_summary_model/    # Fine-tuned T5 model and tokenizer files
├── .gitignore
└── README.md
```

## Setup

1. **Clone the repo**
   ```bash
   git clone <Dimpal-sahal-05>
   cd "Test app"
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # macOS / Linux
   ```

3. **Install dependencies**
   ```bash
   pip install fastapi uvicorn torch transformers sentencepiece protobuf
   ```

4. **Add the model**
   Put your fine-tuned model files in the `saved_summary_model/` folder
   (`config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, etc.).
   The weights are not stored in this repo because they are large.

## Run

```bash
uvicorn app:app --reload
```

Then open **http://127.0.0.1:8000** in your browser.

## API

### `POST /summarize/`

Request:
```json
{ "dialogue": "Alex: Have you tried the new AI coding assistant? Sam: Yes, ..." }
```

Response:
```json
{ "summary": "..." }
```

Quick test with curl:
```bash
curl -X POST http://127.0.0.1:8000/summarize/ \
  -H "Content-Type: application/json" \
  -d '{"dialogue": "Alex: Hi! Sam: Hello, how are you?"}'
```

## Troubleshooting

- **`ERR_CONNECTION_REFUSED` / "Failed to fetch"**: the server is not running. Check the terminal for errors. It should end with `Application startup complete.`
- **`OMP Error #15` on Windows**: already handled in `app.py` by setting `KMP_DUPLICATE_LIB_OK=TRUE` before importing `torch`.
- **`405 Method Not Allowed`**: the page was opened from a static server (such as VS Code Live Server) instead of FastAPI. The frontend sends requests to `http://127.0.0.1:8000` in that case, so make sure the FastAPI server is running.
- **Model fails to load**: make sure `saved_summary_model/` is in the same folder as `app.py` and contains the weights file.

## Notes

- The input is truncated to 512 tokens (the model's maximum length).
- Text is lowercased before inference. Keep this consistent with how the model was trained.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
 