# Local File Mode

The Llama Resource Planner now supports **Local File Mode** for precise analysis of GGUF files stored on your disk!

## Why Local File Mode?

- **100% accurate** - reads exact file sizes and metadata directly from your files
- **Complete information** - inspects all tensors, layers, and quantization details
- **Fast** - no network calls or API rate limits
- **Offline** - works without internet connection
- **Reliable** - no dependency on HuggingFace API changes

## Setup

### 1. Start the Backend Server

The local file mode requires a Node.js backend server to read GGUF files from disk.

```bash
# In the llama-resource-planner directory
yarn server
```

You should see:
```
🚀 GGUF Parser Server running on http://localhost:3001
📁 Ready to parse local GGUF files
```

### 2. Run the Frontend (in a separate terminal)

```bash
yarn dev
```

Or run both at once:
```bash
yarn dev:full
```

## Usage

### 1. Switch to Local File Mode

In the Model Selection panel, toggle from **HuggingFace** to **Local File**.

You'll see a green dot (●) when the backend is online.

### 2. Enter File Path

Enter the full path to your local GGUF file:

```
/home/user/models/MiniMax-M2-UD-Q4_K_XL-00001-of-00003.gguf
```

### 3. Parse

Click **Parse** to analyze the file. The planner will:

- ✓ Read exact file size
- ✓ Parse GGUF metadata
- ✓ Detect architecture (layers, hidden size, etc.)
- ✓ Auto-detect MoE (Mixture of Experts) from tensor patterns
- ✓ Extract quantization information

## API Endpoints

The backend server provides:

### `POST /api/parse-gguf`

Parse a single GGUF file.

**Request:**
```json
{
  "filePath": "/path/to/model.gguf"
}
```

**Response:**
```json
{
  "source": "local",
  "filePath": "/path/to/model.gguf",
  "fileName": "model.gguf",
  "fileSizeGB": 122.58,
  "architecture": "minimax-m2",
  "quantization": "Q4_K_XL",
  "config": {
    "num_hidden_layers": 62,
    "hidden_size": 3072,
    "expert_count": 256,
    ...
  },
  "isMoE": true,
  "tensorCount": 15486
}
```

### `POST /api/list-gguf`

List all GGUF files in a directory.

**Request:**
```json
{
  "directory": "/path/to/models"
}
```

**Response:**
```json
{
  "files": [
    {
      "name": "model.gguf",
      "path": "/path/to/models/model.gguf",
      "size": 131601719296,
      "sizeGB": "122.58",
      "modified": "2025-12-09T10:30:00.000Z"
    }
  ]
}
```

### `GET /api/health`

Check if the backend is running.

**Response:**
```json
{
  "status": "ok",
  "mode": "local"
}
```

## Features Detected

The local file parser automatically detects:

- **Architecture**: llama, mistral, qwen2, gemma, phi2, glm4moe, minimax-m2, etc.
- **Quantization**: F32, F16, Q4_0, Q4_1, Q4_K_S, Q4_K_M, Q5_K_S, Q5_K_M, Q6_K, Q8_0, etc.
- **Model Config**: layers, hidden size, attention heads, vocab size, intermediate size
- **MoE Models**: Expert count, routing strategy, expert FFN length
- **Context Length**: Maximum sequence length
- **Exact File Size**: Byte-accurate measurements

## MoE Detection

For Mixture of Experts models, the parser:

1. Checks GGUF metadata for `expert_count` fields
2. Falls back to tensor pattern analysis:
   - Detects `_exps.weight` tensors
   - Infers expert count from tensor shapes
   - Identifies router tensors (`ffn_gate_inp`)
   - Extracts expert FFN dimensions

This ensures accurate MoE detection even when metadata is incomplete!

## Troubleshooting

### Backend Offline

If you see "(Backend offline)":

1. Make sure the server is running: `yarn server`
2. Check that port 3001 is not in use
3. Verify Node.js version >= 18

### File Not Found

- Use absolute paths, not relative paths
- Check file permissions (must be readable)
- Ensure file extension is `.gguf` or `.GGUF`

### Parse Error

- Verify the file is a valid GGUF file
- Check for file corruption
- Ensure you have enough RAM to parse large files

## Comparison: HuggingFace vs Local Mode

| Feature | HuggingFace Mode | Local File Mode |
|---------|------------------|-----------------|
| **Accuracy** | Depends on API | 100% accurate |
| **Speed** | Network latency | Instant |
| **File Size** | Sometimes incomplete | Exact bytes |
| **MoE Detection** | May need fallbacks | Always accurate |
| **Offline Support** | No | Yes |
| **Browse Models** | Yes | No |
| **Setup** | None | Backend server |

## Best Practice

Use **both** modes strategically:

1. **HuggingFace mode** - Browse and discover models before downloading
2. **Local file mode** - Precise analysis of downloaded models for production planning

---

Happy planning! 🚀
