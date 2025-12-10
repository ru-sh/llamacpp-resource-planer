import express from 'express';
import cors from 'cors';
import { gguf } from '@huggingface/gguf';
import { promises as fs } from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = 3001;

app.use(cors());
app.use(express.json());

/**
 * Parse a local GGUF file and return complete metadata
 */
app.post('/api/parse-gguf', async (req, res) => {
  try {
    const { filePath } = req.body;

    if (!filePath) {
      return res.status(400).json({ error: 'filePath is required' });
    }

    console.log(`Parsing GGUF file: ${filePath}`);

    // Get file stats (size)
    const stats = await fs.stat(filePath);
    const fileSizeGB = stats.size / (1024 ** 3);

    console.log(`File size: ${fileSizeGB.toFixed(2)} GB`);

    // Parse GGUF file
    const parsed = await gguf(`file://${filePath}`, { allowLocalFile: true });

    // Extract metadata
    const metadata = parsed.metadata;
    const tensorInfos = parsed.tensorInfos;

    // Get architecture
    const architecture = metadata['general.architecture'];

    // Extract relevant config fields based on architecture
    const config = {};

    // Common fields
    const fieldMappings = {
      num_hidden_layers: [`${architecture}.block_count`, 'llama.block_count', 'gpt2.block_count'],
      hidden_size: [`${architecture}.embedding_length`, 'llama.embedding_length'],
      num_attention_heads: [`${architecture}.attention.head_count`, 'llama.attention.head_count'],
      num_key_value_heads: [`${architecture}.attention.head_count_kv`, 'llama.attention.head_count_kv'],
      vocab_size: ['tokenizer.ggml.token_count', `${architecture}.vocab_size`],
      intermediate_size: [`${architecture}.feed_forward_length`, 'llama.feed_forward_length'],
      context_length: [`${architecture}.context_length`, 'llama.context_length'],
      // MoE fields
      expert_count: [`${architecture}.expert_count`, 'llama.expert_count'],
      expert_used_count: [`${architecture}.expert_used_count`, 'llama.expert_used_count'],
      expert_feed_forward_length: [`${architecture}.expert_feed_forward_length`, 'llama.expert_feed_forward_length'],
    };

    // Extract config values
    for (const [key, possibleKeys] of Object.entries(fieldMappings)) {
      for (const metaKey of possibleKeys) {
        if (metaKey in metadata) {
          config[key] = metadata[metaKey];
          break;
        }
      }
    }

    // Detect MoE from tensor patterns if not in metadata
    let isMoE = !!config.expert_count;
    let detectedExpertCount = config.expert_count || null;
    let detectedExpertFFNLength = config.expert_feed_forward_length || null;

    if (!isMoE) {
      // Scan tensors for MoE patterns
      for (const tensor of tensorInfos) {
        if (tensor.name.includes('_exps.weight') || tensor.name.includes('_exps.bias')) {
          isMoE = true;
          // Try to get expert count from tensor shape
          if (tensor.shape && tensor.shape.length >= 3) {
            const lastDim = tensor.shape[tensor.shape.length - 1];
            detectedExpertCount = Number(lastDim);

            // Get FFN length
            if (tensor.name.includes('ffn_up_exps') || tensor.name.includes('ffn_gate_exps')) {
              detectedExpertFFNLength = Number(tensor.shape[1]);
            }
          }
          break;
        }
      }

      if (isMoE) {
        config.expert_count = detectedExpertCount;
        config.expert_feed_forward_length = detectedExpertFFNLength;
        if (!config.expert_used_count) {
          config.expert_used_count = 2; // Default top-2 routing
        }
      }
    }

    // Get quantization from metadata or filename
    let quantization = 'F16';
    if (metadata['general.file_type']) {
      const fileType = metadata['general.file_type'];
      const quantMap = {
        0: 'F32', 1: 'F16',
        2: 'Q4_0', 3: 'Q4_1',
        6: 'Q5_0', 7: 'Q5_1',
        8: 'Q8_0',
        10: 'Q2_K', 11: 'Q3_K_S', 12: 'Q3_K_M', 13: 'Q3_K_L',
        14: 'Q4_K_S', 15: 'Q4_K_M',
        16: 'Q5_K_S', 17: 'Q5_K_M',
        18: 'Q6_K'
      };
      quantization = quantMap[fileType] || 'Unknown';
    }

    // Try to extract from filename as fallback
    const fileName = path.basename(filePath);
    const quantMatch = fileName.match(/[-_](Q\d_K_[A-Z]+|Q\d_\d|F\d+|BF\d+)/i);
    if (quantMatch && quantization === 'Unknown') {
      quantization = quantMatch[1].toUpperCase();
    }

    // Build response
    const response = {
      source: 'local',
      filePath,
      fileName,
      fileSizeGB,
      architecture,
      quantization,
      config,
      isMoE,
      tensorCount: tensorInfos.length,
      metadata: {
        general: {
          name: metadata['general.name'],
          architecture: metadata['general.architecture'],
          quantized_by: metadata['general.quantized_by'],
        },
        config
      }
    };

    console.log('Parsed successfully:', {
      architecture,
      layers: config.num_hidden_layers,
      hiddenSize: config.hidden_size,
      isMoE,
      experts: config.expert_count,
      quantization,
      size: `${fileSizeGB.toFixed(2)} GB`
    });

    res.json(response);

  } catch (error) {
    console.error('Error parsing GGUF file:', error);
    res.status(500).json({
      error: 'Failed to parse GGUF file',
      details: error.message,
      stack: error.stack
    });
  }
});

/**
 * List GGUF files in a directory
 */
app.post('/api/list-gguf', async (req, res) => {
  try {
    const { directory } = req.body;

    if (!directory) {
      return res.status(400).json({ error: 'directory is required' });
    }

    console.log(`Listing GGUF files in: ${directory}`);

    const files = await fs.readdir(directory);
    const ggufFiles = [];

    for (const file of files) {
      if (file.endsWith('.gguf') || file.endsWith('.GGUF')) {
        const filePath = path.join(directory, file);
        const stats = await fs.stat(filePath);

        ggufFiles.push({
          name: file,
          path: filePath,
          size: stats.size,
          sizeGB: (stats.size / (1024 ** 3)).toFixed(2),
          modified: stats.mtime
        });
      }
    }

    ggufFiles.sort((a, b) => b.modified - a.modified);

    res.json({ files: ggufFiles });

  } catch (error) {
    console.error('Error listing files:', error);
    res.status(500).json({
      error: 'Failed to list files',
      details: error.message
    });
  }
});

/**
 * Health check endpoint
 */
app.get('/api/health', (req, res) => {
  res.json({ status: 'ok', mode: 'local' });
});

app.listen(PORT, () => {
  console.log(`🚀 GGUF Parser Server running on http://localhost:${PORT}`);
  console.log(`📁 Ready to parse local GGUF files`);
});
