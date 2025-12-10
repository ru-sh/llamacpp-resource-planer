import { gguf } from '@huggingface/gguf';
import type { GGUFParseOutput, MetadataValue } from '@huggingface/gguf';

export interface GGUFArchitectureInfo {
  numLayers: number | null;
  hiddenSize: number | null;
  numAttentionHeads: number | null;
  numKeyValueHeads: number | null;
  vocabSize: number | null;
  intermediateSize: number | null;
  contextLength: number | null;
  architecture: string | null;
  modelType: string | null;
  // Mixture of Experts (MoE) specific fields
  expertCount: number | null;
  expertUsedCount: number | null;
  expertFeedForwardLength: number | null;
}

export class GGUFParserService {
  /**
   * Parse GGUF file from a URL and extract architecture information
   */
  async parseGGUFFromUrl(url: string): Promise<GGUFArchitectureInfo> {
    try {
      console.log(`Parsing GGUF file from URL: ${url}`);

      // Parse the GGUF file
      const parsedGGUF: GGUFParseOutput = await gguf(url);

      console.log('GGUF metadata keys:', Object.keys(parsedGGUF.metadata));

      // Cast metadata to a more flexible type for easier access
      const metadata = parsedGGUF.metadata as any as Record<string, MetadataValue>;

      // Extract architecture information from metadata
      const info: GGUFArchitectureInfo = {
        numLayers: this.extractNumber(metadata, [
          'llama.block_count',
          'gpt2.block_count',
          'phi2.block_count',
          'mistral.block_count',
          'gemma.block_count',
          'qwen2.block_count',
          'glm4moe.block_count',
          'glm.block_count',
          'chatglm.block_count'
        ]),
        hiddenSize: this.extractNumber(metadata, [
          'llama.embedding_length',
          'gpt2.embedding_length',
          'phi2.embedding_length',
          'mistral.embedding_length',
          'gemma.embedding_length',
          'qwen2.embedding_length',
          'glm4moe.embedding_length',
          'glm.embedding_length',
          'chatglm.embedding_length'
        ]),
        numAttentionHeads: this.extractNumber(metadata, [
          'llama.attention.head_count',
          'gpt2.attention.head_count',
          'phi2.attention.head_count',
          'mistral.attention.head_count',
          'gemma.attention.head_count',
          'qwen2.attention.head_count',
          'glm4moe.attention.head_count',
          'glm.attention.head_count',
          'chatglm.attention.head_count'
        ]),
        numKeyValueHeads: this.extractNumber(metadata, [
          'llama.attention.head_count_kv',
          'gpt2.attention.head_count_kv',
          'phi2.attention.head_count_kv',
          'mistral.attention.head_count_kv',
          'gemma.attention.head_count_kv',
          'qwen2.attention.head_count_kv',
          'glm4moe.attention.head_count_kv',
          'glm.attention.head_count_kv',
          'chatglm.attention.head_count_kv'
        ]),
        vocabSize: this.extractNumber(metadata, [
          'tokenizer.ggml.token_count',
          'llama.vocab_size',
          'gpt2.vocab_size',
          'glm4moe.vocab_size',
          'glm.vocab_size',
          'chatglm.vocab_size'
        ]),
        intermediateSize: this.extractNumber(metadata, [
          'llama.feed_forward_length',
          'gpt2.feed_forward_length',
          'phi2.feed_forward_length',
          'mistral.feed_forward_length',
          'gemma.feed_forward_length',
          'qwen2.feed_forward_length',
          'glm4moe.feed_forward_length',
          'glm.feed_forward_length',
          'chatglm.feed_forward_length'
        ]),
        contextLength: this.extractNumber(metadata, [
          'llama.context_length',
          'gpt2.context_length',
          'phi2.context_length',
          'mistral.context_length',
          'gemma.context_length',
          'qwen2.context_length',
          'glm4moe.context_length',
          'glm.context_length',
          'chatglm.context_length'
        ]),
        architecture: this.extractString(metadata, ['general.architecture']),
        modelType: this.extractString(metadata, ['general.type']),
        // MoE-specific fields
        expertCount: this.extractNumber(metadata, [
          'glm4moe.expert_count',
          'llama.expert_count',
          'mistral.expert_count',
          'qwen2.expert_count'
        ]),
        expertUsedCount: this.extractNumber(metadata, [
          'glm4moe.expert_used_count',
          'llama.expert_used_count',
          'mistral.expert_used_count',
          'qwen2.expert_used_count'
        ]),
        expertFeedForwardLength: this.extractNumber(metadata, [
          'glm4moe.expert_feed_forward_length',
          'llama.expert_feed_forward_length',
          'mistral.expert_feed_forward_length',
          'qwen2.expert_feed_forward_length'
        ])
      };

      console.log('Extracted architecture info:', info);

      return info;
    } catch (error) {
      console.error('Error parsing GGUF file:', error);
      throw error;
    }
  }

  /**
   * Extract a number value from metadata, trying multiple possible keys
   */
  private extractNumber(
    metadata: Record<string, MetadataValue>,
    keys: string[]
  ): number | null {
    for (const key of keys) {
      if (key in metadata) {
        const value = metadata[key];
        if (typeof value === 'number') {
          return value;
        }
        // Try to parse if it's a string
        if (typeof value === 'string') {
          const parsed = parseInt(value, 10);
          if (!isNaN(parsed)) {
            return parsed;
          }
        }
        // Try to convert bigint
        if (typeof value === 'bigint') {
          return Number(value);
        }
      }
    }
    return null;
  }

  /**
   * Extract a string value from metadata, trying multiple possible keys
   */
  private extractString(
    metadata: Record<string, MetadataValue>,
    keys: string[]
  ): string | null {
    for (const key of keys) {
      if (key in metadata) {
        const value = metadata[key];
        if (typeof value === 'string') {
          return value;
        }
      }
    }
    return null;
  }

  /**
   * Detect tensor names and patterns from GGUF file
   * This can be used to understand the model's layer structure
   */
  async detectTensorPatterns(url: string): Promise<{
    layerPattern: string | null;
    maxLayer: number | null;
    tensorTypes: Set<string>;
  }> {
    try {
      const parsedGGUF: GGUFParseOutput = await gguf(url);

      const tensorTypes = new Set<string>();
      let maxLayer = -1;
      let layerPattern: string | null = null;

      // Analyze tensor names to detect patterns
      for (const tensorInfo of parsedGGUF.tensorInfos) {
        const name = tensorInfo.name;

        // Extract layer number patterns (e.g., "blk.0", "model.layers.0")
        const blkMatch = name.match(/blk\.(\d+)/);
        const layersMatch = name.match(/layers\.(\d+)/);

        if (blkMatch) {
          const layer = parseInt(blkMatch[1], 10);
          maxLayer = Math.max(maxLayer, layer);
          layerPattern = 'blk';
        } else if (layersMatch) {
          const layer = parseInt(layersMatch[1], 10);
          maxLayer = Math.max(maxLayer, layer);
          layerPattern = 'layers';
        }

        // Extract tensor type (e.g., "ffn_up", "attn_q", etc.)
        const parts = name.split('.');
        const type = parts[parts.length - 1];
        tensorTypes.add(type);
      }

      return {
        layerPattern,
        maxLayer: maxLayer >= 0 ? maxLayer : null,
        tensorTypes
      };
    } catch (error) {
      console.error('Error detecting tensor patterns:', error);
      throw error;
    }
  }
}

export const ggufParserService = new GGUFParserService();
