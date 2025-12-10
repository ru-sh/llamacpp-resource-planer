import { hfService } from './huggingface';
import { ggufParserService } from './ggufParser';
import type { ModelMetadata, ModelInfo, HardwareSpec } from '../types';

// Constant for KV cache memory calculation
// This is per token, per layer, for both key and value tensors
// The actual multiplier depends on the precision used for KV cache
const KV_CACHE_BYTES: Record<string, number> = {
  'F16': 2,  // 16-bit float: 2 bytes per element
  'Q8_0': 1, // 8-bit quantized: 1 byte per element (approximate)
  'Q4_0': 0.5, // 4-bit quantized: 0.5 bytes per element
};

export class ModelService {
  // Extract quantization from model ID (e.g., 'unsloth/MiniMax-M2-GGUF:Q4_K_XL' -> 'Q4_K_XL')
  private extractQuantization(modelId: string): string {
    const parts = modelId.split(':');
    return parts.length > 1 ? parts[1] : 'unknown';
  }

  // Estimate model size based on architecture and quantization
  private estimateModelSize(metadata: ModelMetadata, quantization: string): number {
    // Extract model architecture parameters
    const config = metadata.config || {};
    const hiddenSize = config.hidden_size || 4096;
    const numLayers = config.num_hidden_layers || 32;
    const vocabSize = config.vocab_size || 32000;
    const intermediateSize = config.intermediate_size || 11008;

    // MoE (Mixture of Experts) parameters
    const expertCount = config.expert_count || null;
    const expertUsedCount = config.expert_used_count || null;
    const expertFeedForwardLength = config.expert_feed_forward_length || intermediateSize;

    const isMoE = expertCount !== null && expertCount > 0;

    // Calculate parameter count
    // Rough estimate based on transformer architecture
    let paramCount = 0;

    // Embedding layer
    paramCount += vocabSize * hiddenSize;

    // Transformer layers
    // Self-attention: Q, K, V projections + output projection
    paramCount += numLayers * (3 * hiddenSize * hiddenSize + hiddenSize * hiddenSize);

    // MLP/FFN layers
    if (isMoE) {
      // For MoE: multiple experts per layer
      // GLM uses gated FFN (like LLaMA): gate + up + down projections
      // Each expert has: gate (h->ffn) + up (h->ffn) + down (ffn->h)
      const paramsPerExpert = 3 * expertFeedForwardLength * hiddenSize;
      paramCount += numLayers * expertCount * paramsPerExpert;

      // Router/gating network per layer: hidden_size -> expert_count
      paramCount += numLayers * hiddenSize * expertCount;

      console.log(`MoE detected: ${expertCount} experts per layer, ${expertUsedCount || 'unknown'} used per token`);
      console.log(`Expert FFN length: ${expertFeedForwardLength}, params per expert: ${paramsPerExpert.toLocaleString()}`);
    } else {
      // Standard FFN: up, down, gate projections
      paramCount += numLayers * (intermediateSize * hiddenSize + hiddenSize * intermediateSize);
    }

    // LayerNorms
    paramCount += numLayers * 2 * hiddenSize;

    // Final layer norm
    paramCount += hiddenSize;

    // Output projection (tied with embedding)
    // Typically tied, so we don't double count

    // Convert to bytes based on quantization
    // Different quantization schemes have different average bits per parameter
    const bytesPerParam = this.getQuantizationBytes(quantization);

    return paramCount * bytesPerParam;
  }

  private getQuantizationBytes(quantization: string): number {
    // Estimate bytes per parameter based on quantization type
    // These are approximate values
    if (quantization.includes('Q4')) return 0.5;  // 4-bit
    if (quantization.includes('Q5')) return 0.625; // 5-bit
    if (quantization.includes('Q6')) return 0.75; // 6-bit
    if (quantization.includes('Q8')) return 1.0;  // 8-bit
    return 2.0; // default to F16
  }

  // Calculate KV cache size based on context length and hardware specs
  private calculateKVCacheSize(
    metadata: ModelMetadata,
    contextSize: number,
    kvCachePrecision: string = 'F16'
  ): number {
    const config = metadata.config || {};
    const hiddenSize = config.hidden_size || 4096;
    const numLayers = config.num_hidden_layers || 32;
    const numHeads = config.num_attention_heads || 32;
    const numKeyValueHeads = config.num_key_value_heads || numHeads;

    // KV cache stores key and value tensors for each token
    // Each tensor has shape [seq_len, num_heads, head_dim]
    const headDim = hiddenSize / numHeads;

    // Total elements in KV cache = 2 (key & value) * seq_len * num_layers * num_heads * head_dim
    // But with GQA/MQA, num_heads for KV might be different
    const kvElements = 2 * contextSize * numLayers * numKeyValueHeads * headDim;

    // Multiply by bytes per element based on precision
    const bytesPerElement = KV_CACHE_BYTES[kvCachePrecision] || 2;

    return kvElements * bytesPerElement;
  }

  // Calculate total memory requirement for a model
  public calculateMemoryRequirements(
    metadata: ModelMetadata,
    modelId: string,
    hardware: HardwareSpec,
    contextSize: number = 2048,
    kvCachePrecision: string = 'F16'
  ): {
    modelSize: number,  // in GB
    kvCacheSize: number, // in GB
    total: number,      // in GB
    recommended: boolean
  } {
    const quantization = this.extractQuantization(modelId);
    const modelSize = this.estimateModelSize(metadata, quantization) / (1024 ** 3); // Convert to GB
    const kvCacheSize = this.calculateKVCacheSize(metadata, contextSize, kvCachePrecision) / (1024 ** 3); // Convert to GB
    const total = modelSize + kvCacheSize;

    // Check if model can fit in available memory
    // Prefer GPU for model weights if available
    const gpuMemory = hardware.gpuVram * hardware.gpuCount;
    const systemMemory = hardware.systemRam;

    // Assume we can use GPU for weights if available, otherwise CPU
    const availableMemory = gpuMemory > 0 ? gpuMemory : systemMemory;
    const recommended = total * 1.1 <= availableMemory; // Include 10% overhead

    return {
      modelSize,
      kvCacheSize,
      total,
      recommended
    };
  }

  // Get model information including metadata and estimated size
  public async getModelInfo(modelId: string): Promise<ModelInfo> {
    try {
      // Extract quantization from model ID
      const quantization = this.extractQuantization(modelId);

      // Get base model ID without quantization
      const baseModelId = modelId.split(':')[0];

      // Fetch model metadata
      const { metadata } = await hfService.getModelInfo(baseModelId);

      // Get GGUF files from siblings (contains all files recursively)
      const siblings = metadata.siblings || [];
      const ggufFiles = siblings.filter(file => {
        const filename = file.rfilename || '';
        return filename.endsWith('.gguf') || filename.endsWith('.GGUF');
      });

      // Try to parse GGUF file metadata for accurate layer information
      try {
        const ggufFile = await hfService.findGGUFFileForQuantization(baseModelId, quantization, metadata);
        if (ggufFile) {
          console.log(`Found GGUF file: ${ggufFile.fileName}`);
          console.log(`Parsing GGUF metadata from: ${ggufFile.url}`);

          const ggufInfo = await ggufParserService.parseGGUFFromUrl(ggufFile.url);

          // Update metadata config with parsed GGUF information
          if (!metadata.config) {
            metadata.config = {};
          }

          if (ggufInfo.numLayers !== null) {
            console.log(`Detected ${ggufInfo.numLayers} layers from GGUF metadata`);
            metadata.config.num_hidden_layers = ggufInfo.numLayers;
          }

          if (ggufInfo.hiddenSize !== null) {
            metadata.config.hidden_size = ggufInfo.hiddenSize;
          }

          if (ggufInfo.numAttentionHeads !== null) {
            metadata.config.num_attention_heads = ggufInfo.numAttentionHeads;
          }

          if (ggufInfo.numKeyValueHeads !== null) {
            metadata.config.num_key_value_heads = ggufInfo.numKeyValueHeads;
          }

          if (ggufInfo.vocabSize !== null) {
            metadata.config.vocab_size = ggufInfo.vocabSize;
          }

          if (ggufInfo.intermediateSize !== null) {
            metadata.config.intermediate_size = ggufInfo.intermediateSize;
          }

          // MoE-specific fields
          if (ggufInfo.expertCount !== null) {
            metadata.config.expert_count = ggufInfo.expertCount;
          }

          if (ggufInfo.expertUsedCount !== null) {
            metadata.config.expert_used_count = ggufInfo.expertUsedCount;
          }

          if (ggufInfo.expertFeedForwardLength !== null) {
            metadata.config.expert_feed_forward_length = ggufInfo.expertFeedForwardLength;
          }

          console.log('Updated model config with GGUF metadata:', metadata.config);
        } else {
          console.warn('No suitable GGUF file found for parsing metadata');
        }
      } catch (error) {
        console.error('Error parsing GGUF metadata:', error);
        console.log('Attempting to fetch config from base model...');
      }

      // If config is still incomplete or missing, try fetching from base model
      // GGUF repos often don't have complete config.json, but the base model does
      if (!metadata.config || !metadata.config.num_hidden_layers || !metadata.config.hidden_size) {
        console.log('Config incomplete, checking for base_model...');

        // Check if there's a base_model in cardData or tags
        let baseModel: string | undefined;

        // cardData.base_model can be string or string[]
        if (metadata.cardData?.base_model) {
          baseModel = Array.isArray(metadata.cardData.base_model)
            ? metadata.cardData.base_model[0]
            : metadata.cardData.base_model;
        }

        // Fallback to checking tags
        if (!baseModel) {
          const baseModelTag = metadata.tags?.find(tag => tag.startsWith('base_model:'));
          if (baseModelTag) {
            baseModel = baseModelTag.replace('base_model:', '').replace('base_model:quantized:', '');
          }
        }

        if (baseModel) {
          try {
            console.log(`Fetching config from base model: ${baseModel}`);
            const configUrl = `https://huggingface.co/${baseModel}/raw/main/config.json`;
            const configResponse = await fetch(configUrl);

            if (configResponse.ok) {
              const baseConfig = await configResponse.json();
              console.log('Successfully fetched base model config');

              // Merge base config with existing metadata config
              if (!metadata.config) {
                metadata.config = {};
              }

              // Copy essential fields from base config
              metadata.config.num_hidden_layers = metadata.config.num_hidden_layers || baseConfig.num_hidden_layers;
              metadata.config.hidden_size = metadata.config.hidden_size || baseConfig.hidden_size;
              metadata.config.num_attention_heads = metadata.config.num_attention_heads || baseConfig.num_attention_heads;
              metadata.config.num_key_value_heads = metadata.config.num_key_value_heads || baseConfig.num_key_value_heads;
              metadata.config.vocab_size = metadata.config.vocab_size || baseConfig.vocab_size;
              metadata.config.intermediate_size = metadata.config.intermediate_size || baseConfig.intermediate_size;

              // MoE-specific fields
              if (baseConfig.num_experts) {
                metadata.config.expert_count = baseConfig.num_experts;
              }
              if (baseConfig.num_experts_per_tok) {
                metadata.config.expert_used_count = baseConfig.num_experts_per_tok;
              }
              if (baseConfig.moe_intermediate_size) {
                metadata.config.expert_feed_forward_length = baseConfig.moe_intermediate_size;
              }

              console.log('Updated config with base model data:', metadata.config);
            } else {
              console.warn(`Failed to fetch base model config: ${configResponse.status}`);
            }
          } catch (fetchError) {
            console.error('Error fetching base model config:', fetchError);
          }
        } else {
          console.warn('No base_model found, using fallback defaults');
        }
      }

      // Final fallback: If MoE fields are still missing, try to detect from tensor patterns
      if (!metadata.config?.expert_count) {
        console.log('MoE fields missing, attempting tensor pattern detection...');
        try {
          const ggufFile = await hfService.findGGUFFileForQuantization(baseModelId, quantization, metadata);
          if (ggufFile) {
            console.log(`Detecting tensor patterns from: ${ggufFile.url}`);
            const tensorPatterns = await ggufParserService.detectTensorPatterns(ggufFile.url);

            if (tensorPatterns.isMoE) {
              console.log('✓ MoE detected from tensor patterns!');
              if (!metadata.config) {
                metadata.config = {};
              }

              if (tensorPatterns.expertCount !== null) {
                metadata.config.expert_count = tensorPatterns.expertCount;
                console.log(`  Expert count: ${tensorPatterns.expertCount}`);
              }

              if (tensorPatterns.expertFeedForwardLength !== null) {
                metadata.config.expert_feed_forward_length = tensorPatterns.expertFeedForwardLength;
                console.log(`  Expert FFN length: ${tensorPatterns.expertFeedForwardLength}`);
              }

              // If expert_used_count is not set, use a reasonable default (2 for top-2 routing)
              if (!metadata.config.expert_used_count) {
                metadata.config.expert_used_count = 2;
                console.log(`  Expert used count: 2 (default top-2 routing)`);
              }

              console.log('Updated config with tensor pattern detection:', metadata.config);
            }
          }
        } catch (patternError) {
          console.error('Error detecting tensor patterns:', patternError);
          console.warn('Continuing without MoE detection');
        }
      }

      let estimatedSize = 0;
      if (ggufFiles.length > 0) {
        // Filter for the specific quantization file
        // GGUF files typically follow naming pattern: model-name-Q4_K_XL.gguf
        // Also handle UD-prefixed and split files: model-UD-Q4_K_XL-00001-of-00005.gguf
        const escapedQuant = quantization.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        const quantizationPattern = new RegExp(`[-_](?:UD[-_])?${escapedQuant}(?:[-_]\\d{5}[-_]of[-_]\\d{5})?\\.(gguf|GGUF)$`, 'i');
        const matchingFiles = ggufFiles.filter(file => {
          return quantizationPattern.test(file.rfilename);
        });

        if (matchingFiles.length > 0) {
          // Use the size of the matching quantization file(s)
          const totalSize = matchingFiles.reduce((sum, file) => sum + (file.size || 0), 0);
          const filesWithSize = matchingFiles.filter(f => f.size && f.size > 0).length;
          console.log(`Found ${matchingFiles.length} matching files, ${filesWithSize} with size info, total size: ${totalSize} bytes`);

          // Only use siblings size if ALL files have size information
          if (totalSize > 0 && filesWithSize === matchingFiles.length) {
            estimatedSize = totalSize / (1024 ** 3); // Convert to GB
            console.log(`Using size from siblings: ${estimatedSize.toFixed(2)} GB`);
          } else {
            // Files matched but no size info, try fetching from tree endpoint
            console.warn(`Matched files have no size info, fetching from tree endpoint...`);

            // Extract the subdirectory from the first matched file path
            // e.g., "UD-Q4_K_XL/MiniMax-M2-UD-Q4_K_XL-00001-of-00003.gguf" -> "UD-Q4_K_XL"
            const firstFilePath = matchingFiles[0].rfilename;
            const subdirMatch = firstFilePath.match(/^([^/]+)\//);
            const subdir = subdirMatch ? subdirMatch[1] : null;

            console.log(`Detected subdirectory: ${subdir || 'root'}`);

            try {
              // Fetch from the specific subdirectory if found, otherwise root
              const treePath = subdir ? `${baseModelId}/tree/main/${subdir}` : `${baseModelId}/tree/main`;
              console.log(`Fetching from: ${treePath}`);

              const treeFilesResponse = await fetch(`https://huggingface.co/api/models/${treePath}`);
              if (!treeFilesResponse.ok) {
                throw new Error(`Failed to fetch tree: ${treeFilesResponse.status}`);
              }
              const treeFiles = await treeFilesResponse.json();

              console.log(`Fetched ${treeFiles.length} files from tree endpoint`);

              interface TreeFile {
                type: string;
                path: string;
                size?: number;
              }

              const treeGgufFiles = (treeFiles as TreeFile[]).filter(f =>
                f.type === 'file' &&
                (f.path.endsWith('.gguf') || f.path.endsWith('.GGUF'))
              );
              console.log(`Found ${treeGgufFiles.length} GGUF files in tree`);
              if (treeGgufFiles.length > 0) {
                console.log(`First 5 GGUF files:`, treeGgufFiles.slice(0, 5).map(f => f.path));
              }

              // Match files from tree using the same pattern
              const matchingTreeFiles = treeGgufFiles.filter(file => {
                // For subdirectory queries, match against just the filename
                // For root queries, match against the full path
                const pathToMatch = subdir ? file.path : file.path;
                const matches = quantizationPattern.test(pathToMatch);
                if (matches) {
                  console.log(`✓ Tree file matched: ${file.path}`);
                }
                return matches;
              });
              console.log(`Matched ${matchingTreeFiles.length} files from tree with pattern ${quantizationPattern}`);

              if (matchingTreeFiles.length > 0) {
                const treeTotalSize = matchingTreeFiles.reduce((sum: number, file: TreeFile) => sum + (file.size || 0), 0);
                console.log(`Found ${matchingTreeFiles.length} matching files from tree, total size: ${treeTotalSize} bytes`);
                if (treeTotalSize > 0) {
                  estimatedSize = treeTotalSize / (1024 ** 3); // Convert to GB
                } else {
                  // Still no size, fall back to calculation
                  console.warn(`Tree files also have no size info, using parameter-based estimation`);
                  estimatedSize = this.estimateModelSize(metadata, quantization) / (1024 ** 3);
                }
              } else {
                console.warn(`No matching files in tree, using parameter-based estimation`);
                estimatedSize = this.estimateModelSize(metadata, quantization) / (1024 ** 3);
              }
            } catch (treeError) {
              console.error('Error fetching tree files:', treeError);
              console.warn(`Falling back to parameter-based estimation`);
              estimatedSize = this.estimateModelSize(metadata, quantization) / (1024 ** 3);
            }
          }
        } else {
          // If no matching file found, fall back to estimation
          console.warn(`No GGUF file found matching quantization ${quantization}, using estimation`);
          estimatedSize = this.estimateModelSize(metadata, quantization) / (1024 ** 3);
        }
      } else {
        // Otherwise use estimated size based on architecture
        estimatedSize = this.estimateModelSize(metadata, quantization) / (1024 ** 3);
      }

      return {
        name: metadata.id,
        revision: 'main', // Default to main branch
        quantization,
        metadata,
        estimatedSize
      };
    } catch (error) {
      console.error('Error getting model info:', error);
      throw error;
    }
  }

  // Generate llama.cpp command based on configuration
  public generateLlamaCppCommand(
    modelInfo: ModelInfo,
    hardware: HardwareSpec,
    contextSize: number,
    temperature: number,
    topP: number,
    topK: number,
    repeatPenalty: number,
    enableRpc: boolean = false,
    rpcNodes: { id: string; address: string; vram: number; active: boolean }[] = [],
    tensorDistribution: string[] = [],
    kvCachePrecision: string = 'F16'
  ): string {
    // Base command
    const parts = ['/home/ruslan/llama.cpp/build-rpc-cuda/bin/llama-server'];

    // Model specification
    parts.push(`-hf ${modelInfo.name}:${modelInfo.quantization}`);

    // Hardware settings
    parts.push(`--threads ${hardware.cpuCores}`);

    // GPU layers - use all layers if GPU available
    if (hardware.gpuVram > 0 && hardware.gpuCount > 0) {
      parts.push(`--n-gpu-layers 999`);
    }

    // Context size
    parts.push(`--ctx-size ${contextSize}`);

    // KV cache types (separate flags for K and V)
    parts.push(`--cache-type-k ${kvCachePrecision.toLowerCase()}`);
    parts.push(`--cache-type-v ${kvCachePrecision.toLowerCase()}`);

    // Generation parameters
    parts.push(`--temp ${temperature}`);
    parts.push(`--top-p ${topP}`);
    parts.push(`--top-k ${topK}`);
    parts.push(`--repeat-penalty ${repeatPenalty}`);

    // RPC configuration (must come before -ot arguments)
    if (enableRpc && rpcNodes.length > 0) {
      // Add RPC server addresses for active nodes
      const activeNodes = rpcNodes.filter(node => node.active);
      if (activeNodes.length > 0) {
        const rpcAddresses = activeNodes.map(node => node.address).join(',');
        parts.push(`--rpc ${rpcAddresses}`);
      }
    }

    // Tensor distribution overrides
    tensorDistribution.forEach(distribution => {
      parts.push(`-ot "${distribution}"`);
    });

    // Add port placeholder
    parts.push(`--port ${'${PORT}'}`);

    return parts.join(' \\\n      ');
  }
}

export const modelService = new ModelService();