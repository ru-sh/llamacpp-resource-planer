import { hfService } from './huggingface';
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
    
    // Calculate parameter count
    // Rough estimate based on transformer architecture
    let paramCount = 0;
    
    // Embedding layer
    paramCount += vocabSize * hiddenSize;
    
    // Transformer layers
    // Self-attention: Q, K, V projections + output projection
    paramCount += numLayers * (3 * hiddenSize * hiddenSize + hiddenSize * hiddenSize);
    // MLP: up, down, gate projections
    paramCount += numLayers * (intermediateSize * hiddenSize + hiddenSize * intermediateSize);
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
      
      // Get model files to identify GGUF files and their sizes
      const files = await hfService.getModelFiles(baseModelId);
      const ggufFiles = files.filter(file => file.path.endsWith('.gguf') || file.path.endsWith('.GGUF'));
      
      let estimatedSize = 0;
      if (ggufFiles.length > 0) {
        // If we can find GGUF files, use their actual sizes
        const totalSize = ggufFiles.reduce((sum, file) => sum + (file.size || 0), 0);
        estimatedSize = totalSize / (1024 ** 3); // Convert to GB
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
    const parts = ['/home/ruslan/llama.cpp/build/bin/llama-server'];
    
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
    
    // KV cache type
    parts.push(`--cache-type-kv ${kvCachePrecision.toLowerCase()}`);
    
    // Generation parameters
    parts.push(`--temp ${temperature}`);
    parts.push(`--top-p ${topP}`);
    parts.push(`--top-k ${topK}`);
    parts.push(`--repeat-penalty ${repeatPenalty}`);
    
    // Tensor distribution overrides
    tensorDistribution.forEach(distribution => {
      parts.push(`-ot "${distribution}"`);
    });
    
    // RPC configuration
    if (enableRpc && rpcNodes.length > 0) {
      // Add RPC server addresses for active nodes
      const activeNodes = rpcNodes.filter(node => node.active);
      if (activeNodes.length > 0) {
        const rpcAddresses = activeNodes.map(node => node.address).join(',');
        parts.push(`--rpc ${rpcAddresses}`);
        
        // Add RPC-specific tensor distributions
        // Example: offload some layers to RPC nodes
        activeNodes.forEach((_, index) => {
          const nodeId = index + 1;
          // Example distribution - adjust based on actual requirements
          parts.push(`-ot "blk\\.([0-9]|[1-2][0-9]|3[0-1])\\.ffn_(up|down|gate)_exps=RPC${nodeId}"`);
        });
      }
    }
    
    // Add port placeholder
    parts.push(`--port ${'${PORT}'}`);
    
    return parts.join(' \\\n      ');
  }
}

export const modelService = new ModelService();