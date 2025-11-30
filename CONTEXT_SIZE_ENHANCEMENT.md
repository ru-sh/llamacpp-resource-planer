# Context Size Memory Calculation Enhancement

## Overview
Context size is a critical factor in llama.cpp memory usage that was insufficiently addressed in the original specifications. The KV (Key-Value) cache memory requirements scale directly with context size and can represent a significant portion of total memory usage, especially for large context windows.

## Enhanced Memory Calculation Model

### KV Cache Memory Formula
```
KV Cache Memory = context_size × num_layers × hidden_size × num_heads × 2 × dtype_bytes
```

Where:
- `context_size`: User-specified context window (tokens)
- `num_layers`: Number of transformer layers in the model
- `hidden_size`: Hidden dimension size per attention head
- `num_heads`: Number of attention heads
- `2`: Factor for both Key and Value caches
- `dtype_bytes`: Bytes per element based on KV cache precision

### Enhanced Type Definitions

```typescript
// Enhanced model metadata to include architecture details
interface ModelArchitecture {
  numLayers: number;
  hiddenSize: number;
  numHeads: number;
  numKeyValueHeads?: number; // For GQA (Grouped Query Attention)
  vocabSize: number;
  maxContextLength: number;
  architecture: 'llama' | 'mistral' | 'phi' | 'gemma' | 'qwen' | 'other';
}

interface ModelMetadata {
  id: string;
  name: string;
  author: string;
  description?: string;
  tags: string[];
  downloads: number;
  likes: number;
  createdAt: string;
  updatedAt: string;
  safetensors?: SafetensorsMetadata;
  architecture?: ModelArchitecture; // Enhanced with architecture details
}

// Enhanced memory allocation to separate model weights from KV cache
interface MemoryAllocation {
  modelWeights: {
    cpu: number;
    gpu: number;
    rpc: Record<string, number>;
  };
  kvCache: {
    cpu: number;
    gpu: number;
    rpc: Record<string, number>;
  };
  total: {
    cpu: number;
    gpu: number;
    rpc: Record<string, number>;
  };
}

// Enhanced configuration to include context-related settings
interface LlamaCppConfig {
  modelPath: string;
  contextSize: number;
  batchSize: number; // Also affects memory
  threads: number;
  gpuLayers: number;
  temperature: number;
  topP: number;
  topK: number;
  port: number;
  overrideTensors: string[];
  additionalArgs: string[];
  kvCacheType: 'f16' | 'q8_0' | 'q4_0'; // KV cache quantization
}
```

### Enhanced Memory Calculator Service

```typescript
export class EnhancedMemoryCalculatorService {
  // KV cache precision multipliers
  private readonly KV_CACHE_BYTES: Record<string, number> = {
    'f16': 2,
    'q8_0': 1,
    'q4_0': 0.5
  };

  calculateKVCacheMemory(
    architecture: ModelArchitecture,
    contextSize: number,
    kvCacheType: string = 'f16'
  ): number {
    const {
      numLayers,
      hiddenSize,
      numHeads,
      numKeyValueHeads
    } = architecture;

    // Handle Grouped Query Attention (GQA) models
    const effectiveKVHeads = numKeyValueHeads || numHeads;
    const headDim = hiddenSize / numHeads;

    // KV cache memory = context_size × num_layers × head_dim × kv_heads × 2 (K+V) × dtype_bytes
    const kvCacheSize = contextSize * numLayers * headDim * effectiveKVHeads * 2 * this.KV_CACHE_BYTES[kvCacheType];

    return kvCacheSize;
  }

  calculateTotalMemoryAllocation(
    tensors: TensorInfo[],
    assignments: TensorAssignment[],
    architecture: ModelArchitecture,
    contextSize: number,
    kvCacheType: string = 'f16'
  ): MemoryAllocation {
    // Calculate model weights allocation (existing logic)
    const modelWeights = this.calculateModelWeightsAllocation(tensors, assignments);
    
    // Calculate KV cache allocation
    const kvCacheSize = this.calculateKVCacheMemory(architecture, contextSize, kvCacheType);
    const kvCache = this.allocateKVCache(kvCacheSize, assignments);

    // Combine allocations
    const total = {
      cpu: modelWeights.cpu + kvCache.cpu,
      gpu: modelWeights.gpu + kvCache.gpu,
      rpc: {}
    };

    // Combine RPC allocations
    const allRpcNodes = new Set([
      ...Object.keys(modelWeights.rpc),
      ...Object.keys(kvCache.rpc)
    ]);

    allRpcNodes.forEach(nodeId => {
      total.rpc[nodeId] = (modelWeights.rpc[nodeId] || 0) + (kvCache.rpc[nodeId] || 0);
    });

    return {
      modelWeights,
      kvCache,
      total
    };
  }

  private allocateKVCache(
    kvCacheSize: number,
    assignments: TensorAssignment[]
  ): { cpu: number; gpu: number; rpc: Record<string, number> } {
    // KV cache allocation strategy:
    // 1. Prefer GPU if attention layers are on GPU
    // 2. Follow the same distribution as attention layers
    // 3. Default to GPU if available

    const allocation = { cpu: 0, gpu: 0, rpc: {} };

    // Find where attention layers are allocated
    const attentionAssignment = assignments.find(a => 
      a.tensorPattern.includes('attn') || a.tensorPattern.includes('self_attn')
    );

    if (attentionAssignment) {
      // Allocate KV cache to the same target as attention layers
      switch (attentionAssignment.target) {
        case 'CPU':
          allocation.cpu = kvCacheSize;
          break;
        case 'GPU':
          allocation.gpu = kvCacheSize;
          break;
        default:
          if (attentionAssignment.target.startsWith('RPC')) {
            allocation.rpc[attentionAssignment.target] = kvCacheSize;
          }
          break;
      }
    } else {
      // Default to GPU if no specific attention assignment
      allocation.gpu = kvCacheSize;
    }

    return allocation;
  }

  // Enhanced validation including KV cache considerations
  validateMemoryLimits(
    allocation: MemoryAllocation,
    limits: { cpu: number; gpu: number; rpc: Record<string, number> },
    contextSize: number
  ): string[] {
    const warnings: string[] = [];

    // Check total memory limits
    if (allocation.total.cpu > limits.cpu * 0.8) {
      const kvCacheGB = allocation.kvCache.cpu / (1024 * 1024 * 1024);
      warnings.push(
        `CPU memory usage exceeds 80% of available RAM. ` +
        `KV cache (${kvCacheGB.toFixed(1)}GB) for context size ${contextSize} is significant. ` +
        `Consider reducing context size or moving KV cache to GPU.`
      );
    }

    if (allocation.total.gpu > limits.gpu * 0.9) {
      const kvCacheGB = allocation.kvCache.gpu / (1024 * 1024 * 1024);
      warnings.push(
        `GPU memory usage exceeds 90% of available VRAM. ` +
        `KV cache (${kvCacheGB.toFixed(1)}GB) for context size ${contextSize} requires significant VRAM. ` +
        `Consider reducing context size or using KV cache quantization.`
      );
    }

    // Context size specific warnings
    if (contextSize > 32768) {
      warnings.push(
        `Large context size (${contextSize}) will require significant memory for KV cache. ` +
        `Consider using smaller context size for better performance.`
      );
    }

    return warnings;
  }

  // Calculate optimal context size based on available memory
  calculateOptimalContextSize(
    architecture: ModelArchitecture,
    availableMemory: number,
    modelWeightMemory: number,
    kvCacheType: string = 'f16'
  ): number {
    const availableForKVCache = availableMemory - modelWeightMemory;
    
    if (availableForKVCache <= 0) {
      return 0; // No memory available for KV cache
    }

    const {
      numLayers,
      hiddenSize,
      numHeads,
      numKeyValueHeads
    } = architecture;

    const effectiveKVHeads = numKeyValueHeads || numHeads;
    const headDim = hiddenSize / numHeads;
    const bytesPerToken = numLayers * headDim * effectiveKVHeads * 2 * this.KV_CACHE_BYTES[kvCacheType];

    const maxContextSize = Math.floor(availableForKVCache / bytesPerToken);
    
    // Cap at model's maximum context length
    return Math.min(maxContextSize, architecture.maxContextLength);
  }
}
```

### Enhanced UI Components

#### Context Size Configuration
```typescript
// Enhanced context size input with memory impact preview
interface ContextSizeInputProps {
  value: number;
  onChange: (value: number) => void;
  architecture?: ModelArchitecture;
  availableMemory: number;
  modelWeightMemory: number;
}

export function ContextSizeInput({ 
  value, 
  onChange, 
  architecture, 
  availableMemory, 
  modelWeightMemory 
}: ContextSizeInputProps) {
  const [kvCacheType, setKvCacheType] = useState<'f16' | 'q8_0' | 'q4_0'>('f16');
  
  const calculator = new EnhancedMemoryCalculatorService();
  
  const kvCacheMemory = architecture 
    ? calculator.calculateKVCacheMemory(architecture, value, kvCacheType)
    : 0;
    
  const optimalContextSize = architecture
    ? calculator.calculateOptimalContextSize(architecture, availableMemory, modelWeightMemory, kvCacheType)
    : 0;

  return (
    <div className="space-y-4">
      <div>
        <label className="block text-sm font-medium text-gray-700">
          Context Size (tokens)
        </label>
        <div className="mt-1 flex items-center space-x-2">
          <input
            type="number"
            value={value}
            onChange={(e) => onChange(parseInt(e.target.value))}
            min="512"
            max={architecture?.maxContextLength || 32768}
            step="512"
            className="block w-full rounded-md border-gray-300 shadow-sm"
          />
          <span className="text-sm text-gray-500">
            Max: {architecture?.maxContextLength?.toLocaleString() || 'Unknown'}
          </span>
        </div>
      </div>

      <div>
        <label className="block text-sm font-medium text-gray-700">
          KV Cache Precision
        </label>
        <select
          value={kvCacheType}
          onChange={(e) => setKvCacheType(e.target.value as any)}
          className="mt-1 block w-full rounded-md border-gray-300 shadow-sm"
        >
          <option value="f16">F16 (High quality, more memory)</option>
          <option value="q8_0">Q8_0 (Good quality, less memory)</option>
          <option value="q4_0">Q4_0 (Lower quality, least memory)</option>
        </select>
      </div>

      {architecture && (
        <div className="rounded-lg bg-blue-50 p-4">
          <h4 className="font-medium text-blue-900">Memory Impact</h4>
          <div className="mt-2 space-y-1 text-sm text-blue-700">
            <div>KV Cache: {formatBytes(kvCacheMemory)}</div>
            <div>Total Context Memory: {formatBytes(modelWeightMemory + kvCacheMemory)}</div>
            {optimalContextSize < value && (
              <div className="text-orange-600">
                ⚠️ Recommended max context: {optimalContextSize.toLocaleString()} tokens
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
```

### Enhanced Memory Visualization

```typescript
// Enhanced memory breakdown including KV cache
export function EnhancedMemoryBreakdown({ allocation }: { allocation: MemoryAllocation }) {
  const totalMemory = allocation.total.cpu + allocation.total.gpu + 
    Object.values(allocation.total.rpc).reduce((sum, mem) => sum + mem, 0);

  return (
    <div className="space-y-4">
      <h3 className="font-medium">Memory Breakdown</h3>
      
      <div className="space-y-3">
        <div>
          <div className="flex justify-between text-sm">
            <span>Model Weights</span>
            <span>{formatBytes(allocation.modelWeights.cpu + allocation.modelWeights.gpu)}</span>
          </div>
          <div className="mt-1 h-2 bg-gray-200 rounded">
            <div 
              className="h-2 bg-blue-500 rounded"
              style={{ 
                width: `${((allocation.modelWeights.cpu + allocation.modelWeights.gpu) / totalMemory) * 100}%` 
              }}
            />
          </div>
        </div>

        <div>
          <div className="flex justify-between text-sm">
            <span>KV Cache</span>
            <span>{formatBytes(allocation.kvCache.cpu + allocation.kvCache.gpu)}</span>
          </div>
          <div className="mt-1 h-2 bg-gray-200 rounded">
            <div 
              className="h-2 bg-green-500 rounded"
              style={{ 
                width: `${((allocation.kvCache.cpu + allocation.kvCache.gpu) / totalMemory) * 100}%` 
              }}
            />
          </div>
        </div>

        <div className="pt-2 border-t">
          <div className="flex justify-between font-medium">
            <span>Total Memory</span>
            <span>{formatBytes(totalMemory)}</span>
          </div>
        </div>
      </div>
    </div>
  );
}
```

## Integration Points

### 1. Model Architecture Detection
- Parse model config.json to extract architecture parameters
- Fallback to common defaults for known model families
- User override option for custom architectures

### 2. Context Size Recommendations
- Calculate optimal context size based on available memory
- Warn when context size exceeds memory capacity
- Suggest KV cache quantization for large contexts

### 3. Enhanced Preset Strategies
- Update all preset strategies to consider KV cache allocation
- Balance model weights and KV cache across devices
- Prioritize KV cache placement with attention layers

### 4. Real-time Memory Updates
- Recalculate memory usage when context size changes
- Update warnings and recommendations dynamically
- Show memory breakdown with KV cache visualization

This enhancement ensures that context size is properly integrated into all memory calculations and user interface components, providing accurate memory predictions and optimization recommendations.