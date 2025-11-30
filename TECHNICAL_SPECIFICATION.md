# Llama.cpp Resource Planner - Technical Specification

## TypeScript Type Definitions

### Core Model Types

```typescript
// Model metadata from Hugging Face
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
}

interface SafetensorsMetadata {
  total_size: number;
  weight_map: Record<string, string>;
  metadata: Record<string, TensorMetadata>;
}

interface TensorMetadata {
  dtype: TensorDataType;
  shape: number[];
  data_offsets: [number, number];
}

type TensorDataType = 'F32' | 'F16' | 'BF16' | 'Q8_0' | 'Q4_K_M' | 'Q4_K_S' | 'Q2_K' | 'Q3_K_M' | 'Q3_K_S' | 'Q5_K_M' | 'Q5_K_S' | 'Q6_K';

// Processed tensor information
interface TensorInfo {
  name: string;
  dtype: TensorDataType;
  shape: number[];
  size: number; // in bytes
  layerType: LayerType;
  layerIndex?: number;
}

type LayerType = 'embedding' | 'attention' | 'ffn_gate' | 'ffn_up' | 'ffn_down' | 'norm' | 'output' | 'other';
```

### Hardware Configuration Types

```typescript
interface SystemHardware {
  ram: number; // GB
  vram: number; // GB
  cpuCores: number;
  gpuModel?: string;
}

interface RPCNode {
  id: string;
  name: string;
  host: string;
  port: number;
  ram: number; // GB
  vram: number; // GB
  cpuCores: number;
  enabled: boolean;
}

interface HardwareConfig {
  local: SystemHardware;
  rpcNodes: RPCNode[];
}
```

### Resource Allocation Types

```typescript
type AllocationTarget = 'CPU' | 'GPU' | `RPC${number}`;

interface TensorAssignment {
  tensorPattern: string; // regex pattern for tensor names
  target: AllocationTarget;
  priority: number;
}

interface MemoryAllocation {
  cpu: number; // bytes
  gpu: number; // bytes
  rpc: Record<string, number>; // nodeId -> bytes
}

interface ResourcePlan {
  mode: 'preset' | 'advanced';
  preset?: PresetMode;
  assignments: TensorAssignment[];
  memoryUsage: MemoryAllocation;
  warnings: string[];
}

type PresetMode = 'cpu-only' | 'gpu-only' | 'balanced' | 'rpc-enabled';
```

### Command Generation Types

```typescript
interface LlamaCppConfig {
  modelPath: string;
  contextSize: number;
  threads: number;
  gpuLayers: number;
  temperature: number;
  topP: number;
  topK: number;
  port: number;
  overrideTensors: string[]; // -ot parameters
  additionalArgs: string[];
}

interface GeneratedCommand {
  command: string;
  config: LlamaCppConfig;
  estimatedMemory: MemoryAllocation;
  warnings: string[];
}
```

## Memory Calculation Algorithms

### Tensor Size Calculation

```typescript
const DTYPE_BYTES: Record<TensorDataType, number> = {
  'F32': 4,
  'F16': 2,
  'BF16': 2,
  'Q8_0': 1.125,
  'Q4_K_M': 0.55,
  'Q4_K_S': 0.55,
  'Q2_K': 0.34,
  'Q3_K_M': 0.43,
  'Q3_K_S': 0.43,
  'Q5_K_M': 0.69,
  'Q5_K_S': 0.69,
  'Q6_K': 0.86
};

function calculateTensorSize(tensor: TensorMetadata): number {
  const elements = tensor.shape.reduce((acc, dim) => acc * dim, 1);
  const bytesPerElement = DTYPE_BYTES[tensor.dtype];
  return elements * bytesPerElement;
}
```

### Layer Pattern Matching

```typescript
const LAYER_PATTERNS: Record<LayerType, RegExp[]> = {
  embedding: [/^(token_embd|embed_tokens)/],
  attention: [/\.attn\.(q|k|v|o)_proj/, /\.self_attn\.(q|k|v|o)_proj/],
  ffn_gate: [/\.ffn_gate/, /\.mlp\.gate_proj/],
  ffn_up: [/\.ffn_up/, /\.mlp\.up_proj/],
  ffn_down: [/\.ffn_down/, /\.mlp\.down_proj/],
  norm: [/\.(ln|norm|rms_norm)/, /\.input_layernorm/, /\.post_attention_layernorm/],
  output: [/^(output|lm_head)/],
  other: []
};

function classifyTensor(tensorName: string): LayerType {
  for (const [layerType, patterns] of Object.entries(LAYER_PATTERNS)) {
    if (patterns.some(pattern => pattern.test(tensorName))) {
      return layerType as LayerType;
    }
  }
  return 'other';
}
```

### Memory Distribution Algorithm

```typescript
interface DistributionStrategy {
  name: string;
  description: string;
  distribute: (tensors: TensorInfo[], hardware: HardwareConfig) => TensorAssignment[];
}

const PRESET_STRATEGIES: Record<PresetMode, DistributionStrategy> = {
  'cpu-only': {
    name: 'CPU Only',
    description: 'All tensors on CPU memory',
    distribute: (tensors) => [{
      tensorPattern: '.*',
      target: 'CPU',
      priority: 1
    }]
  },
  
  'gpu-only': {
    name: 'GPU Only',
    description: 'Maximum GPU utilization',
    distribute: (tensors, hardware) => {
      const totalSize = tensors.reduce((sum, t) => sum + t.size, 0);
      const availableVRAM = hardware.local.vram * 1024 * 1024 * 1024; // Convert GB to bytes
      
      if (totalSize <= availableVRAM * 0.9) { // Leave 10% buffer
        return [{ tensorPattern: '.*', target: 'GPU', priority: 1 }];
      } else {
        // Prioritize attention and FFN layers for GPU
        return [
          { tensorPattern: '.*\\.attn\\.(q|k|v|o)_proj.*', target: 'GPU', priority: 1 },
          { tensorPattern: '.*\\.ffn_(up|down|gate).*', target: 'GPU', priority: 2 },
          { tensorPattern: '.*', target: 'CPU', priority: 3 }
        ];
      }
    }
  },
  
  'balanced': {
    name: 'Balanced CPU/GPU',
    description: 'Optimal distribution between CPU and GPU',
    distribute: (tensors, hardware) => {
      // Complex algorithm to balance based on tensor types and sizes
      return [
        { tensorPattern: '.*\\.attn\\.(q|k|v)_proj.*', target: 'GPU', priority: 1 },
        { tensorPattern: '.*\\.ffn_(up|gate).*', target: 'GPU', priority: 2 },
        { tensorPattern: '.*\\.ffn_down.*', target: 'CPU', priority: 3 },
        { tensorPattern: '.*\\.(ln|norm).*', target: 'CPU', priority: 4 },
        { tensorPattern: '.*', target: 'CPU', priority: 5 }
      ];
    }
  },
  
  'rpc-enabled': {
    name: 'RPC Distributed',
    description: 'Distribute across local and remote nodes',
    distribute: (tensors, hardware) => {
      const assignments: TensorAssignment[] = [];
      const enabledNodes = hardware.rpcNodes.filter(node => node.enabled);
      
      // Distribute layers across RPC nodes
      enabledNodes.forEach((node, index) => {
        const layerStart = Math.floor((index * 64) / enabledNodes.length);
        const layerEnd = Math.floor(((index + 1) * 64) / enabledNodes.length) - 1;
        
        assignments.push({
          tensorPattern: `blk\\.[${layerStart}-${layerEnd}]\\..*`,
          target: `RPC${index + 1}` as AllocationTarget,
          priority: index + 1
        });
      });
      
      // Keep embeddings and output on local GPU
      assignments.push(
        { tensorPattern: '^(token_embd|embed_tokens|output|lm_head).*', target: 'GPU', priority: 0 }
      );
      
      return assignments;
    }
  }
};
```

## Command Generation Logic

### Override Tensor Parameter Generation

```typescript
function generateOverrideTensorParams(assignments: TensorAssignment[]): string[] {
  return assignments
    .sort((a, b) => a.priority - b.priority)
    .map(assignment => {
      const target = assignment.target === 'CPU' ? 'CPU' : 
                    assignment.target === 'GPU' ? 'GPU' : 
                    assignment.target; // RPC1, RPC2, etc.
      
      return `-ot "${assignment.tensorPattern}=${target}"`;
    });
}
```

### Full Command Assembly

```typescript
function buildLlamaCppCommand(config: LlamaCppConfig): string {
  const parts = [
    '/path/to/llama.cpp/build/bin/llama-server',
    `-hf ${config.modelPath}`,
    `--threads ${config.threads}`,
    `--n-gpu-layers ${config.gpuLayers}`,
    `--ctx-size ${config.contextSize}`,
    `--temp ${config.temperature}`,
    `--top-p ${config.topP}`,
    `--top-k ${config.topK}`,
    ...config.overrideTensors,
    `--port ${config.port}`,
    ...config.additionalArgs
  ];
  
  return parts.join(' \\\n      ');
}
```

## Validation Rules

### Hardware Validation

```typescript
interface ValidationRule<T> {
  field: keyof T;
  validate: (value: any) => boolean;
  message: string;
}

const HARDWARE_VALIDATION: ValidationRule<SystemHardware>[] = [
  {
    field: 'ram',
    validate: (value) => value >= 4 && value <= 1024,
    message: 'RAM must be between 4GB and 1024GB'
  },
  {
    field: 'vram',
    validate: (value) => value >= 0 && value <= 128,
    message: 'VRAM must be between 0GB and 128GB'
  },
  {
    field: 'cpuCores',
    validate: (value) => value >= 1 && value <= 256,
    message: 'CPU cores must be between 1 and 256'
  }
];
```

### Memory Overflow Detection

```typescript
function validateMemoryAllocation(
  allocation: MemoryAllocation,
  hardware: HardwareConfig
): string[] {
  const warnings: string[] = [];
  
  // Check local memory limits
  const ramLimitBytes = hardware.local.ram * 1024 * 1024 * 1024;
  const vramLimitBytes = hardware.local.vram * 1024 * 1024 * 1024;
  
  if (allocation.cpu > ramLimitBytes * 0.8) {
    warnings.push(`CPU memory usage (${formatBytes(allocation.cpu)}) exceeds 80% of available RAM`);
  }
  
  if (allocation.gpu > vramLimitBytes * 0.9) {
    warnings.push(`GPU memory usage (${formatBytes(allocation.gpu)}) exceeds 90% of available VRAM`);
  }
  
  // Check RPC node limits
  Object.entries(allocation.rpc).forEach(([nodeId, usage]) => {
    const node = hardware.rpcNodes.find(n => n.id === nodeId);
    if (node) {
      const nodeLimit = (node.ram + node.vram) * 1024 * 1024 * 1024;
      if (usage > nodeLimit * 0.8) {
        warnings.push(`RPC node ${node.name} memory usage exceeds 80% of capacity`);
      }
    }
  });
  
  return warnings;
}
```

## API Integration Specifications

### Hugging Face Hub API

```typescript
interface HuggingFaceAPI {
  searchModels(query: string, filters?: ModelFilters): Promise<ModelMetadata[]>;
  getModelMetadata(modelId: string): Promise<SafetensorsMetadata>;
  downloadModelInfo(modelId: string): Promise<ModelInfo>;
}

interface ModelFilters {
  library?: string[];
  tags?: string[];
  sort?: 'downloads' | 'likes' | 'updated';
  limit?: number;
}

// Implementation using @huggingface/hub
async function fetchModelMetadata(modelId: string): Promise<SafetensorsMetadata> {
  const { parseSafetensorsMetadata } = await import('@huggingface/hub');
  
  try {
    const metadata = await parseSafetensorsMetadata({
      repo: modelId,
      filename: 'model.safetensors.index.json'
    });
    
    return metadata;
  } catch (error) {
    // Fallback to single file metadata
    return await parseSafetensorsMetadata({
      repo: modelId,
      filename: 'model.safetensors'
    });
  }
}
```

## Performance Optimization Strategies

### Caching Strategy

```typescript
interface CacheEntry<T> {
  data: T;
  timestamp: number;
  ttl: number; // time to live in milliseconds
}

class ModelMetadataCache {
  private cache = new Map<string, CacheEntry<SafetensorsMetadata>>();
  private readonly DEFAULT_TTL = 24 * 60 * 60 * 1000; // 24 hours
  
  async get(modelId: string): Promise<SafetensorsMetadata | null> {
    const entry = this.cache.get(modelId);
    
    if (entry && Date.now() - entry.timestamp < entry.ttl) {
      return entry.data;
    }
    
    this.cache.delete(modelId);
    return null;
  }
  
  set(modelId: string, data: SafetensorsMetadata, ttl = this.DEFAULT_TTL): void {
    this.cache.set(modelId, {
      data,
      timestamp: Date.now(),
      ttl
    });
  }
}
```

### Debounced Search

```typescript
function useDebounce<T>(value: T, delay: number): T {
  const [debouncedValue, setDebouncedValue] = useState<T>(value);
  
  useEffect(() => {
    const handler = setTimeout(() => {
      setDebouncedValue(value);
    }, delay);
    
    return () => {
      clearTimeout(handler);
    };
  }, [value, delay]);
  
  return debouncedValue;
}
```

This technical specification provides the complete foundation for implementing the llama.cpp resource planner application with all necessary type definitions, algorithms, and implementation details.