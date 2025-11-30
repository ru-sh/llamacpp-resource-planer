export interface ModelMetadata {
  id: string;
  author: string;
  lastModified: string;
  pipeline_tag: string | null;
  tags: string[];
  library_name: string | null;
  config?: {
    architeture?: string;
    hidden_size?: number;
    intermediate_size?: number;
    num_attention_heads?: number;
    num_hidden_layers?: number;
    num_key_value_heads?: number;
    rms_norm_eps?: number;
    vocab_size?: number;
    context_length?: number;
  };
  cardData?: {
    language?: string[];
    license?: string;
    datasets?: string[];
    metrics?: string[];
    model_size?: string;
    tags?: string[];
  };
}

export interface ModelInfo {
  name: string;
  revision: string;
  quantization: string;
  metadata: ModelMetadata;
  estimatedSize: number;
}

export interface HardwareSpec {
  cpuCores: number;
  systemRam: number; // in GB
  gpuVram: number; // in GB
  gpuCount: number;
  tensorCores: boolean;
}

export interface RPCNode {
  id: string;
  name: string;
  address: string; // RPC server address (e.g., "192.168.1.100:50052")
  vram: number; // in GB
  latency: number; // in ms
  active: boolean;
}

export interface ResourceAllocation {
  memoryType: 'CPU' | 'GPU' | string; // GPU, CPU, or RPC<number>
  tensorTypes: string[];
  percentage: number;
}

export interface GenerationConfig {
  contextSize: number;
  temperature: number;
  topP: number;
  topK: number;
  repeatPenalty: number;
}

export interface LaunchCommandConfig {
  model: ModelInfo | null;
  hardware: HardwareSpec;
  rpcNodes: RPCNode[];
  allocationStrategy: 'CPU_ONLY' | 'GPU_ONLY' | 'BALANCED' | 'ADVANCED' | 'RPC_ENABLED';
  allocations: ResourceAllocation[];
  command: string;
  predictedMemory: {
    cpuRam: number; // in GB
    gpuVram: number; // in GB
    rpcVram: number; // in GB
  };
}