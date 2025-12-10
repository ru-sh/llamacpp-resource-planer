export interface ModelMetadata {
  id: string;
  author: string;
  lastModified: string;
  pipeline_tag: string | null;
  tags: string[];
  library_name: string | null;
  siblings?: Array<{
    rfilename: string;
    size?: number;
  }>;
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
    max_position_embeddings?: number;
    // MoE (Mixture of Experts) fields
    expert_count?: number;
    expert_used_count?: number;
    expert_feed_forward_length?: number;
  };
  cardData?: {
    language?: string[];
    license?: string;
    datasets?: string[];
    metrics?: string[];
    model_size?: string;
    tags?: string[];
    base_model?: string | string[]; // Base model reference (e.g., "Qwen/Qwen3-Next-80B-A3B-Instruct")
  };
}

export interface ModelInfo {
  name: string;
  revision: string;
  quantization: string;
  metadata: ModelMetadata;
  estimatedSize: number;
  localFilePath?: string; // For local file mode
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
  vram: number; // in GB (VRAM per GPU)
  gpuCount: number; // Number of GPUs on this RPC node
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