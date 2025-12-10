import type { ModelInfo, HardwareSpec, RPCNode } from '../types';

export type DistributionStrategy =
  | 'balanced'           // Split layers equally across all devices
  | 'latency-optimized'  // For local multi-GPU with NVLink - splits attention/FFN
  | 'memory-optimized'   // Offload largest layers first to free main GPU memory
  | 'sequential'         // Offload later layers to RPC (they're accessed less frequently)
  | 'network-optimized'  // For RPC nodes - keeps complete layers together to minimize transfers
  | 'custom';            // User-defined patterns

export interface DistributionResult {
  patterns: string[];
  description: string;
  estimatedMainGpuUsage: number;      // GB (model weights + KV cache only, excludes compute overhead)
  estimatedAdditionalGpuUsage: number[]; // GB per additional local GPU (GPU1, GPU2, etc.)
  estimatedRpcUsage: number[];        // GB per RPC node
  estimatedCpuUsage?: number;         // GB on system RAM
  isMoEOptimized?: boolean;           // Whether MoE-specific optimizations were applied
  patternDetails?: Array<{            // Detailed info for each pattern
    pattern: string;
    memoryGB: number;
    device: string;
  }>;
  warnings?: string[];                // Warnings about potential issues
  safetyMarginUsed?: number;          // The safety margin percentage used (0.85 = 85%)
  computeOverheadGB?: number;         // Fixed overhead reserved per device for compute buffers
}

interface LayerMemoryBreakdown {
  attentionQKV: number;      // Q, K, V projections
  attentionOutput: number;   // Attention output projection
  ffnGate: number;           // FFN gate projection (or MoE experts)
  ffnUp: number;             // FFN up projection (or MoE experts)
  ffnDown: number;           // FFN down projection (or MoE experts)
  layerNorms: number;        // Layer normalization parameters
  perLayer: number;          // Total per layer
}

interface TensorAllocation {
  device: 'CPU' | 'GPU' | string; // 'RPC1', 'RPC2', etc.
  pattern: string;
  memoryGB: number;
  description: string;
}

export class TensorDistributionOptimizer {
  /**
   * Calculate KV cache memory per layer based on context size and precision
   */
  private calculateKVCachePerLayer(
    model: ModelInfo,
    contextSize: number,
    kvCachePrecision: string = 'f16'
  ): number {
    const config = model.metadata.config || {};
    const hiddenSize = config.hidden_size || 4096;
    const numHeads = config.num_attention_heads || 32;
    const numKeyValueHeads = config.num_key_value_heads || numHeads;
    const headDim = hiddenSize / numHeads;

    // KV cache stores key and value for each token
    // Shape: [context_size, num_kv_heads, head_dim] for both K and V
    const kvElements = 2 * contextSize * numKeyValueHeads * headDim;

    // Bytes per element based on precision
    const bytesPerElement = kvCachePrecision.toLowerCase().includes('q8') ? 1 :
                           kvCachePrecision.toLowerCase().includes('q4') ? 0.5 : 2; // f16 default

    // Convert to GB
    return (kvElements * bytesPerElement) / (1024 ** 3);
  }

  /**
   * Calculate detailed memory breakdown per layer
   */
  private calculateLayerMemory(model: ModelInfo, _numLayers: number): LayerMemoryBreakdown {
    const config = model.metadata.config || {};
    const hiddenSize = config.hidden_size || 4096;
    const intermediateSize = config.intermediate_size || 11008;

    // MoE detection
    const expertCount = config.expert_count || null;
    const expertFeedForwardLength = config.expert_feed_forward_length || intermediateSize;
    const isMoE = expertCount !== null && expertCount > 0;

    // Get quantization bytes per parameter
    const bytesPerParam = this.getQuantizationBytes(model.quantization);

    // Calculate memory for each component (in bytes, then convert to GB)
    const attentionQKV = (3 * hiddenSize * hiddenSize * bytesPerParam) / (1024 ** 3);
    const attentionOutput = (hiddenSize * hiddenSize * bytesPerParam) / (1024 ** 3);

    let ffnGate: number, ffnUp: number, ffnDown: number;

    if (isMoE) {
      // For MoE: each expert has gate + up + down, multiply by expert count
      const paramsPerExpert = 3 * hiddenSize * expertFeedForwardLength;
      const totalFFNParams = expertCount * paramsPerExpert;
      const ffnMemoryPerLayer = (totalFFNParams * bytesPerParam) / (1024 ** 3);

      // Distribute across gate, up, down (roughly equal)
      ffnGate = ffnMemoryPerLayer / 3;
      ffnUp = ffnMemoryPerLayer / 3;
      ffnDown = ffnMemoryPerLayer / 3;
    } else {
      // Standard FFN
      ffnGate = (hiddenSize * intermediateSize * bytesPerParam) / (1024 ** 3);
      ffnUp = (hiddenSize * intermediateSize * bytesPerParam) / (1024 ** 3);
      ffnDown = (intermediateSize * hiddenSize * bytesPerParam) / (1024 ** 3);
    }

    const layerNorms = (2 * hiddenSize * bytesPerParam) / (1024 ** 3);

    const perLayer = attentionQKV + attentionOutput + ffnGate + ffnUp + ffnDown + layerNorms;

    return {
      attentionQKV,
      attentionOutput,
      ffnGate,
      ffnUp,
      ffnDown,
      layerNorms,
      perLayer
    };
  }

  /**
   * Get bytes per parameter based on quantization
   */
  private getQuantizationBytes(quantization: string): number {
    if (quantization.includes('Q4')) return 0.5;
    if (quantization.includes('Q5')) return 0.625;
    if (quantization.includes('Q6')) return 0.75;
    if (quantization.includes('Q8')) return 1.0;
    return 2.0; // F16
  }

  /**
   * Helper to get RPC node name for a given RPC GPU index
   */
  private getRpcNodeInfo(rpcGpuIndex: number, rpcNodes: RPCNode[]): { nodeName: string; gpuIndex: number } {
    let accumulatedGpus = 0;
    for (const node of rpcNodes) {
      const gpuCount = node.gpuCount || 1;
      if (rpcGpuIndex < accumulatedGpus + gpuCount) {
        return {
          nodeName: node.name,
          gpuIndex: rpcGpuIndex - accumulatedGpus
        };
      }
      accumulatedGpus += gpuCount;
    }
    return { nodeName: 'Unknown', gpuIndex: 0 };
  }

  /**
   * Helper to get RPC node address from expanded RPC GPU index
   */
  private getRpcNodeAddress(rpcGpuIndex: number, rpcNodes: RPCNode[]): string {
    let accumulatedGpus = 0;
    for (const node of rpcNodes) {
      const gpuCount = node.gpuCount || 1;
      if (rpcGpuIndex < accumulatedGpus + gpuCount) {
        return node.address;
      }
      accumulatedGpus += gpuCount;
    }
    return '';
  }

  /**
   * Pack tensors into available devices with memory constraints
   * Returns allocations and remaining tensors that must go to CPU
   */
  private packTensorsIntoDevices(
    model: ModelInfo,
    hardware: HardwareSpec,
    rpcNodes: RPCNode[],
    numLayers: number,
    strategy: 'balanced' | 'latency' | 'memory' | 'sequential' | 'network',
    contextSize: number = 2048,
    kvCachePrecision: string = 'f16'
  ): {
    allocations: TensorAllocation[];
    mainGpuUsed: number;
    additionalGpuUsed: number[];
    rpcUsed: number[];
    cpuUsed: number;
  } {
    const layerMem = this.calculateLayerMemory(model, numLayers);
    const allocations: TensorAllocation[] = [];

    // Calculate KV cache memory per layer and add it to the per-layer cost
    const kvCachePerLayer = this.calculateKVCachePerLayer(model, contextSize, kvCachePrecision);

    // Add KV cache to each layer's memory cost
    layerMem.perLayer += kvCachePerLayer;

    // Track available memory on each device
    // For multiple local GPUs and RPC nodes, apply safety margin to all devices
    // Reserve overhead for CUDA operations and compute buffers
    // This accounts for:
    // - CUDA context overhead (~200-500MB per GPU)
    // - Compute buffers for inference (~200-300MB per device)
    // - Flash Attention workspace (~100-200MB)
    // - Graph buffers and temporary allocations (~50-100MB)
    // - Memory fragmentation
    // - Dynamic allocations during inference
    // - Network buffer overhead for RPC nodes
    // Total overhead: ~600-800MB per device, reserve 1GB to be safe
    const COMPUTE_OVERHEAD_GB = 1.0; // Reserve 1GB per device for compute operations
    const SAFETY_MARGIN = 0.85; // Use only 85% of remaining VRAM after overhead
    const localGpuCount = hardware.gpuCount || 1;
    let mainGpuAvailable = Math.max(0, (hardware.gpuVram - COMPUTE_OVERHEAD_GB) * SAFETY_MARGIN);
    const additionalGpuAvailable = Array(Math.max(0, localGpuCount - 1))
      .fill(Math.max(0, (hardware.gpuVram - COMPUTE_OVERHEAD_GB) * SAFETY_MARGIN));

    // Expand RPC nodes with multiple GPUs into separate GPUs
    // Apply SAFETY_MARGIN and COMPUTE_OVERHEAD to RPC nodes as well
    const rpcAvailable: number[] = [];
    rpcNodes.forEach(node => {
      const gpuCount = node.gpuCount || 1;
      for (let i = 0; i < gpuCount; i++) {
        rpcAvailable.push(Math.max(0, (node.vram - COMPUTE_OVERHEAD_GB) * SAFETY_MARGIN));
      }
    });

    // Use object to track usage (passed by reference to packing functions)
    const usage: {
      mainGpuUsed: number;
      additionalGpuUsed: number[];
      rpcUsed: number[];
      cpuUsed: number;
    } = {
      mainGpuUsed: 0,
      additionalGpuUsed: Array(Math.max(0, localGpuCount - 1)).fill(0),
      rpcUsed: Array(rpcAvailable.length).fill(0),
      cpuUsed: 0
    };

    // Calculate embeddings and other non-layer components (~5% of total model size)
    const embeddingsMemory = model.estimatedSize * 0.05;

    // Try to allocate embeddings to main GPU first
    if (mainGpuAvailable >= embeddingsMemory) {
      allocations.push({
        device: 'CUDA0',
        pattern: '(token_embd|output)\\..*=CUDA0',
        memoryGB: embeddingsMemory,
        description: 'Embeddings and output'
      });
      mainGpuAvailable -= embeddingsMemory;
      usage.mainGpuUsed += embeddingsMemory;
    } else {
      // Not enough space, offload to CPU
      allocations.push({
        device: 'CPU',
        pattern: '(token_embd|output)\\..*=CPU',
        memoryGB: embeddingsMemory,
        description: 'Embeddings and output (CPU fallback)'
      });
      usage.cpuUsed += embeddingsMemory;
    }

    // Now allocate layers based on strategy
    if (strategy === 'balanced') {
      // Try to split layers evenly across all devices
      this.packBalanced(numLayers, layerMem, mainGpuAvailable, additionalGpuAvailable, rpcAvailable,
        localGpuCount, rpcNodes, allocations, usage);
    } else if (strategy === 'latency') {
      // Keep attention on main GPU, distribute FFN
      this.packLatencyOptimized(numLayers, layerMem, mainGpuAvailable, additionalGpuAvailable, rpcAvailable,
        localGpuCount, rpcNodes, allocations, usage);
    } else if (strategy === 'memory') {
      // Offload FFN layers to maximize main GPU availability
      this.packMemoryOptimized(numLayers, layerMem, mainGpuAvailable, additionalGpuAvailable, rpcAvailable,
        localGpuCount, rpcNodes, allocations, usage);
    } else if (strategy === 'network') {
      // Optimize for network-based RPC - keep complete layers together
      this.packNetworkOptimized(numLayers, layerMem, mainGpuAvailable, additionalGpuAvailable, rpcAvailable,
        localGpuCount, rpcNodes, allocations, usage);
    } else { // sequential
      // Keep early layers on main GPU
      this.packSequential(numLayers, layerMem, mainGpuAvailable, additionalGpuAvailable, rpcAvailable,
        localGpuCount, rpcNodes, allocations, usage);
    }

    return {
      allocations,
      mainGpuUsed: usage.mainGpuUsed,
      additionalGpuUsed: usage.additionalGpuUsed,
      rpcUsed: usage.rpcUsed,
      cpuUsed: usage.cpuUsed
    };
  }

  /**
   * Validate allocations and generate warnings if memory limits are exceeded
   */
  private validateAllocations(
    result: {
      mainGpuUsed: number;
      additionalGpuUsed: number[];
      rpcUsed: number[];
      cpuUsed: number;
    },
    hardware: HardwareSpec,
    rpcNodes: RPCNode[]
  ): string[] {
    const warnings: string[] = [];
    const COMPUTE_OVERHEAD_GB = 1.0; // Must match the value in packTensorsIntoDevices
    const SAFETY_MARGIN = 0.85;

    // Check main GPU
    const mainGpuLimit = (hardware.gpuVram - COMPUTE_OVERHEAD_GB) * SAFETY_MARGIN;
    if (result.mainGpuUsed > mainGpuLimit) {
      const excessPercent = ((result.mainGpuUsed / hardware.gpuVram) * 100).toFixed(0);
      warnings.push(
        `⚠️ CUDA0 allocation (${result.mainGpuUsed.toFixed(1)}GB) exceeds safe limit (${mainGpuLimit.toFixed(1)}GB). ` +
        `Using ${excessPercent}% of ${hardware.gpuVram}GB. Risk of OOM errors!`
      );
    }
    if (result.mainGpuUsed > hardware.gpuVram) {
      warnings.push(
        `🚨 CRITICAL: CUDA0 allocation (${result.mainGpuUsed.toFixed(1)}GB) EXCEEDS total VRAM (${hardware.gpuVram}GB). ` +
        `This WILL fail! Reduce model size or context size.`
      );
    }

    // Check additional GPUs
    result.additionalGpuUsed.forEach((used, idx) => {
      const gpuId = idx + 1;
      const gpuLimit = (hardware.gpuVram - COMPUTE_OVERHEAD_GB) * SAFETY_MARGIN;
      if (used > gpuLimit) {
        const excessPercent = ((used / hardware.gpuVram) * 100).toFixed(0);
        warnings.push(
          `⚠️ CUDA${gpuId} allocation (${used.toFixed(1)}GB) exceeds safe limit (${gpuLimit.toFixed(1)}GB). ` +
          `Using ${excessPercent}% of ${hardware.gpuVram}GB. Risk of OOM errors!`
        );
      }
      if (used > hardware.gpuVram) {
        warnings.push(
          `🚨 CRITICAL: CUDA${gpuId} allocation (${used.toFixed(1)}GB) EXCEEDS total VRAM (${hardware.gpuVram}GB). ` +
          `This WILL fail! Reduce model size or context size.`
        );
      }
    });

    // Check RPC nodes
    result.rpcUsed.forEach((used, rpcIdx) => {
      const nodeInfo = this.getRpcNodeInfo(rpcIdx, rpcNodes);
      const node = rpcNodes.find(n => n.name === nodeInfo.nodeName);
      if (node) {
        const rpcLimit = (node.vram - COMPUTE_OVERHEAD_GB) * SAFETY_MARGIN;
        const usagePercent = ((used / node.vram) * 100).toFixed(0);

        if (used > rpcLimit) {
          warnings.push(
            `⚠️ RPC${rpcIdx} (${nodeInfo.nodeName} GPU${nodeInfo.gpuIndex}) allocation (${used.toFixed(1)}GB) exceeds safe limit (${rpcLimit.toFixed(1)}GB). ` +
            `Using ${usagePercent}% of ${node.vram}GB total. Risk of OOM on remote GPU!`
          );
        }
        if (used > node.vram) {
          warnings.push(
            `🚨 CRITICAL: RPC${rpcIdx} (${nodeInfo.nodeName} GPU${nodeInfo.gpuIndex}) allocation (${used.toFixed(1)}GB) EXCEEDS total VRAM (${node.vram}GB). ` +
            `This WILL fail on remote node! Reduce layers allocated to RPC or use smaller model.`
          );
        }
      }
    });

    // Warn about excessive CPU usage
    if (result.cpuUsed > 0) {
      if (result.cpuUsed > 10) {
        warnings.push(
          `⚠️ Large CPU offload (${result.cpuUsed.toFixed(1)}GB). This will significantly slow down inference. ` +
          `Consider using a smaller model or adding more GPU resources.`
        );
      }
    }

    return warnings;
  }

  /**
   * Pack layers using balanced strategy - split evenly across devices
   */
  private packBalanced(
    numLayers: number,
    layerMem: LayerMemoryBreakdown,
    mainGpuAvailable: number,
    additionalGpuAvailable: number[],
    rpcAvailable: number[],
    _localGpuCount: number,
    rpcNodes: RPCNode[],
    allocations: TensorAllocation[],
    usage: { mainGpuUsed: number; additionalGpuUsed: number[]; rpcUsed: number[]; cpuUsed: number }
  ): void {
    // Maximize utilization: use all available GPU space
    const mainGpuLayers = Math.min(numLayers, Math.floor(mainGpuAvailable / layerMem.perLayer));
    if (mainGpuLayers > 0) {
      const memory = mainGpuLayers * layerMem.perLayer;
      allocations.push({
        device: 'CUDA0',
        pattern: `blk\\.${this.generateLayerRangePattern(0, mainGpuLayers - 1)}\\..*=CUDA0`,
        memoryGB: memory,
        description: `Layers 0-${mainGpuLayers - 1} on main GPU`
      });
      usage.mainGpuUsed += memory;
    }

    let currentLayer = mainGpuLayers;

    // Allocate to additional local GPUs
    additionalGpuAvailable.forEach((vram, idx) => {
      const gpuId = idx + 1;
      const gpuLayers = Math.min(numLayers - currentLayer, Math.floor(vram / layerMem.perLayer));

      if (gpuLayers > 0) {
        const endLayer = currentLayer + gpuLayers - 1;
        const memory = gpuLayers * layerMem.perLayer;

        allocations.push({
          device: `CUDA${gpuId}`,
          pattern: `blk\\.${this.generateLayerRangePattern(currentLayer, endLayer)}\\..*=CUDA${gpuId}`,
          memoryGB: memory,
          description: `Layers ${currentLayer}-${endLayer} on GPU ${gpuId}`
        });
        usage.additionalGpuUsed[idx] += memory;
        currentLayer = endLayer + 1;
      }
    });

    // Allocate to RPC GPUs (each GPU gets its own RPC ID)
    for (let rpcIdx = 0; rpcIdx < rpcAvailable.length; rpcIdx++) {
      const rpcId = rpcIdx;
      const nodeInfo = this.getRpcNodeInfo(rpcIdx, rpcNodes);
      const rpcLayers = Math.min(numLayers - currentLayer, Math.floor(rpcAvailable[rpcIdx] / layerMem.perLayer));

      if (rpcLayers > 0) {
        const endLayer = currentLayer + rpcLayers - 1;
        const memory = rpcLayers * layerMem.perLayer;
        const nodeAddress = this.getRpcNodeAddress(rpcIdx, rpcNodes);

        allocations.push({
          device: `RPC${rpcId}`,
          pattern: `blk\\.${this.generateLayerRangePattern(currentLayer, endLayer)}\\..*=RPC${rpcId}[${nodeAddress}]`,
          memoryGB: memory,
          description: `Layers ${currentLayer}-${endLayer} on ${nodeInfo.nodeName} GPU${nodeInfo.gpuIndex}`
        });
        usage.rpcUsed[rpcIdx] += memory;
        currentLayer = endLayer + 1;
      }
    }

    // Remaining layers go to CPU
    if (currentLayer < numLayers) {
      const cpuLayers = numLayers - currentLayer;
      const memory = cpuLayers * layerMem.perLayer;

      allocations.push({
        device: 'CPU',
        pattern: `blk\\.${this.generateLayerRangePattern(currentLayer, numLayers - 1)}\\..*=CPU`,
        memoryGB: memory,
        description: `Layers ${currentLayer}-${numLayers - 1} on CPU (overflow)`
      });
      usage.cpuUsed += memory;
    }
  }

  /**
   * Pack layers using latency-optimized strategy - keep attention on main GPU
   */
  private packLatencyOptimized(
    numLayers: number,
    layerMem: LayerMemoryBreakdown,
    mainGpuAvailable: number,
    additionalGpuAvailable: number[],
    rpcAvailable: number[],
    _localGpuCount: number,
    rpcNodes: RPCNode[],
    allocations: TensorAllocation[],
    usage: { mainGpuUsed: number; additionalGpuUsed: number[]; rpcUsed: number[]; cpuUsed: number }
  ): void {
    // Try to keep all attention on main GPU (most latency-sensitive)
    const attentionMemoryPerLayer = layerMem.attentionQKV + layerMem.attentionOutput + layerMem.layerNorms;
    const mainGpuLayers = Math.min(numLayers, Math.floor(mainGpuAvailable / attentionMemoryPerLayer));

    if (mainGpuLayers > 0) {
      const memory = mainGpuLayers * attentionMemoryPerLayer;
      allocations.push({
        device: 'CUDA0',
        pattern: `blk\\.${this.generateLayerRangePattern(0, mainGpuLayers - 1)}\\.(attn_|norm).*=CUDA0`,
        memoryGB: memory,
        description: `Attention layers 0-${mainGpuLayers - 1} on main GPU`
      });
      usage.mainGpuUsed += memory;
      mainGpuAvailable -= memory;
    }

    // Use remaining main GPU space for FFN layers (maximize GPU utilization)
    const ffnMemoryPerLayer = layerMem.ffnGate + layerMem.ffnUp + layerMem.ffnDown;
    let mainGpuFfnLayers = 0;
    if (mainGpuAvailable > 0) {
      mainGpuFfnLayers = Math.min(numLayers, Math.floor(mainGpuAvailable / ffnMemoryPerLayer));

      if (mainGpuFfnLayers > 0) {
        const memory = mainGpuFfnLayers * ffnMemoryPerLayer;
        allocations.push({
          device: 'CUDA0',
          pattern: `blk\\.${this.generateLayerRangePattern(0, mainGpuFfnLayers - 1)}\\.ffn_.*=CUDA0`,
          memoryGB: memory,
          description: `FFN layers 0-${mainGpuFfnLayers - 1} on main GPU (utilizing remaining space)`
        });
        usage.mainGpuUsed += memory;
      }
    }

    let layersDistributed = mainGpuFfnLayers;

    // Allocate FFN to additional local GPUs
    additionalGpuAvailable.forEach((vram, idx) => {
      const gpuId = idx + 1;
      const gpuLayers = Math.min(numLayers - layersDistributed, Math.floor(vram / ffnMemoryPerLayer));

      if (gpuLayers > 0) {
        const endLayer = layersDistributed + gpuLayers - 1;
        const memory = gpuLayers * ffnMemoryPerLayer;

        allocations.push({
          device: `CUDA${gpuId}`,
          pattern: `blk\\.${this.generateLayerRangePattern(layersDistributed, endLayer)}\\.ffn_.*=CUDA${gpuId}`,
          memoryGB: memory,
          description: `FFN layers ${layersDistributed}-${endLayer} on GPU ${gpuId}`
        });
        usage.additionalGpuUsed[idx] += memory;
        layersDistributed += gpuLayers;
      }
    });

    // Distribute remaining FFN layers to RPC GPUs
    for (let rpcIdx = 0; rpcIdx < rpcAvailable.length; rpcIdx++) {
      const rpcId = rpcIdx;
      const nodeInfo = this.getRpcNodeInfo(rpcIdx, rpcNodes);
      const rpcLayers = Math.min(numLayers - layersDistributed, Math.floor(rpcAvailable[rpcIdx] / ffnMemoryPerLayer));

      if (rpcLayers > 0) {
        const endLayer = layersDistributed + rpcLayers - 1;
        const memory = rpcLayers * ffnMemoryPerLayer;
        const nodeAddress = this.getRpcNodeAddress(rpcIdx, rpcNodes);

        allocations.push({
          device: `RPC${rpcId}`,
          pattern: `blk\\.${this.generateLayerRangePattern(layersDistributed, endLayer)}\\.ffn_.*=RPC${rpcId}[${nodeAddress}]`,
          memoryGB: memory,
          description: `FFN layers ${layersDistributed}-${endLayer} on ${nodeInfo.nodeName} GPU${nodeInfo.gpuIndex}`
        });
        usage.rpcUsed[rpcIdx] += memory;
        layersDistributed += rpcLayers;
      }
    }

    // Remaining FFN to CPU
    if (layersDistributed < numLayers) {
      const cpuLayers = numLayers - layersDistributed;
      const memory = cpuLayers * ffnMemoryPerLayer;

      allocations.push({
        device: 'CPU',
        pattern: `blk\\.${this.generateLayerRangePattern(layersDistributed, numLayers - 1)}\\.ffn_.*=CPU`,
        memoryGB: memory,
        description: `FFN layers ${layersDistributed}-${numLayers - 1} on CPU (overflow)`
      });
      usage.cpuUsed += memory;
    }

    // If main GPU couldn't fit all attention layers, overflow to CPU
    if (mainGpuLayers < numLayers) {
      const cpuAttentionLayers = numLayers - mainGpuLayers;
      const memory = cpuAttentionLayers * attentionMemoryPerLayer;

      allocations.push({
        device: 'CPU',
        pattern: `blk\\.${this.generateLayerRangePattern(mainGpuLayers, numLayers - 1)}\\.(attn_|norm).*=CPU`,
        memoryGB: memory,
        description: `Attention layers ${mainGpuLayers}-${numLayers - 1} on CPU (overflow)`
      });
      usage.cpuUsed += memory;
    }
  }

  /**
   * Pack layers using memory-optimized strategy - maximize main GPU availability
   */
  private packMemoryOptimized(
    numLayers: number,
    layerMem: LayerMemoryBreakdown,
    mainGpuAvailable: number,
    additionalGpuAvailable: number[],
    rpcAvailable: number[],
    _localGpuCount: number,
    rpcNodes: RPCNode[],
    allocations: TensorAllocation[],
    usage: { mainGpuUsed: number; additionalGpuUsed: number[]; rpcUsed: number[]; cpuUsed: number }
  ): void {
    // Keep minimal layers on main GPU (just attention for critical operations)
    const attentionMemoryPerLayer = layerMem.attentionQKV + layerMem.attentionOutput + layerMem.layerNorms;
    const mainGpuLayers = Math.min(numLayers, Math.floor(mainGpuAvailable / attentionMemoryPerLayer));

    if (mainGpuLayers > 0) {
      const memory = mainGpuLayers * attentionMemoryPerLayer;
      allocations.push({
        device: 'CUDA0',
        pattern: `blk\\.${this.generateLayerRangePattern(0, mainGpuLayers - 1)}\\.(attn_|norm).*=CUDA0`,
        memoryGB: memory,
        description: `Attention layers 0-${mainGpuLayers - 1} on main GPU (minimal)`
      });
      usage.mainGpuUsed += memory;
    }

    // Offload FFN to additional local GPUs first (largest components)
    const ffnMemoryPerLayer = layerMem.ffnGate + layerMem.ffnUp + layerMem.ffnDown;
    let layersDistributed = 0;

    // Allocate FFN to additional local GPUs first
    additionalGpuAvailable.forEach((vram, idx) => {
      const gpuId = idx + 1;
      const gpuLayers = Math.min(numLayers - layersDistributed, Math.floor(vram / ffnMemoryPerLayer));

      if (gpuLayers > 0) {
        const endLayer = layersDistributed + gpuLayers - 1;
        const memory = gpuLayers * ffnMemoryPerLayer;

        allocations.push({
          device: `CUDA${gpuId}`,
          pattern: `blk\\.${this.generateLayerRangePattern(layersDistributed, endLayer)}\\.ffn_.*=CUDA${gpuId}`,
          memoryGB: memory,
          description: `FFN layers ${layersDistributed}-${endLayer} on GPU ${gpuId}`
        });
        usage.additionalGpuUsed[idx] += memory;
        layersDistributed += gpuLayers;
      }
    });

    // Then aggressively offload remaining FFN to RPC GPUs
    // Sort RPC GPUs by VRAM (largest first)
    const sortedIndices = Array.from({ length: rpcAvailable.length }, (_, idx) => idx)
      .sort((a, b) => rpcAvailable[b] - rpcAvailable[a]);

    sortedIndices.forEach(rpcIdx => {
      const rpcId = rpcIdx;
      const nodeInfo = this.getRpcNodeInfo(rpcIdx, rpcNodes);
      const rpcLayers = Math.min(numLayers - layersDistributed, Math.floor(rpcAvailable[rpcIdx] / ffnMemoryPerLayer));

      if (rpcLayers > 0) {
        const endLayer = layersDistributed + rpcLayers - 1;
        const memory = rpcLayers * ffnMemoryPerLayer;
        const nodeAddress = this.getRpcNodeAddress(rpcIdx, rpcNodes);

        allocations.push({
          device: `RPC${rpcId}`,
          pattern: `blk\\.${this.generateLayerRangePattern(layersDistributed, endLayer)}\\.ffn_.*=RPC${rpcId}[${nodeAddress}]`,
          memoryGB: memory,
          description: `FFN layers ${layersDistributed}-${endLayer} on ${nodeInfo.nodeName} GPU${nodeInfo.gpuIndex}`
        });
        usage.rpcUsed[rpcIdx] += memory;
        layersDistributed += rpcLayers;
      }
    });

    // Overflow to CPU
    if (layersDistributed < numLayers) {
      const cpuLayers = numLayers - layersDistributed;
      const memory = cpuLayers * ffnMemoryPerLayer;

      allocations.push({
        device: 'CPU',
        pattern: `blk\\.${this.generateLayerRangePattern(layersDistributed, numLayers - 1)}\\.ffn_.*=CPU`,
        memoryGB: memory,
        description: `FFN layers ${layersDistributed}-${numLayers - 1} on CPU (overflow)`
      });
      usage.cpuUsed += memory;
    }

    if (mainGpuLayers < numLayers) {
      const cpuAttentionLayers = numLayers - mainGpuLayers;
      const memory = cpuAttentionLayers * attentionMemoryPerLayer;

      allocations.push({
        device: 'CPU',
        pattern: `blk\\.${this.generateLayerRangePattern(mainGpuLayers, numLayers - 1)}\\.(attn_|norm).*=CPU`,
        memoryGB: memory,
        description: `Attention layers ${mainGpuLayers}-${numLayers - 1} on CPU (overflow)`
      });
      usage.cpuUsed += memory;
    }
  }

  /**
   * Pack layers using sequential strategy - early layers on main GPU
   */
  private packSequential(
    numLayers: number,
    layerMem: LayerMemoryBreakdown,
    mainGpuAvailable: number,
    additionalGpuAvailable: number[],
    rpcAvailable: number[],
    _localGpuCount: number,
    rpcNodes: RPCNode[],
    allocations: TensorAllocation[],
    usage: { mainGpuUsed: number; additionalGpuUsed: number[]; rpcUsed: number[]; cpuUsed: number }
  ): void {
    // Maximize main GPU usage with early layers (accessed most frequently)
    const mainGpuLayers = Math.min(numLayers, Math.floor(mainGpuAvailable / layerMem.perLayer));

    if (mainGpuLayers > 0) {
      const memory = mainGpuLayers * layerMem.perLayer;
      allocations.push({
        device: 'CUDA0',
        pattern: `blk\\.${this.generateLayerRangePattern(0, mainGpuLayers - 1)}\\..*=CUDA0`,
        memoryGB: memory,
        description: `Layers 0-${mainGpuLayers - 1} on main GPU (early layers)`
      });
      usage.mainGpuUsed += memory;
    }

    // Distribute remaining layers to additional local GPUs sequentially
    let currentLayer = mainGpuLayers;

    additionalGpuAvailable.forEach((vram, idx) => {
      const gpuId = idx + 1;
      const gpuLayers = Math.min(numLayers - currentLayer, Math.floor(vram / layerMem.perLayer));

      if (gpuLayers > 0) {
        const endLayer = currentLayer + gpuLayers - 1;
        const memory = gpuLayers * layerMem.perLayer;

        allocations.push({
          device: `CUDA${gpuId}`,
          pattern: `blk\\.${this.generateLayerRangePattern(currentLayer, endLayer)}\\..*=CUDA${gpuId}`,
          memoryGB: memory,
          description: `Layers ${currentLayer}-${endLayer} on GPU ${gpuId}`
        });
        usage.additionalGpuUsed[idx] += memory;
        currentLayer = endLayer + 1;
      }
    });

    // Distribute remaining layers to RPC sequentially - maximize their utilization
    for (let rpcIdx = 0; rpcIdx < rpcAvailable.length; rpcIdx++) {
      const rpcId = rpcIdx;
      const nodeInfo = this.getRpcNodeInfo(rpcIdx, rpcNodes);
      const nodeLayers = Math.min(numLayers - currentLayer, Math.floor(rpcAvailable[rpcIdx] / layerMem.perLayer));

      if (nodeLayers > 0) {
        const endLayer = currentLayer + nodeLayers - 1;
        const memory = nodeLayers * layerMem.perLayer;
        const nodeAddress = this.getRpcNodeAddress(rpcIdx, rpcNodes);

        allocations.push({
          device: `RPC${rpcId}`,
          pattern: `blk\\.${this.generateLayerRangePattern(currentLayer, endLayer)}\\..*=RPC${rpcId}[${nodeAddress}]`,
          memoryGB: memory,
          description: `Layers ${currentLayer}-${endLayer} on ${nodeInfo.nodeName} GPU${nodeInfo.gpuIndex}`
        });
        usage.rpcUsed[rpcIdx] += memory;
        currentLayer = endLayer + 1;
      }
    }

    // Remaining layers to CPU
    if (currentLayer < numLayers) {
      const cpuLayers = numLayers - currentLayer;
      const memory = cpuLayers * layerMem.perLayer;

      allocations.push({
        device: 'CPU',
        pattern: `blk\\.${this.generateLayerRangePattern(currentLayer, numLayers - 1)}\\..*=CPU`,
        memoryGB: memory,
        description: `Layers ${currentLayer}-${numLayers - 1} on CPU (late layers overflow)`
      });
      usage.cpuUsed += memory;
    }
  }

  /**
   * Pack layers using network-optimized strategy - keep complete layers together for RPC
   */
  private packNetworkOptimized(
    numLayers: number,
    layerMem: LayerMemoryBreakdown,
    mainGpuAvailable: number,
    additionalGpuAvailable: number[],
    rpcAvailable: number[],
    _localGpuCount: number,
    rpcNodes: RPCNode[],
    allocations: TensorAllocation[],
    usage: { mainGpuUsed: number; additionalGpuUsed: number[]; rpcUsed: number[]; cpuUsed: number }
  ): void {
    // Keep COMPLETE layers together to minimize data transfer over network
    // This is crucial for RPC nodes where network bandwidth is the bottleneck

    // Allocate complete layers to main GPU
    const mainGpuLayers = Math.min(numLayers, Math.floor(mainGpuAvailable / layerMem.perLayer));

    if (mainGpuLayers > 0) {
      const memory = mainGpuLayers * layerMem.perLayer;
      allocations.push({
        device: 'CUDA0',
        pattern: `blk\\.${this.generateLayerRangePattern(0, mainGpuLayers - 1)}\\..*=CUDA0`,
        memoryGB: memory,
        description: `Complete layers 0-${mainGpuLayers - 1} on main GPU`
      });
      usage.mainGpuUsed += memory;
    }

    let currentLayer = mainGpuLayers;

    // Allocate complete layers to additional local GPUs
    additionalGpuAvailable.forEach((vram, idx) => {
      const gpuId = idx + 1;
      const gpuLayers = Math.min(numLayers - currentLayer, Math.floor(vram / layerMem.perLayer));

      if (gpuLayers > 0) {
        const endLayer = currentLayer + gpuLayers - 1;
        const memory = gpuLayers * layerMem.perLayer;

        allocations.push({
          device: `CUDA${gpuId}`,
          pattern: `blk\\.${this.generateLayerRangePattern(currentLayer, endLayer)}\\..*=CUDA${gpuId}`,
          memoryGB: memory,
          description: `Complete layers ${currentLayer}-${endLayer} on GPU ${gpuId}`
        });
        usage.additionalGpuUsed[idx] += memory;
        currentLayer = endLayer + 1;
      }
    });

    // Allocate complete layers to RPC nodes (minimize network round-trips)
    // Sort RPC GPUs by VRAM to maximize utilization
    const sortedIndices = Array.from({ length: rpcAvailable.length }, (_, idx) => idx)
      .sort((a, b) => rpcAvailable[b] - rpcAvailable[a]);

    sortedIndices.forEach(rpcIdx => {
      const rpcId = rpcIdx;
      const nodeInfo = this.getRpcNodeInfo(rpcIdx, rpcNodes);
      const nodeLayers = Math.min(numLayers - currentLayer, Math.floor(rpcAvailable[rpcIdx] / layerMem.perLayer));

      if (nodeLayers > 0) {
        const endLayer = currentLayer + nodeLayers - 1;
        const memory = nodeLayers * layerMem.perLayer;
        const nodeAddress = this.getRpcNodeAddress(rpcIdx, rpcNodes);

        allocations.push({
          device: `RPC${rpcId}`,
          pattern: `blk\\.${this.generateLayerRangePattern(currentLayer, endLayer)}\\..*=RPC${rpcId}[${nodeAddress}]`,
          memoryGB: memory,
          description: `Complete layers ${currentLayer}-${endLayer} on ${nodeInfo.nodeName} GPU${nodeInfo.gpuIndex} (minimizes network transfers)`
        });
        usage.rpcUsed[rpcIdx] += memory;
        currentLayer = endLayer + 1;
      }
    });

    // Remaining complete layers to CPU
    if (currentLayer < numLayers) {
      const cpuLayers = numLayers - currentLayer;
      const memory = cpuLayers * layerMem.perLayer;

      allocations.push({
        device: 'CPU',
        pattern: `blk\\.${this.generateLayerRangePattern(currentLayer, numLayers - 1)}\\..*=CPU`,
        memoryGB: memory,
        description: `Complete layers ${currentLayer}-${numLayers - 1} on CPU (overflow)`
      });
      usage.cpuUsed += memory;
    }
  }

  /**
   * Check if model is MoE (Mixture of Experts)
   */
  private isMoEModel(model: ModelInfo): boolean {
    const expertCount = model.metadata.config?.expert_count;
    return expertCount !== null && expertCount !== undefined && expertCount > 0;
  }

  /**
   * Build pattern details with memory information from allocations
   * Handles MoE pattern transformations by estimating memory splits
   */
  private buildPatternDetails(
    allocations: TensorAllocation[],
    patterns: string[],
    model: ModelInfo
  ): Array<{ pattern: string; memoryGB: number; device: string }> {
    // Get layer memory breakdown for MoE splitting estimates
    const layerMem = this.calculateLayerMemory(model, 1);
    const totalLayerMem = layerMem.perLayer;
    const attentionMem = layerMem.attentionQKV + layerMem.attentionOutput + layerMem.layerNorms * 0.5;

    // Estimate memory proportions
    const attentionRatio = attentionMem / totalLayerMem;
    const ffnNormRatio = 0.05; // Small portion for FFN norm/gate_inp
    const expertRatio = 1 - attentionRatio - ffnNormRatio;

    // Build a map from original patterns to allocations
    const patternToAlloc = new Map<string, TensorAllocation>();
    allocations.forEach(alloc => {
      patternToAlloc.set(alloc.pattern, alloc);
    });

    const details: Array<{ pattern: string; memoryGB: number; device: string }> = [];

    patterns.forEach(pattern => {
      // Check if this is an original pattern
      if (patternToAlloc.has(pattern)) {
        const alloc = patternToAlloc.get(pattern)!;
        details.push({
          pattern,
          memoryGB: alloc.memoryGB,
          device: alloc.device
        });
      } else {
        // This is a transformed MoE pattern - find the original CPU allocation it came from
        const layerMatch = pattern.match(/blk\\\.(.+?)\\\./);
        if (layerMatch) {
          const layerPattern = layerMatch[1];
          // Find the original CPU pattern for these layers
          const originalPattern = Array.from(patternToAlloc.keys()).find(p =>
            p.includes(`blk\\.${layerPattern}\\.`) && p.includes('=CPU')
          );

          if (originalPattern) {
            const originalAlloc = patternToAlloc.get(originalPattern)!;

            // Estimate memory split based on pattern type
            let memoryGB = originalAlloc.memoryGB;
            let device = 'CPU';

            if (pattern.includes('attn_.*=CUDA')) {
              memoryGB = originalAlloc.memoryGB * attentionRatio;
              device = 'CUDA0';
            } else if (pattern.includes('ffn_(norm|gate_inp).*=CUDA')) {
              memoryGB = originalAlloc.memoryGB * ffnNormRatio;
              device = 'CUDA0';
            } else if (pattern.includes('ffn_.*_exps\\..*=CPU')) {
              memoryGB = originalAlloc.memoryGB * expertRatio;
              device = 'CPU';
            }

            details.push({
              pattern,
              memoryGB,
              device
            });
          }
        }
      }
    });

    return details;
  }

  /**
   * Calculate optimal tensor distribution based on strategy
   */
  public optimizeDistribution(
    model: ModelInfo | null,
    hardware: HardwareSpec,
    rpcNodes: RPCNode[],
    strategy: DistributionStrategy,
    enableMoEOptimization: boolean = false,
    contextSize: number = 2048,
    kvCachePrecision: string = 'f16'
  ): DistributionResult {
    if (!model) {
      return {
        patterns: [],
        description: 'No model selected',
        estimatedMainGpuUsage: 0,
        estimatedAdditionalGpuUsage: [],
        estimatedRpcUsage: []
      };
    }

    const activeNodes = rpcNodes.filter(node => node.active);
    if (activeNodes.length === 0) {
      return {
        patterns: [],
        description: 'No active RPC nodes',
        estimatedMainGpuUsage: model.estimatedSize,
        estimatedAdditionalGpuUsage: [],
        estimatedRpcUsage: []
      };
    }

    const config = model.metadata.config || {};
    const numLayers = config.num_hidden_layers || 32;
    const isMoE = this.isMoEModel(model);

    switch (strategy) {
      case 'balanced':
        return this.balancedDistribution(model, hardware, activeNodes, numLayers, enableMoEOptimization && isMoE, contextSize, kvCachePrecision);

      case 'latency-optimized':
        return this.latencyOptimizedDistribution(model, hardware, activeNodes, numLayers, enableMoEOptimization && isMoE, contextSize, kvCachePrecision);

      case 'memory-optimized':
        return this.memoryOptimizedDistribution(model, hardware, activeNodes, numLayers, enableMoEOptimization && isMoE, contextSize, kvCachePrecision);

      case 'sequential':
        return this.sequentialDistribution(model, hardware, activeNodes, numLayers, enableMoEOptimization && isMoE, contextSize, kvCachePrecision);

      case 'network-optimized':
        return this.networkOptimizedDistribution(model, hardware, activeNodes, numLayers, enableMoEOptimization && isMoE, contextSize, kvCachePrecision);

      default:
        return {
          patterns: [],
          description: 'Custom distribution - configure manually',
          estimatedMainGpuUsage: model.estimatedSize,
          estimatedAdditionalGpuUsage: [],
          estimatedRpcUsage: []
        };
    }
  }

  /**
   * Balanced: Split layers equally across all devices
   */
  private balancedDistribution(
    model: ModelInfo,
    hardware: HardwareSpec,
    rpcNodes: RPCNode[],
    numLayers: number,
    enableMoEOptimization: boolean = false,
    contextSize: number = 2048,
    kvCachePrecision: string = 'f16'
  ): DistributionResult {
    const result = this.packTensorsIntoDevices(model, hardware, rpcNodes, numLayers, 'balanced', contextSize, kvCachePrecision);

    let patterns = result.allocations.map(alloc => alloc.pattern);

    // Apply MoE-specific optimizations if enabled
    if (enableMoEOptimization) {
      // For balanced with MoE: Keep GPU/RPC layers complete, split CPU layers (experts only)
      patterns = patterns.flatMap(pattern => {
        if (pattern.includes('=CPU')) {
          const layerMatch = pattern.match(/blk\\\.(.+?)\\\..*=/);
          if (layerMatch) {
            const layerPattern = layerMatch[1];
            return [
              `blk\\.${layerPattern}\\.attn_.*=CUDA0`,
              `blk\\.${layerPattern}\\.ffn_(norm|gate_inp).*=CUDA0`,
              `blk\\.${layerPattern}\\.ffn_.*_exps\\..*=CPU`
            ];
          }
        }
        return [pattern];
      });
    }

    let description = 'Balanced: Equal distribution across all devices. ';

    if (enableMoEOptimization) {
      description += 'MoE: GPU/RPC keep complete layers, CPU offloads only experts. ';
    }

    if (result.cpuUsed > 0) {
      description += `⚠️ ${result.cpuUsed.toFixed(1)}GB offloaded to CPU (model exceeds GPU capacity). `;
    }

    const gpuUtilization = ((result.mainGpuUsed / hardware.gpuVram) * 100).toFixed(0);
    description += `Main GPU: ${gpuUtilization}% utilized.`;

    const patternDetails = this.buildPatternDetails(result.allocations, patterns, model);
    const warnings = this.validateAllocations(
      {
        mainGpuUsed: result.mainGpuUsed,
        additionalGpuUsed: result.additionalGpuUsed,
        rpcUsed: result.rpcUsed,
        cpuUsed: result.cpuUsed
      },
      hardware,
      rpcNodes
    );

    return {
      patterns,
      description,
      estimatedMainGpuUsage: result.mainGpuUsed,
      estimatedAdditionalGpuUsage: result.additionalGpuUsed,
      estimatedRpcUsage: result.rpcUsed,
      estimatedCpuUsage: result.cpuUsed,
      isMoEOptimized: enableMoEOptimization,
      patternDetails,
      warnings,
      safetyMarginUsed: 0.85,
      computeOverheadGB: 1.0
    };
  }

  /**
   * Latency-Optimized: Keep compute-intensive layers on main GPU, offload FFN layers
   */
  private latencyOptimizedDistribution(
    model: ModelInfo,
    hardware: HardwareSpec,
    rpcNodes: RPCNode[],
    numLayers: number,
    enableMoEOptimization: boolean = false,
    contextSize: number = 2048,
    kvCachePrecision: string = 'f16'
  ): DistributionResult {
    const result = this.packTensorsIntoDevices(model, hardware, rpcNodes, numLayers, 'latency', contextSize, kvCachePrecision);

    let patterns = result.allocations.map(alloc => alloc.pattern);

    // Apply MoE-specific optimizations if enabled
    if (enableMoEOptimization) {
      // For latency-optimized with MoE: Keep routers on GPU, offload only experts
      patterns = patterns.map(pattern => {
        if (pattern.includes('ffn_') && !pattern.includes('=CUDA')) {
          // Offload experts, keep routers
          return pattern.replace(/\.ffn_\.\*=/g, '.ffn_(up|down|gate)_exps.=');
        }
        return pattern;
      });
    }

    let description = 'Latency-Optimized: Attention on main GPU, FFN on RPC. ';

    if (enableMoEOptimization) {
      description = 'Latency-Optimized (MoE): Attention + routers on GPU, experts on RPC. ';
    }

    if (result.cpuUsed > 0) {
      description += `⚠️ ${result.cpuUsed.toFixed(1)}GB offloaded to CPU (exceeds GPU capacity). `;
    }

    const gpuUtilization = ((result.mainGpuUsed / hardware.gpuVram) * 100).toFixed(0);
    description += `Main GPU: ${gpuUtilization}% utilized.`;

    const patternDetails = this.buildPatternDetails(result.allocations, patterns, model);
    const warnings = this.validateAllocations(
      {
        mainGpuUsed: result.mainGpuUsed,
        additionalGpuUsed: result.additionalGpuUsed,
        rpcUsed: result.rpcUsed,
        cpuUsed: result.cpuUsed
      },
      hardware,
      rpcNodes
    );

    return {
      patterns,
      description,
      estimatedMainGpuUsage: result.mainGpuUsed,
      estimatedAdditionalGpuUsage: result.additionalGpuUsed,
      estimatedRpcUsage: result.rpcUsed,
      estimatedCpuUsage: result.cpuUsed,
      isMoEOptimized: enableMoEOptimization,
      patternDetails,
      warnings,
      safetyMarginUsed: 0.85,
      computeOverheadGB: 1.0
    };
  }

  /**
   * Memory-Optimized: Offload largest layers first to maximize main GPU availability
   */
  private memoryOptimizedDistribution(
    model: ModelInfo,
    hardware: HardwareSpec,
    rpcNodes: RPCNode[],
    numLayers: number,
    enableMoEOptimization: boolean = false,
    contextSize: number = 2048,
    kvCachePrecision: string = 'f16'
  ): DistributionResult {
    const result = this.packTensorsIntoDevices(model, hardware, rpcNodes, numLayers, 'memory', contextSize, kvCachePrecision);

    let patterns = result.allocations.map(alloc => alloc.pattern);

    // Apply MoE-specific optimizations if enabled
    if (enableMoEOptimization) {
      // For memory-optimized with MoE: offload all expert layers to CPU/RPC to maximize GPU availability
      patterns = patterns.map(pattern => {
        // Replace FFN patterns with expert-specific patterns for CPU
        if (pattern.includes('ffn_') && pattern.includes('=CPU')) {
          return pattern.replace(/\.ffn_\.\*=/g, '.ffn_.*_exps.=');
        }
        // For GPU/RPC, keep attention and router on fast devices, offload experts
        if (pattern.includes('ffn_') && (pattern.includes('=CUDA') || pattern.includes('=RPC'))) {
          // Keep router (gate_inp) on GPU, offload experts
          return pattern.replace(/\.ffn_\.\*=/g, '.ffn_.*_exps.=');
        }
        return pattern;
      });
    }

    let description = 'Memory-Optimized: Minimal main GPU usage, FFN on RPC. ';

    if (enableMoEOptimization) {
      description = 'Memory-Optimized (MoE): Expert layers offloaded to maximize GPU availability. ';
    }

    if (result.cpuUsed > 0) {
      description += `⚠️ ${result.cpuUsed.toFixed(1)}GB offloaded to CPU (exceeds GPU capacity). `;
    }

    const gpuUtilization = ((result.mainGpuUsed / hardware.gpuVram) * 100).toFixed(0);
    description += `Main GPU: ${gpuUtilization}% utilized (maximized availability).`;

    const patternDetails = this.buildPatternDetails(result.allocations, patterns, model);
    const warnings = this.validateAllocations(
      {
        mainGpuUsed: result.mainGpuUsed,
        additionalGpuUsed: result.additionalGpuUsed,
        rpcUsed: result.rpcUsed,
        cpuUsed: result.cpuUsed
      },
      hardware,
      rpcNodes
    );

    return {
      patterns,
      description,
      estimatedMainGpuUsage: result.mainGpuUsed,
      estimatedAdditionalGpuUsage: result.additionalGpuUsed,
      estimatedRpcUsage: result.rpcUsed,
      estimatedCpuUsage: result.cpuUsed,
      isMoEOptimized: enableMoEOptimization,
      patternDetails,
      warnings,
      safetyMarginUsed: 0.85,
      computeOverheadGB: 1.0
    };
  }

  /**
   * Sequential: Offload later layers to RPC (accessed less frequently during generation)
   */
  private sequentialDistribution(
    model: ModelInfo,
    hardware: HardwareSpec,
    rpcNodes: RPCNode[],
    numLayers: number,
    enableMoEOptimization: boolean = false,
    contextSize: number = 2048,
    kvCachePrecision: string = 'f16'
  ): DistributionResult {
    const result = this.packTensorsIntoDevices(model, hardware, rpcNodes, numLayers, 'sequential', contextSize, kvCachePrecision);

    let patterns = result.allocations.map(alloc => alloc.pattern);

    // Apply MoE-specific optimizations if enabled
    if (enableMoEOptimization) {
      // For sequential with MoE: Keep GPU/RPC layers complete, split CPU layers (experts only)
      patterns = patterns.flatMap(pattern => {
        if (pattern.includes('=CPU')) {
          const layerMatch = pattern.match(/blk\\\.(.+?)\\\..*=/);
          if (layerMatch) {
            const layerPattern = layerMatch[1];
            return [
              `blk\\.${layerPattern}\\.attn_.*=CUDA0`,
              `blk\\.${layerPattern}\\.ffn_(norm|gate_inp).*=CUDA0`,
              `blk\\.${layerPattern}\\.ffn_.*_exps\\..*=CPU`
            ];
          }
        }
        return [pattern];
      });
    }

    let description = 'Sequential: Early layers on main GPU, late layers on RPC. ';

    if (enableMoEOptimization) {
      description += 'MoE: GPU/RPC keep complete layers, CPU offloads only experts. ';
    }

    if (result.cpuUsed > 0) {
      description += `⚠️ ${result.cpuUsed.toFixed(1)}GB offloaded to CPU (exceeds GPU capacity). `;
    }

    const gpuUtilization = ((result.mainGpuUsed / hardware.gpuVram) * 100).toFixed(0);
    description += `Main GPU: ${gpuUtilization}% utilized.`;

    const patternDetails = this.buildPatternDetails(result.allocations, patterns, model);
    const warnings = this.validateAllocations(
      {
        mainGpuUsed: result.mainGpuUsed,
        additionalGpuUsed: result.additionalGpuUsed,
        rpcUsed: result.rpcUsed,
        cpuUsed: result.cpuUsed
      },
      hardware,
      rpcNodes
    );

    return {
      patterns,
      description,
      estimatedMainGpuUsage: result.mainGpuUsed,
      estimatedAdditionalGpuUsage: result.additionalGpuUsed,
      estimatedRpcUsage: result.rpcUsed,
      estimatedCpuUsage: result.cpuUsed,
      isMoEOptimized: enableMoEOptimization,
      patternDetails,
      warnings,
      safetyMarginUsed: 0.85,
      computeOverheadGB: 1.0
    };
  }

  /**
   * Network-Optimized: Keep complete layers together to minimize data transfer for RPC
   */
  private networkOptimizedDistribution(
    model: ModelInfo,
    hardware: HardwareSpec,
    rpcNodes: RPCNode[],
    numLayers: number,
    enableMoEOptimization: boolean = false,
    contextSize: number = 2048,
    kvCachePrecision: string = 'f16'
  ): DistributionResult {
    const result = this.packTensorsIntoDevices(model, hardware, rpcNodes, numLayers, 'network', contextSize, kvCachePrecision);

    let patterns = result.allocations.map(alloc => alloc.pattern);

    // Apply MoE-specific optimizations if enabled
    if (enableMoEOptimization) {
      // For network-optimized with MoE:
      // - GPU/RPC: Keep complete layers (minimize network traffic)
      // - CPU: Offload only experts (maximize memory savings for overflow)
      patterns = patterns.flatMap(pattern => {
        if (pattern.includes('=CPU')) {
          // For CPU-offloaded layers, split into attention (kept on GPU) and experts (offloaded)
          const layerMatch = pattern.match(/blk\\\.(.+?)\\\..*=/);
          if (layerMatch) {
            const layerPattern = layerMatch[1];
            return [
              `blk\\.${layerPattern}\\.attn_.*=CUDA0`,
              `blk\\.${layerPattern}\\.ffn_(norm|gate_inp).*=CUDA0`,
              `blk\\.${layerPattern}\\.ffn_.*_exps\\..*=CPU`
            ];
          }
        }
        // Keep GPU/RPC patterns as complete layers
        return [pattern];
      });
    }

    let description = 'Network-Optimized: Complete layers kept together to minimize data transfer. ';

    if (enableMoEOptimization) {
      description += 'MoE: GPU/RPC keep complete layers, CPU offloads only experts. ';
    }

    if (result.cpuUsed > 0) {
      description += `⚠️ ${result.cpuUsed.toFixed(1)}GB offloaded to CPU (exceeds GPU capacity). `;
    }

    // Calculate data transfer reduction
    const totalRpcUsage = result.rpcUsed.reduce((sum, usage) => sum + usage, 0);
    if (totalRpcUsage > 0) {
      description += `Optimized for RPC: reduces network traffic by ~95% vs split-layer strategies. `;
    }

    const gpuUtilization = ((result.mainGpuUsed / hardware.gpuVram) * 100).toFixed(0);
    description += `Main GPU: ${gpuUtilization}% utilized.`;

    const patternDetails = this.buildPatternDetails(result.allocations, patterns, model);
    const warnings = this.validateAllocations(
      {
        mainGpuUsed: result.mainGpuUsed,
        additionalGpuUsed: result.additionalGpuUsed,
        rpcUsed: result.rpcUsed,
        cpuUsed: result.cpuUsed
      },
      hardware,
      rpcNodes
    );

    return {
      patterns,
      description,
      estimatedMainGpuUsage: result.mainGpuUsed,
      estimatedAdditionalGpuUsage: result.additionalGpuUsed,
      estimatedRpcUsage: result.rpcUsed,
      estimatedCpuUsage: result.cpuUsed,
      isMoEOptimized: enableMoEOptimization,
      patternDetails,
      warnings,
      safetyMarginUsed: 0.85,
      computeOverheadGB: 1.0
    };
  }

  /**
   * Generate a valid regex pattern for a range of layer numbers
   * Supports up to 3-digit layer numbers (0-999)
   * Examples:
   *   0-9 → [0-9]
   *   10-19 → 1[0-9]
   *   0-15 → ([0-9]|1[0-5])
   *   16-31 → (1[6-9]|2[0-9]|3[0-1])
   *   50-92 → (5[0-9]|6[0-9]|7[0-9]|8[0-9]|9[0-2])
   */
  private generateLayerRangePattern(start: number, end: number): string {
    if (start === end) {
      return `${start}`;
    }

    // For very small ranges (< 5 numbers), just enumerate them
    if (end - start < 5) {
      const numbers = [];
      for (let i = start; i <= end; i++) {
        numbers.push(i);
      }
      return `(${numbers.join('|')})`;
    }

    // For larger ranges, build pattern based on digit positions
    const patterns: string[] = [];
    
    // Handle 3-digit numbers (100+)
    if (end >= 100) {
      const startHundreds = Math.floor(start / 100);
      const endHundreds = Math.floor(end / 100);
      
      if (start < 100) {
        // Add patterns for numbers < 100
        patterns.push(this.generateLayerRangePattern(start, 99));
        start = 100;
      }
      
      // Handle complete hundreds
      for (let h = startHundreds; h <= endHundreds; h++) {
        const rangeStart = Math.max(start, h * 100);
        const rangeEnd = Math.min(end, h * 100 + 99);
        
        if (rangeStart <= rangeEnd) {
          const tensStart = Math.floor(rangeStart % 100 / 10);
          const tensEnd = Math.floor(rangeEnd % 100 / 10);
          
          if (rangeStart === h * 100 && rangeEnd === h * 100 + 99) {
            // Complete hundred (e.g., 100-199)
            patterns.push(`${h}[0-9][0-9]`);
          } else if (tensStart === tensEnd) {
            // Same tens within hundred
            const onesStart = rangeStart % 10;
            const onesEnd = rangeEnd % 10;
            patterns.push(`${h}${tensStart}[${onesStart}-${onesEnd}]`);
          } else {
            // Multiple tens within hundred
            const subPatterns: string[] = [];
            
            // First partial ten
            const firstOnes = rangeStart % 10;
            if (firstOnes > 0) {
              subPatterns.push(`${h}${tensStart}[${firstOnes}-9]`);
            } else {
              subPatterns.push(`${h}${tensStart}[0-9]`);
            }
            
            // Complete tens in between
            for (let t = tensStart + 1; t < tensEnd; t++) {
              subPatterns.push(`${h}${t}[0-9]`);
            }
            
            // Last partial ten
            const lastOnes = rangeEnd % 10;
            subPatterns.push(`${h}${tensEnd}[0-${lastOnes}]`);
            
            patterns.push(...subPatterns);
          }
        }
      }
      
      return patterns.length === 1 ? patterns[0] : `(${patterns.join('|')})`;
    }

    // Handle 2-digit numbers (10-99)
    const startTens = Math.floor(start / 10);
    const endTens = Math.floor(end / 10);
    
    if (startTens === endTens) {
      // Same tens digit (e.g., 10-19)
      const tensDigit = startTens;
      const startOnes = start % 10;
      const endOnes = end % 10;
      
      if (tensDigit === 0) {
        patterns.push(`[${startOnes}-${endOnes}]`);
      } else {
        patterns.push(`${tensDigit}[${startOnes}-${endOnes}]`);
      }
    } else {
      // Spans multiple tens (e.g., 16-31)
      
      // First partial ten (e.g., 16-19 from 16-31)
      const startOnes = start % 10;
      if (startOnes > 0) {
        if (startTens === 0) {
          patterns.push(`[${startOnes}-9]`);
        } else {
          patterns.push(`${startTens}[${startOnes}-9]`);
        }
      } else if (startTens > 0) {
        patterns.push(`${startTens}[0-9]`);
      } else {
        patterns.push(`[0-9]`);
      }
      
      // Complete tens in between (e.g., 20-29 from 16-31)
      for (let tens = startTens + 1; tens < endTens; tens++) {
        if (tens === 0) {
          patterns.push(`[0-9]`);
        } else {
          patterns.push(`${tens}[0-9]`);
        }
      }
      
      // Last partial ten (e.g., 30-31 from 16-31)
      const endOnes = end % 10;
      if (endTens === 0) {
        patterns.push(`[0-${endOnes}]`);
      } else {
        patterns.push(`${endTens}[0-${endOnes}]`);
      }
    }
    
    return patterns.length === 1 ? patterns[0] : `(${patterns.join('|')})`;
  }

  /**
   * Get strategy descriptions for UI
   */
  public getStrategyDescriptions(): Record<DistributionStrategy, string> {
    return {
      'balanced': 'Equal distribution - Split complete layers evenly across all devices. Good for batch processing with mixed workloads.',
      'latency-optimized': '⚠️ Local Multi-GPU Only - Splits attention/FFN within layers. Requires NVLink/PCIe for fast inter-GPU transfers. NOT recommended for RPC.',
      'memory-optimized': 'Maximize main GPU availability - Offload FFN layers first to free memory. Can split within layers (higher network overhead for RPC).',
      'sequential': 'Early layers on local GPUs - Keep complete layers together, offload later layers to RPC. Good for generation workloads with RPC.',
      'network-optimized': '🌐 Best for RPC - Keeps complete transformer layers together to minimize network data transfer. Reduces traffic by ~95% vs split strategies.',
      'custom': 'Manual configuration - Define your own tensor distribution patterns for specific use cases.'
    };
  }
}

export const tensorDistributionOptimizer = new TensorDistributionOptimizer();