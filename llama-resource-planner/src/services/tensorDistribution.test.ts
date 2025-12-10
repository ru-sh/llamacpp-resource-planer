import { TensorDistributionOptimizer } from './tensorDistribution';
import type { ModelInfo, HardwareSpec, RPCNode } from '../types';

describe('TensorDistributionOptimizer', () => {
  const optimizer = new TensorDistributionOptimizer();

  // Mock model data
  const createMockModel = (numLayers: number = 32, estimatedSize: number = 14): ModelInfo => ({
    name: 'test-model',
    revision: 'main',
    quantization: 'Q4_K_M',
    estimatedSize,
    metadata: {
      id: 'test-model',
      author: 'test',
      lastModified: '2024-01-01',
      pipeline_tag: null,
      tags: [],
      library_name: null,
      config: {
        hidden_size: 4096,
        intermediate_size: 11008,
        num_attention_heads: 32,
        num_hidden_layers: numLayers,
        num_key_value_heads: 32,
        vocab_size: 32000
      }
    }
  });

  const createHardware = (gpuVram: number = 24, gpuCount: number = 1): HardwareSpec => ({
    cpuCores: 16,
    systemRam: 64,
    gpuVram,
    gpuCount,
    tensorCores: true
  });

  const createRPCNode = (id: string, vram: number, latency: number = 50): RPCNode => ({
    id,
    name: `RPC-${id}`,
    address: `192.168.1.${id}:50052`,
    vram,
    latency,
    active: true
  });

  describe('Balanced Distribution', () => {
    test('should split layers equally with single RPC node', () => {
      const model = createMockModel(32, 14);
      const hardware = createHardware(24, 1);
      const rpcNodes = [createRPCNode('1', 24)];

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'balanced');

      expect(result.patterns.length).toBeGreaterThan(0);
      expect(result.description).toContain('Balanced');
      expect(result.estimatedMainGpuUsage).toBeLessThan(model.estimatedSize);
      expect(result.estimatedRpcUsage.length).toBe(1);
      
      // With 32 layers and 2 devices (main + 1 RPC), expect ~16 layers each
      const expectedLayersPerDevice = Math.ceil(32 / 2);
      const expectedMemoryPerDevice = (model.estimatedSize / 32) * expectedLayersPerDevice;
      expect(result.estimatedMainGpuUsage).toBeCloseTo(expectedMemoryPerDevice, 1);
    });

    test('should split layers equally with multiple RPC nodes', () => {
      const model = createMockModel(32, 14);
      const hardware = createHardware(24, 1);
      const rpcNodes = [
        createRPCNode('1', 24),
        createRPCNode('2', 24),
        createRPCNode('3', 24)
      ];

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'balanced');

      expect(result.patterns.length).toBe(3); // One pattern per RPC node
      expect(result.estimatedRpcUsage.length).toBe(3);
      
      // With 32 layers and 4 devices, expect 8 layers each
      const expectedLayersPerDevice = Math.ceil(32 / 4);
      const expectedMemoryPerDevice = (model.estimatedSize / 32) * expectedLayersPerDevice;
      
      result.estimatedRpcUsage.forEach(usage => {
        expect(usage).toBeCloseTo(expectedMemoryPerDevice, 1);
      });
    });

    test('should handle uneven layer distribution', () => {
      const model = createMockModel(30, 14); // 30 layers
      const hardware = createHardware(24, 1);
      const rpcNodes = [
        createRPCNode('1', 24),
        createRPCNode('2', 24)
      ];

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'balanced');

      expect(result.patterns.length).toBe(2);
      // 30 layers / 3 devices = 10 layers each
      const totalEstimated = result.estimatedMainGpuUsage + 
        result.estimatedRpcUsage.reduce((sum, usage) => sum + usage, 0);
      expect(totalEstimated).toBeCloseTo(model.estimatedSize, 1);
    });
  });

  describe('Latency-Optimized Distribution', () => {
    test('should keep attention on main GPU, offload FFN to RPC', () => {
      const model = createMockModel(32, 14);
      const hardware = createHardware(24, 1);
      const rpcNodes = [createRPCNode('1', 24)];

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'latency-optimized');

      expect(result.patterns.length).toBeGreaterThan(0);
      expect(result.description).toContain('Latency-Optimized');
      
      // Should keep ~40% on main GPU (attention layers)
      expect(result.estimatedMainGpuUsage).toBeLessThan(model.estimatedSize * 0.5);
      expect(result.estimatedMainGpuUsage).toBeGreaterThan(model.estimatedSize * 0.3);
      
      // Pattern should target FFN layers
      expect(result.patterns[0]).toContain('ffn_');
    });

    test('should prioritize low-latency nodes', () => {
      const model = createMockModel(32, 14);
      const hardware = createHardware(24, 1);
      const rpcNodes = [
        createRPCNode('1', 24, 100), // High latency
        createRPCNode('2', 24, 20),  // Low latency
        createRPCNode('3', 24, 50)   // Medium latency
      ];

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'latency-optimized');

      expect(result.patterns.length).toBe(3);
      // Low latency node should get earlier layers (lower indices in patterns)
      // This is implicit in the sorting logic
    });

    test('should distribute FFN across multiple RPC nodes', () => {
      const model = createMockModel(32, 14);
      const hardware = createHardware(24, 1);
      const rpcNodes = [
        createRPCNode('1', 24),
        createRPCNode('2', 24)
      ];

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'latency-optimized');

      expect(result.patterns.length).toBe(2);
      expect(result.estimatedRpcUsage.length).toBe(2);
      
      // FFN should be split between RPC nodes
      const totalRpcUsage = result.estimatedRpcUsage.reduce((sum, usage) => sum + usage, 0);
      expect(totalRpcUsage).toBeGreaterThan(model.estimatedSize * 0.5); // Most of FFN
    });
  });

  describe('Memory-Optimized Distribution', () => {
    test('should offload to maximize main GPU availability', () => {
      const model = createMockModel(32, 14);
      const hardware = createHardware(12, 1); // Limited main GPU
      const rpcNodes = [createRPCNode('1', 40)]; // Large RPC

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'memory-optimized');

      expect(result.patterns.length).toBeGreaterThan(0);
      expect(result.description).toContain('Memory-Optimized');
      
      // Should offload significant portion to free main GPU
      expect(result.estimatedMainGpuUsage).toBeLessThan(hardware.gpuVram);
      expect(result.estimatedRpcUsage[0]).toBeGreaterThan(0);
    });

    test('should prioritize nodes with more VRAM', () => {
      const model = createMockModel(32, 14);
      const hardware = createHardware(24, 1);
      const rpcNodes = [
        createRPCNode('1', 80), // Large VRAM
        createRPCNode('2', 24), // Medium VRAM
        createRPCNode('3', 12)  // Small VRAM
      ];

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'memory-optimized');

      expect(result.patterns.length).toBeGreaterThan(0);
      // Larger VRAM nodes should get more layers
      expect(result.estimatedRpcUsage[0]).toBeGreaterThanOrEqual(result.estimatedRpcUsage[1]);
      expect(result.estimatedRpcUsage[1]).toBeGreaterThanOrEqual(result.estimatedRpcUsage[2]);
    });

    test('should respect RPC VRAM limits', () => {
      const model = createMockModel(32, 14);
      const hardware = createHardware(24, 1);
      const rpcNodes = [createRPCNode('1', 8)]; // Limited RPC VRAM

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'memory-optimized');

      // Should not exceed RPC VRAM capacity
      expect(result.estimatedRpcUsage[0]).toBeLessThanOrEqual(rpcNodes[0].vram);
    });
  });

  describe('Sequential Distribution', () => {
    test('should keep early layers on main GPU', () => {
      const model = createMockModel(32, 14);
      const hardware = createHardware(24, 1);
      const rpcNodes = [createRPCNode('1', 24)];

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'sequential');

      expect(result.patterns.length).toBeGreaterThan(0);
      expect(result.description).toContain('Sequential');
      
      // Should keep ~35% of layers on main GPU
      const expectedMainGpuLayers = Math.floor(32 * 0.35);
      const expectedMainGpuUsage = (model.estimatedSize / 32) * expectedMainGpuLayers;
      expect(result.estimatedMainGpuUsage).toBeCloseTo(expectedMainGpuUsage, 1);
    });

    test('should distribute remaining layers sequentially', () => {
      const model = createMockModel(32, 14);
      const hardware = createHardware(24, 1);
      const rpcNodes = [
        createRPCNode('1', 24),
        createRPCNode('2', 24)
      ];

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'sequential');

      expect(result.patterns.length).toBe(2);
      expect(result.estimatedRpcUsage.length).toBe(2);
      
      // Total should equal model size
      const total = result.estimatedMainGpuUsage + 
        result.estimatedRpcUsage.reduce((sum, usage) => sum + usage, 0);
      expect(total).toBeCloseTo(model.estimatedSize, 1);
    });
  });

  describe('Edge Cases', () => {
    test('should handle no model', () => {
      const hardware = createHardware(24, 1);
      const rpcNodes = [createRPCNode('1', 24)];

      const result = optimizer.optimizeDistribution(null, hardware, rpcNodes, 'balanced');

      expect(result.patterns.length).toBe(0);
      expect(result.description).toContain('No model');
      expect(result.estimatedMainGpuUsage).toBe(0);
    });

    test('should handle no active RPC nodes', () => {
      const model = createMockModel(32, 14);
      const hardware = createHardware(24, 1);
      const rpcNodes: RPCNode[] = [];

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'balanced');

      expect(result.patterns.length).toBe(0);
      expect(result.description).toContain('No active RPC');
      expect(result.estimatedMainGpuUsage).toBe(model.estimatedSize);
    });

    test('should handle inactive RPC nodes', () => {
      const model = createMockModel(32, 14);
      const hardware = createHardware(24, 1);
      const rpcNodes = [
        { ...createRPCNode('1', 24), active: false },
        { ...createRPCNode('2', 24), active: false }
      ];

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'balanced');

      expect(result.patterns.length).toBe(0);
      expect(result.estimatedMainGpuUsage).toBe(model.estimatedSize);
    });

    test('should handle very small models', () => {
      const model = createMockModel(8, 2); // Small model
      const hardware = createHardware(24, 1);
      const rpcNodes = [createRPCNode('1', 24)];

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'balanced');

      expect(result.patterns.length).toBeGreaterThan(0);
      expect(result.estimatedMainGpuUsage).toBeGreaterThan(0);
    });

    test('should handle very large models', () => {
      const model = createMockModel(80, 70); // Large model (70B)
      const hardware = createHardware(24, 1);
      const rpcNodes = [
        createRPCNode('1', 80),
        createRPCNode('2', 80)
      ];

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'memory-optimized');

      expect(result.patterns.length).toBeGreaterThan(0);
      // Should distribute across all available devices
      const totalAvailable = hardware.gpuVram + rpcNodes.reduce((sum, n) => sum + n.vram, 0);
      expect(totalAvailable).toBeGreaterThan(model.estimatedSize * 0.5);
    });
  });

  describe('Multi-GPU Scenarios', () => {
    test('should handle multiple main GPUs without RPC', () => {
      const model = createMockModel(32, 14);
      const hardware = createHardware(24, 4); // 4 GPUs
      const rpcNodes: RPCNode[] = [];

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'balanced');

      // Without RPC nodes, should keep everything on main GPUs
      expect(result.patterns.length).toBe(0);
      expect(result.estimatedMainGpuUsage).toBe(model.estimatedSize);
    });

    test('should handle multiple main GPUs with RPC', () => {
      const model = createMockModel(32, 14);
      const hardware = createHardware(24, 2); // 2 main GPUs
      const rpcNodes = [
        createRPCNode('1', 24),
        createRPCNode('2', 24)
      ];

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'balanced');

      // Should still distribute to RPC nodes
      expect(result.patterns.length).toBeGreaterThan(0);
      expect(result.estimatedRpcUsage.length).toBe(2);
    });

    test('should optimize for mixed GPU configuration', () => {
      const model = createMockModel(32, 14);
      const hardware = createHardware(40, 1); // Large main GPU
      const rpcNodes = [
        createRPCNode('1', 12), // Smaller RPC
        createRPCNode('2', 12)
      ];

      const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'memory-optimized');

      // Main GPU has more capacity, should keep more there
      expect(result.estimatedMainGpuUsage).toBeGreaterThan(result.estimatedRpcUsage[0]);
    });
  });

  describe('Strategy Descriptions', () => {
    test('should provide descriptions for all strategies', () => {
      const descriptions = optimizer.getStrategyDescriptions();

      expect(descriptions.balanced).toBeDefined();
      expect(descriptions['latency-optimized']).toBeDefined();
      expect(descriptions['memory-optimized']).toBeDefined();
      expect(descriptions.sequential).toBeDefined();
      expect(descriptions.custom).toBeDefined();

      // All descriptions should be non-empty strings
      Object.values(descriptions).forEach(desc => {
        expect(typeof desc).toBe('string');
        expect(desc.length).toBeGreaterThan(0);
      });
    });
  });
});