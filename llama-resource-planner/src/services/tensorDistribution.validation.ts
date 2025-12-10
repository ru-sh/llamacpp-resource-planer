/**
 * Validation tests for Tensor Distribution Optimizer
 * Run with: npx tsx src/services/tensorDistribution.validation.ts
 */

import { TensorDistributionOptimizer } from './tensorDistribution';
import type { ModelInfo, HardwareSpec, RPCNode } from '../types';

const optimizer = new TensorDistributionOptimizer();

// Helper to create mock data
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

// Test runner
let passedTests = 0;
let failedTests = 0;

function assert(condition: boolean, message: string) {
  if (!condition) {
    console.error(`❌ FAILED: ${message}`);
    failedTests++;
    return false;
  }
  passedTests++;
  return true;
}

function testCase(name: string, fn: () => void) {
  console.log(`\n🧪 ${name}`);
  try {
    fn();
    console.log(`✅ PASSED`);
  } catch (error) {
    console.error(`❌ FAILED: ${error}`);
    failedTests++;
  }
}

console.log('='.repeat(80));
console.log('TENSOR DISTRIBUTION OPTIMIZER VALIDATION TESTS');
console.log('='.repeat(80));

// Test 1: Balanced Distribution with Single RPC Node
testCase('Balanced Distribution - Single RPC Node', () => {
  const model = createMockModel(32, 14);
  const hardware = createHardware(24, 1);
  const rpcNodes = [createRPCNode('1', 24)];

  const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'balanced');

  assert(result.patterns.length > 0, 'Should generate patterns');
  assert(result.description.includes('Balanced'), 'Description should mention Balanced');
  assert(result.estimatedMainGpuUsage < model.estimatedSize, 'Main GPU usage should be less than total');
  assert(result.estimatedRpcUsage.length === 1, 'Should have 1 RPC usage estimate');
  
  const expectedLayersPerDevice = Math.ceil(32 / 2);
  const expectedMemoryPerDevice = (model.estimatedSize / 32) * expectedLayersPerDevice;
  const diff = Math.abs(result.estimatedMainGpuUsage - expectedMemoryPerDevice);
  assert(diff < 1, `Main GPU usage should be ~${expectedMemoryPerDevice}GB, got ${result.estimatedMainGpuUsage}GB`);
  
  console.log(`  📊 Main GPU: ${result.estimatedMainGpuUsage.toFixed(2)}GB`);
  console.log(`  📊 RPC Node: ${result.estimatedRpcUsage[0].toFixed(2)}GB`);
  console.log(`  📝 Patterns: ${result.patterns.length}`);
});

// Test 2: Balanced Distribution with Multiple RPC Nodes
testCase('Balanced Distribution - Multiple RPC Nodes', () => {
  const model = createMockModel(32, 14);
  const hardware = createHardware(24, 1);
  const rpcNodes = [
    createRPCNode('1', 24),
    createRPCNode('2', 24),
    createRPCNode('3', 24)
  ];

  const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'balanced');

  assert(result.patterns.length === 3, 'Should generate 3 patterns (one per RPC node)');
  assert(result.estimatedRpcUsage.length === 3, 'Should have 3 RPC usage estimates');
  
  const total = result.estimatedMainGpuUsage + result.estimatedRpcUsage.reduce((s, u) => s + u, 0);
  const diff = Math.abs(total - model.estimatedSize);
  assert(diff < 2, `Total usage should equal model size (${model.estimatedSize}GB), got ${total.toFixed(2)}GB`);
  
  console.log(`  📊 Main GPU: ${result.estimatedMainGpuUsage.toFixed(2)}GB`);
  result.estimatedRpcUsage.forEach((usage, i) => {
    console.log(`  📊 RPC Node ${i + 1}: ${usage.toFixed(2)}GB`);
  });
});

// Test 3: Latency-Optimized Distribution
testCase('Latency-Optimized Distribution', () => {
  const model = createMockModel(32, 14);
  const hardware = createHardware(24, 1);
  const rpcNodes = [createRPCNode('1', 24)];

  const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'latency-optimized');

  assert(result.patterns.length > 0, 'Should generate patterns');
  assert(result.description.includes('Latency-Optimized'), 'Description should mention Latency-Optimized');
  assert(result.estimatedMainGpuUsage < model.estimatedSize * 0.5, 'Main GPU should have <50% (attention only)');
  assert(result.estimatedMainGpuUsage > model.estimatedSize * 0.3, 'Main GPU should have >30%');
  assert(result.patterns[0].includes('ffn_'), 'Pattern should target FFN layers');
  
  console.log(`  📊 Main GPU (Attention): ${result.estimatedMainGpuUsage.toFixed(2)}GB (${((result.estimatedMainGpuUsage/model.estimatedSize)*100).toFixed(0)}%)`);
  console.log(`  📊 RPC Node (FFN): ${result.estimatedRpcUsage[0].toFixed(2)}GB (${((result.estimatedRpcUsage[0]/model.estimatedSize)*100).toFixed(0)}%)`);
});

// Test 4: Latency-Optimized with Multiple Nodes (Latency Priority)
testCase('Latency-Optimized - Prioritize Low Latency Nodes', () => {
  const model = createMockModel(32, 14);
  const hardware = createHardware(24, 1);
  const rpcNodes = [
    createRPCNode('1', 24, 100), // High latency
    createRPCNode('2', 24, 20),  // Low latency
    createRPCNode('3', 24, 50)   // Medium latency
  ];

  const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'latency-optimized');

  assert(result.patterns.length === 3, 'Should generate 3 patterns');
  console.log(`  📊 Generated ${result.patterns.length} patterns for latency-sorted nodes`);
  console.log(`  ℹ️  Low-latency nodes get earlier layers (implicit in sorting)`);
});

// Test 5: Memory-Optimized Distribution
testCase('Memory-Optimized Distribution', () => {
  const model = createMockModel(32, 14);
  const hardware = createHardware(12, 1); // Limited main GPU
  const rpcNodes = [createRPCNode('1', 40)]; // Large RPC

  const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'memory-optimized');

  assert(result.patterns.length > 0, 'Should generate patterns');
  assert(result.description.includes('Memory-Optimized'), 'Description should mention Memory-Optimized');
  assert(result.estimatedMainGpuUsage < hardware.gpuVram, 'Main GPU usage should be under capacity');
  assert(result.estimatedRpcUsage[0] > 0, 'RPC should have some usage');
  
  console.log(`  📊 Main GPU: ${result.estimatedMainGpuUsage.toFixed(2)}GB / ${hardware.gpuVram}GB (${((result.estimatedMainGpuUsage/hardware.gpuVram)*100).toFixed(0)}%)`);
  console.log(`  📊 RPC Node: ${result.estimatedRpcUsage[0].toFixed(2)}GB / ${rpcNodes[0].vram}GB (${((result.estimatedRpcUsage[0]/rpcNodes[0].vram)*100).toFixed(0)}%)`);
});

// Test 6: Memory-Optimized with Different VRAM Sizes
testCase('Memory-Optimized - Prioritize High VRAM Nodes', () => {
  const model = createMockModel(32, 14);
  const hardware = createHardware(24, 1);
  const rpcNodes = [
    createRPCNode('1', 80), // Large VRAM
    createRPCNode('2', 24), // Medium VRAM
    createRPCNode('3', 12)  // Small VRAM
  ];

  const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'memory-optimized');

  assert(result.patterns.length > 0, 'Should generate patterns');
  assert(result.estimatedRpcUsage[0] >= result.estimatedRpcUsage[1], 'Larger VRAM node should get more');
  assert(result.estimatedRpcUsage[1] >= result.estimatedRpcUsage[2], 'Medium VRAM node should get more than small');
  
  console.log(`  📊 RPC Node 1 (80GB): ${result.estimatedRpcUsage[0].toFixed(2)}GB`);
  console.log(`  📊 RPC Node 2 (24GB): ${result.estimatedRpcUsage[1].toFixed(2)}GB`);
  console.log(`  📊 RPC Node 3 (12GB): ${result.estimatedRpcUsage[2].toFixed(2)}GB`);
});

// Test 7: Sequential Distribution
testCase('Sequential Distribution', () => {
  const model = createMockModel(32, 14);
  const hardware = createHardware(24, 1);
  const rpcNodes = [createRPCNode('1', 24)];

  const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'sequential');

  assert(result.patterns.length > 0, 'Should generate patterns');
  assert(result.description.includes('Sequential'), 'Description should mention Sequential');
  
  const expectedMainGpuLayers = Math.floor(32 * 0.35);
  const expectedMainGpuUsage = (model.estimatedSize / 32) * expectedMainGpuLayers;
  const diff = Math.abs(result.estimatedMainGpuUsage - expectedMainGpuUsage);
  assert(diff < 1, `Main GPU should keep ~35% of layers (${expectedMainGpuUsage.toFixed(2)}GB)`);
  
  console.log(`  📊 Main GPU (Early Layers): ${result.estimatedMainGpuUsage.toFixed(2)}GB (${((result.estimatedMainGpuUsage/model.estimatedSize)*100).toFixed(0)}%)`);
  console.log(`  📊 RPC Node (Later Layers): ${result.estimatedRpcUsage[0].toFixed(2)}GB (${((result.estimatedRpcUsage[0]/model.estimatedSize)*100).toFixed(0)}%)`);
});

// Test 8: Edge Case - No Model
testCase('Edge Case - No Model', () => {
  const hardware = createHardware(24, 1);
  const rpcNodes = [createRPCNode('1', 24)];

  const result = optimizer.optimizeDistribution(null, hardware, rpcNodes, 'balanced');

  assert(result.patterns.length === 0, 'Should generate no patterns');
  assert(result.description.includes('No model'), 'Description should mention no model');
  assert(result.estimatedMainGpuUsage === 0, 'Main GPU usage should be 0');
  
  console.log(`  ℹ️  Correctly handles null model`);
});

// Test 9: Edge Case - No Active RPC Nodes
testCase('Edge Case - No Active RPC Nodes', () => {
  const model = createMockModel(32, 14);
  const hardware = createHardware(24, 1);
  const rpcNodes: RPCNode[] = [];

  const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'balanced');

  assert(result.patterns.length === 0, 'Should generate no patterns');
  assert(result.description.includes('No active RPC'), 'Description should mention no RPC nodes');
  assert(result.estimatedMainGpuUsage === model.estimatedSize, 'All model should be on main GPU');
  
  console.log(`  ℹ️  Correctly handles no RPC nodes`);
});

// Test 10: Multi-GPU Scenario
testCase('Multi-GPU - Multiple Main GPUs with RPC', () => {
  const model = createMockModel(32, 14);
  const hardware = createHardware(24, 2); // 2 main GPUs
  const rpcNodes = [
    createRPCNode('1', 24),
    createRPCNode('2', 24)
  ];

  const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'balanced');

  assert(result.patterns.length > 0, 'Should still distribute to RPC nodes');
  assert(result.estimatedRpcUsage.length === 2, 'Should have 2 RPC usage estimates');
  
  console.log(`  📊 Main GPUs (${hardware.gpuCount}x ${hardware.gpuVram}GB): ${result.estimatedMainGpuUsage.toFixed(2)}GB`);
  result.estimatedRpcUsage.forEach((usage, i) => {
    console.log(`  📊 RPC Node ${i + 1}: ${usage.toFixed(2)}GB`);
  });
});

// Test 11: Large Model Scenario
testCase('Large Model - 70B Parameters', () => {
  const model = createMockModel(80, 70); // 70B model
  const hardware = createHardware(24, 1);
  const rpcNodes = [
    createRPCNode('1', 80),
    createRPCNode('2', 80)
  ];

  const result = optimizer.optimizeDistribution(model, hardware, rpcNodes, 'memory-optimized');

  assert(result.patterns.length > 0, 'Should generate patterns');
  const totalCapacity = hardware.gpuVram + rpcNodes.reduce((sum, n) => sum + n.vram, 0);
  assert(totalCapacity > model.estimatedSize * 0.5, 'Total capacity should handle large model');
  
  console.log(`  📊 Model Size: ${model.estimatedSize}GB`);
  console.log(`  📊 Total Capacity: ${totalCapacity}GB`);
  console.log(`  📊 Main GPU: ${result.estimatedMainGpuUsage.toFixed(2)}GB`);
  result.estimatedRpcUsage.forEach((usage, i) => {
    console.log(`  📊 RPC Node ${i + 1}: ${usage.toFixed(2)}GB`);
  });
});

// Test 12: Strategy Descriptions
testCase('Strategy Descriptions', () => {
  const descriptions = optimizer.getStrategyDescriptions();

  assert(descriptions.balanced !== undefined, 'Should have balanced description');
  assert(descriptions['latency-optimized'] !== undefined, 'Should have latency-optimized description');
  assert(descriptions['memory-optimized'] !== undefined, 'Should have memory-optimized description');
  assert(descriptions.sequential !== undefined, 'Should have sequential description');
  assert(descriptions.custom !== undefined, 'Should have custom description');

  Object.entries(descriptions).forEach(([strategy, desc]) => {
    assert(typeof desc === 'string' && desc.length > 0, `${strategy} should have non-empty description`);
    console.log(`  ✓ ${strategy}: "${desc.substring(0, 50)}..."`);
  });
});

// Summary
console.log('\n' + '='.repeat(80));
console.log('TEST SUMMARY');
console.log('='.repeat(80));
console.log(`✅ Passed: ${passedTests}`);
console.log(`❌ Failed: ${failedTests}`);
console.log(`📊 Total: ${passedTests + failedTests}`);
console.log(`🎯 Success Rate: ${((passedTests / (passedTests + failedTests)) * 100).toFixed(1)}%`);
console.log('='.repeat(80));

if (failedTests > 0) {
  process.exit(1);
}