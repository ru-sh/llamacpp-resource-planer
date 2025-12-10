import React, { useState } from 'react';
import { tensorDistributionOptimizer, type DistributionStrategy } from '../services/tensorDistribution';
import type { ModelInfo, HardwareSpec, RPCNode } from '../types';

interface TensorDistributionOptimizerProps {
  model: ModelInfo | null;
  hardware: HardwareSpec;
  rpcNodes: RPCNode[];
  onApplyDistribution: (patterns: string[]) => void;
  contextSize: number;
  kvCachePrecision: string;
}

const TensorDistributionOptimizer: React.FC<TensorDistributionOptimizerProps> = ({
  model,
  hardware,
  rpcNodes,
  onApplyDistribution,
  contextSize,
  kvCachePrecision
}) => {
  const [selectedStrategy, setSelectedStrategy] = useState<DistributionStrategy>('balanced');
  const [showPreview, setShowPreview] = useState(false);
  const [previewResult, setPreviewResult] = useState<ReturnType<typeof tensorDistributionOptimizer.optimizeDistribution> | null>(null);
  const [enableMoEOptimization, setEnableMoEOptimization] = useState(true);

  const strategies = tensorDistributionOptimizer.getStrategyDescriptions();
  const activeNodes = rpcNodes.filter(node => node.active);

  // Check if model is MoE
  const isMoEModel = model?.metadata?.config?.expert_count && model.metadata.config.expert_count > 0;

  // Check if user is using latency-optimized with RPC nodes (suboptimal)
  const showRpcWarning = selectedStrategy === 'latency-optimized' && activeNodes.length > 0;

  // Determine if optimizer is useful in current setup
  const hasMultipleGpus = hardware.gpuCount > 1;
  const hasRpcNodes = activeNodes.length > 0;
  const isOptimizerUseful = hasMultipleGpus || hasRpcNodes || !model;

  const handleOptimize = () => {
    const result = tensorDistributionOptimizer.optimizeDistribution(
      model,
      hardware,
      rpcNodes,
      selectedStrategy,
      enableMoEOptimization,
      contextSize,
      kvCachePrecision.toLowerCase()
    );
    setPreviewResult(result);
    setShowPreview(true);
  };

  const handleApply = () => {
    const result = tensorDistributionOptimizer.optimizeDistribution(
      model,
      hardware,
      rpcNodes,
      selectedStrategy,
      enableMoEOptimization,
      contextSize,
      kvCachePrecision.toLowerCase()
    );
    onApplyDistribution(result.patterns);
    setShowPreview(false);
  };

  // Show helpful message only if single GPU and no RPC nodes
  if (!isOptimizerUseful && hardware.gpuCount === 1) {
    return (
      <div className="bg-white p-6 rounded-lg shadow">
        <h2 className="text-xl font-semibold mb-4">Automatic Tensor Distribution</h2>
        <div className="text-center py-8 text-gray-500">
          <p className="mb-2">Automatic optimization is most useful for:</p>
          <ul className="text-sm text-left inline-block mt-2 space-y-1">
            <li>• Multi-GPU local setups (configure in Hardware Config)</li>
            <li>• Distributed inference with RPC nodes</li>
            <li>• Optimizing GPU-to-CPU offloading</li>
          </ul>
          <p className="mt-4 text-xs">
            Current setup: Single GPU. You can still use manual tensor distribution below.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="bg-white p-6 rounded-lg shadow">
      <h2 className="text-xl font-semibold mb-4">Automatic Tensor Distribution</h2>
      
      <div className="space-y-4">
        <div>
          <label className="block text-sm font-medium text-gray-700 mb-3">
            Optimization Strategy
          </label>
          <div className="space-y-2">
            {(Object.keys(strategies) as DistributionStrategy[]).map((strategy) => (
              <label
                key={strategy}
                className={`flex items-start p-3 border rounded-lg cursor-pointer transition-colors ${
                  selectedStrategy === strategy
                    ? 'border-blue-500 bg-blue-50'
                    : 'border-gray-200 hover:border-gray-300'
                }`}
              >
                <input
                  type="radio"
                  name="strategy"
                  value={strategy}
                  checked={selectedStrategy === strategy}
                  onChange={(e) => setSelectedStrategy(e.target.value as DistributionStrategy)}
                  className="mt-1 h-4 w-4 text-blue-600 focus:ring-blue-500 border-gray-300"
                />
                <div className="ml-3 flex-1">
                  <div className="font-medium text-gray-900 capitalize">
                    {strategy.replace('-', ' ')}
                  </div>
                  <div className="text-sm text-gray-600 mt-1">
                    {strategies[strategy]}
                  </div>
                </div>
              </label>
            ))}
          </div>
        </div>

        {isMoEModel && (
          <div className="p-4 bg-purple-50 rounded-lg border border-purple-200">
            <div className="flex items-start">
              <div className="flex items-center h-5">
                <input
                  type="checkbox"
                  id="enableMoEOptimization"
                  checked={enableMoEOptimization}
                  onChange={(e) => setEnableMoEOptimization(e.target.checked)}
                  className="w-4 h-4 text-purple-600 focus:ring-purple-500 border-gray-300 rounded"
                />
              </div>
              <div className="ml-3">
                <label htmlFor="enableMoEOptimization" className="text-sm font-medium text-purple-900">
                  🧠 Enable MoE-Specific Optimizations
                </label>
                <p className="text-xs text-purple-700 mt-1">
                  Detected {model?.metadata?.config?.expert_count} experts. When enabled, strategies will use expert-level offloading patterns
                  (e.g., <code className="bg-purple-100 px-1 rounded">.ffn_.*_exps.=CPU</code>) instead of generic FFN patterns.
                  This can improve memory efficiency by selectively offloading expert layers.
                </p>
                {previewResult?.isMoEOptimized && (
                  <p className="text-xs text-purple-700 mt-1 font-medium">
                    ✓ Current preview uses MoE-optimized patterns
                  </p>
                )}
              </div>
            </div>
          </div>
        )}

        {showRpcWarning && (
          <div className="p-4 bg-orange-50 rounded-lg border border-orange-300">
            <div className="flex items-start">
              <svg className="w-5 h-5 text-orange-600 mt-0.5 flex-shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
              </svg>
              <div className="ml-3 text-sm text-orange-800">
                <strong>Warning:</strong> Latency-optimized splits layers within transformer blocks, causing excessive network traffic for RPC nodes.
                <div className="mt-1">
                  <strong>Recommendation:</strong> Use <span className="font-mono bg-orange-100 px-1 rounded">network-optimized</span> strategy instead to reduce data transfer by ~95%.
                </div>
              </div>
            </div>
          </div>
        )}

        <div className="flex space-x-3">
          <button
            onClick={handleOptimize}
            disabled={!model}
            className="flex-1 px-4 py-2 bg-blue-600 text-white rounded-md hover:bg-blue-700 transition-colors duration-200 disabled:opacity-50 disabled:cursor-not-allowed"
          >
            Preview Distribution
          </button>
          <button
            onClick={handleApply}
            disabled={!model}
            className="flex-1 px-4 py-2 bg-green-600 text-white rounded-md hover:bg-green-700 transition-colors duration-200 disabled:opacity-50 disabled:cursor-not-allowed"
          >
            Apply to Configuration
          </button>
        </div>

        {showPreview && previewResult && (
          <div className="mt-4 p-4 bg-gray-50 rounded-lg border border-gray-200">
            <div className="flex justify-between items-start mb-3">
              <h3 className="font-semibold text-gray-900">Distribution Preview</h3>
              <button
                onClick={() => setShowPreview(false)}
                className="text-gray-400 hover:text-gray-600"
              >
                <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                </svg>
              </button>
            </div>

            <div className="space-y-3">
              {/* Display warnings if any */}
              {previewResult.warnings && previewResult.warnings.length > 0 && (
                <div className="p-4 bg-red-50 rounded-lg border-2 border-red-300">
                  <div className="flex items-start">
                    <svg className="w-6 h-6 text-red-600 mt-0.5 flex-shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
                    </svg>
                    <div className="ml-3 flex-1">
                      <h4 className="text-sm font-bold text-red-900 mb-2">Memory Allocation Warnings</h4>
                      <ul className="space-y-2">
                        {previewResult.warnings.map((warning, index) => (
                          <li key={index} className="text-sm text-red-800">
                            {warning}
                          </li>
                        ))}
                      </ul>
                    </div>
                  </div>
                </div>
              )}

              <div className="text-sm text-gray-700">
                <strong>Strategy:</strong> {previewResult.description}
                {previewResult.safetyMarginUsed && previewResult.computeOverheadGB && (
                  <div className="mt-2 text-xs text-gray-600">
                    <div>Safety margin: {(previewResult.safetyMarginUsed * 100).toFixed(0)}% of available VRAM</div>
                    <div>Compute overhead: {previewResult.computeOverheadGB.toFixed(1)}GB reserved per device for buffers</div>
                    <div className="mt-1 font-medium">
                      Effective limit: {((hardware.gpuVram - previewResult.computeOverheadGB) * previewResult.safetyMarginUsed).toFixed(1)}GB per device
                      ({hardware.gpuVram}GB total - {previewResult.computeOverheadGB}GB overhead × {(previewResult.safetyMarginUsed * 100).toFixed(0)}%)
                    </div>
                  </div>
                )}
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <div className="p-3 bg-blue-50 rounded border border-blue-200">
                  <div className="text-xs text-blue-600 font-medium mb-1">CUDA0 (Main)</div>
                  <div className="text-lg font-bold text-blue-700">
                    {previewResult.estimatedMainGpuUsage.toFixed(2)} GB
                  </div>
                  <div className="text-xs text-blue-600 mt-1">
                    {hardware.gpuVram > 0
                      ? `${((previewResult.estimatedMainGpuUsage / hardware.gpuVram) * 100).toFixed(0)}% of ${hardware.gpuVram} GB`
                      : 'No GPU configured'
                    }
                  </div>
                </div>

                {previewResult.estimatedAdditionalGpuUsage?.map((usage, index) => (
                  <div key={`gpu-${index}`} className="p-3 bg-blue-50 rounded border border-blue-200">
                    <div className="text-xs text-blue-600 font-medium mb-1">
                      CUDA{index + 1} (Local)
                    </div>
                    <div className="text-lg font-bold text-blue-700">
                      {usage.toFixed(2)} GB
                    </div>
                    <div className="text-xs text-blue-600 mt-1">
                      {hardware.gpuVram > 0
                        ? `${((usage / hardware.gpuVram) * 100).toFixed(0)}% of ${hardware.gpuVram} GB`
                        : 'N/A'
                      }
                    </div>
                  </div>
                ))}

                {previewResult.estimatedRpcUsage.map((usage, index) => {
                  // Find which RPC node this GPU belongs to
                  let rpcGpuIndex = index;
                  let nodeIndex = 0;
                  let gpuIndexInNode = 0;
                  let accumulatedGpus = 0;

                  for (let i = 0; i < activeNodes.length; i++) {
                    const node = activeNodes[i];
                    const gpuCount = node.gpuCount || 1;
                    if (rpcGpuIndex < accumulatedGpus + gpuCount) {
                      nodeIndex = i;
                      gpuIndexInNode = rpcGpuIndex - accumulatedGpus;
                      break;
                    }
                    accumulatedGpus += gpuCount;
                  }

                  const node = activeNodes[nodeIndex];
                  const rpcId = index;

                  return (
                    <div key={`rpc-${index}`} className="p-3 bg-green-50 rounded border border-green-200">
                      <div className="text-xs text-green-600 font-medium mb-1">
                        RPC{rpcId} ({node?.name} GPU{gpuIndexInNode})
                      </div>
                      <div className="text-lg font-bold text-green-700">
                        {usage.toFixed(2)} GB
                      </div>
                      <div className="text-xs text-green-600 mt-1">
                        {node?.vram > 0
                          ? `${((usage / node.vram) * 100).toFixed(0)}% of ${node.vram} GB`
                          : 'N/A'
                        }
                      </div>
                    </div>
                  );
                })}

                {previewResult.estimatedCpuUsage && previewResult.estimatedCpuUsage > 0 && (
                  <div className="p-3 bg-orange-50 rounded border border-orange-200">
                    <div className="text-xs text-orange-600 font-medium mb-1">CPU/RAM Usage</div>
                    <div className="text-lg font-bold text-orange-700">
                      {previewResult.estimatedCpuUsage.toFixed(2)} GB
                    </div>
                    <div className="text-xs text-orange-600 mt-1">
                      {hardware.systemRam > 0
                        ? `${((previewResult.estimatedCpuUsage / hardware.systemRam) * 100).toFixed(0)}% of ${hardware.systemRam} GB RAM`
                        : 'Overflow to system RAM'
                      }
                    </div>
                  </div>
                )}
              </div>

              <div className="pt-3 border-t border-gray-200">
                <div className="text-xs font-medium text-gray-700 mb-2">Generated Patterns:</div>
                <div className="space-y-1">
                  {previewResult.patternDetails && previewResult.patternDetails.length > 0 ? (
                    previewResult.patternDetails.map((detail, index) => (
                      <div key={index} className="text-xs font-mono bg-white p-2 rounded border border-gray-200 flex justify-between items-center">
                        <span className="flex-1">{detail.pattern}</span>
                        <span className="ml-3 text-blue-600 font-semibold whitespace-nowrap">
                          {detail.memoryGB.toFixed(2)} GB
                        </span>
                      </div>
                    ))
                  ) : previewResult.patterns.length > 0 ? (
                    previewResult.patterns.map((pattern, index) => (
                      <div key={index} className="text-xs font-mono bg-white p-2 rounded border border-gray-200">
                        {pattern}
                      </div>
                    ))
                  ) : (
                    <div className="text-xs text-gray-500 italic">No patterns generated</div>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}

        <div className="mt-4 p-3 bg-yellow-50 rounded-lg border border-yellow-200">
          <div className="flex items-start">
            <svg className="w-5 h-5 text-yellow-600 mt-0.5 flex-shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
            <div className="ml-3 text-sm text-yellow-800">
              <strong>Note:</strong> These are starting recommendations. Fine-tune based on your specific workload and monitor actual memory usage during inference.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default TensorDistributionOptimizer;