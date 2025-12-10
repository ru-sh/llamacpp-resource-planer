import React, { useState } from 'react';
import type { ModelInfo } from '../types';

interface LayerInfo {
  name: string;
  type: string;
  parameters: number;
  memoryMB: number;
  tensorShape: string;
  tensorNames?: string[]; // Actual tensor names in llama.cpp format
  device?: string; // Assigned device (GPU, CPU, RPC1, etc.)
}

interface ModelArchitectureVisualizationProps {
  model: ModelInfo | null;
  quantization: string;
  allocationPatterns?: string[]; // Current tensor distribution patterns
}

const ModelArchitectureVisualization: React.FC<ModelArchitectureVisualizationProps> = ({
  model,
  quantization,
  allocationPatterns
}) => {
  const [isModalOpen, setIsModalOpen] = useState(false);

  /**
   * Determine which device a tensor is assigned to based on allocation patterns
   */
  const getTensorDevice = (tensorName: string): string | undefined => {
    if (!allocationPatterns || allocationPatterns.length === 0) {
      return undefined;
    }

    // Patterns are in format: "pattern=DEVICE" (e.g., "blk\.[0-7]\..*=GPU")
    for (const pattern of allocationPatterns) {
      const match = pattern.match(/^(.+)=(\w+)$/);
      if (!match) continue;

      const [, regexPattern, device] = match;

      try {
        // Convert the pattern to a RegExp
        const regex = new RegExp(`^${regexPattern}$`);

        // Test if this tensor name matches the pattern
        if (regex.test(tensorName)) {
          return device;
        }
      } catch (e) {
        // Invalid regex, skip
        continue;
      }
    }

    return undefined;
  };

  /**
   * Determine the primary device for a layer based on its tensor names
   */
  const getLayerDevice = (tensorNames?: string[]): string | undefined => {
    if (!tensorNames || tensorNames.length === 0) {
      return undefined;
    }

    // Check the first tensor's device
    const device = getTensorDevice(tensorNames[0]);

    // If all tensors are on the same device, return that device
    const allSameDevice = tensorNames.every(name => getTensorDevice(name) === device);

    if (allSameDevice) {
      return device;
    }

    // Mixed devices - return "Mixed"
    return "Mixed";
  };

  if (!model) {
    return (
      <div className="bg-white p-6 rounded-lg shadow">
        <h2 className="text-xl font-semibold mb-4">Model Architecture</h2>
        <p className="text-gray-500 text-center py-8">Select a model to view architecture details</p>
      </div>
    );
  }

  const config = model.metadata.config || {};
  const hiddenSize = config.hidden_size || 4096;
  const numLayers = config.num_hidden_layers || 32;
  const vocabSize = config.vocab_size || 32000;
  const intermediateSize = config.intermediate_size || 11008;
  const numHeads = config.num_attention_heads || 32;
  const numKeyValueHeads = config.num_key_value_heads || numHeads;
  // const headDim = hiddenSize / numHeads; // Reserved for future KV cache calculations

  // MoE (Mixture of Experts) parameters
  const expertCount = config.expert_count || null;
  const expertUsedCount = config.expert_used_count || null;
  const expertFeedForwardLength = config.expert_feed_forward_length || intermediateSize;
  const isMoE = expertCount !== null && expertCount > 0;

  // Calculate bytes per parameter based on quantization
  const getBytesPerParam = (quant: string): number => {
    if (quant.includes('Q4')) return 0.5;
    if (quant.includes('Q5')) return 0.625;
    if (quant.includes('Q6')) return 0.75;
    if (quant.includes('Q8')) return 1.0;
    return 2.0; // F16
  };

  const bytesPerParam = getBytesPerParam(quantization);

  // Calculate layer information
  const layers: LayerInfo[] = [];

  // Embedding layer
  const embeddingParams = vocabSize * hiddenSize;
  const embeddingTensorNames = ['token_embd.weight'];
  layers.push({
    name: 'Token Embedding',
    type: 'Embedding',
    parameters: embeddingParams,
    memoryMB: (embeddingParams * bytesPerParam) / (1024 * 1024),
    tensorShape: `[${vocabSize}, ${hiddenSize}]`,
    tensorNames: embeddingTensorNames,
    device: getLayerDevice(embeddingTensorNames)
  });

  // Transformer layers
  for (let i = 0; i < numLayers; i++) {
    // Self-attention Q, K, V projections
    const qkvParams = 3 * hiddenSize * hiddenSize;
    const qkvTensorNames = [`blk.${i}.attn_q.weight`, `blk.${i}.attn_k.weight`, `blk.${i}.attn_v.weight`];
    layers.push({
      name: `Layer ${i} - Attention QKV`,
      type: 'Linear',
      parameters: qkvParams,
      memoryMB: (qkvParams * bytesPerParam) / (1024 * 1024),
      tensorShape: `[${hiddenSize}, ${hiddenSize * 3}]`,
      tensorNames: qkvTensorNames,
      device: getLayerDevice(qkvTensorNames)
    });

    // Attention output projection
    const attnOutParams = hiddenSize * hiddenSize;
    const attnOutTensorNames = [`blk.${i}.attn_output.weight`];
    layers.push({
      name: `Layer ${i} - Attention Output`,
      type: 'Linear',
      parameters: attnOutParams,
      memoryMB: (attnOutParams * bytesPerParam) / (1024 * 1024),
      tensorShape: `[${hiddenSize}, ${hiddenSize}]`,
      tensorNames: attnOutTensorNames,
      device: getLayerDevice(attnOutTensorNames)
    });

    // MLP/FFN projections (MoE-aware)
    if (isMoE) {
      // For MoE: each expert has gate + up + down projections
      const ffnSize = expertFeedForwardLength;
      const paramsPerExpert = 3 * hiddenSize * ffnSize;
      const totalFFNParams = expertCount * paramsPerExpert;

      // Generate expert tensor names
      const expertTensorNames: string[] = [];
      for (let e = 0; e < expertCount; e++) {
        expertTensorNames.push(`blk.${i}.ffn_gate_exps.${e}.weight`);
        expertTensorNames.push(`blk.${i}.ffn_up_exps.${e}.weight`);
        expertTensorNames.push(`blk.${i}.ffn_down_exps.${e}.weight`);
      }

      layers.push({
        name: `Layer ${i} - MoE Experts (${expertCount}x)`,
        type: 'MoE',
        parameters: totalFFNParams,
        memoryMB: (totalFFNParams * bytesPerParam) / (1024 * 1024),
        tensorShape: `${expertCount} experts × [3 × ${hiddenSize} × ${ffnSize}]`,
        tensorNames: expertTensorNames,
        device: getLayerDevice(expertTensorNames)
      });

      // Router/gating network
      const routerParams = hiddenSize * expertCount;
      const routerTensorNames = [`blk.${i}.ffn_gate_inp.weight`];
      layers.push({
        name: `Layer ${i} - MoE Router`,
        type: 'Linear',
        parameters: routerParams,
        memoryMB: (routerParams * bytesPerParam) / (1024 * 1024),
        tensorShape: `[${hiddenSize}, ${expertCount}]`,
        tensorNames: routerTensorNames,
        device: getLayerDevice(routerTensorNames)
      });
    } else {
      // Standard FFN: gate + up + down projections
      const gateParams = hiddenSize * intermediateSize;
      const gateTensorNames = [`blk.${i}.ffn_gate.weight`];
      layers.push({
        name: `Layer ${i} - FFN Gate`,
        type: 'Linear',
        parameters: gateParams,
        memoryMB: (gateParams * bytesPerParam) / (1024 * 1024),
        tensorShape: `[${hiddenSize}, ${intermediateSize}]`,
        tensorNames: gateTensorNames,
        device: getLayerDevice(gateTensorNames)
      });

      const upParams = hiddenSize * intermediateSize;
      const upTensorNames = [`blk.${i}.ffn_up.weight`];
      layers.push({
        name: `Layer ${i} - FFN Up`,
        type: 'Linear',
        parameters: upParams,
        memoryMB: (upParams * bytesPerParam) / (1024 * 1024),
        tensorShape: `[${hiddenSize}, ${intermediateSize}]`,
        tensorNames: upTensorNames,
        device: getLayerDevice(upTensorNames)
      });

      const downParams = intermediateSize * hiddenSize;
      const downTensorNames = [`blk.${i}.ffn_down.weight`];
      layers.push({
        name: `Layer ${i} - FFN Down`,
        type: 'Linear',
        parameters: downParams,
        memoryMB: (downParams * bytesPerParam) / (1024 * 1024),
        tensorShape: `[${intermediateSize}, ${hiddenSize}]`,
        tensorNames: downTensorNames,
        device: getLayerDevice(downTensorNames)
      });
    }

    // Layer norms (2 per layer)
    const normParams = 2 * hiddenSize;
    const normTensorNames = [`blk.${i}.attn_norm.weight`, `blk.${i}.ffn_norm.weight`];
    layers.push({
      name: `Layer ${i} - LayerNorms`,
      type: 'LayerNorm',
      parameters: normParams,
      memoryMB: (normParams * bytesPerParam) / (1024 * 1024),
      tensorShape: `[${hiddenSize}]`,
      tensorNames: normTensorNames,
      device: getLayerDevice(normTensorNames)
    });
  }

  // Final layer norm
  const finalNormTensorNames = ['output_norm.weight'];
  layers.push({
    name: 'Final LayerNorm',
    type: 'LayerNorm',
    parameters: hiddenSize,
    memoryMB: (hiddenSize * bytesPerParam) / (1024 * 1024),
    tensorShape: `[${hiddenSize}]`,
    tensorNames: finalNormTensorNames,
    device: getLayerDevice(finalNormTensorNames)
  });

  // Calculate totals
  const totalParams = layers.reduce((sum, layer) => sum + layer.parameters, 0);
  const totalMemoryMB = layers.reduce((sum, layer) => sum + layer.memoryMB, 0);

  // Group layers by transformer layer
  const groupedLayers: { [key: string]: LayerInfo[] } = {
    'Embedding': [],
    'Final': []
  };

  for (let i = 0; i < numLayers; i++) {
    groupedLayers[`Transformer Layer ${i}`] = [];
  }

  layers.forEach(layer => {
    if (layer.name.includes('Token Embedding')) {
      groupedLayers['Embedding'].push(layer);
    } else if (layer.name.includes('Final')) {
      groupedLayers['Final'].push(layer);
    } else {
      const match = layer.name.match(/Layer (\d+)/);
      if (match) {
        const layerNum = parseInt(match[1]);
        groupedLayers[`Transformer Layer ${layerNum}`].push(layer);
      }
    }
  });

  const formatNumber = (num: number): string => {
    if (num >= 1e9) return `${(num / 1e9).toFixed(2)}B`;
    if (num >= 1e6) return `${(num / 1e6).toFixed(2)}M`;
    if (num >= 1e3) return `${(num / 1e3).toFixed(2)}K`;
    return num.toFixed(0);
  };

  const formatMemory = (mb: number): string => {
    if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
    return `${mb.toFixed(2)} MB`;
  };

  return (
    <>
      {/* Main Card with Button */}
      <div className="bg-white p-6 rounded-lg shadow">
        <h2 className="text-xl font-semibold mb-4">Model Architecture Visualization</h2>

        {/* Quick Summary */}
        <div className="mb-4 p-4 bg-blue-50 rounded-lg">
          <div className="grid grid-cols-2 gap-3 text-sm">
            <div>
              <span className="text-gray-600">Model:</span>
              <span className="ml-2 font-medium">{model.name}</span>
            </div>
            <div>
              <span className="text-gray-600">Quantization:</span>
              <span className="ml-2 font-medium">{quantization}</span>
            </div>
            <div>
              <span className="text-gray-600">Layers:</span>
              <span className="ml-2 font-medium">{numLayers}</span>
            </div>
            <div>
              <span className="text-gray-600">Hidden Size:</span>
              <span className="ml-2 font-medium">{hiddenSize}</span>
            </div>
            <div className="col-span-2 pt-2 border-t border-blue-200">
              <span className="text-gray-600">Total Parameters:</span>
              <span className="ml-2 font-bold text-blue-600">{formatNumber(totalParams)}</span>
            </div>
            <div className="col-span-2">
              <span className="text-gray-600">Total Memory:</span>
              <span className="ml-2 font-bold text-blue-600">{formatMemory(totalMemoryMB)}</span>
            </div>
          </div>
        </div>

        {/* View Details Button */}
        <button
          onClick={() => setIsModalOpen(true)}
          className="w-full px-4 py-3 bg-blue-600 text-white rounded-md hover:bg-blue-700 transition-colors duration-200 flex items-center justify-center gap-2"
        >
          <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z" />
          </svg>
          View Detailed Architecture
        </button>
      </div>

      {/* Fullscreen Modal */}
      {isModalOpen && (
        <div className="fixed inset-0 z-50 overflow-hidden bg-black bg-opacity-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-lg shadow-2xl w-full h-full max-w-7xl max-h-[95vh] flex flex-col">
            {/* Modal Header */}
            <div className="flex items-center justify-between p-6 border-b border-gray-200">
              <h2 className="text-2xl font-semibold">Model Architecture Details</h2>
              <button
                onClick={() => setIsModalOpen(false)}
                className="text-gray-400 hover:text-gray-600 transition-colors"
              >
                <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                </svg>
              </button>
            </div>

            {/* Modal Content - Scrollable */}
            <div className="flex-1 overflow-y-auto p-6">
              {/* Summary */}
              <div className="mb-6 p-4 bg-blue-50 rounded-lg">
                <h3 className="font-semibold text-lg mb-3">Architecture Summary</h3>
                <div className="grid grid-cols-2 gap-4 text-sm">
                  <div>
                    <span className="text-gray-600">Model:</span>
                    <span className="ml-2 font-medium">{model.name}</span>
                  </div>
                  <div>
                    <span className="text-gray-600">Quantization:</span>
                    <span className="ml-2 font-medium">{quantization}</span>
                  </div>
                  <div>
                    <span className="text-gray-600">Hidden Size:</span>
                    <span className="ml-2 font-medium">{hiddenSize}</span>
                  </div>
                  <div>
                    <span className="text-gray-600">Layers:</span>
                    <span className="ml-2 font-medium">{numLayers}</span>
                  </div>
                  <div>
                    <span className="text-gray-600">Attention Heads:</span>
                    <span className="ml-2 font-medium">{numHeads}</span>
                  </div>
                  <div>
                    <span className="text-gray-600">KV Heads:</span>
                    <span className="ml-2 font-medium">{numKeyValueHeads}</span>
                  </div>
                  <div>
                    <span className="text-gray-600">Intermediate Size:</span>
                    <span className="ml-2 font-medium">{intermediateSize}</span>
                  </div>
                  <div>
                    <span className="text-gray-600">Vocab Size:</span>
                    <span className="ml-2 font-medium">{vocabSize}</span>
                  </div>
                  {isMoE && (
                    <>
                      <div>
                        <span className="text-gray-600">Expert Count:</span>
                        <span className="ml-2 font-medium text-purple-600">{expertCount}</span>
                      </div>
                      <div>
                        <span className="text-gray-600">Experts Used:</span>
                        <span className="ml-2 font-medium text-purple-600">{expertUsedCount || 'N/A'}</span>
                      </div>
                      <div>
                        <span className="text-gray-600">Expert FFN Size:</span>
                        <span className="ml-2 font-medium text-purple-600">{expertFeedForwardLength}</span>
                      </div>
                      <div className="col-span-2 bg-purple-50 -mx-4 -mb-4 p-3 rounded">
                        <span className="text-purple-700 text-xs font-semibold">🧠 MoE Architecture Detected</span>
                      </div>
                    </>
                  )}
                  <div className="col-span-2 pt-2 border-t border-blue-200">
                    <span className="text-gray-600">Total Parameters:</span>
                    <span className="ml-2 font-bold text-blue-600">{formatNumber(totalParams)}</span>
                  </div>
                  <div className="col-span-2">
                    <span className="text-gray-600">Total Memory:</span>
                    <span className="ml-2 font-bold text-blue-600">{formatMemory(totalMemoryMB)}</span>
                  </div>
                </div>
              </div>

              {/* Layer Groups */}
              <div className="space-y-4">
                {Object.entries(groupedLayers).map(([groupName, groupLayers]) => {
                  if (groupLayers.length === 0) return null;

                  const groupParams = groupLayers.reduce((sum, l) => sum + l.parameters, 0);
                  const groupMemory = groupLayers.reduce((sum, l) => sum + l.memoryMB, 0);

                  return (
                    <details key={groupName} className="border border-gray-200 rounded-lg">
                      <summary className="cursor-pointer p-3 bg-gray-50 hover:bg-gray-100 rounded-lg font-medium flex justify-between items-center">
                        <span>{groupName}</span>
                        <span className="text-sm text-gray-600">
                          {formatNumber(groupParams)} params • {formatMemory(groupMemory)}
                        </span>
                      </summary>
                      <div className="p-3 space-y-2">
                        {groupLayers.map((layer, idx) => {
                          // Determine device badge color
                          const getDeviceBadgeColor = (device?: string) => {
                            if (!device) return 'bg-gray-200 text-gray-600';
                            if (device === 'CUDA0' || device === 'CUDA') return 'bg-blue-100 text-blue-700 border-blue-300';
                            if (device.startsWith('CUDA')) return 'bg-blue-100 text-blue-700 border-blue-300';
                            if (device.startsWith('RPC')) return 'bg-green-100 text-green-700 border-green-300';
                            if (device === 'CPU') return 'bg-orange-100 text-orange-700 border-orange-300';
                            if (device === 'Mixed') return 'bg-purple-100 text-purple-700 border-purple-300';
                            return 'bg-gray-100 text-gray-600 border-gray-300';
                          };

                          return (
                          <div key={idx} className="text-sm p-2 bg-gray-50 rounded">
                            <div className="flex justify-between items-center">
                              <div className="flex-1">
                                <div className="flex items-center gap-2">
                                  <div className="font-medium text-gray-800">{layer.name}</div>
                                  {layer.device && (
                                    <span className={`text-xs px-2 py-0.5 rounded border font-semibold ${getDeviceBadgeColor(layer.device)}`}>
                                      {layer.device}
                                    </span>
                                  )}
                                </div>
                                <div className="text-xs text-gray-500">
                                  {layer.type} • Shape: {layer.tensorShape}
                                </div>
                              </div>
                              <div className="text-right">
                                <div className="font-medium text-gray-700">{formatNumber(layer.parameters)}</div>
                                <div className="text-xs text-gray-500">{formatMemory(layer.memoryMB)}</div>
                              </div>
                            </div>
                            {layer.tensorNames && layer.tensorNames.length > 0 && (
                              <div className="mt-2 pt-2 border-t border-gray-200">
                                <div className="text-xs text-gray-600 font-medium mb-1">Tensor names:</div>
                                <div className="space-y-0.5">
                                  {layer.tensorNames.slice(0, 3).map((tensorName, tIdx) => (
                                    <code key={tIdx} className="text-xs bg-white px-2 py-0.5 rounded border border-gray-200 block font-mono text-blue-600">
                                      {tensorName}
                                    </code>
                                  ))}
                                  {layer.tensorNames.length > 3 && (
                                    <div className="text-xs text-gray-500 italic pl-2">
                                      ... and {layer.tensorNames.length - 3} more
                                    </div>
                                  )}
                                </div>
                              </div>
                            )}
                          </div>
                          );
                        })}
                      </div>
                    </details>
                  );
                })}
              </div>

              {/* Example Tensor Names */}
              <div className="mt-6 p-4 bg-green-50 rounded-lg border border-green-200">
                <h3 className="font-semibold text-sm mb-3 text-green-800">📝 Actual Tensor Names (llama.cpp format)</h3>
                <div className="space-y-3">
                  <div>
                    <div className="text-xs font-medium text-green-700 mb-1">Embedding & Output:</div>
                    <div className="space-y-1">
                      <code className="text-xs bg-white px-2 py-1 rounded border border-green-200 block font-mono">
                        token_embd.weight
                      </code>
                      <code className="text-xs bg-white px-2 py-1 rounded border border-green-200 block font-mono">
                        output.weight
                      </code>
                    </div>
                  </div>

                  <div>
                    <div className="text-xs font-medium text-green-700 mb-1">Transformer Blocks (example: layer 0, 1, ... {numLayers - 1}):</div>
                    <div className="space-y-1">
                      <code className="text-xs bg-white px-2 py-1 rounded border border-green-200 block font-mono">
                        blk.0.attn_norm.weight
                      </code>
                      <code className="text-xs bg-white px-2 py-1 rounded border border-green-200 block font-mono">
                        blk.0.attn_q.weight, blk.0.attn_k.weight, blk.0.attn_v.weight
                      </code>
                      <code className="text-xs bg-white px-2 py-1 rounded border border-green-200 block font-mono">
                        blk.0.attn_output.weight
                      </code>
                      <code className="text-xs bg-white px-2 py-1 rounded border border-green-200 block font-mono">
                        blk.0.ffn_norm.weight
                      </code>
                      {isMoE ? (
                        <>
                          <code className="text-xs bg-purple-100 px-2 py-1 rounded border border-purple-300 block font-mono">
                            blk.0.ffn_gate_inp.weight <span className="text-purple-600">(MoE router)</span>
                          </code>
                          <code className="text-xs bg-purple-100 px-2 py-1 rounded border border-purple-300 block font-mono">
                            blk.0.ffn_gate_exps.0.weight, blk.0.ffn_gate_exps.1.weight, ... blk.0.ffn_gate_exps.{expertCount - 1}.weight
                          </code>
                          <code className="text-xs bg-purple-100 px-2 py-1 rounded border border-purple-300 block font-mono">
                            blk.0.ffn_up_exps.0.weight, blk.0.ffn_up_exps.1.weight, ... blk.0.ffn_up_exps.{expertCount - 1}.weight
                          </code>
                          <code className="text-xs bg-purple-100 px-2 py-1 rounded border border-purple-300 block font-mono">
                            blk.0.ffn_down_exps.0.weight, blk.0.ffn_down_exps.1.weight, ... blk.0.ffn_down_exps.{expertCount - 1}.weight
                          </code>
                        </>
                      ) : (
                        <>
                          <code className="text-xs bg-white px-2 py-1 rounded border border-green-200 block font-mono">
                            blk.0.ffn_gate.weight
                          </code>
                          <code className="text-xs bg-white px-2 py-1 rounded border border-green-200 block font-mono">
                            blk.0.ffn_up.weight
                          </code>
                          <code className="text-xs bg-white px-2 py-1 rounded border border-green-200 block font-mono">
                            blk.0.ffn_down.weight
                          </code>
                        </>
                      )}
                    </div>
                  </div>

                  <div>
                    <div className="text-xs font-medium text-green-700 mb-1">Example Regex Patterns:</div>
                    <div className="space-y-1">
                      <div className="text-xs bg-white px-2 py-1 rounded border border-green-200 font-mono">
                        <span className="text-blue-600">blk\.[0-9]+\..*</span>
                        <span className="text-gray-600 ml-2">→ All tensors in all layers</span>
                      </div>
                      <div className="text-xs bg-white px-2 py-1 rounded border border-green-200 font-mono">
                        <span className="text-blue-600">blk\.[0-9]+\.attn_.*</span>
                        <span className="text-gray-600 ml-2">→ All attention tensors</span>
                      </div>
                      <div className="text-xs bg-white px-2 py-1 rounded border border-green-200 font-mono">
                        <span className="text-blue-600">blk\.[0-9]+\.ffn_.*</span>
                        <span className="text-gray-600 ml-2">→ All FFN tensors</span>
                      </div>
                      {isMoE && (
                        <div className="text-xs bg-purple-100 px-2 py-1 rounded border border-purple-300 font-mono">
                          <span className="text-purple-600">blk\.[0-9]+\.ffn_.*_exps\..*</span>
                          <span className="text-gray-600 ml-2">→ All expert tensors</span>
                        </div>
                      )}
                      <div className="text-xs bg-white px-2 py-1 rounded border border-green-200 font-mono">
                        <span className="text-blue-600">blk\.(1[0-9]|2[0-9]|3[0-1])\..*</span>
                        <span className="text-gray-600 ml-2">→ Layers 10-31 only</span>
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              {/* Tensor Distribution Planning Helper */}
              <div className="mt-6 p-4 bg-yellow-50 rounded-lg border border-yellow-200">
                <h3 className="font-semibold text-sm mb-2 text-yellow-800">💡 Tensor Distribution Tips</h3>
                <ul className="text-xs text-yellow-700 space-y-1">
                  <li>• FFN layers (gate, up, down) are typically the largest and best candidates for offloading</li>
                  <li>• Attention layers are smaller but more latency-sensitive - keep on fastest device</li>
                  <li>• Consider offloading later layers (higher indices) to RPC nodes first</li>
                  {isMoE && <li>• For MoE models: offload expert weights (<code className="bg-yellow-100 px-1 rounded">ffn_.*_exps</code>) to save memory while keeping routing on GPU</li>}
                  <li>• Match the tensor names shown above using regex patterns in your distribution configuration</li>
                </ul>
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
};

export default ModelArchitectureVisualization;