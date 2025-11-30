import React from 'react';
import type { ModelInfo } from '../types';

interface LayerInfo {
  name: string;
  type: string;
  parameters: number;
  memoryMB: number;
  tensorShape: string;
}

interface ModelArchitectureVisualizationProps {
  model: ModelInfo | null;
  quantization: string;
}

const ModelArchitectureVisualization: React.FC<ModelArchitectureVisualizationProps> = ({ 
  model,
  quantization 
}) => {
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
  layers.push({
    name: 'Token Embedding',
    type: 'Embedding',
    parameters: embeddingParams,
    memoryMB: (embeddingParams * bytesPerParam) / (1024 * 1024),
    tensorShape: `[${vocabSize}, ${hiddenSize}]`
  });

  // Transformer layers
  for (let i = 0; i < numLayers; i++) {
    // Self-attention Q, K, V projections
    const qkvParams = 3 * hiddenSize * hiddenSize;
    layers.push({
      name: `Layer ${i} - Attention QKV`,
      type: 'Linear',
      parameters: qkvParams,
      memoryMB: (qkvParams * bytesPerParam) / (1024 * 1024),
      tensorShape: `[${hiddenSize}, ${hiddenSize * 3}]`
    });

    // Attention output projection
    const attnOutParams = hiddenSize * hiddenSize;
    layers.push({
      name: `Layer ${i} - Attention Output`,
      type: 'Linear',
      parameters: attnOutParams,
      memoryMB: (attnOutParams * bytesPerParam) / (1024 * 1024),
      tensorShape: `[${hiddenSize}, ${hiddenSize}]`
    });

    // MLP gate projection
    const gateParams = hiddenSize * intermediateSize;
    layers.push({
      name: `Layer ${i} - FFN Gate`,
      type: 'Linear',
      parameters: gateParams,
      memoryMB: (gateParams * bytesPerParam) / (1024 * 1024),
      tensorShape: `[${hiddenSize}, ${intermediateSize}]`
    });

    // MLP up projection
    const upParams = hiddenSize * intermediateSize;
    layers.push({
      name: `Layer ${i} - FFN Up`,
      type: 'Linear',
      parameters: upParams,
      memoryMB: (upParams * bytesPerParam) / (1024 * 1024),
      tensorShape: `[${hiddenSize}, ${intermediateSize}]`
    });

    // MLP down projection
    const downParams = intermediateSize * hiddenSize;
    layers.push({
      name: `Layer ${i} - FFN Down`,
      type: 'Linear',
      parameters: downParams,
      memoryMB: (downParams * bytesPerParam) / (1024 * 1024),
      tensorShape: `[${intermediateSize}, ${hiddenSize}]`
    });

    // Layer norms (2 per layer)
    const normParams = 2 * hiddenSize;
    layers.push({
      name: `Layer ${i} - LayerNorms`,
      type: 'LayerNorm',
      parameters: normParams,
      memoryMB: (normParams * bytesPerParam) / (1024 * 1024),
      tensorShape: `[${hiddenSize}]`
    });
  }

  // Final layer norm
  layers.push({
    name: 'Final LayerNorm',
    type: 'LayerNorm',
    parameters: hiddenSize,
    memoryMB: (hiddenSize * bytesPerParam) / (1024 * 1024),
    tensorShape: `[${hiddenSize}]`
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
    <div className="bg-white p-6 rounded-lg shadow">
      <h2 className="text-xl font-semibold mb-4">Model Architecture Visualization</h2>
      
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
                {groupLayers.map((layer, idx) => (
                  <div key={idx} className="flex justify-between items-center text-sm p-2 bg-gray-50 rounded">
                    <div className="flex-1">
                      <div className="font-medium text-gray-800">{layer.name}</div>
                      <div className="text-xs text-gray-500">
                        {layer.type} • Shape: {layer.tensorShape}
                      </div>
                    </div>
                    <div className="text-right">
                      <div className="font-medium text-gray-700">{formatNumber(layer.parameters)}</div>
                      <div className="text-xs text-gray-500">{formatMemory(layer.memoryMB)}</div>
                    </div>
                  </div>
                ))}
              </div>
            </details>
          );
        })}
      </div>

      {/* Tensor Distribution Planning Helper */}
      <div className="mt-6 p-4 bg-yellow-50 rounded-lg border border-yellow-200">
        <h3 className="font-semibold text-sm mb-2 text-yellow-800">💡 Tensor Distribution Tips</h3>
        <ul className="text-xs text-yellow-700 space-y-1">
          <li>• FFN layers (gate, up, down) are typically the largest and best candidates for offloading</li>
          <li>• Attention layers are smaller but more latency-sensitive - keep on fastest device</li>
          <li>• Consider offloading later layers (higher indices) to RPC nodes first</li>
          <li>• Use regex patterns like <code className="bg-yellow-100 px-1 rounded">blk\.[0-9]\\.ffn_*</code> for layer ranges</li>
        </ul>
      </div>
    </div>
  );
};

export default ModelArchitectureVisualization;