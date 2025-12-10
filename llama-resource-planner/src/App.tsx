import React, { useState, useEffect } from 'react';
import ModelSelector from './components/ModelSelector';
import HardwareConfig from './components/HardwareConfig';
import RPCNodesConfig from './components/RPCNodesConfig';
import CommandPreview from './components/CommandPreview';
import ModelArchitectureVisualization from './components/ModelArchitectureVisualization';
import TensorDistributionOptimizer from './components/TensorDistributionOptimizer';
import { modelService } from './services/model';
import type { ModelInfo, RPCNode } from './types';
// @ts-expect-error: file-saver module is used for saving files and doesn't have type declarations
import { saveAs } from 'file-saver';

function App() {
  const [kvCachePrecision, setKvCachePrecision] = useState<'F16' | 'Q8_0' | 'Q4_0'>(
      () => {
        const saved = localStorage.getItem('llama-planner-kv-cache-precision');
        return (saved as 'F16' | 'Q8_0' | 'Q4_0') || 'F16';
      }
    );
    const [model, setModel] = useState<ModelInfo | null>(() => {
      const saved = localStorage.getItem('llama-planner-model');
      return saved ? JSON.parse(saved) : null;
    });
    const [hardware, setHardware] = useState(() => {
      const saved = localStorage.getItem('llama-planner-hardware');
      return saved ? JSON.parse(saved) : {
        cpuCores: 8,
        systemRam: 32,
        gpuVram: 24,
        gpuCount: 1,
        tensorCores: false
      };
    });
    const [rpcNodes, setRpcNodes] = useState<RPCNode[]>(() => {
      const saved = localStorage.getItem('llama-planner-rpc-nodes');
      const nodes = saved ? JSON.parse(saved) : [];
      // Migration: add gpuCount to existing nodes that don't have it
      return nodes.map((node: RPCNode) => ({
        ...node,
        gpuCount: node.gpuCount || 1
      }));
    });
    const [enableRpc, setEnableRpc] = useState(() => {
      const saved = localStorage.getItem('llama-planner-enable-rpc');
      return saved ? JSON.parse(saved) : false;
    });
    const [contextSize, setContextSize] = useState(() => {
      const saved = localStorage.getItem('llama-planner-context-size');
      return saved ? parseInt(saved) : 2048;
    });
    const [temperature, setTemperature] = useState(() => {
      const saved = localStorage.getItem('llama-planner-temperature');
      return saved ? parseFloat(saved) : 0.7;
    });
    const [topP, setTopP] = useState(() => {
      const saved = localStorage.getItem('llama-planner-top-p');
      return saved ? parseFloat(saved) : 0.9;
    });
    const [topK, setTopK] = useState(() => {
      const saved = localStorage.getItem('llama-planner-top-k');
      return saved ? parseInt(saved) : 40;
    });
    const [repeatPenalty, setRepeatPenalty] = useState(() => {
      const saved = localStorage.getItem('llama-planner-repeat-penalty');
      return saved ? parseFloat(saved) : 1.1;
    });
    const [tensorDistribution, setTensorDistribution] = useState<string[]>(() => {
      const saved = localStorage.getItem('llama-planner-tensor-distribution');
      return saved ? JSON.parse(saved) : [
        'blk\\.[1-9][5-9]\\.ffn_(up|down|gate)_exps=CPU',
        'blk\\.(21)\\.ffn_(up|down|gate)_exps=CPU',
        'blk\\.[0-9]\\.ffn_(up|down)_exps=CPU'
      ];
    });

  const exportConfiguration = () => {
    const config = {
      model,
      hardware,
      rpcNodes,
      enableRpc,
      contextSize,
      temperature,
      topP,
      topK,
      repeatPenalty,
      tensorDistribution,
      kvCachePrecision,
      timestamp: new Date().toISOString()
    };
    const blob = new Blob([JSON.stringify(config, null, 2)], { type: 'application/json' });
    saveAs(blob, `llama-config-${Date.now()}.json`);
  };

  // Load recent configurations
  const getRecentConfigurations = (): Array<{name: string; timestamp: string}> => {
    const saved = localStorage.getItem('llama-planner-recent-configs');
    return saved ? JSON.parse(saved) : [];
  };

  const saveCurrentConfiguration = (name: string) => {
    if (!model) return;

    const config = {
      name,
      model,
      hardware,
      rpcNodes,
      enableRpc,
      contextSize,
      temperature,
      topP,
      topK,
      repeatPenalty,
      tensorDistribution,
      kvCachePrecision,
      timestamp: new Date().toISOString()
    };

    const recent = getRecentConfigurations();
    const newRecent = [{name, timestamp: config.timestamp}, ...recent.filter(c => c.name !== name)].slice(0, 10);
    localStorage.setItem('llama-planner-recent-configs', JSON.stringify(newRecent));
    localStorage.setItem(`llama-planner-config-${name}`, JSON.stringify(config));
  };

  const loadConfiguration = (name: string) => {
    const saved = localStorage.getItem(`llama-planner-config-${name}`);
    if (!saved) return;

    try {
      const config = JSON.parse(saved);
      
      if (config.model) setModel(config.model);
      if (config.hardware) setHardware(config.hardware);
      if (config.rpcNodes) setRpcNodes(config.rpcNodes);
      if (config.enableRpc !== undefined) setEnableRpc(config.enableRpc);
      if (config.contextSize) setContextSize(config.contextSize);
      if (config.temperature) setTemperature(config.temperature);
      if (config.topP) setTopP(config.topP);
      if (config.topK) setTopK(config.topK);
      if (config.repeatPenalty) setRepeatPenalty(config.repeatPenalty);
      if (config.tensorDistribution) setTensorDistribution(config.tensorDistribution);
      if (config.kvCachePrecision) setKvCachePrecision(config.kvCachePrecision);
      
      alert('Configuration loaded successfully!');
    } catch {
      alert('Error loading configuration');
    }
  };

  const deleteConfiguration = (name: string) => {
    localStorage.removeItem(`llama-planner-config-${name}`);
    const recent = getRecentConfigurations();
    const newRecent = recent.filter(c => c.name !== name);
    localStorage.setItem('llama-planner-recent-configs', JSON.stringify(newRecent));
  };

  useEffect(() => {
    if (model) {
      localStorage.setItem('llama-planner-model', JSON.stringify(model));
    }
  }, [model]);

  useEffect(() => {
    localStorage.setItem('llama-planner-hardware', JSON.stringify(hardware));
  }, [hardware]);

  useEffect(() => {
    localStorage.setItem('llama-planner-rpc-nodes', JSON.stringify(rpcNodes));
  }, [rpcNodes]);

  useEffect(() => {
    localStorage.setItem('llama-planner-enable-rpc', JSON.stringify(enableRpc));
  }, [enableRpc]);

  useEffect(() => {
    localStorage.setItem('llama-planner-context-size', contextSize.toString());
  }, [contextSize]);

  useEffect(() => {
    localStorage.setItem('llama-planner-temperature', temperature.toString());
  }, [temperature]);

  useEffect(() => {
    localStorage.setItem('llama-planner-top-p', topP.toString());
  }, [topP]);

  useEffect(() => {
    localStorage.setItem('llama-planner-top-k', topK.toString());
  }, [topK]);

  useEffect(() => {
    localStorage.setItem('llama-planner-repeat-penalty', repeatPenalty.toString());
  }, [repeatPenalty]);

  useEffect(() => {
    localStorage.setItem('llama-planner-tensor-distribution', JSON.stringify(tensorDistribution));
  }, [tensorDistribution]);

  useEffect(() => {
    localStorage.setItem('llama-planner-kv-cache-precision', kvCachePrecision);
  }, [kvCachePrecision]);

  const importConfiguration = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (e) => {
      try {
        const config = JSON.parse(e.target?.result as string);
        
        if (config.model) setModel(config.model);
        if (config.hardware) setHardware(config.hardware);
        if (config.rpcNodes) setRpcNodes(config.rpcNodes);
        if (config.enableRpc !== undefined) setEnableRpc(config.enableRpc);
        if (config.contextSize) setContextSize(config.contextSize);
        if (config.temperature) setTemperature(config.temperature);
        if (config.topP) setTopP(config.topP);
        if (config.topK) setTopK(config.topK);
        if (config.repeatPenalty) setRepeatPenalty(config.repeatPenalty);
        if (config.tensorDistribution) setTensorDistribution(config.tensorDistribution);
        if (config.kvCachePrecision) setKvCachePrecision(config.kvCachePrecision);
        
        alert('Configuration imported successfully!');
      } catch {
        alert('Error importing configuration: Invalid file format');
      }
    };
    reader.readAsText(file);
    
    // Reset file input
    event.target.value = '';
  };

  const handleModelSelect = (selectedModel: ModelInfo) => {
    setModel(selectedModel);
  };

  const handleHardwareUpdate = (newHardware: typeof hardware) => {
    setHardware(newHardware);
  };

  const handleRpcNodesChange = (nodes: RPCNode[]) => {
    setRpcNodes(nodes);
  };

  const generateCommand = () => {
    if (!model) return 'Select a model to generate command';

    return modelService.generateLlamaCppCommand(
      model,
      hardware,
      contextSize,
      temperature,
      topP,
      topK,
      repeatPenalty,
      enableRpc,
      rpcNodes,
      tensorDistribution,
      kvCachePrecision
    );
  };

  const calculateOptimalContextSize = () => {
    if (!model) return null;
    
    // Calculate available memory for KV cache after model weights
    const memReq = modelService.calculateMemoryRequirements(
      model.metadata,
      `${model.name}:${model.quantization}`,
      hardware,
      2048, // Use default context size for initial calculation
      kvCachePrecision
    );
    
    // Estimate available memory for KV cache (conservative estimate)
    let availableMemory = 0;
    if (hardware.tensorCores && hardware.gpuVram > 0) {
      // For GPU with tensor cores, assume GPU VRAM is primary
      availableMemory = hardware.gpuVram * 0.8; // Use 80% of GPU VRAM
    } else if (hardware.gpuVram > 0) {
      // For GPU without tensor cores
      availableMemory = hardware.gpuVram * 0.7; // Use 70% of GPU VRAM
    } else {
      // For CPU-only
      availableMemory = hardware.systemRam * 0.7; // Use 70% of system RAM
    }
    
    // Subtract model size from available memory
    availableMemory -= memReq.modelSize;
    
    if (availableMemory <= 0) return 0;
    
    // Extract model architecture parameters from metadata.config
    const config = model.metadata.config || {};
    const hiddenSize = config.hidden_size || 4096;
    const numLayers = config.num_hidden_layers || 32;
    const numHeads = config.num_attention_heads || 32;
    const numKeyValueHeads = config.num_key_value_heads || numHeads;
    
    // Calculate bytes per token for KV cache
    // KV cache stores key and value tensors for each token
    // Each tensor has shape [seq_len, num_layers, num_heads, head_dim]
    const headDim = hiddenSize / numHeads;
    const elementsPerToken = 2 * numLayers * numKeyValueHeads * headDim; // 2 for key & value
    
    let bytesPerElement = 0;
    switch (kvCachePrecision) {
      case 'F16':
        bytesPerElement = 2;  // 16-bit float
        break;
      case 'Q8_0':
        bytesPerElement = 1;  // 8-bit quantized
        break;
      case 'Q4_0':
        bytesPerElement = 0.5; // 4-bit quantized
        break;
    }
    
    const bytesPerToken = elementsPerToken * bytesPerElement;
    const tokensPerGb = (1024 * 1024 * 1024) / bytesPerToken;
    const optimalContext = Math.floor(availableMemory * tokensPerGb);
    
    // Cap at maximum supported context size
    return Math.min(optimalContext, 32768);
  };

  const isCommandEnabled = Boolean(model);

  return (
    <div className="min-h-screen bg-gray-50 py-8 px-4">
      <div className="max-w-6xl mx-auto space-y-8">
        <header className="text-center">
          <h1 className="text-3xl font-bold text-gray-900 mb-2">
            llama.cpp Resource Planner
          </h1>
          <p className="text-lg text-gray-600">
            Generate optimized launch commands for local and distributed inference
          </p>
        </header>
        
        {/* Model Selection - Full Width */}
        <ModelSelector onModelSelect={handleModelSelect} currentModel={model} />

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Left Column - Configuration Panels */}
          <div className="space-y-8">
            <HardwareConfig
              onSubmit={handleHardwareUpdate}
              initialValues={hardware}
            />

            <RPCNodesConfig
              nodes={rpcNodes}
              onChange={handleRpcNodesChange}
            />

            {rpcNodes.length > 0 && (
              <div className="bg-white p-6 rounded-lg shadow">
                <div className="flex items-center space-x-3">
                  <input
                    type="checkbox"
                    id="enableRpc"
                    checked={enableRpc}
                    onChange={(e) => setEnableRpc(e.target.checked)}
                    className="w-4 h-4 text-blue-600 focus:ring-blue-500 border-gray-300 rounded"
                  />
                  <label htmlFor="enableRpc" className="text-sm font-medium text-gray-700">
                    Enable RPC for distributed inference
                    <span className="ml-2 text-xs text-gray-500">Distribute inference across multiple nodes</span>
                  </label>
                </div>
              </div>
            )}

            <div className="bg-white p-6 rounded-lg shadow">
              <h2 className="text-xl font-semibold mb-4">Configuration Management</h2>

              <div className="space-y-4">
                <div>
                  <button
                    onClick={exportConfiguration}
                    className="w-full px-4 py-2 bg-green-600 text-white rounded-md hover:bg-green-700 transition-colors duration-200 flex items-center justify-center space-x-2"
                  >
                    <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 10v6m0 0l-3-3m3 3l3-3m2 8H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                    </svg>
                    <span>Export Configuration</span>
                  </button>
                </div>

                <div>
                  <label className="w-full px-4 py-2 bg-blue-600 text-white rounded-md hover:bg-blue-700 transition-colors duration-200 flex items-center justify-center space-x-2 cursor-pointer">
                    <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
                    </svg>
                    <span>Import Configuration</span>
                    <input
                      type="file"
                      accept=".json"
                      onChange={importConfiguration}
                      className="hidden"
                    />
                  </label>
                </div>

                <div className="pt-4 border-t border-gray-200">
                  <h3 className="text-sm font-medium text-gray-700 mb-2">Save Configuration</h3>
                  <div className="flex space-x-2">
                    <input
                      type="text"
                      placeholder="Configuration name"
                      className="flex-1 px-3 py-2 border border-gray-300 rounded-md text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent"
                      onKeyPress={(e) => {
                        if (e.key === 'Enter' && (e.target as HTMLInputElement).value.trim()) {
                          saveCurrentConfiguration((e.target as HTMLInputElement).value.trim());
                          (e.target as HTMLInputElement).value = '';
                        }
                      }}
                    />
                    <button
                      onClick={() => {
                        const input = document.querySelector('input[placeholder="Configuration name"]') as HTMLInputElement;
                        if (input?.value.trim()) {
                          saveCurrentConfiguration(input.value.trim());
                          input.value = '';
                        }
                      }}
                      className="px-3 py-2 bg-gray-600 text-white rounded-md hover:bg-gray-700 transition-colors duration-200 text-sm"
                    >
                      Save
                    </button>
                  </div>
                </div>

                <div className="pt-4 border-t border-gray-200">
                  <h3 className="text-sm font-medium text-gray-700 mb-2">Load Configuration</h3>
                  <div className="space-y-1 max-h-40 overflow-y-auto">
                    {getRecentConfigurations().map((config) => (
                      <div key={config.name} className="flex items-center justify-between p-2 bg-gray-50 rounded-md text-sm">
                        <button
                          onClick={() => loadConfiguration(config.name)}
                          className="flex-1 text-left hover:text-blue-600 transition-colors duration-200"
                        >
                          {config.name}
                          <span className="text-xs text-gray-500 ml-2">
                            {new Date(config.timestamp).toLocaleDateString()} {new Date(config.timestamp).toLocaleTimeString()}
                          </span>
                        </button>
                        <button
                          onClick={() => {
                            if (window.confirm(`Delete configuration "${config.name}"?`)) {
                              deleteConfiguration(config.name);
                            }
                          }}
                          className="ml-2 text-red-600 hover:text-red-800 transition-colors duration-200"
                        >
                          <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
                          </svg>
                        </button>
                      </div>
                    ))}
                    {getRecentConfigurations().length === 0 && (
                      <p className="text-sm text-gray-500 italic">No saved configurations yet</p>
                    )}
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Right Column - Model Visualization and Other Panels */}
          <div className="space-y-8">
            <ModelArchitectureVisualization
              model={model}
              quantization={model?.quantization || 'unknown'}
              allocationPatterns={tensorDistribution}
            />

            <div className="bg-white p-6 rounded-lg shadow">
              <h2 className="text-xl font-semibold mb-4">Generation Parameters</h2>
              
              <div className="space-y-4">
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    Context Size: {contextSize}
                    <span className="ml-2 text-xs text-gray-500">Larger context = more memory, longer generation</span>
                  </label>
                  <input
                    type="range"
                    min="512"
                    max="32768"
                    step="512"
                    value={contextSize}
                    onChange={(e) => {
                      const value = parseInt(e.target.value);
                      if (value > 32768) {
                        alert('Maximum context size is 32K');
                        return;
                      }
                      setContextSize(value);
                    }}
                    className={`w-full h-2 rounded-lg appearance-none cursor-pointer slider ${
                      contextSize > 8192
                        ? 'bg-red-200'
                        : contextSize > 4096
                          ? 'bg-yellow-200'
                          : 'bg-gray-200'
                    }`}
                  />
                  <div className="flex justify-between text-xs text-gray-500 mt-1">
                    <span>512</span>
                    <span>32K</span>
                  </div>
                  {contextSize > 32768 && (
                    <p className="text-xs text-red-600 mt-1">
                      Error: Maximum supported context size is 32K
                    </p>
                  )}
                  
                  {contextSize > 8192 && (
                    <p className="text-xs text-red-600 mt-1">
                      Warning: High context size may cause memory issues
                    </p>
                  )}
                  {contextSize > 4096 && contextSize <= 8192 && (
                    <p className="text-xs text-yellow-600 mt-1">
                      Note: Large context size increases memory usage
                    </p>
                  )}
                  
                  {model && (
                    <div className="pt-2">
                      <div className="flex items-center justify-between text-sm">
                        <span className="text-gray-600">Optimal context size:</span>
                        <button
                          onClick={() => {
                            const optimal = calculateOptimalContextSize();
                            if (optimal && optimal > 0) {
                              setContextSize(optimal);
                            }
                          }}
                          className="text-blue-600 hover:text-blue-800 font-medium"
                        >
                          {calculateOptimalContextSize()} tokens
                        </button>
                      </div>
                      <p className="text-xs text-gray-500 mt-1">
                        Recommended based on available memory and model size
                      </p>
                    </div>
                  )}
                </div>
                
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    Temperature: {temperature.toFixed(1)}
                    <span className="ml-2 text-xs text-gray-500">Higher = more creative, lower = more focused</span>
                  </label>
                  <input
                    type="range"
                    min="0"
                    max="2"
                    step="0.1"
                    value={temperature}
                    onChange={(e) => setTemperature(parseFloat(e.target.value))}
                    className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer slider"
                  />
                </div>
                
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    Top-p: {topP.toFixed(2)}
                    <span className="ml-2 text-xs text-gray-500">Higher = more diverse, lower = more predictable</span>
                  </label>
                  <input
                    type="range"
                    min="0"
                    max="1"
                    step="0.05"
                    value={topP}
                    onChange={(e) => setTopP(parseFloat(e.target.value))}
                    className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer slider"
                  />
                </div>
                
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    Top-k: {topK}
                    <span className="ml-2 text-xs text-gray-500">Higher = more choices, lower = more focused</span>
                  </label>
                  <input
                    type="range"
                    min="1"
                    max="100"
                    value={topK}
                    onChange={(e) => setTopK(parseInt(e.target.value))}
                    className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer slider"
                  />
                </div>
                
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    Repeat Penalty: {repeatPenalty.toFixed(2)}
                    <span className="ml-2 text-xs text-gray-500">Higher = less repetition, lower = more repetition</span>
                  </label>
                  <input
                    type="range"
                    min="0.1"
                    max="2"
                    step="0.1"
                    value={repeatPenalty}
                    onChange={(e) => setRepeatPenalty(parseFloat(e.target.value))}
                    className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer slider"
                  />
                </div>
              </div>
            </div>
            
            <div className="bg-white p-6 rounded-lg shadow">
              <h2 className="text-xl font-semibold mb-4">Memory Requirements</h2>
              
              <div className="space-y-4">
                {model && (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div className="p-4 bg-blue-50 rounded-lg">
                      <h3 className="font-medium text-gray-900 mb-2">Model Size</h3>
                      <div className="flex justify-between items-center">
                        <span className="text-2xl font-bold text-blue-600">
                          {model.estimatedSize.toFixed(2)} GB
                        </span>
                        <span className="text-sm text-gray-500">weights</span>
                      </div>
                    </div>
                    
                    <div className="p-4 bg-green-50 rounded-lg">
                      <h3 className="font-medium text-gray-900 mb-2">KV Cache</h3>
                      <div className="flex justify-between items-center">
                        <span className="text-2xl font-bold text-green-600">
                          {(() => {
                            const memReq = modelService.calculateMemoryRequirements(
                              model.metadata,
                              `${model.name}:${model.quantization}`,
                              hardware,
                              contextSize,
                              kvCachePrecision
                            );
                            return memReq.kvCacheSize.toFixed(2);
                          })()} GB
                        </span>
                        <span className="text-sm text-gray-500">at {contextSize}</span>
                      </div>
                    </div>
                  </div>
                )}
                
                <div className="pt-4 border-t border-gray-200">
                  <h3 className="font-medium text-gray-900 mb-2">Total Memory</h3>
                  <div className="flex justify-between items-center">
                    <span className="text-2xl font-bold text-purple-600">
                      {(() => {
                        if (!model) return '0.00';
                        const memReq = modelService.calculateMemoryRequirements(
                          model.metadata,
                          `${model.name}:${model.quantization}`,
                          hardware,
                          contextSize,
                          kvCachePrecision
                        );
                        return (memReq.modelSize + memReq.kvCacheSize).toFixed(2);
                      })()} GB
                    </span>
                    <span className="text-sm text-gray-500">model + KV cache</span>
                  </div>
                </div>
              </div>
            </div>
            
            <div className="bg-white p-6 rounded-lg shadow">
              <h2 className="text-xl font-semibold mb-4">KV Cache Configuration</h2>
              
              <div className="space-y-4">
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    KV Cache Precision
                    <span className="ml-2 text-xs text-gray-500">Higher precision = better quality, more memory</span>
                  </label>
                  <div className="grid grid-cols-3 gap-2">
                    {['F16', 'Q8_0', 'Q4_0'].map((precision) => (
                      <button
                        key={precision}
                        type="button"
                        className={`px-3 py-2 text-sm rounded border ${
                          kvCachePrecision === precision
                            ? 'border-blue-500 bg-blue-50 text-blue-700'
                            : 'border-gray-300 bg-white text-gray-700 hover:bg-gray-50'
                        }`}
                        onClick={() => setKvCachePrecision(precision as 'F16' | 'Q8_0' | 'Q4_0')}
                      >
                        {precision}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </div>
            
            <TensorDistributionOptimizer
              model={model}
              hardware={hardware}
              rpcNodes={rpcNodes}
              onApplyDistribution={(patterns) => setTensorDistribution(patterns)}
              contextSize={contextSize}
              kvCachePrecision={kvCachePrecision}
            />
            
            <div className="bg-white p-6 rounded-lg shadow">
              <h2 className="text-xl font-semibold mb-4">Manual Tensor Distribution</h2>
              
              <div className="space-y-3 mb-4">
                {tensorDistribution.map((pattern, index) => (
                  <div key={index} className="flex items-center space-x-2">
                    <input
                      type="text"
                      value={pattern}
                      onChange={(e) => {
                        const newPatterns = [...tensorDistribution];
                        newPatterns[index] = e.target.value;
                        setTensorDistribution(newPatterns);
                      }}
                      className="flex-1 px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 text-sm"
                    />
                    <button
                      onClick={() => setTensorDistribution(tensorDistribution.filter((_, i) => i !== index))}
                      className="px-2 py-1 bg-red-600 text-white rounded text-sm hover:bg-red-700"
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
              
              <button
                type="button"
                onClick={() => setTensorDistribution([...tensorDistribution, ''])}
                className="px-3 py-1 bg-blue-600 text-white text-sm rounded hover:bg-blue-700"
              >
                Add Pattern
              </button>
              
              <div className="mt-4 border-t border-gray-200 pt-4">
                <h3 className="text-sm font-medium text-gray-900 mb-3">Common Patterns</h3>
                <div className="space-y-2">
                  <div className="p-3 bg-blue-50 rounded text-sm">
                    <code>blk\\.[1-9][5-9]\\.ffn_.*=CPU</code>
                    <p className="text-gray-700 mt-1">Offload high-numbered block FFN tensors to CPU (memory intensive, less compute intensive)</p>
                  </div>
                  <div className="p-3 bg-blue-50 rounded text-sm">
                    <code>blk\\.[0-4][0-9]\\.attn_.*=GPU</code>
                    <p className="text-gray-700 mt-1">Keep low-numbered attention layers on GPU (more compute intensive)</p>
                  </div>
                  <div className="p-3 bg-blue-50 rounded text-sm">
                    <code>blk\\.(10|15|20)\\.attn_k\\.weight=CPU</code>
                    <p className="text-gray-700 mt-1">Offload specific attention key weights to CPU to save GPU memory</p>
                  </div>
                </div>
              </div>

              {model && model.metadata.config?.expert_count && (
                <div className="mt-4 border-t border-gray-200 pt-4">
                  <h3 className="text-sm font-medium text-gray-900 mb-3 flex items-center">
                    <span className="mr-2">🧠 MoE-Specific Patterns</span>
                    <span className="text-xs font-normal text-purple-600 bg-purple-50 px-2 py-0.5 rounded">
                      {model.metadata.config.expert_count} experts detected
                    </span>
                  </h3>
                  <p className="text-xs text-gray-600 mb-3">
                    Choose based on available VRAM. Click to apply pattern:
                  </p>
                  <div className="space-y-2">
                    <div className="p-3 bg-purple-50 rounded text-sm border border-purple-200">
                      <div className="flex justify-between items-start mb-2">
                        <div className="flex-1">
                          <code className="text-purple-900">.ffn_.*_exps.=CPU</code>
                          <p className="text-gray-700 mt-1">
                            <strong>Maximum offload</strong> - All MoE experts to CPU (gate, up, down). Use when VRAM is very limited.
                          </p>
                        </div>
                        <button
                          onClick={() => setTensorDistribution(['.ffn_.*_exps.=CPU'])}
                          className="ml-2 px-2 py-1 bg-purple-600 text-white text-xs rounded hover:bg-purple-700"
                        >
                          Apply
                        </button>
                      </div>
                    </div>

                    <div className="p-3 bg-purple-50 rounded text-sm border border-purple-200">
                      <div className="flex justify-between items-start mb-2">
                        <div className="flex-1">
                          <code className="text-purple-900">.ffn_(up|down)_exps.=CPU</code>
                          <p className="text-gray-700 mt-1">
                            <strong>Selective offload</strong> - Only up/down experts to CPU, keep gate on GPU. Balanced approach.
                          </p>
                        </div>
                        <button
                          onClick={() => setTensorDistribution(['.ffn_(up|down)_exps.=CPU'])}
                          className="ml-2 px-2 py-1 bg-purple-600 text-white text-xs rounded hover:bg-purple-700"
                        >
                          Apply
                        </button>
                      </div>
                    </div>

                    <div className="p-3 bg-purple-50 rounded text-sm border border-purple-200">
                      <div className="flex justify-between items-start mb-2">
                        <div className="flex-1">
                          <code className="text-purple-900">.ffn_up_exps.=CPU</code>
                          <p className="text-gray-700 mt-1">
                            <strong>Minimal offload</strong> - Only up experts to CPU (largest). Keep gate/down on GPU for best performance.
                          </p>
                        </div>
                        <button
                          onClick={() => setTensorDistribution(['.ffn_up_exps.=CPU'])}
                          className="ml-2 px-2 py-1 bg-purple-600 text-white text-xs rounded hover:bg-purple-700"
                        >
                          Apply
                        </button>
                      </div>
                    </div>

                    <div className="p-3 bg-purple-50 rounded text-sm border border-purple-200">
                      <div className="flex justify-between items-start mb-2">
                        <div className="flex-1">
                          <code className="text-purple-900 text-xs">\\.(6|7|8|9|[0-9][0-9]|[0-9][0-9][0-9])\\.ffn_.*_exps.=CPU</code>
                          <p className="text-gray-700 mt-1">
                            <strong>Layer-range targeting</strong> - Offload experts only from layer 6 onwards. Early layers on GPU.
                          </p>
                        </div>
                        <button
                          onClick={() => setTensorDistribution(['\\.(6|7|8|9|[0-9][0-9]|[0-9][0-9][0-9])\\.ffn_.*_exps.=CPU'])}
                          className="ml-2 px-2 py-1 bg-purple-600 text-white text-xs rounded hover:bg-purple-700"
                        >
                          Apply
                        </button>
                      </div>
                    </div>
                  </div>

                  <div className="mt-3 p-3 bg-yellow-50 rounded border border-yellow-200">
                    <p className="text-xs text-yellow-800">
                      <strong>💡 Tip:</strong> MoE models use sparse activation - only {model.metadata.config.expert_used_count || 2} of {model.metadata.config.expert_count} experts activate per token.
                      CPU offloading can be efficient since most experts stay idle.
                    </p>
                  </div>
                </div>
              )}

              <div className="mt-4 border-t border-gray-200 pt-4">
                <h3 className="text-sm font-medium text-gray-900 mb-3">Pattern Syntax</h3>
                <ul className="text-sm text-gray-700 space-y-1">
                  <li><strong>blk\\.[0-9]+\\.</strong>: Match specific transformer blocks by number</li>
                  <li><strong>ffn_.*</strong>: Match all Feed-Forward Network tensors (up_proj, down_proj, gate_proj)</li>
                  <li><strong>attn_.*</strong>: Match all Attention tensors (q_proj, k_proj, v_proj, o_proj)</li>
                  <li><strong>ffn_.*_exps</strong>: Match MoE expert layers (gate_exps, up_exps, down_exps)</li>
                  <li><strong>ffn_(up|down)_exps</strong>: Match only specific MoE expert types</li>
                  <li><strong>{"RPC{number}"}</strong>: Offload to specific RPC node (RPC1, RPC2, etc.)</li>
                  <li><strong>=CPU/GPU</strong>: Target for tensor offloading</li>
                </ul>
              </div>
            </div>
          </div>
        </div>
        
        {/* Command Preview - Full Width at Bottom */}
        <CommandPreview
          command={generateCommand()}
          enabled={isCommandEnabled}
        />
      </div>
    </div>
  );
}

export default App;
