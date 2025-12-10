import React, { useState, useEffect } from 'react';
import { modelService } from '../services/model';
import { localFileService } from '../services/localFile';
import type { ModelInfo } from '../types';

type ModelMode = 'huggingface' | 'local';

interface ModelSelectorProps {
  onModelSelect: (model: ModelInfo) => void;
  currentModel?: ModelInfo | null;
}

const ModelSelector: React.FC<ModelSelectorProps> = ({ onModelSelect, currentModel }) => {
  const [mode, setMode] = useState<ModelMode>('huggingface');
  const [modelId, setModelId] = useState(() => {
    // Initialize with current model ID if available
    return currentModel ? `${currentModel.name}:${currentModel.quantization}` : '';
  });
  const [localFilePath, setLocalFilePath] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [backendStatus, setBackendStatus] = useState<'checking' | 'online' | 'offline'>('checking');

  // Check backend status on component mount
  useEffect(() => {
    const checkBackend = async () => {
      const isOnline = await localFileService.checkHealth();
      setBackendStatus(isOnline ? 'online' : 'offline');
    };
    checkBackend();
  }, []);

  // Update modelId when currentModel changes (e.g., from localStorage)
  useEffect(() => {
    if (currentModel) {
      setModelId(`${currentModel.name}:${currentModel.quantization}`);
    }
  }, [currentModel]);

  const handleHuggingFaceSelect = async () => {
    if (!modelId.trim()) return;
    
    setIsLoading(true);
    setError(null);
    
    // Validate model ID format
    if (!modelId.trim()) {
      setError('Model ID is required');
      setIsLoading(false);
      return;
    }
    
    if (!modelId.includes('/')) {
      setError('Model ID must include a username and model name (e.g., username/model-name)');
      setIsLoading(false);
      return;
    }
    
    if (!modelId.includes(':')) {
      setError('Model ID must specify a quantization (e.g., :Q4_K_XL)');
      setIsLoading(false);
      return;
    }
    
    try {
      const modelInfo = await modelService.getModelInfo(modelId);
      onModelSelect(modelInfo);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch model information');
    } finally {
      setIsLoading(false);
    }
  };

  const handleLocalFileSelect = async () => {
    if (!localFilePath.trim()) {
      setError('Please enter a file path');
      return;
    }

    setIsLoading(true);
    setError(null);

    try {
      const modelInfo = await localFileService.parseGGUFFile(localFilePath);
      onModelSelect(modelInfo);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to parse local file');
    } finally {
      setIsLoading(false);
    }
  };

  const handleSelect = () => {
    if (mode === 'huggingface') {
      handleHuggingFaceSelect();
    } else {
      handleLocalFileSelect();
    }
  };

  return (
    <div className="bg-white p-6 rounded-lg shadow">
      <h2 className="text-xl font-semibold mb-4">Model Selection</h2>

      {/* Mode Toggle */}
      <div className="mb-4">
        <div className="flex gap-4">
          <label className="flex items-center cursor-pointer">
            <input
              type="radio"
              value="huggingface"
              checked={mode === 'huggingface'}
              onChange={(e) => setMode(e.target.value as ModelMode)}
              className="mr-2"
            />
            <span className="text-sm font-medium text-gray-700">HuggingFace</span>
          </label>
          <label className="flex items-center cursor-pointer">
            <input
              type="radio"
              value="local"
              checked={mode === 'local'}
              onChange={(e) => setMode(e.target.value as ModelMode)}
              className="mr-2"
            />
            <span className="text-sm font-medium text-gray-700">Local File</span>
            {backendStatus === 'offline' && (
              <span className="ml-2 text-xs text-red-600">(Backend offline)</span>
            )}
            {backendStatus === 'online' && (
              <span className="ml-2 text-xs text-green-600">●</span>
            )}
          </label>
        </div>
      </div>

      <div className="space-y-4">
        {mode === 'huggingface' ? (
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Hugging Face Model ID
            </label>
            <div className="flex gap-2">
              <input
                type="text"
                value={modelId}
                onChange={(e) => setModelId(e.target.value)}
                placeholder="unsloth/MiniMax-M2-GGUF:Q4_K_XL"
                className="flex-1 px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
                onKeyPress={(e) => e.key === 'Enter' && handleSelect()}
              />
              <button
                onClick={handleSelect}
                disabled={isLoading}
                className="px-4 py-2 bg-blue-600 text-white rounded-md hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {isLoading ? 'Loading...' : 'Select'}
              </button>
            </div>
            <p className="text-sm text-gray-500 mt-2">
              Format: 'username/model-name:quantization'
            </p>
          </div>
        ) : (
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Local GGUF File Path
            </label>
            <div className="flex gap-2">
              <input
                type="text"
                value={localFilePath}
                onChange={(e) => setLocalFilePath(e.target.value)}
                placeholder="/path/to/model.gguf"
                className="flex-1 px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
                onKeyPress={(e) => e.key === 'Enter' && handleSelect()}
                disabled={backendStatus !== 'online'}
              />
              <button
                onClick={handleSelect}
                disabled={isLoading || backendStatus !== 'online'}
                className="px-4 py-2 bg-blue-600 text-white rounded-md hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {isLoading ? 'Parsing...' : 'Parse'}
              </button>
            </div>
            {backendStatus === 'offline' && (
              <p className="text-sm text-red-600 mt-2">
                Backend server is offline. Run <code className="bg-gray-100 px-1 rounded">yarn server</code> to start it.
              </p>
            )}
            {backendStatus === 'online' && (
              <p className="text-sm text-gray-500 mt-2">
                Enter the full path to a local GGUF file
              </p>
            )}
          </div>
        )}

        {error && (
          <div className="text-red-600 text-sm bg-red-50 p-3 rounded">
            {error}
          </div>
        )}
      </div>
    </div>
  );
};

export default ModelSelector;