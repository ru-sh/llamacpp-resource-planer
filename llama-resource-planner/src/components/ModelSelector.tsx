import React, { useState, useEffect } from 'react';
import { modelService } from '../services/model';
import type { ModelInfo } from '../types';

interface ModelSelectorProps {
  onModelSelect: (model: ModelInfo) => void;
  currentModel?: ModelInfo | null;
}

const ModelSelector: React.FC<ModelSelectorProps> = ({ onModelSelect, currentModel }) => {
  const [modelId, setModelId] = useState(() => {
    // Initialize with current model ID if available
    return currentModel ? `${currentModel.name}:${currentModel.quantization}` : '';
  });
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Update modelId when currentModel changes (e.g., from localStorage)
  useEffect(() => {
    if (currentModel) {
      setModelId(`${currentModel.name}:${currentModel.quantization}`);
    }
  }, [currentModel]);

  const handleSelect = async () => {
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

  return (
    <div className="bg-white p-6 rounded-lg shadow">
      <h2 className="text-xl font-semibold mb-4">Model Selection</h2>
      
      <div className="space-y-4">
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
        </div>
        
        {error && (
          <div className="text-red-600 text-sm bg-red-50 p-3 rounded">
            {error}
          </div>
        )}
      </div>
      
      <p className="text-sm text-gray-500 mt-4">
        Enter a Hugging Face model ID in the format 'username/model-name:quantization'
      </p>
    </div>
  );
};

export default ModelSelector;