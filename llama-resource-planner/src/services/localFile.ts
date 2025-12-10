import type { ModelInfo } from '../types';

const API_BASE_URL = 'http://localhost:3001/api';

export interface LocalGGUFFile {
  name: string;
  path: string;
  size: number;
  sizeGB: string;
  modified: Date;
}

export interface LocalGGUFParseResult {
  source: 'local';
  filePath: string;
  fileName: string;
  fileSizeGB: number;
  architecture: string;
  quantization: string;
  config: {
    num_hidden_layers?: number;
    hidden_size?: number;
    num_attention_heads?: number;
    num_key_value_heads?: number;
    vocab_size?: number;
    intermediate_size?: number;
    context_length?: number;
    expert_count?: number;
    expert_used_count?: number;
    expert_feed_forward_length?: number;
  };
  isMoE: boolean;
  tensorCount: number;
  metadata: {
    general: {
      name?: string;
      architecture?: string;
      quantized_by?: string;
    };
    config: Record<string, unknown>;
  };
}

export class LocalFileService {
  /**
   * Check if the local backend is running
   */
  async checkHealth(): Promise<boolean> {
    try {
      const response = await fetch(`${API_BASE_URL}/health`);
      const data = await response.json();
      return data.status === 'ok';
    } catch {
      return false;
    }
  }

  /**
   * Parse a local GGUF file
   */
  async parseGGUFFile(filePath: string): Promise<ModelInfo> {
    try {
      const response = await fetch(`${API_BASE_URL}/parse-gguf`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ filePath }),
      });

      if (!response.ok) {
        const error = await response.json();
        throw new Error(error.details || error.error || 'Failed to parse file');
      }

      const data: LocalGGUFParseResult = await response.json();

      // Convert to ModelInfo format
      const modelInfo: ModelInfo = {
        name: data.fileName.replace(/\.(gguf|GGUF)$/, ''),
        revision: 'local',
        quantization: data.quantization,
        metadata: {
          id: data.fileName,
          author: 'local',
          lastModified: new Date().toISOString(),
          pipeline_tag: null,
          tags: ['gguf', 'local'],
          library_name: null,
          siblings: [],
          config: {
            architeture: data.architecture,
            num_hidden_layers: data.config.num_hidden_layers || 32,
            hidden_size: data.config.hidden_size || 4096,
            num_attention_heads: data.config.num_attention_heads || 32,
            num_key_value_heads: data.config.num_key_value_heads || data.config.num_attention_heads || 32,
            vocab_size: data.config.vocab_size || 32000,
            intermediate_size: data.config.intermediate_size || 11008,
            max_position_embeddings: data.config.context_length || 2048,
            // MoE fields
            expert_count: data.config.expert_count,
            expert_used_count: data.config.expert_used_count,
            expert_feed_forward_length: data.config.expert_feed_forward_length,
          },
        },
        estimatedSize: data.fileSizeGB,
        localFilePath: data.filePath,
      };

      return modelInfo;
    } catch (error) {
      console.error('Error parsing local GGUF file:', error);
      throw error;
    }
  }

  /**
   * List GGUF files in a directory
   */
  async listGGUFFiles(directory: string): Promise<LocalGGUFFile[]> {
    try {
      const response = await fetch(`${API_BASE_URL}/list-gguf`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ directory }),
      });

      if (!response.ok) {
        const error = await response.json();
        throw new Error(error.details || error.error || 'Failed to list files');
      }

      const data = await response.json();
      return data.files;
    } catch (error) {
      console.error('Error listing GGUF files:', error);
      throw error;
    }
  }
}

export const localFileService = new LocalFileService();
