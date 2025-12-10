import type { ModelMetadata } from '../types';

export interface ModelFile {
  path: string;
  type: 'file' | 'dir';
  size?: number;
  rfilename: string;
  lastModified?: string;
}

export interface TreeEntry {
  path: string;
  type: 'file' | 'dir';
  size?: number;
  rfilename?: string;
  lastCommit?: {
    oid: string;
    title: string;
    message: string;
    author: string;
    committer: string;
    date: string;
  };
  security?: {
    avScanner?: {
      status: 'suspicious' | 'safe';
      virus?: string;
    };
  };
}

const API_BASE_URL = 'https://huggingface.co/api';

export class HuggingFaceService {
  private async request<T>(endpoint: string): Promise<T> {
    const response = await fetch(`${API_BASE_URL}${endpoint}`);
    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`);
    }
    return response.json();
  }

  async getModelInfo(modelId: string): Promise<{ id: string; modelId: string; metadata: ModelMetadata }> {
    // Extract model ID and quantization from input (e.g., 'unsloth/MiniMax-M2-GGUF:Q4_K_XL')
    const [id] = modelId.split(':', 2);
    // eslint-disable-next-line @typescript-eslint/no-unused-vars
    
    try {
      const metadata = await this.request<ModelMetadata>(`/models/${id}`);
      
      return {
        id,
        modelId,
        metadata
      };
    } catch (error) {
      console.error('Error fetching model metadata:', error);
      throw error;
    }
  }

  async getModelFiles(modelId: string): Promise<TreeEntry[]> {
    try {
      return await this.request<TreeEntry[]>(`/models/${modelId}/tree/main`);
    } catch (error) {
      console.error('Error fetching model files:', error);
      throw error;
    }
  }

  async getFileMetadata(modelId: string, filePath: string): Promise<Record<string, unknown>> {
    try {
      return await this.request<Record<string, unknown>>(`/models/${modelId}/raw/main/${filePath}`);
    } catch (error) {
      console.error('Error fetching file metadata:', error);
      throw error;
    }
  }

  /**
   * Get the CDN URL for a GGUF file
   * @param modelId - The model ID (e.g., "unsloth/MiniMax-M2-GGUF")
   * @param fileName - The GGUF file name (e.g., "GLM-4.6-UD-Q4_K_XL-00001-of-00005.gguf")
   * @param revision - The branch/revision (default: "main")
   */
  getGGUFFileUrl(modelId: string, fileName: string, revision: string = 'main'): string {
    return `https://huggingface.co/${modelId}/resolve/${revision}/${fileName}`;
  }

  /**
   * Find a GGUF file that matches the specified quantization
   * @param modelId - The model ID
   * @param quantization - The quantization type (e.g., "Q4_K_XL")
   * @param metadata - Optional pre-fetched metadata (to avoid duplicate API calls)
   */
  async findGGUFFileForQuantization(
    modelId: string,
    quantization: string,
    metadata?: ModelMetadata
  ): Promise<{ fileName: string; url: string } | null> {
    try {
      // Get siblings from metadata (contains all files recursively)
      if (!metadata) {
        const modelInfo = await this.getModelInfo(modelId);
        metadata = modelInfo.metadata;
      }

      const siblings = metadata.siblings || [];

      console.log(`DEBUG: Total files from siblings: ${siblings.length}`);
      console.log(`DEBUG: First 10 siblings:`, siblings.slice(0, 10).map(f => ({
        rfilename: f.rfilename,
        size: f.size
      })));

      // Filter for GGUF files
      const ggufFiles = siblings.filter(f => {
        const filename = f.rfilename || '';
        return filename.endsWith('.gguf') || filename.endsWith('.GGUF');
      });

      console.log(`Looking for quantization: ${quantization}`);
      console.log(`Total GGUF files found: ${ggufFiles.length}`);
      console.log(`First 10 GGUF files:`, ggufFiles.slice(0, 10).map(f => f.rfilename));

      // Try to find a file matching the quantization
      // Pattern handles both:
      // - Simple files: model-Q4_K_XL.gguf
      // - UD-prefixed files: model-UD-Q4_K_XL.gguf
      // - Split files: model-Q4_K_XL-00001-of-00005.gguf or model-UD-Q4_K_XL-00001-of-00005.gguf
      const escapedQuant = quantization.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      const quantizationPattern = new RegExp(`[-_](?:UD[-_])?${escapedQuant}(?:[-_]\\d{5}[-_]of[-_]\\d{5})?\\.(gguf|GGUF)$`, 'i');

      console.log(`Quantization pattern: ${quantizationPattern}`);

      const matchingFile = ggufFiles.find(file => {
        const filename = file.rfilename;
        const matches = quantizationPattern.test(filename);
        if (matches) {
          console.log(`✓ Matched: ${filename}`);
        }
        return matches;
      });

      if (matchingFile) {
        console.log(`✓ Using matched file: ${matchingFile.rfilename}`);
        return {
          fileName: matchingFile.rfilename,
          url: this.getGGUFFileUrl(modelId, matchingFile.rfilename)
        };
      }

      console.warn(`No exact match found for quantization ${quantization}, trying fallbacks...`);

      // If no exact match, try to find the first GGUF file (for single-file models)
      if (ggufFiles.length === 1) {
        console.log(`Using single GGUF file: ${ggufFiles[0].rfilename}`);
        return {
          fileName: ggufFiles[0].rfilename,
          url: this.getGGUFFileUrl(modelId, ggufFiles[0].rfilename)
        };
      }

      // If there are multiple files, try to find the first split file
      const splitFiles = ggufFiles.filter(f => {
        return /[-_]00001[-_]of[-_]\d+\.(gguf|GGUF)$/i.test(f.rfilename);
      });
      console.log(`Found ${splitFiles.length} split files (00001-of-*)`);
      if (splitFiles.length > 0) {
        console.log(`Using first split file: ${splitFiles[0].rfilename}`);
        return {
          fileName: splitFiles[0].rfilename,
          url: this.getGGUFFileUrl(modelId, splitFiles[0].rfilename)
        };
      }

      console.warn(`No suitable GGUF file found for quantization ${quantization}`);
      return null;
    } catch (error) {
      console.error('Error finding GGUF file:', error);
      throw error;
    }
  }
}

export const hfService = new HuggingFaceService();