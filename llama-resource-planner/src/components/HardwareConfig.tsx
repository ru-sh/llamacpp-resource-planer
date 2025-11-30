import React, { useState } from 'react';

interface HardwareConfigProps {
  onSubmit: (hardware: {
    cpuCores: number;
    systemRam: number;
    gpuVram: number;
    gpuCount: number;
    tensorCores: boolean;
  }) => void;
  initialValues?: {
    cpuCores?: number;
    systemRam?: number;
    gpuVram?: number;
    gpuCount?: number;
    tensorCores?: boolean;
  };
}

const HardwareConfig: React.FC<HardwareConfigProps> = ({ 
  onSubmit, 
  initialValues = {} 
}) => {
  const [cpuCores, setCpuCores] = useState<number>(initialValues.cpuCores || 8);
  const [systemRam, setSystemRam] = useState<number>(initialValues.systemRam || 32);
  const [gpuVram, setGpuVram] = useState<number>(initialValues.gpuVram || 24);
  const [gpuCount, setGpuCount] = useState<number>(initialValues.gpuCount || 1);
  const [tensorCores, setTensorCores] = useState<boolean>(initialValues.tensorCores || false);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onSubmit({
      cpuCores,
      systemRam,
      gpuVram,
      gpuCount,
      tensorCores
    });
  };

  return (
    <div className="bg-white p-6 rounded-lg shadow">
      <h2 className="text-xl font-semibold mb-4">Hardware Configuration</h2>
      
      <form onSubmit={handleSubmit} className="space-y-6">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              CPU Cores
            </label>
            <input
              type="number"
              min="1"
              max="256"
              value={cpuCores}
              onChange={(e) => setCpuCores(parseInt(e.target.value) || 1)}
              className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
            />
          </div>
          
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              System RAM (GB)
            </label>
            <input
              type="number"
              min="4"
              max="1024"
              step="1"
              value={systemRam}
              onChange={(e) => setSystemRam(parseFloat(e.target.value) || 4)}
              className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
            />
          </div>
          
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              GPU VRAM (GB)
            </label>
            <input
              type="number"
              min="0"
              max="200"
              step="1"
              value={gpuVram}
              onChange={(e) => setGpuVram(parseFloat(e.target.value) || 0)}
              className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
            />
          </div>
          
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Number of GPUs
            </label>
            <input
              type="number"
              min="1"
              max="8"
              value={gpuCount}
              onChange={(e) => setGpuCount(parseInt(e.target.value) || 1)}
              className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
            />
          </div>
        </div>
        
        <div className="flex items-center">
          <input
            type="checkbox"
            id="tensorCores"
            checked={tensorCores}
            onChange={(e) => setTensorCores(e.target.checked)}
            className="h-4 w-4 text-blue-600 focus:ring-blue-500 border-gray-300 rounded"
          />
          <label htmlFor="tensorCores" className="ml-2 block text-sm text-gray-700">
            Enable Tensor Cores (NVIDIA GPUs)
          </label>
        </div>
        
        <div>
          <button
            type="button"
            onClick={() => setAdvancedOpen(!advancedOpen)}
            className="text-sm text-blue-600 hover:text-blue-800 font-medium"
          >
            {advancedOpen ? 'Hide' : 'Show'} Advanced Options
          </button>
          
          {advancedOpen && (
            <div className="mt-4 p-4 bg-gray-50 rounded-md">
              <p className="text-sm text-gray-600 mb-3">
                Advanced hardware settings:
              </p>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div>
                  <label className="block text-xs font-medium text-gray-700 mb-1">
                    CPU Frequency (GHz)
                  </label>
                  <input
                    type="number"
                    min="1"
                    max="10"
                    step="0.1"
                    defaultValue="3.5"
                    className="w-full px-2 py-1 text-sm border border-gray-300 rounded focus:outline-none focus:ring-1 focus:ring-blue-500"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-gray-700 mb-1">
                    GPU Frequency (MHz)
                  </label>
                  <input
                    type="number"
                    min="1000"
                    max="3000"
                    step="10"
                    defaultValue="1800"
                    className="w-full px-2 py-1 text-sm border border-gray-300 rounded focus:outline-none focus:ring-1 focus:ring-blue-500"
                  />
                </div>
                <div className="md:col-span-2">
                  <label className="block text-xs font-medium text-gray-700 mb-1">
                    Memory Bandwidth (GB/s)
                  </label>
                  <input
                    type="number"
                    min="10"
                    max="2000"
                    step="10"
                    defaultValue="100"
                    className="w-full px-2 py-1 text-sm border border-gray-300 rounded focus:outline-none focus:ring-1 focus:ring-blue-500"
                  />
                </div>
              </div>
            </div>
          )}
        </div>
        
        <button
          type="submit"
          className="w-full px-4 py-2 bg-blue-600 text-white font-medium rounded-md hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2"
        >
          Update Configuration
        </button>
      </form>
    </div>
  );
};

export default HardwareConfig;