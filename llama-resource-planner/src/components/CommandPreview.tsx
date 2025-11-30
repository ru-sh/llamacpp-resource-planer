import React from 'react';

interface CommandPreviewProps {
  command: string;
  enabled: boolean;
}

const CommandPreview: React.FC<CommandPreviewProps> = ({ command, enabled }) => {
  const handleCopy = async () => {
    if (!enabled) return;
    
    try {
      await navigator.clipboard.writeText(command);
      // In a real app, we might show a toast notification here
      console.log('Command copied to clipboard');
    } catch (err) {
      console.error('Failed to copy command:', err);
    }
  };

  return (
    <div className="bg-white p-6 rounded-lg shadow">
      <div className="flex justify-between items-center mb-4">
        <h2 className="text-xl font-semibold">Generated Command</h2>
        <button
          onClick={handleCopy}
          disabled={!enabled}
          className={`px-4 py-2 rounded-md text-sm font-medium flex items-center gap-2
            ${enabled 
              ? 'bg-blue-600 text-white hover:bg-blue-700 focus:ring-blue-500' 
              : 'bg-gray-200 text-gray-500 cursor-not-allowed'
            }
            focus:outline-none focus:ring-2 focus:ring-offset-2 transition-colors`}
        >
          <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6-6h8a2 2 0 012 2v8a2 2 0 01-2 2h-8a2 2 0 01-2-2v-8a2 2 0 012-2z" />
          </svg>
          Copy to Clipboard
        </button>
      </div>
      
      <div className="relative">
        <pre className={`p-4 rounded-md text-sm overflow-x-auto font-mono
          ${enabled ? 'bg-gray-100' : 'bg-gray-50 text-gray-400'}`}
        >
          <code>{command}</code>
        </pre>
        
        {!enabled && (
          <div className="absolute inset-0 bg-gray-50 bg-opacity-75 rounded-md flex items-center justify-center">
            <p className="text-gray-500 text-center">
              Configure model and hardware settings to generate command
            </p>
          </div>
        )}
      </div>
      
      <div className="mt-4 p-4 bg-blue-50 rounded-md">
        <h3 className="font-medium text-blue-900 mb-2">Usage Instructions</h3>
        <ul className="text-sm text-blue-800 list-disc list-inside space-y-1">
          <li>Set the PORT environment variable before running the command</li>
          <li>Ensure llama.cpp is built with RPC support if using remote nodes</li>
          <li>Adjust tensor distribution patterns based on your model architecture</li>
          <li>Monitor memory usage during inference and adjust offloading as needed</li>
        </ul>
      </div>
    </div>
  );
};

export default CommandPreview;