import React, { useState } from 'react';
import type { RPCNode } from '../types';

interface RPCNodesConfigProps {
  nodes: RPCNode[];
  onChange: (nodes: RPCNode[]) => void;
}

const RPCNodesConfig: React.FC<RPCNodesConfigProps> = ({ nodes, onChange }) => {
  const [showAddForm, setShowAddForm] = useState(false);
  const [newNode, setNewNode] = useState<Omit<RPCNode, 'id'>>({
    name: '',
    address: '',
    vram: 24,
    gpuCount: 1,
    latency: 50,
    active: true
  });

  const handleAddNode = () => {
    if (!newNode.name.trim() || !newNode.address.trim()) return;
    
    const node: RPCNode = {
      ...newNode,
      id: Date.now().toString(),
    };
    
    onChange([...nodes, node]);
    setNewNode({
      name: '',
      address: '',
      vram: 24,
      gpuCount: 1,
      latency: 50,
      active: true
    });
    setShowAddForm(false);
  };

  const handleUpdateNode = (id: string, updates: Partial<RPCNode>) => {
    onChange(nodes.map(node => 
      node.id === id ? { ...node, ...updates } : node
    ));
  };

  const handleRemoveNode = (id: string) => {
    onChange(nodes.filter(node => node.id !== id));
  };

  const handleToggleAll = (active: boolean) => {
    onChange(nodes.map(node => ({ ...node, active })));
  };

  return (
    <div className="bg-white p-6 rounded-lg shadow">
      <h2 className="text-xl font-semibold mb-4">RPC Nodes Configuration</h2>
      
      <div className="flex justify-between items-center mb-4">
        <div className="flex items-center space-x-4">
          <button
            type="button"
            onClick={() => handleToggleAll(true)}
            className="text-sm text-blue-600 hover:text-blue-800"
          >
            Enable All
          </button>
          <button
            type="button"
            onClick={() => handleToggleAll(false)}
            className="text-sm text-gray-600 hover:text-gray-800"
          >
            Disable All
          </button>
        </div>
        
        <button
          type="button"
          onClick={() => setShowAddForm(!showAddForm)}
          className="px-3 py-1 bg-blue-600 text-white text-sm rounded hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2"
        >
          {showAddForm ? 'Cancel' : 'Add Node'}
        </button>
      </div>
      
      {showAddForm && (
        <div className="mb-6 p-4 bg-blue-50 rounded-md border border-blue-200">
          <h3 className="font-medium text-blue-900 mb-3">Add New RPC Node</h3>
          
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-4">
            <div>
              <label className="block text-sm font-medium text-blue-900 mb-1">
                Name
              </label>
              <input
                type="text"
                value={newNode.name}
                onChange={(e) => setNewNode({ ...newNode, name: e.target.value })}
                placeholder="Node 1"
                className="w-full px-3 py-2 border border-blue-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
              />
            </div>
            
            <div>
              <label className="block text-sm font-medium text-blue-900 mb-1">
                Address
              </label>
              <input
                type="text"
                value={newNode.address}
                onChange={(e) => setNewNode({ ...newNode, address: e.target.value })}
                placeholder="192.168.1.100:50052"
                className="w-full px-3 py-2 border border-blue-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
              />
            </div>
          </div>
          
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-4">
            <div>
              <label className="block text-sm font-medium text-blue-900 mb-1">
                VRAM per GPU (GB)
              </label>
              <input
                type="number"
                min="1"
                max="200"
                value={newNode.vram}
                onChange={(e) => setNewNode({ ...newNode, vram: parseFloat(e.target.value) || 1 })}
                className="w-full px-3 py-2 border border-blue-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-blue-900 mb-1">
                Number of GPUs
              </label>
              <input
                type="number"
                min="1"
                max="8"
                value={newNode.gpuCount}
                onChange={(e) => setNewNode({ ...newNode, gpuCount: parseInt(e.target.value) || 1 })}
                className="w-full px-3 py-2 border border-blue-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-blue-900 mb-1">
                Latency (ms)
              </label>
              <input
                type="number"
                min="1"
                max="500"
                value={newNode.latency}
                onChange={(e) => setNewNode({ ...newNode, latency: parseFloat(e.target.value) || 1 })}
                className="w-full px-3 py-2 border border-blue-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
              />
            </div>

            <div className="flex items-end">
              <div className="flex items-center">
                <input
                  type="checkbox"
                  id="active"
                  checked={newNode.active}
                  onChange={(e) => setNewNode({ ...newNode, active: e.target.checked })}
                  className="h-4 w-4 text-blue-600 focus:ring-blue-500 border-blue-300 rounded"
                />
                <label htmlFor="active" className="ml-2 block text-sm text-blue-900">
                  Active
                </label>
              </div>
            </div>
          </div>
          
          <div className="flex justify-end">
            <button
              type="button"
              onClick={handleAddNode}
              disabled={!newNode.name.trim() || !newNode.address.trim()}
              className="px-4 py-2 bg-blue-600 text-white rounded hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 disabled:opacity-50 disabled:cursor-not-allowed"
            >
              Add Node
            </button>
          </div>
        </div>
      )}
      
      {nodes.length === 0 ? (
        <div className="text-center py-8 text-gray-500">
          <p>No RPC nodes configured. Add a node to enable distributed inference.</p>
        </div>
      ) : (
        <div className="space-y-3">
          {nodes.map(node => (
            <div
              key={node.id}
              className={`p-4 rounded-md border transition-all ${
                node.active 
                  ? 'border-green-200 bg-green-50' 
                  : 'border-gray-200 bg-gray-50 opacity-75'
              }`}
            >
              <div className="flex flex-wrap justify-between items-start gap-2">
                <div className="flex-1 min-w-0">
                  <div className="flex items-center space-x-3 mb-1">
                    <div className={`w-3 h-3 rounded-full flex-shrink-0 ${node.active ? 'bg-green-400' : 'bg-gray-400'}`}></div>
                    <span className="font-medium">{node.name}</span>
                    <span className="text-sm text-gray-600">
                      ({node.gpuCount || 1}× {node.vram} GB = {((node.gpuCount || 1) * node.vram).toFixed(0)} GB total)
                    </span>
                  </div>
                  <div className="ml-6 text-sm text-gray-600">
                    <code className="bg-gray-100 px-2 py-1 rounded">{node.address}</code>
                  </div>
                </div>
                
                <div className="flex items-center space-x-4">
                  <span className="text-sm text-gray-600">
                    Latency: {node.latency}ms
                  </span>
                  
                  <div className="flex items-center space-x-2">
                    <label className="flex items-center text-sm">
                      <input
                        type="checkbox"
                        checked={node.active}
                        onChange={(e) => handleUpdateNode(node.id, { active: e.target.checked })}
                        className="mr-1 h-4 w-4 text-blue-600 focus:ring-blue-500 border-gray-300 rounded"
                      />
                      <span className={node.active ? 'text-green-700' : 'text-gray-700'}>
                        {node.active ? 'Active' : 'Inactive'}
                      </span>
                    </label>
                  </div>
                  
                  <button
                    type="button"
                    onClick={() => handleRemoveNode(node.id)}
                    className="text-red-600 hover:text-red-800 text-sm font-medium"
                  >
                    Remove
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
      
      {nodes.length > 0 && (
        <div className="mt-4 p-4 bg-gray-50 rounded-md">
          <h3 className="font-medium text-gray-900 mb-2">RPC Configuration Notes</h3>
          <ul className="text-sm text-gray-600 list-disc list-inside space-y-1">
            <li>Active nodes will be used for tensor offloading</li>
            <li>Lower latency nodes will be prioritized for offloading</li>
            <li>Configure tensor distribution patterns in the advanced settings</li>
          </ul>
        </div>
      )}
    </div>
  );
};

export default RPCNodesConfig;