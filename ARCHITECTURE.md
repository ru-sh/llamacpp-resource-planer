# Llama.cpp Resource Planner - Technical Architecture

## Project Overview
A React-based single-page application that generates optimized llama.cpp launch commands by analyzing model metadata from Hugging Face and calculating resource allocation based on user hardware specifications.

## Technology Stack
- **Frontend Framework**: React 18+ with TypeScript
- **Build Tool**: Vite
- **Styling**: Tailwind CSS
- **HTTP Client**: Axios
- **Model Metadata**: @huggingface/hub library
- **State Management**: React Context + useReducer
- **Form Handling**: React Hook Form with Zod validation

## Application Architecture

### Core Components Structure
```
src/
├── components/
│   ├── ModelSelector/
│   │   ├── ModelSearch.tsx
│   │   ├── ModelCard.tsx
│   │   └── ModelMetadata.tsx
│   ├── HardwareConfig/
│   │   ├── SystemSpecs.tsx
│   │   ├── RPCNodeConfig.tsx
│   │   └── HardwarePresets.tsx
│   ├── ResourcePlanner/
│   │   ├── PresetModes.tsx
│   │   ├── AdvancedConfig.tsx
│   │   ├── TensorDistribution.tsx
│   │   └── MemoryCalculator.tsx
│   ├── CommandGenerator/
│   │   ├── CommandPreview.tsx
│   │   ├── ParameterBuilder.tsx
│   │   └── ExportOptions.tsx
│   └── UI/
│       ├── Layout.tsx
│       ├── Tabs.tsx
│       ├── Modal.tsx
│       └── Tooltip.tsx
├── services/
│   ├── huggingface.ts
│   ├── memoryCalculator.ts
│   ├── commandBuilder.ts
│   └── storage.ts
├── types/
│   ├── model.ts
│   ├── hardware.ts
│   └── config.ts
├── utils/
│   ├── tensorUtils.ts
│   ├── formatters.ts
│   └── validators.ts
└── hooks/
    ├── useModelMetadata.ts
    ├── useMemoryCalculation.ts
    └── useLocalStorage.ts
```

## Key Features & Implementation

### 1. Model Metadata Fetching
- Use Hugging Face Hub API to fetch model metadata
- Parse safetensors metadata to extract tensor information
- Calculate total model size and layer distribution
- Cache metadata for performance

### 2. Hardware Configuration
- **System Specs Input**: RAM, VRAM, CPU cores
- **RPC Node Configuration**: Multiple remote nodes with individual specs
- **Validation**: Ensure realistic hardware specifications
- **Presets**: Common hardware configurations

### 3. Resource Allocation Modes

#### Simple Presets:
- **CPU-only**: All layers on CPU
- **GPU-only**: Maximum GPU utilization
- **Balanced**: Optimal CPU/GPU distribution
- **RPC-enabled**: Include remote nodes in calculation

#### Advanced Manual Mode:
- Layer-by-layer tensor type assignment
- Custom `-ot` parameter generation
- Real-time memory usage preview
- Conflict detection and warnings

### 4. Memory Calculation Algorithm

```typescript
interface TensorInfo {
  name: string;
  dtype: string;
  shape: number[];
  size: number;
}

interface MemoryAllocation {
  cpu: number;
  gpu: number;
  rpc: { [nodeId: string]: number };
}

// Calculate memory requirements based on tensor assignments
function calculateMemoryUsage(
  tensors: TensorInfo[],
  assignments: TensorAssignment[]
): MemoryAllocation
```

### 5. Command Generation
- Build llama.cpp command with all parameters
- Generate `-ot` (override tensor) parameters for layer distribution
- Include context size, threading, and other optimization flags
- Validate command syntax and parameter compatibility

## Data Flow Architecture

```mermaid
graph TD
    A[Model Selection] --> B[Fetch Metadata]
    B --> C[Parse Tensor Info]
    C --> D[Hardware Input]
    D --> E[Resource Calculation]
    E --> F{Mode Selection}
    F -->|Simple| G[Preset Algorithm]
    F -->|Advanced| H[Manual Configuration]
    G --> I[Generate Command]
    H --> I[Generate Command]
    I --> J[Command Preview]
    J --> K[Export/Copy]
```

## Memory Calculation Logic

### Tensor Type Memory Requirements
- **F32**: 4 bytes per parameter
- **F16**: 2 bytes per parameter  
- **Q8_0**: 1.125 bytes per parameter
- **Q4_K**: ~0.55 bytes per parameter
- **Q2_K**: ~0.34 bytes per parameter

### Layer Distribution Strategy
1. **Analyze model architecture**: Identify layer types and sizes
2. **Calculate memory footprint**: For each tensor type assignment
3. **Optimize distribution**: Balance between CPU/GPU/RPC based on:
   - Available memory on each device
   - Network bandwidth for RPC
   - Processing capabilities
4. **Generate -ot parameters**: Create regex patterns for layer assignment

## User Interface Design

### Layout Structure
- **Header**: App title and mode toggle (Simple/Advanced)
- **Main Content**: Tabbed interface
  - Tab 1: Model Selection
  - Tab 2: Hardware Configuration  
  - Tab 3: Resource Planning
  - Tab 4: Command Generation
- **Sidebar**: Real-time memory usage preview
- **Footer**: Export options and help links

### Responsive Design
- Mobile-first approach with Tailwind CSS
- Collapsible sections for complex configurations
- Touch-friendly controls for mobile devices
- Progressive disclosure of advanced features

## Performance Considerations
- **Lazy Loading**: Load model metadata on demand
- **Debounced Search**: Prevent excessive API calls
- **Memoization**: Cache expensive calculations
- **Virtual Scrolling**: For large model lists
- **Web Workers**: For heavy memory calculations

## Error Handling & Validation
- **Network Errors**: Graceful handling of API failures
- **Input Validation**: Real-time validation with helpful error messages
- **Memory Overflow**: Warnings when configuration exceeds hardware limits
- **Command Validation**: Syntax checking for generated commands

## Testing Strategy
- **Unit Tests**: Core calculation algorithms
- **Integration Tests**: API interactions and data flow
- **E2E Tests**: Complete user workflows
- **Performance Tests**: Memory calculation benchmarks

## Deployment & Distribution
- **Static Site**: Deploy to Vercel/Netlify
- **PWA Support**: Offline functionality for cached models
- **Docker**: Containerized deployment option
- **GitHub Pages**: Open source distribution