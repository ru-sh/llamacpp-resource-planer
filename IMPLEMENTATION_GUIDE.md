# Llama.cpp Resource Planner - Implementation Guide

## Project Setup & Dependencies

### Initial Project Setup

```bash
# Create React project with Vite and TypeScript
npm create vite@latest llama-resource-planner -- --template react-ts
cd llama-resource-planner

# Install core dependencies
npm install

# Install additional dependencies
npm install @huggingface/hub axios react-hook-form @hookform/resolvers zod
npm install lucide-react clsx tailwind-merge

# Install development dependencies
npm install -D @types/node @tailwindcss/forms @tailwindcss/typography
npm install -D eslint-plugin-react-hooks @typescript-eslint/eslint-plugin
npm install -D prettier prettier-plugin-tailwindcss

# Initialize Tailwind CSS
npx tailwindcss init -p
```

### Package.json Configuration

```json
{
  "name": "llama-resource-planner",
  "private": true,
  "version": "1.0.0",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "tsc && vite build",
    "lint": "eslint . --ext ts,tsx --report-unused-disable-directives --max-warnings 0",
    "preview": "vite preview",
    "format": "prettier --write \"src/**/*.{ts,tsx,js,jsx,json,css,md}\""
  },
  "dependencies": {
    "@hookform/resolvers": "^3.3.2",
    "@huggingface/hub": "^0.15.1",
    "axios": "^1.6.2",
    "clsx": "^2.0.0",
    "lucide-react": "^0.294.0",
    "react": "^18.2.0",
    "react-dom": "^18.2.0",
    "react-hook-form": "^7.48.2",
    "tailwind-merge": "^2.0.0",
    "zod": "^3.22.4"
  },
  "devDependencies": {
    "@tailwindcss/forms": "^0.5.7",
    "@tailwindcss/typography": "^0.5.10",
    "@types/node": "^20.9.0",
    "@types/react": "^18.2.37",
    "@types/react-dom": "^18.2.15",
    "@typescript-eslint/eslint-plugin": "^6.10.0",
    "@typescript-eslint/parser": "^6.10.0",
    "@vitejs/plugin-react": "^4.1.1",
    "autoprefixer": "^10.4.16",
    "eslint": "^8.53.0",
    "eslint-plugin-react-hooks": "^4.6.0",
    "eslint-plugin-react-refresh": "^0.4.4",
    "postcss": "^8.4.31",
    "prettier": "^3.1.0",
    "prettier-plugin-tailwindcss": "^0.5.7",
    "tailwindcss": "^3.3.5",
    "typescript": "^5.2.2",
    "vite": "^4.5.0"
  }
}
```

### Tailwind CSS Configuration

```javascript
// tailwind.config.js
/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        primary: {
          50: '#eff6ff',
          500: '#3b82f6',
          600: '#2563eb',
          700: '#1d4ed8',
        },
        secondary: {
          50: '#f8fafc',
          500: '#64748b',
          600: '#475569',
        },
        cpu: '#8b5cf6',
        gpu: '#10b981',
        rpc: '#f59e0b',
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace'],
      },
    },
  },
  plugins: [
    require('@tailwindcss/forms'),
    require('@tailwindcss/typography'),
  ],
}
```

### Vite Configuration

```typescript
// vite.config.ts
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'path'

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    port: 3000,
    open: true,
  },
  build: {
    outDir: 'dist',
    sourcemap: true,
  },
})
```

## Project Structure Implementation

### Directory Structure

```
src/
├── components/
│   ├── ui/                     # Reusable UI components
│   │   ├── Button.tsx
│   │   ├── Input.tsx
│   │   ├── Card.tsx
│   │   ├── Tabs.tsx
│   │   ├── Modal.tsx
│   │   ├── Tooltip.tsx
│   │   └── index.ts
│   ├── ModelSelector/
│   │   ├── ModelSearch.tsx
│   │   ├── ModelCard.tsx
│   │   ├── ModelDetails.tsx
│   │   └── index.ts
│   ├── HardwareConfig/
│   │   ├── SystemSpecs.tsx
│   │   ├── RPCNodeConfig.tsx
│   │   ├── HardwarePresets.tsx
│   │   └── index.ts
│   ├── ResourcePlanner/
│   │   ├── PresetModes.tsx
│   │   ├── AdvancedConfig.tsx
│   │   ├── TensorDistribution.tsx
│   │   ├── MemoryCalculator.tsx
│   │   └── index.ts
│   ├── CommandGenerator/
│   │   ├── CommandPreview.tsx
│   │   ├── ParameterBuilder.tsx
│   │   ├── ExportOptions.tsx
│   │   └── index.ts
│   └── Layout/
│       ├── Header.tsx
│       ├── Sidebar.tsx
│       ├── MainContent.tsx
│       └── index.ts
├── services/
│   ├── huggingface.ts
│   ├── memoryCalculator.ts
│   ├── commandBuilder.ts
│   ├── storage.ts
│   └── api.ts
├── hooks/
│   ├── useModelMetadata.ts
│   ├── useMemoryCalculation.ts
│   ├── useLocalStorage.ts
│   ├── useDebounce.ts
│   └── index.ts
├── types/
│   ├── model.ts
│   ├── hardware.ts
│   ├── config.ts
│   └── index.ts
├── utils/
│   ├── tensorUtils.ts
│   ├── formatters.ts
│   ├── validators.ts
│   ├── constants.ts
│   └── index.ts
├── context/
│   ├── AppContext.tsx
│   ├── ModelContext.tsx
│   └── index.ts
├── styles/
│   ├── globals.css
│   └── components.css
├── App.tsx
├── main.tsx
└── vite-env.d.ts
```

## Implementation Phases

### Phase 1: Foundation & Core Setup

#### 1.1 Basic UI Components
```typescript
// src/components/ui/Button.tsx
import { ButtonHTMLAttributes, forwardRef } from 'react'
import { clsx } from 'clsx'

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'outline' | 'ghost'
  size?: 'sm' | 'md' | 'lg'
  loading?: boolean
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant = 'primary', size = 'md', loading, children, disabled, ...props }, ref) => {
    return (
      <button
        className={clsx(
          'inline-flex items-center justify-center rounded-lg font-medium transition-colors',
          'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary-500',
          'disabled:pointer-events-none disabled:opacity-50',
          {
            'bg-primary-600 text-white hover:bg-primary-700': variant === 'primary',
            'bg-secondary-100 text-secondary-900 hover:bg-secondary-200': variant === 'secondary',
            'border border-secondary-300 bg-white hover:bg-secondary-50': variant === 'outline',
            'hover:bg-secondary-100': variant === 'ghost',
          },
          {
            'h-8 px-3 text-sm': size === 'sm',
            'h-10 px-4': size === 'md',
            'h-12 px-6 text-lg': size === 'lg',
          },
          className
        )}
        ref={ref}
        disabled={disabled || loading}
        {...props}
      >
        {loading && (
          <svg className="mr-2 h-4 w-4 animate-spin" viewBox="0 0 24 24">
            <circle cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" opacity="0.25" />
            <path fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
          </svg>
        )}
        {children}
      </button>
    )
  }
)
```

#### 1.2 Type Definitions
```typescript
// src/types/index.ts
export * from './model'
export * from './hardware'
export * from './config'

// src/types/model.ts
export type TensorDataType = 'F32' | 'F16' | 'BF16' | 'Q8_0' | 'Q4_K_M' | 'Q4_K_S' | 'Q2_K' | 'Q3_K_M' | 'Q3_K_S' | 'Q5_K_M' | 'Q5_K_S' | 'Q6_K'

export interface ModelMetadata {
  id: string
  name: string
  author: string
  description?: string
  tags: string[]
  downloads: number
  likes: number
  createdAt: string
  updatedAt: string
  safetensors?: SafetensorsMetadata
}

export interface SafetensorsMetadata {
  total_size: number
  weight_map: Record<string, string>
  metadata: Record<string, TensorMetadata>
}

export interface TensorMetadata {
  dtype: TensorDataType
  shape: number[]
  data_offsets: [number, number]
}

export interface TensorInfo {
  name: string
  dtype: TensorDataType
  shape: number[]
  size: number
  layerType: LayerType
  layerIndex?: number
}

export type LayerType = 'embedding' | 'attention' | 'ffn_gate' | 'ffn_up' | 'ffn_down' | 'norm' | 'output' | 'other'
```

#### 1.3 Application Context
```typescript
// src/context/AppContext.tsx
import { createContext, useContext, useReducer, ReactNode } from 'react'
import { ModelMetadata, HardwareConfig, ResourcePlan } from '@/types'

interface AppState {
  selectedModel: ModelMetadata | null
  hardwareConfig: HardwareConfig
  resourcePlan: ResourcePlan | null
  currentTab: number
  mode: 'simple' | 'advanced'
}

type AppAction = 
  | { type: 'SET_MODEL'; payload: ModelMetadata }
  | { type: 'SET_HARDWARE'; payload: HardwareConfig }
  | { type: 'SET_RESOURCE_PLAN'; payload: ResourcePlan }
  | { type: 'SET_TAB'; payload: number }
  | { type: 'SET_MODE'; payload: 'simple' | 'advanced' }

const initialState: AppState = {
  selectedModel: null,
  hardwareConfig: {
    local: { ram: 16, vram: 12, cpuCores: 8 },
    rpcNodes: []
  },
  resourcePlan: null,
  currentTab: 0,
  mode: 'simple'
}

function appReducer(state: AppState, action: AppAction): AppState {
  switch (action.type) {
    case 'SET_MODEL':
      return { ...state, selectedModel: action.payload }
    case 'SET_HARDWARE':
      return { ...state, hardwareConfig: action.payload }
    case 'SET_RESOURCE_PLAN':
      return { ...state, resourcePlan: action.payload }
    case 'SET_TAB':
      return { ...state, currentTab: action.payload }
    case 'SET_MODE':
      return { ...state, mode: action.payload }
    default:
      return state
  }
}

const AppContext = createContext<{
  state: AppState
  dispatch: React.Dispatch<AppAction>
} | null>(null)

export function AppProvider({ children }: { children: ReactNode }) {
  const [state, dispatch] = useReducer(appReducer, initialState)
  
  return (
    <AppContext.Provider value={{ state, dispatch }}>
      {children}
    </AppContext.Provider>
  )
}

export function useAppContext() {
  const context = useContext(AppContext)
  if (!context) {
    throw new Error('useAppContext must be used within AppProvider')
  }
  return context
}
```

### Phase 2: Core Services Implementation

#### 2.1 Hugging Face Service
```typescript
// src/services/huggingface.ts
import { parseSafetensorsMetadata } from '@huggingface/hub'
import { ModelMetadata, SafetensorsMetadata } from '@/types'

export class HuggingFaceService {
  private cache = new Map<string, { data: SafetensorsMetadata; timestamp: number }>()
  private readonly CACHE_TTL = 24 * 60 * 60 * 1000 // 24 hours

  async searchModels(query: string, filters?: {
    library?: string[]
    tags?: string[]
    sort?: 'downloads' | 'likes' | 'updated'
    limit?: number
  }): Promise<ModelMetadata[]> {
    const params = new URLSearchParams({
      search: query,
      filter: 'safetensors',
      sort: filters?.sort || 'downloads',
      limit: String(filters?.limit || 20)
    })

    if (filters?.library) {
      filters.library.forEach(lib => params.append('library', lib))
    }

    if (filters?.tags) {
      filters.tags.forEach(tag => params.append('tags', tag))
    }

    const response = await fetch(`https://huggingface.co/api/models?${params}`)
    if (!response.ok) {
      throw new Error(`Failed to search models: ${response.statusText}`)
    }

    const models = await response.json()
    return models.map(this.transformModelData)
  }

  async getModelMetadata(modelId: string): Promise<SafetensorsMetadata> {
    // Check cache first
    const cached = this.cache.get(modelId)
    if (cached && Date.now() - cached.timestamp < this.CACHE_TTL) {
      return cached.data
    }

    try {
      // Try to get metadata from index file first
      const metadata = await parseSafetensorsMetadata({
        repo: modelId,
        filename: 'model.safetensors.index.json'
      })

      this.cache.set(modelId, { data: metadata, timestamp: Date.now() })
      return metadata
    } catch (error) {
      // Fallback to single file
      try {
        const metadata = await parseSafetensorsMetadata({
          repo: modelId,
          filename: 'model.safetensors'
        })

        this.cache.set(modelId, { data: metadata, timestamp: Date.now() })
        return metadata
      } catch (fallbackError) {
        throw new Error(`Failed to fetch model metadata: ${fallbackError}`)
      }
    }
  }

  private transformModelData(apiModel: any): ModelMetadata {
    return {
      id: apiModel.id,
      name: apiModel.id.split('/').pop() || apiModel.id,
      author: apiModel.id.split('/')[0] || 'Unknown',
      description: apiModel.description,
      tags: apiModel.tags || [],
      downloads: apiModel.downloads || 0,
      likes: apiModel.likes || 0,
      createdAt: apiModel.createdAt,
      updatedAt: apiModel.lastModified
    }
  }
}

export const huggingFaceService = new HuggingFaceService()
```

#### 2.2 Memory Calculator Service
```typescript
// src/services/memoryCalculator.ts
import { TensorInfo, TensorDataType, MemoryAllocation, TensorAssignment } from '@/types'

const DTYPE_BYTES: Record<TensorDataType, number> = {
  'F32': 4,
  'F16': 2,
  'BF16': 2,
  'Q8_0': 1.125,
  'Q4_K_M': 0.55,
  'Q4_K_S': 0.55,
  'Q2_K': 0.34,
  'Q3_K_M': 0.43,
  'Q3_K_S': 0.43,
  'Q5_K_M': 0.69,
  'Q5_K_S': 0.69,
  'Q6_K': 0.86
}

export class MemoryCalculatorService {
  calculateTensorSize(tensor: { dtype: TensorDataType; shape: number[] }): number {
    const elements = tensor.shape.reduce((acc, dim) => acc * dim, 1)
    const bytesPerElement = DTYPE_BYTES[tensor.dtype]
    return elements * bytesPerElement
  }

  calculateMemoryAllocation(
    tensors: TensorInfo[],
    assignments: TensorAssignment[]
  ): MemoryAllocation {
    const allocation: MemoryAllocation = {
      cpu: 0,
      gpu: 0,
      rpc: {}
    }

    // Sort assignments by priority
    const sortedAssignments = [...assignments].sort((a, b) => a.priority - b.priority)

    tensors.forEach(tensor => {
      // Find the first matching assignment
      const assignment = sortedAssignments.find(a => 
        new RegExp(a.tensorPattern).test(tensor.name)
      )

      if (!assignment) return

      const size = tensor.size

      switch (assignment.target) {
        case 'CPU':
          allocation.cpu += size
          break
        case 'GPU':
          allocation.gpu += size
          break
        default:
          // RPC node (e.g., 'RPC1', 'RPC2')
          if (assignment.target.startsWith('RPC')) {
            const nodeId = assignment.target
            allocation.rpc[nodeId] = (allocation.rpc[nodeId] || 0) + size
          }
          break
      }
    })

    return allocation
  }

  estimateStartupTime(allocation: MemoryAllocation): number {
    // Base startup time
    let startupTime = 10 // seconds

    // Add time based on model size
    const totalSize = allocation.cpu + allocation.gpu + 
      Object.values(allocation.rpc).reduce((sum, size) => sum + size, 0)
    
    const sizeGB = totalSize / (1024 * 1024 * 1024)
    startupTime += sizeGB * 5 // ~5 seconds per GB

    // Add network transfer time for RPC
    const rpcSize = Object.values(allocation.rpc).reduce((sum, size) => sum + size, 0)
    if (rpcSize > 0) {
      const rpcSizeGB = rpcSize / (1024 * 1024 * 1024)
      startupTime += rpcSizeGB * 8 // ~8 seconds per GB for network transfer
    }

    return Math.round(startupTime)
  }

  validateMemoryLimits(
    allocation: MemoryAllocation,
    limits: { cpu: number; gpu: number; rpc: Record<string, number> }
  ): string[] {
    const warnings: string[] = []

    // Check CPU memory (80% threshold)
    if (allocation.cpu > limits.cpu * 0.8) {
      warnings.push(`CPU memory usage exceeds 80% of available RAM`)
    }

    // Check GPU memory (90% threshold)
    if (allocation.gpu > limits.gpu * 0.9) {
      warnings.push(`GPU memory usage exceeds 90% of available VRAM`)
    }

    // Check RPC nodes (80% threshold)
    Object.entries(allocation.rpc).forEach(([nodeId, usage]) => {
      const limit = limits.rpc[nodeId]
      if (limit && usage > limit * 0.8) {
        warnings.push(`RPC node ${nodeId} memory usage exceeds 80% of capacity`)
      }
    })

    return warnings
  }
}

export const memoryCalculator = new MemoryCalculatorService()
```

### Phase 3: Component Implementation

#### 3.1 Model Search Component
```typescript
// src/components/ModelSelector/ModelSearch.tsx
import { useState, useEffect } from 'react'
import { Search, Filter } from 'lucide-react'
import { Button, Input } from '@/components/ui'
import { useDebounce } from '@/hooks'
import { huggingFaceService } from '@/services'
import { ModelMetadata } from '@/types'

interface ModelSearchProps {
  onModelSelect: (model: ModelMetadata) => void
}

export function ModelSearch({ onModelSelect }: ModelSearchProps) {
  const [query, setQuery] = useState('')
  const [models, setModels] = useState<ModelMetadata[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const debouncedQuery = useDebounce(query, 500)

  useEffect(() => {
    if (!debouncedQuery.trim()) {
      setModels([])
      return
    }

    searchModels(debouncedQuery)
  }, [debouncedQuery])

  const searchModels = async (searchQuery: string) => {
    setLoading(true)
    setError(null)

    try {
      const results = await huggingFaceService.searchModels(searchQuery, {
        library: ['transformers'],
        tags: ['text-generation'],
        sort: 'downloads',
        limit: 20
      })
      setModels(results)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to search models')
      setModels([])
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-4">
      <div className="relative">
        <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-secondary-500" />
        <Input
          placeholder="Search models..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          className="pl-10"
        />
      </div>

      <div className="flex items-center gap-2">
        <Button variant="outline" size="sm">
          <Filter className="mr-2 h-4 w-4" />
          Filters
        </Button>
        <select className="rounded-lg border border-secondary-300 px-3 py-1 text-sm">
          <option>Sort: Downloads</option>
          <option>Sort: Likes</option>
          <option>Sort: Updated</option>
        </select>
      </div>

      {error && (
        <div className="rounded-lg bg-red-50 p-4 text-red-700">
          {error}
        </div>
      )}

      {loading && (
        <div className="flex items-center justify-center py-8">
          <div className="h-8 w-8 animate-spin rounded-full border-4 border-primary-200 border-t-primary-600" />
        </div>
      )}

      <div className="space-y-3">
        {models.map((model) => (
          <ModelCard
            key={model.id}
            model={model}
            onSelect={() => onModelSelect(model)}
          />
        ))}
      </div>
    </div>
  )
}
```

## Testing Strategy

### Unit Tests Setup
```typescript
// src/services/__tests__/memoryCalculator.test.ts
import { describe, it, expect } from 'vitest'
import { MemoryCalculatorService } from '../memoryCalculator'

describe('MemoryCalculatorService', () => {
  const calculator = new MemoryCalculatorService()

  it('should calculate tensor size correctly', () => {
    const tensor = {
      dtype: 'F32' as const,
      shape: [1000, 1000]
    }

    const size = calculator.calculateTensorSize(tensor)
    expect(size).toBe(4000000) // 1M elements * 4 bytes
  })

  it('should allocate memory based on assignments', () => {
    const tensors = [
      { name: 'model.embed_tokens.weight', dtype: 'F32' as const, shape: [1000], size: 4000, layerType: 'embedding' as const },
      { name: 'model.layers.0.self_attn.q_proj.weight', dtype: 'F16' as const, shape: [1000], size: 2000, layerType: 'attention' as const }
    ]

    const assignments = [
      { tensorPattern: 'embed_tokens', target: 'CPU' as const, priority: 1 },
      { tensorPattern: 'self_attn', target: 'GPU' as const, priority: 2 }
    ]

    const allocation = calculator.calculateMemoryAllocation(tensors, assignments)
    
    expect(allocation.cpu).toBe(4000)
    expect(allocation.gpu).toBe(2000)
  })
})
```

### Integration Tests
```typescript
// src/components/__tests__/ModelSearch.test.tsx
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { vi } from 'vitest'
import { ModelSearch } from '../ModelSelector/ModelSearch'
import { huggingFaceService } from '@/services'

vi.mock('@/services', () => ({
  huggingFaceService: {
    searchModels: vi.fn()
  }
}))

describe('ModelSearch', () => {
  it('should search models when query is entered', async () => {
    const mockModels = [
      { id: 'test/model', name: 'Test Model', author: 'test', downloads: 100, likes: 10 }
    ]
    
    vi.mocked(huggingFaceService.searchModels).mockResolvedValue(mockModels)

    const onModelSelect = vi.fn()
    render(<ModelSearch onModelSelect={onModelSelect} />)

    const searchInput = screen.getByPlaceholderText('Search models...')
    fireEvent.change(searchInput, { target: { value: 'test model' } })

    await waitFor(() => {
      expect(screen.getByText('Test Model')).toBeInTheDocument()
    })
  })
})
```

## Deployment Configuration

### Docker Setup
```dockerfile
# Dockerfile
FROM node:18-alpine AS builder

WORKDIR /app
COPY package*.json ./
RUN npm ci

COPY . .
RUN npm run build

FROM nginx:alpine
COPY --from=builder /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/nginx.conf

EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
```

### Vercel Deployment
```json
// vercel.json
{
  "builds": [
    {
      "src": "package.json",
      "use": "@vercel/static-build",
      "config": {
        "distDir": "dist"
      }
    }
  ],
  "routes": [
    {
      "src": "/(.*)",
      "dest": "/index.html"
    }
  ]
}
```

This implementation guide provides a comprehensive roadmap for building the llama.cpp resource planner application, with detailed code examples, testing strategies, and deployment configurations.