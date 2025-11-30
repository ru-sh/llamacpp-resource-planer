# Llama.cpp Resource Planner - UI/UX Specification

## Design System & Visual Identity

### Color Palette
```css
/* Primary Colors */
--primary-50: #eff6ff;
--primary-500: #3b82f6;
--primary-600: #2563eb;
--primary-700: #1d4ed8;

/* Secondary Colors */
--secondary-50: #f8fafc;
--secondary-500: #64748b;
--secondary-600: #475569;

/* Status Colors */
--success-500: #10b981;
--warning-500: #f59e0b;
--error-500: #ef4444;
--info-500: #06b6d4;

/* Memory Usage Colors */
--cpu-color: #8b5cf6;
--gpu-color: #10b981;
--rpc-color: #f59e0b;
```

### Typography Scale
- **Headings**: Inter font family
- **Body**: Inter font family
- **Code**: JetBrains Mono

### Component Design Tokens
- **Border Radius**: 0.5rem (rounded-lg)
- **Shadows**: Tailwind's shadow-lg for cards
- **Spacing**: 4px base unit (Tailwind's spacing scale)

## Application Layout Structure

### Header Component
```
┌─────────────────────────────────────────────────────────────┐
│ 🦙 Llama.cpp Resource Planner    [Simple] [Advanced]  [?]   │
└─────────────────────────────────────────────────────────────┘
```

**Features:**
- Logo and application title
- Mode toggle (Simple/Advanced)
- Help/documentation link
- Responsive: Collapses to hamburger menu on mobile

### Main Layout (Desktop)
```
┌─────────────────────────────────────────────────────────────┐
│                        Header                               │
├─────────────────────────────────┬───────────────────────────┤
│                                 │                           │
│           Main Content          │      Memory Preview       │
│                                 │                           │
│  ┌─────────────────────────────┐│  ┌─────────────────────┐  │
│  │ Tab 1: Model Selection      ││  │ 💾 Memory Usage     │  │
│  │ Tab 2: Hardware Config      ││  │                     │  │
│  │ Tab 3: Resource Planning    ││  │ CPU:  4.2GB / 16GB  │  │
│  │ Tab 4: Command Generation   ││  │ GPU:  7.8GB / 12GB  │  │
│  └─────────────────────────────┘│  │ RPC1: 2.1GB / 8GB   │  │
│                                 │  │                     │  │
│                                 │  └─────────────────────┘  │
│                                 │                           │
└─────────────────────────────────┴───────────────────────────┘
```

### Mobile Layout (Responsive)
```
┌─────────────────────────────────┐
│            Header               │
├─────────────────────────────────┤
│                                 │
│        Main Content             │
│                                 │
│  ┌─────────────────────────────┐│
│  │ Tab Navigation              ││
│  └─────────────────────────────┘│
│                                 │
│  ┌─────────────────────────────┐│
│  │ Active Tab Content          ││
│  │                             ││
│  └─────────────────────────────┘│
│                                 │
│  ┌─────────────────────────────┐│
│  │ Collapsible Memory Preview  ││
│  └─────────────────────────────┘│
│                                 │
└─────────────────────────────────┘
```

## Tab-by-Tab UI Specifications

### Tab 1: Model Selection

#### Model Search Interface
```
┌─────────────────────────────────────────────────────────────┐
│ 🔍 Search models...                                    [🔍] │
├─────────────────────────────────────────────────────────────┤
│ Filters: [All] [GGUF] [Safetensors] [Sort: Downloads ▼]     │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │ 📦 microsoft/DialoGPT-medium                           │ │
│ │ 💾 1.2GB • 🔥 15.2K downloads • ⭐ 234 likes           │ │
│ │ Conversational AI model fine-tuned on Reddit data     │ │
│ │                                    [Select] [Preview] │ │
│ └─────────────────────────────────────────────────────────┘ │
│                                                             │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │ 📦 unsloth/MiniMax-M2-GGUF                             │ │
│ │ 💾 4.8GB • 🔥 8.7K downloads • ⭐ 156 likes            │ │
│ │ Efficient language model with Q4_K quantization       │ │
│ │                                    [Select] [Preview] │ │
│ └─────────────────────────────────────────────────────────┘ │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Features:**
- Real-time search with debouncing
- Filter by model type, quantization
- Sort by downloads, likes, recent updates
- Model cards showing key metrics
- Preview modal for detailed model information

#### Selected Model Details
```
┌─────────────────────────────────────────────────────────────┐
│ ✅ Selected: unsloth/MiniMax-M2-GGUF                        │
├─────────────────────────────────────────────────────────────┤
│ Model Size: 4.8GB                                          │
│ Quantization: Q4_K_M                                        │
│ Architecture: Llama                                         │
│ Context Length: 32,768 tokens                              │
│ Parameters: 7B                                              │
│                                                             │
│ 📊 Tensor Analysis:                                         │
│ • Embedding layers: 512MB                                  │
│ • Attention layers: 2.1GB                                  │
│ • FFN layers: 1.8GB                                        │
│ • Output layers: 256MB                                     │
│                                                             │
│ [Change Model] [View on Hugging Face]                      │
└─────────────────────────────────────────────────────────────┘
```

### Tab 2: Hardware Configuration

#### System Hardware Input
```
┌─────────────────────────────────────────────────────────────┐
│ 🖥️ Local System Hardware                                   │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│ System RAM (GB)     [16        ] 💡 Recommended: 16GB+     │
│ GPU VRAM (GB)       [12        ] 💡 Optional for CPU mode  │
│ CPU Cores           [8         ] 💡 Physical cores only    │
│ GPU Model           [RTX 4070  ] 💡 Optional                │
│                                                             │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │ 📋 Hardware Presets                                     │ │
│ │ [Gaming PC]  [Workstation]  [Server]  [Custom]         │ │
│ └─────────────────────────────────────────────────────────┘ │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

#### RPC Nodes Configuration
```
┌─────────────────────────────────────────────────────────────┐
│ 🌐 RPC Remote Nodes                          [+ Add Node]   │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │ ☑️ Node 1: GPU Server                                   │ │
│ │ Host: 192.168.1.100    Port: 8080                      │ │
│ │ RAM: 32GB    VRAM: 24GB    CPU: 16 cores               │ │
│ │                                    [Edit] [Remove] [⚡] │ │
│ └─────────────────────────────────────────────────────────┘ │
│                                                             │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │ ☐ Node 2: CPU Server                                   │ │
│ │ Host: 192.168.1.101    Port: 8080                      │ │
│ │ RAM: 64GB    VRAM: 0GB     CPU: 32 cores               │ │
│ │                                    [Edit] [Remove] [⚡] │ │
│ └─────────────────────────────────────────────────────────┘ │
│                                                             │
│ 💡 Test connection with ⚡ button                           │
└─────────────────────────────────────────────────────────────┘
```

### Tab 3: Resource Planning

#### Simple Mode Interface
```
┌─────────────────────────────────────────────────────────────┐
│ 🎯 Resource Allocation Strategy                             │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │ ◉ CPU Only                                             │ │
│ │   All processing on CPU memory                         │ │
│ │   💾 Estimated usage: 4.8GB RAM                        │ │
│ └─────────────────────────────────────────────────────────┘ │
│                                                             │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │ ○ GPU Accelerated                                      │ │
│ │   Maximum GPU utilization with CPU fallback           │ │
│ │   💾 Estimated usage: 4.2GB VRAM + 0.6GB RAM          │ │
│ └─────────────────────────────────────────────────────────┘ │
│                                                             │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │ ○ Balanced CPU/GPU                                     │ │
│ │   Optimal distribution for mixed workloads             │ │
│ │   💾 Estimated usage: 2.4GB VRAM + 2.4GB RAM          │ │
│ └─────────────────────────────────────────────────────────┘ │
│                                                             │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │ ○ RPC Distributed                                      │ │
│ │   Distribute across local and remote nodes             │ │
│ │   💾 Estimated usage: 1.2GB local + 3.6GB remote      │ │
│ └─────────────────────────────────────────────────────────┘ │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

#### Advanced Mode Interface
```
┌─────────────────────────────────────────────────────────────┐
│ ⚙️ Advanced Tensor Distribution                             │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│ Layer Type          Pattern                    Target       │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │ Embedding      ^(token_embd|embed_tokens)    [GPU    ▼] │ │
│ │ Attention Q/K  \.attn\.(q|k)_proj           [GPU    ▼] │ │
│ │ Attention V/O  \.attn\.(v|o)_proj           [CPU    ▼] │ │
│ │ FFN Gate       \.ffn_gate                   [RPC1   ▼] │ │
│ │ FFN Up         \.ffn_up                     [RPC1   ▼] │ │
│ │ FFN Down       \.ffn_down                   [CPU    ▼] │ │
│ │ Layer Norm     \.(ln|norm)                  [CPU    ▼] │ │
│ │ Output         ^(output|lm_head)            [GPU    ▼] │ │
│ └─────────────────────────────────────────────────────────┘ │
│                                                             │
│ [+ Add Custom Rule]  [Reset to Preset]  [Validate Config]  │
│                                                             │
│ ⚠️ Warnings:                                                │
│ • GPU memory usage (11.2GB) exceeds available VRAM (12GB)  │
│ • Consider moving some layers to CPU                       │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Tab 4: Command Generation

#### Generated Command Preview
```
┌─────────────────────────────────────────────────────────────┐
│ 🚀 Generated llama.cpp Command                              │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │ /home/user/llama.cpp/build/bin/llama-server \           │ │
│ │       -hf unsloth/MiniMax-M2-GGUF:Q4_K_XL \             │ │
│ │       --threads 8 \                                     │ │
│ │       --n-gpu-layers 999 \                              │ │
│ │       --ctx-size 30000 \                                │ │
│ │       --temp 1.0 \                                      │ │
│ │       --top-p 0.95 \                                    │ │
│ │       --top-k 40 \                                      │ │
│ │       -ot "blk\.[1-9][5-9]\.ffn_(up|down|gate)=CPU" \   │ │
│ │       -ot "blk\.61\.ffn_up=RPC1" \                      │ │
│ │       --port 8080                                       │ │
│ └─────────────────────────────────────────────────────────┘ │
│                                                             │
│ [📋 Copy Command]  [💾 Save Config]  [📤 Export]           │
│                                                             │
│ 📊 Estimated Resource Usage:                               │
│ • Local CPU: 2.4GB / 16GB (15%)                           │
│ • Local GPU: 4.2GB / 12GB (35%)                           │
│ • RPC Node 1: 1.8GB / 32GB (6%)                           │
│                                                             │
│ ⏱️ Estimated startup time: ~45 seconds                     │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

#### Additional Configuration Options
```
┌─────────────────────────────────────────────────────────────┐
│ ⚙️ Additional Parameters                                    │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│ Context Size        [30000     ] tokens                     │
│ Temperature         [1.0       ] (0.1 - 2.0)               │
│ Top-P               [0.95      ] (0.1 - 1.0)               │
│ Top-K               [40        ] (1 - 100)                 │
│ Server Port         [8080      ]                           │
│ Thread Count        [8         ] (auto-detected)           │
│                                                             │
│ ☑️ Enable chat template                                     │
│ ☑️ Enable CORS                                              │
│ ☐ Enable metrics endpoint                                  │
│ ☐ Enable embedding mode                                    │
│                                                             │
│ Custom Arguments:                                           │
│ [--rope-freq-base 10000                                  ] │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## Memory Usage Visualization

### Memory Preview Sidebar
```
┌─────────────────────────┐
│ 💾 Memory Usage         │
├─────────────────────────┤
│                         │
│ 🖥️ Local System         │
│ ████████░░ CPU 80%      │
│ 4.2GB / 16GB            │
│                         │
│ 🎮 GPU                  │
│ ██████░░░░ VRAM 60%     │
│ 7.2GB / 12GB            │
│                         │
│ 🌐 RPC Nodes            │
│ Node 1: ███░░░░░░░ 30%  │
│ 2.4GB / 8GB             │
│                         │
│ Node 2: ██░░░░░░░░ 20%  │
│ 1.6GB / 8GB             │
│                         │
│ ⚠️ Warnings: 1          │
│ [View Details]          │
│                         │
└─────────────────────────┘
```

### Detailed Memory Breakdown Modal
```
┌─────────────────────────────────────────────────────────────┐
│ 📊 Detailed Memory Analysis                            [×]  │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│ Layer Type Distribution:                                    │
│                                                             │
│ Embedding Layers    ████░░░░░░  512MB  (CPU)               │
│ Attention Layers    ████████░░  2.1GB  (GPU)               │
│ FFN Gate Layers     ██████░░░░  1.2GB  (RPC1)              │
│ FFN Up Layers       ██████░░░░  1.2GB  (RPC1)              │
│ FFN Down Layers     ████░░░░░░  800MB  (CPU)               │
│ Normalization       ██░░░░░░░░  128MB  (CPU)               │
│ Output Layers       ███░░░░░░░  256MB  (GPU)               │
│                                                             │
│ Memory Efficiency: 87% (Good)                              │
│ Network Bandwidth Required: ~2.4GB (RPC transfer)          │
│                                                             │
│ [Export Report] [Optimize Further]                         │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## User Experience Flow

### Primary User Journey
1. **Model Selection**
   - User searches for a model
   - Previews model details and requirements
   - Selects model for configuration

2. **Hardware Configuration**
   - User inputs local system specs
   - Optionally configures RPC nodes
   - System validates hardware specifications

3. **Resource Planning**
   - User chooses between Simple/Advanced mode
   - In Simple: Selects preset strategy
   - In Advanced: Customizes tensor distribution
   - Real-time memory usage feedback

4. **Command Generation**
   - System generates optimized command
   - User reviews and adjusts parameters
   - Copies command or exports configuration

### Error States & Edge Cases

#### No Model Selected
```
┌─────────────────────────────────────────────────────────────┐
│ ⚠️ No Model Selected                                        │
│                                                             │
│ Please select a model from the Model Selection tab         │
│ before proceeding with resource planning.                  │
│                                                             │
│ [Go to Model Selection]                                     │
└─────────────────────────────────────────────────────────────┘
```

#### Insufficient Memory Warning
```
┌─────────────────────────────────────────────────────────────┐
│ ⚠️ Memory Warning                                           │
│                                                             │
│ The selected configuration requires 18.2GB of memory       │
│ but only 16GB is available on your system.                 │
│                                                             │
│ Suggestions:                                                │
│ • Move more layers to RPC nodes                            │
│ • Use a smaller model                                      │
│ • Enable CPU-only mode                                     │
│                                                             │
│ [Auto-Optimize] [Ignore Warning]                           │
└─────────────────────────────────────────────────────────────┘
```

#### RPC Connection Failed
```
┌─────────────────────────────────────────────────────────────┐
│ ❌ RPC Connection Failed                                    │
│                                                             │
│ Unable to connect to RPC node "GPU Server"                 │
│ (192.168.1.100:8080)                                       │
│                                                             │
│ • Check network connectivity                               │
│ • Verify llama.cpp RPC server is running                  │
│ • Confirm firewall settings                               │
│                                                             │
│ [Retry Connection] [Disable Node] [Edit Settings]          │
└─────────────────────────────────────────────────────────────┘
```

## Accessibility Features

### Keyboard Navigation
- Tab order follows logical flow
- All interactive elements accessible via keyboard
- Escape key closes modals and dropdowns
- Enter key activates primary actions

### Screen Reader Support
- Semantic HTML structure
- ARIA labels for complex components
- Live regions for dynamic content updates
- Descriptive alt text for icons

### Visual Accessibility
- High contrast color scheme option
- Scalable text (respects browser zoom)
- Focus indicators on all interactive elements
- Color-blind friendly memory usage colors

## Responsive Design Breakpoints

### Mobile (< 768px)
- Single column layout
- Collapsible sidebar becomes bottom sheet
- Touch-friendly button sizes (44px minimum)
- Simplified advanced mode interface

### Tablet (768px - 1024px)
- Two-column layout with collapsible sidebar
- Optimized for touch interaction
- Larger form inputs and buttons

### Desktop (> 1024px)
- Full three-column layout
- Hover states and tooltips
- Keyboard shortcuts displayed
- Maximum content width for readability

This comprehensive UI/UX specification provides a complete blueprint for implementing an intuitive and powerful interface for the llama.cpp resource planner application.