const fs = require('fs');

const filePath = './tensorDistribution.ts';
let content = fs.readFileSync(filePath, 'utf8');

// Function names to update
const functions = [
  'latencyOptimizedDistribution',
  'memoryOptimizedDistribution', 
  'sequentialDistribution',
  'networkOptimizedDistribution'
];

functions.forEach(funcName => {
  // Pattern to match the return statement in each function
  const pattern = new RegExp(
    `(private ${funcName}[\\s\\S]*?const patternDetails = this\\.buildPatternDetails\\(result\\.allocations, patterns, model\\);)\\n\\n(\\s+return \\{[\\s\\S]*?patternDetails\\n\\s+\\};\\n\\s+\\})`,
    'g'
  );
  
  content = content.replace(pattern, (match, before, returnBlock) => {
    // Add validation before return
    const validation = `\n    const warnings = this.validateAllocations(
      {
        mainGpuUsed: result.mainGpuUsed,
        additionalGpuUsed: result.additionalGpuUsed,
        rpcUsed: result.rpcUsed,
        cpuUsed: result.cpuUsed
      },
      hardware,
      rpcNodes
    );\n`;
    
    // Update return block to include warnings and safetyMarginUsed
    const updatedReturn = returnBlock.replace(
      /patternDetails\n(\s+)\};/,
      'patternDetails,\n$1  warnings,\n$1  safetyMarginUsed: 0.85\n$1};'
    );
    
    return before + validation + updatedReturn;
  });
});

fs.writeFileSync(filePath, content);
console.log('Updated all distribution functions');
