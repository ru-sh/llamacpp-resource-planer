/**
 * Test regex pattern generation
 * Run with: npx tsx src/services/tensorDistribution.regex-test.ts
 */

import { TensorDistributionOptimizer } from './tensorDistribution';

const optimizer = new TensorDistributionOptimizer();

// Access the private method through a workaround for testing
const generatePattern = (start: number, end: number): string => {
  // @ts-expect-error - accessing private method for testing
  return optimizer.generateLayerRangePattern(start, end);
};

console.log('='.repeat(80));
console.log('REGEX PATTERN GENERATION TESTS');
console.log('='.repeat(80));

const testCases = [
  { start: 0, end: 0, expected: '0', description: 'Single layer 0' },
  { start: 5, end: 5, expected: '5', description: 'Single layer 5' },
  { start: 0, end: 9, expected: '[0-9]', description: 'Layers 0-9' },
  { start: 10, end: 19, expected: '1[0-9]', description: 'Layers 10-19' },
  { start: 20, end: 29, expected: '2[0-9]', description: 'Layers 20-29' },
  { start: 0, end: 5, expected: '(0|1|2|3|4|5)', description: 'Layers 0-5 (small range)' },
  { start: 16, end: 31, expected: '(1[6-9]|2[0-9]|3[0-1])', description: 'Layers 16-31' },
  { start: 0, end: 31, expected: '([0-9]|1[0-9]|2[0-9]|3[0-1])', description: 'Layers 0-31' },
  { start: 10, end: 15, expected: '(10|11|12|13|14|15)', description: 'Layers 10-15 (small range)' },
  { start: 25, end: 35, expected: '(2[5-9]|3[0-5])', description: 'Layers 25-35' },
];

let passed = 0;
let failed = 0;

testCases.forEach(({ start, end, expected, description }) => {
  const pattern = generatePattern(start, end);
  const matches = pattern === expected;
  
  if (matches) {
    console.log(`✅ ${description}`);
    console.log(`   Pattern: ${pattern}`);
    passed++;
  } else {
    console.log(`❌ ${description}`);
    console.log(`   Expected: ${expected}`);
    console.log(`   Got:      ${pattern}`);
    failed++;
  }
});

console.log('\n' + '='.repeat(80));
console.log('PATTERN VALIDATION TESTS');
console.log('='.repeat(80));

// Test that patterns actually match the correct numbers
const validatePattern = (pattern: string, start: number, end: number): boolean => {
  const regex = new RegExp(`^${pattern}$`);
  
  // Test all numbers in range should match
  for (let i = start; i <= end; i++) {
    if (!regex.test(i.toString())) {
      console.log(`❌ Pattern ${pattern} failed to match ${i} (should match)`);
      return false;
    }
  }
  
  // Test numbers outside range should not match
  const testOutside = [
    start - 1,
    end + 1,
    start - 10,
    end + 10,
    0,
    99
  ].filter(n => n >= 0 && (n < start || n > end));
  
  for (const n of testOutside) {
    if (regex.test(n.toString())) {
      console.log(`❌ Pattern ${pattern} incorrectly matched ${n} (should not match)`);
      return false;
    }
  }
  
  return true;
};

const validationTests = [
  { start: 0, end: 9 },
  { start: 10, end: 19 },
  { start: 16, end: 31 },
  { start: 0, end: 31 },
  { start: 25, end: 35 },
  { start: 0, end: 5 },
  { start: 10, end: 15 },
];

validationTests.forEach(({ start, end }) => {
  const pattern = generatePattern(start, end);
  const isValid = validatePattern(pattern, start, end);
  
  if (isValid) {
    console.log(`✅ Pattern for ${start}-${end} correctly matches all numbers in range`);
    console.log(`   Pattern: ${pattern}`);
    passed++;
  } else {
    console.log(`❌ Pattern for ${start}-${end} has matching errors`);
    failed++;
  }
});

console.log('\n' + '='.repeat(80));
console.log('FULL PATTERN EXAMPLES');
console.log('='.repeat(80));

// Show some full pattern examples
const examples = [
  { start: 0, end: 15, tensor: 'ffn_(up|down|gate)', device: 'RPC1' },
  { start: 16, end: 31, tensor: 'ffn_(up|down|gate)', device: 'RPC2' },
  { start: 0, end: 31, tensor: '.*', device: 'RPC1' },
  { start: 10, end: 19, tensor: 'attn_.*', device: 'GPU' },
];

examples.forEach(({ start, end, tensor, device }) => {
  const layerPattern = generatePattern(start, end);
  const fullPattern = `blk\\.${layerPattern}\\.${tensor}=${device}`;
  console.log(`\nLayers ${start}-${end} → ${device}:`);
  console.log(`  ${fullPattern}`);
  
  // Test a few specific layer numbers
  const testLayers = [start, Math.floor((start + end) / 2), end];
  testLayers.forEach(layer => {
    const testString = `blk.${layer}.ffn_up`;
    const regex = new RegExp(fullPattern.replace('=.*', ''));
    const matches = regex.test(testString);
    console.log(`  ${matches ? '✓' : '✗'} Matches: ${testString}`);
  });
});

console.log('\n' + '='.repeat(80));
console.log('TEST SUMMARY');
console.log('='.repeat(80));
console.log(`✅ Passed: ${passed}`);
console.log(`❌ Failed: ${failed}`);
console.log(`📊 Total: ${passed + failed}`);
console.log(`🎯 Success Rate: ${((passed / (passed + failed)) * 100).toFixed(1)}%`);
console.log('='.repeat(80));

if (failed > 0) {
  process.exit(1);
}